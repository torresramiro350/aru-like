from __future__ import annotations

from pathlib import Path
from typing import List

import astropy.units as u
import healpy as hp
import numpy as np
from astropy.io import fits
from astropy.table import Column, Table, join_skycoord, vstack
from astropy.wcs import WCS
from photutils.segmentation import SourceCatalog, SourceFinder

from ..logging import get_logger

logger = get_logger(__name__)


_SEG_COLUMNS = [
    "label",
    "x_centroid",
    "y_centroid",
    "sky_centroid",
    "area",
    "semimajor_axis",
    "semiminor_axis",
    "orientation",
    "eccentricity",
    "min_value",
    "max_value",
    "covariance",
    "elongation",
    "equivalent_radius",
    "fwhm",
]

_SEG_FCOLUMNS = [
    "sky_centroid.ra",
    "sky_centroid.dec",
    "area",
    "semimajor_axis",
    "semiminor_axis",
    "orientation",
    "eccentricity",
    "min_value",
    "max_value",
    "elongation",
    "equivalent_radius",
    "fwhm",
]


def _make_patch_wcs_header(
    ra: float, dec: float, naxis1: int, naxis2: int, resolution: u.Quantity
) -> fits.Header:
    """Build a gnomonic (CAR) WCS header centred on (ra, dec).

    :param ra: Centre right ascension [deg].
    :param dec: Centre declination [deg].
    :param naxis1: Number of pixels along the RA axis.
    :param naxis2: Number of pixels along the Dec axis.
    :param resolution: Angular size of one pixel (astropy Quantity with angle unit).
    :return: A populated ``astropy.io.fits.Header`` ready for WCS parsing.
    """
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = naxis1
    hdr["NAXIS2"] = naxis2
    hdr["CTYPE1"] = "RA---CAR"
    hdr["CTYPE2"] = "DEC--CAR"
    hdr["CRPIX1"] = (naxis1 + 1) / 2
    hdr["CRPIX2"] = (naxis2 + 1) / 2
    hdr["CDELT1"] = -resolution.to(u.deg).value
    hdr["CDELT2"] = resolution.to(u.deg).value
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["COORDSYS"] = "icrs"
    hdr["CRVAL1"] = ra
    hdr["CRVAL2"] = dec
    return hdr


def blind_search_on_array(
    skymap: np.ndarray,
    src_pix_radius: int,
    threshold: float,
    test_radius: u.Quantity = 10 * u.deg,
    resolution: u.Quantity = 3 * u.arcmin,
) -> Table | None:
    """Run the photutils segmentation-based blind search on an in-memory HEALPix
    significance array.

    The sky is divided into ``nside=8`` HEALPix tiles; each tile is reprojected
    onto a flat CAR patch, and ``photutils.SourceFinder`` detects connected
    regions above ``threshold``. Detections from overlapping patches are
    deduplicated by grouping sky centroids within 0.6 deg of each other and
    averaging their properties.

    :param skymap: Full-sky significance HEALPix array (RING ordering).
    :param src_pix_radius: Expected source radius in projected pixels; sets the
        minimum connected area as ``pi * src_pix_radius**2``.
    :param threshold: Detection threshold in map units (sigma).
    :param test_radius: Angular half-size of each reprojection patch.
    :param resolution: Angular size of one projected pixel.
    :return: Averaged source catalog as an astropy Table, or ``None`` if no
        sources are detected or the aggregation step fails.
    """
    from reproject import reproject_from_healpix

    list_of_sources: List[Table] = []
    # Patches must overlap: nside=8 tile centres are ~7.3 deg apart.
    width = height = 2 * test_radius

    if src_pix_radius == 0:
        min_npix = 1
    else:
        min_npix = int(np.ceil(np.pi * src_pix_radius**2))

    nside_search: int = 8
    nregions = hp.nside2npix(nside_search)
    naxis1 = int(np.ceil((width / resolution).decompose().value))
    naxis2 = int(np.ceil((height / resolution).decompose().value))

    finder = SourceFinder(min_npix, contrast=0.1, progress_bar=False, deblend=False)

    ras, decs = hp.pix2ang(nside_search, np.arange(nregions), lonlat=True)
    for ra, dec in zip(ras, decs):
        target_header = _make_patch_wcs_header(ra, dec, naxis1, naxis2, resolution)
        wcs = WCS(target_header)

        try:
            proj_map, _ = reproject_from_healpix(
                (skymap, "icrs"), target_header, nested=False, order=1, field=0
            )
        except Exception as exc:
            logger.warning(
                f"Reprojection failed for patch (ra={ra:.1f}, dec={dec:.1f}): {exc}"
            )
            continue

        sources = finder(proj_map, threshold)
        if sources is None or sources.nlabels == 0:
            continue
        try:
            catalog = SourceCatalog(proj_map, sources, wcs=wcs)
            catalog = catalog.to_table(_SEG_COLUMNS)
        except Exception as exc:
            logger.warning(
                f"Catalog construction failed for patch (ra={ra:.1f}, dec={dec:.1f}): {exc}"
            )
            continue

        list_of_sources.append(catalog)

    average_table: Table | None = None
    try:
        valid_sources = [srcs for srcs in list_of_sources if srcs is not None]
        if not valid_sources:
            logger.info("No sources detected across all patches.")
            return None

        src_table = vstack(valid_sources, join_type="exact", metadata_conflicts="silent")
        allcoord = src_table["sky_centroid"]
        join_func = join_skycoord(0.6 * u.deg)
        srcid = Column(join_func(allcoord, allcoord)[0], name="SrcId")
        src_table.add_column(srcid)

        grouped_catalog = src_table.group_by("SrcId")
        coords = grouped_catalog["sky_centroid"]
        ras_col = Column(coords.ra.wrap_at(180 * u.deg).deg, name="sky_centroid.ra")
        decs_col = Column(coords.dec.deg, name="sky_centroid.dec")

        grouped_catalog.add_columns([ras_col, decs_col])
        grouped_catalog.remove_column("sky_centroid")

        average_table = grouped_catalog[_SEG_FCOLUMNS].groups.aggregate(np.mean)
    except Exception as exc:
        logger.error(
            f"Source aggregation/deduplication failed: {exc}. "
            "Returning None — inspect patch-level warnings above for root cause.",
            exc_info=True,
        )
        average_table = None

    return average_table


def blind_search_on_h2d(
    skymap: np.ma.MaskedArray, wcs: WCS, src_pix_radius: int, threshold: float
) -> Table | None:
    """Segmentation-based blind search on a 2-D (Dec x RA) significance map.

    Runs ``photutils.SourceFinder`` on *skymap* and builds a source catalog
    with sky centroids from *wcs*.  Masked and non-finite pixels (e.g.
    ``-inf`` from TS = 0) are excluded from both the detection and the
    catalog.

    :param skymap: significance image, shape ``(n_dec, n_ra)`` as written
        by :func:`save_th2d`.
    :param wcs: celestial WCS of *skymap* (CAR, equatorial).
    :param src_pix_radius: expected source radius in pixels; the minimum
        connected area is ``ceil(pi * src_pix_radius**2)`` (1 if 0).
    :param threshold: detection threshold in sigma.
    :return: catalog with the :data:`_SEG_COLUMNS` (``sky_centroid``
        replaced by ``sky_centroid.ra`` / ``sky_centroid.dec``), or
        ``None`` if nothing is detected or the catalog step fails.
    """
    if src_pix_radius == 0:
        min_npix = 1
    else:
        min_npix = int(np.ceil(np.pi * src_pix_radius**2))

    values = np.ma.getdata(skymap).astype(np.float64)
    mask = np.ma.getmaskarray(skymap) | ~np.isfinite(values)
    data = np.where(mask, 0.0, values)

    finder = SourceFinder(min_npix, contrast=0.1, deblend=False)
    sources = finder(data, threshold, mask=mask)
    if sources is None or sources.n_labels == 0:
        return None

    try:
        catalog = SourceCatalog(data, sources, mask=mask, wcs=wcs)
        catalog = catalog.to_table(columns=_SEG_COLUMNS)
        coords = catalog["sky_centroid"]
        ras_col = Column(coords.ra.deg, name="sky_centroid.ra")
        decs_col = Column(coords.dec.deg, name="sky_centroid.dec")
        catalog.add_columns([ras_col, decs_col])
        catalog.remove_column("sky_centroid")
    except Exception as exc:
        logger.warning("SourceCatalog failed: %s", exc, exc_info=True)
        catalog = None

    return catalog


def blind_search(
    skymap_filepath: Path,
    src_pix_radius: int,
    threshold: float,
    test_radius: u.Quantity | None = 10 * u.deg,
    resolution: u.Quantity | None = 3 * u.arcmin,
    is_h2d: bool = False,
    extname: str = "PRIMARY",
) -> Table | None:
    """Photutils segmentation-based blind search on a HEALPix significance map.

    Reads the map from ``skymap_filepath`` and delegates to
    :func:`blind_search_on_array`, which documents all parameters.

    :param skymap_filepath: Path to a HEALPix FITS significance map.
    :param src_pix_radius: Expected source radius in projected pixels.
    :param threshold: Detection threshold in map units (sigma, or TS for a
        TS map).
    :param test_radius: Angular half-size of each reprojection patch.
    :param resolution: Angular size of one projected pixel.
    :param is_h2d: Healpix map or 2D histogram?
    :param extname: HDU of a 2D-histogram file to search (``is_h2d`` only):
        ``PRIMARY`` (ARU significance or TS), or one of the extra maps written
        by ``arusigmap``, e.g. ``SIG_EXCESS``, ``SIG_DEFICIT``, ``SIG_LOW``,
        ``SIG_HIGH``, ``TS_EXCESS``, ``TS_DEFICIT``.
    :return: Averaged source catalog as an astropy Table, or ``None``.
    """

    if is_h2d:
        with fits.open(skymap_filepath) as hdul:
            hdu = hdul[extname]
            data = np.asarray(hdu.data)
            header = hdu.header.copy()

        wcs = WCS(header)
        skymap = np.ma.masked_array(data, ~np.isfinite(data))
        catalog = blind_search_on_h2d(
            skymap, wcs, src_pix_radius=src_pix_radius, threshold=threshold
        )

    else:
        skymap = hp.read_map(skymap_filepath)
        catalog = blind_search_on_array(
            skymap,
            src_pix_radius=src_pix_radius,
            threshold=threshold,
            test_radius=test_radius,
            resolution=resolution,
        )

    return catalog
