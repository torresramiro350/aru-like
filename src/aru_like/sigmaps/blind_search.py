from __future__ import annotations

from pathlib import Path
from typing import List

import astropy.units as u
import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Column, Table, join_skycoord, vstack
from astropy.wcs import WCS
from photutils.segmentation import SourceCatalog, SourceFinder

from ..catalogs import retrieve_sources
from ..logging import get_logger

logger = get_logger(__name__)


def _read_sigmap_with_meta(sigmap_file: Path) -> tuple[np.ndarray, dict]:
    sigmap = hp.read_map(sigmap_file, field=0)

    meta: dict = {}
    with fits.open(sigmap_file) as hdul:
        header = hdul[0].header
        for key in ("STARTMJD", "STOPMJD", "NSIDE", "COORDSYS"):
            if key in header:
                meta[key] = header[key]
        if "transits" in header:
            meta["NTRANSITS"] = header["transits"]

    return sigmap, meta


def _greedy_disk_dedup(
    sigmap: np.ndarray, eligible_pix: np.ndarray, nside: int, min_separation_rad: float
) -> np.ndarray:
    """Greedy disk-radius dedup: walk pixels in descending significance order,
    keep each one not already suppressed, and suppress everything within a
    disc of `min_separation_rad` around it.

    :param sigmap: full-sky significance array (out-of-FOV pixels set to UNSEEN).
    :param eligible_pix: indices into `sigmap` that pass the threshold.
    :param nside: HEALPix nside of the map.
    :param min_separation_rad: minimum angular separation between candidates [rad].
    :return: kept pixel indices, sorted in descending significance order.
    """
    order = eligible_pix[np.argsort(-sigmap[eligible_pix])]
    suppressed = np.zeros(sigmap.size, dtype=bool)

    kept: List[int] = []
    for pix in order:
        if suppressed[pix]:
            continue
        kept.append(int(pix))
        vec = hp.pix2vec(nside, int(pix))
        disc = hp.query_disc(nside, vec, min_separation_rad, inclusive=True)
        suppressed[disc] = True

    return np.asarray(kept, dtype=np.int64)


def _crossmatch(
    cand_ra: np.ndarray, cand_dec: np.ndarray, catalog_file: Path, tolerance_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Match each candidate to the nearest known source within `tolerance_deg`.

    :return: (source_names, separations_deg). Unmatched entries get "" and NaN.
    """
    src_names, src_ras, src_decs = retrieve_sources(catalog_file)
    if not src_names:
        return (np.full(cand_ra.size, "", dtype="<U64"), np.full(cand_ra.size, np.nan))

    cand_coords = SkyCoord(ra=cand_ra, dec=cand_dec, unit="deg")
    known_coords = SkyCoord(ra=src_ras, dec=src_decs, unit="deg")

    idx, sep2d, _ = cand_coords.match_to_catalog_sky(known_coords)
    sep_deg = sep2d.deg

    names = np.array(
        [
            src_names[i] if sep_deg[k] <= tolerance_deg else ""
            for k, i in enumerate(idx)
        ],
        dtype="<U64",
    )
    sep_out = np.where(sep_deg <= tolerance_deg, sep_deg, np.nan)
    return names, sep_out


def blind_search_on_array(
    sigmap: np.ndarray,
    threshold: float = 5.0,
    min_separation_deg: float = 1.0,
    catalog_file: Path | None = None,
    crossmatch_tolerance_deg: float = 1.0,
    header_meta: dict | None = None,
    name_prefix: str | None = None,
    quiet: bool = False,
) -> Table:
    """Run blind_search directly on an in-memory significance HEALPix array.

    Same algorithm as :func:`blind_search` but skips the FITS read so it can
    be called per-trial from Monte Carlo drivers.

    :param sigmap: Significance HEALPix array (RING, UNSEEN sentinel out of FOV).
    :param threshold: Minimum significance (sigma) for a pixel to be considered.
    :param min_separation_deg: Minimum angular separation between candidates [deg].
    :param catalog_file: Optional YAML catalog for known-source cross-match.
    :param crossmatch_tolerance_deg: Angular tolerance for cross-matching [deg].
    :param header_meta: Optional dict of metadata to attach to the table
        (STARTMJD/STOPMJD/NTRANSITS/NSIDE/COORDSYS).
    :param name_prefix: Override for the candidate-name prefix; defaults to
        ``ARU_<startmjd>`` when present in meta, else ``ARU``.
    :param quiet: Suppress info-level log lines (useful inside trial loops).
    :return: astropy Table; see :func:`blind_search` for columns and meta.
    """
    nside = hp.npix2nside(sigmap.size)
    header_meta = dict(header_meta) if header_meta is not None else {}

    eligible_mask = (sigmap != hp.UNSEEN) & np.isfinite(sigmap) & (sigmap >= threshold)
    eligible_pix = np.nonzero(eligible_mask)[0]
    if not quiet:
        logger.info(
            f"{eligible_pix.size} pixels above {threshold:g} sigma "
            f"(min separation {min_separation_deg:g} deg)"
        )

    if eligible_pix.size == 0:
        kept_pix = np.empty(0, dtype=np.int64)
    else:
        kept_pix = _greedy_disk_dedup(
            sigmap, eligible_pix, nside, np.deg2rad(min_separation_deg)
        )
    if not quiet:
        logger.info(f"{kept_pix.size} candidates after dedup")

    ra, dec = hp.pix2ang(nside, kept_pix, lonlat=True)
    sig = sigmap[kept_pix]

    if name_prefix is None:
        start_mjd = header_meta.get("STARTMJD")
        name_prefix = f"ARU_{start_mjd:.2f}" if start_mjd is not None else "ARU"
    names = np.array(
        [f"{name_prefix}_{i:03d}" for i in range(kept_pix.size)], dtype="<U64"
    )

    if catalog_file is not None and kept_pix.size > 0:
        known_source, sep_from_known = _crossmatch(
            ra, dec, catalog_file, crossmatch_tolerance_deg
        )
    else:
        known_source = np.full(kept_pix.size, "", dtype="<U64")
        sep_from_known = np.full(kept_pix.size, np.nan)

    table = Table(
        data={
            "name": names,
            "pix_id": kept_pix.astype(np.int64),
            "ra": ra.astype(np.float64),
            "dec": dec.astype(np.float64),
            "significance": sig.astype(np.float64),
            "known_source": known_source,
            "sep_from_known_deg": sep_from_known.astype(np.float64),
        }
    )
    table["ra"].unit = "deg"
    table["dec"].unit = "deg"
    table["significance"].unit = "sigma"
    table["sep_from_known_deg"].unit = "deg"

    table.meta.update(header_meta)
    table.meta["THRESHOLD"] = float(threshold)
    table.meta["MINSEPDEG"] = float(min_separation_deg)
    if catalog_file is not None:
        table.meta["CATALOG"] = str(catalog_file)
        table.meta["XMATCHTOL"] = float(crossmatch_tolerance_deg)

    return table


def blind_search(
    sigmap_file: Path,
    threshold: float = 5.0,
    min_separation_deg: float = 1.0,
    catalog_file: Path | None = None,
    crossmatch_tolerance_deg: float = 1.0,
    outfile: Path | None = None,
    name_prefix: str | None = None,
) -> Table:
    """Find local-maxima candidates above `threshold` in a saved significance
    HEALPix map, enforcing a minimum angular separation between candidates.

    The dedup is a greedy disk-radius pass: pixels are visited in descending
    significance order; each accepted pixel suppresses all other eligible
    pixels within `min_separation_deg`. This matches the angular scale of the
    top-hat smoothing already applied to the underlying counts maps and
    avoids fragmenting one source into multiple candidates.

    :param sigmap_file: Path to a significance FITS map written by `save_skymap`.
    :param threshold: Minimum significance (sigma) for a pixel to be considered.
    :param min_separation_deg: Minimum angular separation between candidates [deg].
    :param catalog_file: Optional YAML catalog of known sources (schema as in
        `aru_like.catalogs.retrieve_sources`). When given, each candidate is
        tagged with the nearest known source within `crossmatch_tolerance_deg`.
    :param crossmatch_tolerance_deg: Angular tolerance for cross-matching [deg].
    :param outfile: If given, write the resulting table to this path as a FITS
        binary table (overwrites).
    :param name_prefix: Override for the candidate-name prefix; defaults to
        ``ARU_<startmjd>`` when present in meta, else ``ARU``.
    :return: astropy Table with columns name, pix_id, ra, dec, significance,
        known_source, sep_from_known_deg, and meta carrying STARTMJD/STOPMJD/
        NTRANSITS/NSIDE/THRESHOLD/MINSEPDEG.
    """
    sigmap, header_meta = _read_sigmap_with_meta(sigmap_file)
    table = blind_search_on_array(
        sigmap,
        threshold=threshold,
        min_separation_deg=min_separation_deg,
        catalog_file=catalog_file,
        crossmatch_tolerance_deg=crossmatch_tolerance_deg,
        header_meta=header_meta,
        name_prefix=name_prefix,
    )

    if outfile is not None:
        table.write(outfile, format="fits", overwrite=True)
        logger.info(f"Saved {outfile}")

    return table


_SEG_COLUMNS = [
    "label",
    "xcentroid",
    "ycentroid",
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
    hdr["CRPIX1"] = naxis1 / 2
    hdr["CRPIX2"] = naxis2 / 2
    hdr["CDELT1"] = -resolution.to(u.deg).value
    hdr["CDELT2"] = resolution.to(u.deg).value
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["COORDSYS"] = "icrs"
    hdr["CRVAL1"] = ra
    hdr["CRVAL2"] = dec
    return hdr


def blind_search_segmentation_on_array(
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
    width = test_radius / 2
    height = test_radius / 2
    min_npix = int(np.pi * src_pix_radius**2)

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

        src_table = vstack(
            valid_sources, join_type="exact", metadata_conflicts="silent"
        )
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


def blind_search_segmentation(
    skymap_filepath: Path,
    src_pix_radius: int,
    threshold: float,
    test_radius: u.Quantity = 10 * u.deg,
    resolution: u.Quantity = 3 * u.arcmin,
) -> Table | None:
    """Photutils segmentation-based blind search on a HEALPix significance map.

    Reads the map from ``skymap_filepath`` and delegates to
    :func:`blind_search_segmentation_on_array`. See that function for full
    parameter documentation.

    :param skymap_filepath: Path to a HEALPix FITS significance map.
    :param src_pix_radius: Expected source radius in projected pixels.
    :param threshold: Detection threshold in map units (sigma).
    :param test_radius: Angular half-size of each reprojection patch.
    :param resolution: Angular size of one projected pixel.
    :return: Averaged source catalog as an astropy Table, or ``None``.
    """
    skymap = hp.read_map(skymap_filepath)
    return blind_search_segmentation_on_array(
        skymap,
        src_pix_radius=src_pix_radius,
        threshold=threshold,
        test_radius=test_radius,
        resolution=resolution,
    )
