import collections
from pathlib import Path

import boost_histogram as bh
import healpy as hp
import numpy as np
import uproot as up

from ..logging import get_logger
from ..typing import LHAASOPSFContainer, PsfContainmentContainer, ndarrf64, ndarri64

logger = get_logger(__name__)


def angular_separation(theta1, phi1, theta2, phi2):
    """
    All inputs in radians. Returns separation in radians.
    theta = polar angle (zenith angle), phi = azimuth.
    """
    dphi = phi1 - phi2
    cos_psi = np.cos(theta1) * np.cos(theta2) + np.sin(theta1) * np.sin(theta2) * np.cos(
        dphi
    )
    return np.arccos(np.clip(cos_psi, -1.0, 1.0))


def get_all_dec_bins(nside: int, lower_edges: ndarrf64) -> ndarri64:
    """Map every HEALPix pixel to its declination bin index.

    Each pixel centre is converted to a declination in degrees, and a binary
    search against ``lower_edges`` finds the bin it falls into. The result
    can be used directly as an index into per-declination arrays, such as
    the PSF containment radii returned by
    :func:`get_psf_containment_radii`, to build a per-pixel radius map.

    :param nside: HEALPix NSIDE parameter of the target skymap
    :type nside: int
    :param lower_edges: sorted array of lower declination edges for the
        response declination bins, in degrees, as stored in
        ``DecBins/lowerEdge``
    :type lower_edges: numpy.ndarray
    :returns: integer array of length ``hp.nside2npix(nside)``. Each element
        is the index into ``lower_edges`` of the declination bin that
        contains the corresponding pixel.
    :rtype: numpy.ndarray
    """
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    dec_rad = np.pi / 2 - theta
    dec_deg = np.rad2deg(dec_rad)
    bin_idx = np.searchsorted(lower_edges, dec_deg, side="right") - 1
    bin_idx = np.clip(bin_idx, 0, len(lower_edges) - 1)

    return bin_idx


def _compute_quantile_from_hist(
    psf_hist: bh.Histogram, containment_radii_level: float = 0.68
) -> float:
    """Compute the PSF containment radius at a probability level from a histogram.

    The histogram is normalized to a PDF, an empirical CDF is built from it,
    and the bin-centre value at ``containment_radii_level`` is found by
    linear interpolation. This reproduces the behaviour of ROOT's
    ``TH1::GetQuantiles`` using numpy interpolation.

    :param psf_hist: 1-D boost-histogram of angular separations for a single
        (analysis bin, declination bin) pair
    :type psf_hist: boost_histogram.Histogram
    :param containment_radii_level: desired containment fraction in
        ``(0, 1]``, for example ``0.68`` for 68 percent
    :type containment_radii_level: float
    :returns: PSF containment radius in degrees at the requested containment
        level
    :rtype: float
    :raises TypeError: if ``psf_hist`` is not a ``boost_histogram.Histogram``
    """

    if not isinstance(psf_hist, bh.Histogram):
        raise TypeError(f"Expected a histogram but got {type(psf_hist).__name__}")

    pdf = psf_hist.values() / psf_hist.values().sum()
    # Negative weights (LHAASO bkgflag == 0) can make the ECDF decrease; np.interp needs it monotone.
    ecdf = np.maximum.accumulate(np.clip(np.cumsum(pdf), 0.0, 1.0))
    psf_radius = np.interp(containment_radii_level, ecdf, psf_hist.axes[0].centers)

    return psf_radius


def get_psf_containment_radii(
    response_file: Path, containment_radii_level: float = 0.68
) -> PsfContainmentContainer:
    """Read PSF containment radii for all declination bins from the response file.

    The function iterates over every fhit analysis bin and every declination
    bin in the response file and calls :func:`_compute_quantile_from_hist`
    on each PSF histogram to obtain the containment radius at
    ``containment_radii_level``.

    Bin names are normalized automatically. If the response file stores bins
    under ``AnalysisBins/id``, meaning numeric IDs, names are zero-padded to
    two digits. Otherwise the raw string names from ``AnalysisBins/name`` are
    used.

    Use this function for all-sky analyses that need a per-pixel radius map.
    For pointed analyses with a known source declination, use
    :func:`get_psf_containment_radii_single_dec_bin` instead.

    :param response_file: path to the detector response file in ROOT format
    :type response_file: pathlib.Path
    :param containment_radii_level: PSF containment fraction in ``(0, 1]``,
        for example ``0.68`` for the 68 percent containment radius
    :type containment_radii_level: float
    :returns: a :class:`PsfContainmentContainer` whose
        ``dec_bin_containment_map`` is an ordered dict keyed by bin id. Each
        value is a 1-D array of radii in radians, with one entry per
        declination bin.
    :rtype: PsfContainmentContainer
    """

    _is_lhaaso_format: bool = False
    _is_numeric_name: bool = False
    with up.open(response_file, handler=up.MemmapSource) as f:
        if f.get("wcdaevents") is not None:
            _is_lhaaso_format = True
            analysis_bins = [str(i) for i in range(7)]
            mctheta = f["wcdaevents"]["mctheta"].array(library="np")
            mcphi = f["wcdaevents"]["mcphi"].array(library="np")
            rectheta = f["wcdaevents"]["theta"].array(library="np")
            recphi = f["wcdaevents"]["phi"].array(library="np")
            nhit = f["wcdaevents"]["Nhit"].array(library="np")
            bkgflag = f["wcdaevents"]["bkgflag"].array(library="np")
            eweit = f["wcdaevents"]["eweit"].array(library="np")
            wperiod = f["wcdaevents"]["wperiod"].array(library="np")
        else:
            if f.get("AnalysisBins/id", None) is not None:
                analysis_bins: list[str] = (
                    f["AnalysisBins/id"].array(library="np").astype(str).tolist()
                )
                _is_numeric_name = True
            else:
                analysis_bins = (
                    f["AnalysisBins/name"].array(library="np").astype(str).tolist()
                )

        if _is_lhaaso_format:
            # BECAUSE LHAASO only computes one PSF value for the whole sky, then,
            # the lower and upper dec bins are just to keep the same format
            # it will probably be useful in the future?
            psi = np.rad2deg(angular_separation(mctheta, mcphi, rectheta, recphi))
            sign = np.where(bkgflag != 0, +1.0, -1.0)
            w = sign * eweit * wperiod

            binedges: ndarri64 = np.array([30, 60, 100, 200, 300, 500, 800, 2000])
            bin_idx: ndarri64 = np.digitize(nhit, binedges, right=False) - 1
            psi_bins: ndarrf64 = np.linspace(0.0, psi.max(), int(psi.max() / 0.1))
            decbins: ndarrf64 = np.arange(-20, 80, 5)

            upper_edges: ndarrf64 = decbins[1:]
            lower_edges: ndarrf64 = decbins[:-1]

            response_containment_data = collections.OrderedDict()

            for i, bin_id in enumerate(analysis_bins):
                mask = bin_idx == i

                del_angle = bh.Histogram(
                    bh.axis.Variable(psi_bins), storage=bh.storage.Weight()
                )

                if mask.any():
                    if w is None:
                        del_angle.fill(psi[mask])
                    else:
                        del_angle.fill(psi[mask], weight=w[mask])

                else:
                    logger.warning(
                        f"No events in nHit bin {bin_id}; using the all-bins PSF"
                    )
                    if w is None:
                        del_angle.fill(psi)
                    else:
                        del_angle.fill(psi, weight=w)

                psf = _compute_quantile_from_hist(del_angle)

                response_containment_data[bin_id] = psf
            psf_containment_container = LHAASOPSFContainer(response_containment_data)

        else:
            lower_edges: ndarrf64 = f["DecBins/lowerEdge"].array(library="np")
            upper_edges: ndarrf64 = f["DecBins/upperEdge"].array(library="np")

            # read the PSF for different declination bins
            response_containment_data = collections.OrderedDict()
            for bin_id in analysis_bins:
                response_containment_data[bin_id] = np.zeros(lower_edges.size)
                for dec_bin, _ in enumerate(lower_edges):
                    bin_name = str(bin_id).zfill(2) if _is_numeric_name else bin_id
                    dec_bin_name = str(dec_bin).zfill(2)

                    psf_hist: bh.Histogram = f[
                        f"dec_{dec_bin_name}/nh_{bin_name}/PSF_dec{dec_bin}_nh{bin_id}"
                    ].to_boost()

                    response_containment_data[bin_id][dec_bin] = np.deg2rad(
                        _compute_quantile_from_hist(
                            psf_hist, containment_radii_level=containment_radii_level
                        )
                    )

            psf_containment_container = PsfContainmentContainer(
                lower_edges=lower_edges,
                upper_edges=upper_edges,
                dec_bin_containment_map=response_containment_data,
            )

        return psf_containment_container  # , lower_edges


def get_psf_containment_radii_single_dec_bin(
    response_file: Path, source_declination: float, containment_radii_level: float = 0.68
) -> PsfContainmentContainer:
    """Read PSF containment radii at a single declination from the response file.

    The PSF containment radius is evaluated for every fhit analysis bin at
    the declination bin that contains ``source_declination``. Use this for
    pointed analyses where a single radius per analysis bin applies to every
    pixel.

    Bin names are normalized automatically. If the response file stores bins
    under ``AnalysisBins/id``, meaning numeric IDs, names are zero-padded to
    two digits. Otherwise the raw string names from ``AnalysisBins/name`` are
    used.

    For all-sky analyses that need a radius at every declination bin, use
    :func:`get_psf_containment_radii` instead.

    :param response_file: path to the detector response file in ROOT format
    :type response_file: pathlib.Path
    :param source_declination: declination in degrees used to select the
        response declination bin
    :type source_declination: float
    :param containment_radii_level: PSF containment fraction in ``(0, 1]``,
        for example ``0.68`` for the 68 percent containment radius
    :type containment_radii_level: float
    :returns: a :class:`PsfContainmentContainer` whose
        ``dec_bin_containment_map`` is an ordered dict keyed by bin id. Each
        value is a scalar containment radius in radians.
    :rtype: PsfContainmentContainer
    """
    _is_numeric_name: bool = False
    with up.open(response_file, handler=up.MemmapSource) as f:
        if f.get("AnalysisBins/id", None) is not None:
            analysis_bins: list[str] = (
                f["AnalysisBins/id"].array(library="np").astype(str).tolist()
            )
            _is_numeric_name = True
        else:
            analysis_bins = (
                f["AnalysisBins/name"].array(library="np").astype(str).tolist()
            )

        lower_edges: ndarrf64 = f["DecBins/lowerEdge"].array(library="np")
        upper_edges: ndarrf64 = f["DecBins/upperEdge"].array(library="np")

        # read the PSF for different declination bins
        response_containment_data = collections.OrderedDict()
        dec_bin = np.searchsorted(lower_edges, source_declination, side="right") - 1
        dec_bin = np.clip(dec_bin, 0, len(lower_edges) - 1)
        for bin_id in analysis_bins:
            bin_name = str(bin_id).zfill(2) if _is_numeric_name else bin_id
            dec_bin_name = str(dec_bin).zfill(2)

            psf_hist: bh.Histogram = f[
                f"dec_{dec_bin_name}/nh_{bin_name}/PSF_dec{dec_bin}_nh{bin_id}"
            ].to_boost()

            # NOTE: generate an array assuming for each analysis bin the same
            # psf containment radius
            response_containment_data[bin_id] = np.deg2rad(
                _compute_quantile_from_hist(
                    psf_hist, containment_radii_level=containment_radii_level
                )
            )

        psf_containment_container = PsfContainmentContainer(
            lower_edges=lower_edges,
            upper_edges=upper_edges,
            dec_bin_containment_map=response_containment_data,
        )

    return psf_containment_container
