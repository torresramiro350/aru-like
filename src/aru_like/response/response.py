import collections
from pathlib import Path

import boost_histogram as bh
import numpy as np
import uproot as up

# from ..typing.types_catalog import ndarrbool, ndarrf64, ndarri64
from ..typing import PsfContainmentContainer, ndarrf64, ndarri64


def _get_declination_bin(lower_edges: ndarrf64, declination: ndarrf64) -> ndarri64:
    """Get the declination bin for a given pixel declination

    :param lower_edges: lower edges of the declination bins
    :param declination: declination(s) of the pixel
    :return: declination bin(s)
    """
    declination_bins_for_all_pixels: ndarri64 = (
        np.searchsorted(lower_edges, declination, side="left") - 1
    )

    # all declinations beyond the field-of-view will be ignored in any case
    # (those pixels will be masked)
    declination_bins_for_all_pixels[declination_bins_for_all_pixels < 0] = 0

    return declination_bins_for_all_pixels


def _compute_quantile_from_hist(
    psf_hist: bh.Histogram, containment_radii_level: float = 0.68
) -> float:
    """Compute the PSF containment for the desired containment level using the empirical
    distribution function of the PSF histogram. The quantile is computed using the values
    of the ecdf as input to an interpolating function, which is used to improve the
    accuracy of the quantile result (this method simulates ROOT's TProfile::GetQuantile
    method)

    :param psf_data: PSF histogram data from response file
    :param containment_radii_level: containment fraction of PSF desired
    :param single_source_declination: if True, will return a single dec bin
    :return: PSF containment radius for each bin for all declination bins or a single
    dec bin, if specified

    Example usage:

    # the histogram is loaded via the module `boost_histogram`
    >>> psf_hist = bh.Histogram(
    ...     bh.axis.Variable([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ... )

    >>> psf_quantile_radius = compute_quantile_from_hist(
    ...     psf_hist, containment_radii_level=0.68
    ... )
    """

    from scipy.interpolate import interp1d

    if not isinstance(psf_hist, bh.Histogram):
        raise TypeError(f"Expected a histogram but got {type(psf_hist).__name__}")

    pdf = psf_hist.values() / psf_hist.values().sum()
    ecdf = np.cumsum(pdf)
    inv_cdf = interp1d(
        ecdf,
        psf_hist.axes[0].centers,
        kind="linear",
        bounds_error=False,
        fill_value=(psf_hist.axes[0].centers[0], psf_hist.axes[0].centers[-1]),
    )

    return inv_cdf(containment_radii_level)


def get_psf_containment_radii(
    response_file: Path,
    nside: int = 1024,
    containment_radii_level: float = 0.68,
    source_declination: float | None = None,
) -> PsfContainmentContainer:
    """Load the information from the experiment's response function and find
    the corresponding containment for all pixels within the field of view of the
    experiment.

    :param response_file: Path to the response file in ROOT format
    :param nside: HEALPix nside of maps
    :param containment_radii_level: containment for a given confidence level, defaults to 0.68
    :param source_declination: if provided, the same containment level is assumed for
    all sky for a given analysis bin id
    :return: PSF containment radii of a given confidence level for all pixels in the sky.
    """

    _is_numeric_name: bool = False
    with up.open(response_file, handler=up.MemmapSource) as ioresponse:  # pyright: ignore
        if ioresponse.get("AnalysisBins/id", None) is not None:
            analysis_bins: list[str] = (
                ioresponse["AnalysisBins/id"].array(library="np").astype(str).tolist()
            )
            _is_numeric_name = True
        else:
            analysis_bins = (
                ioresponse["AnalysisBins/name"].array(library="np").astype(str).tolist()  # pyright: ignore
            )

        lower_edges: ndarrf64 = ioresponse["DecBins/lowerEdge"].array(library="np")

        # read the PSF for different declination bins
        response_data: PsfContainmentContainer = collections.OrderedDict()
        if source_declination is not None:
            dec_bin = np.searchsorted(lower_edges, source_declination, side="right") - 1
            for bin_id in analysis_bins:
                bin_name = str(bin_id).zfill(2) if _is_numeric_name else bin_id
                dec_bin_name = str(dec_bin).zfill(2)

                psf_hist: bh.Histogram = ioresponse[
                    f"dec_{dec_bin_name}/nh_{bin_name}/PSF_dec{dec_bin}_nh{bin_id}"
                ].to_boost()

                # NOTE: generate an array assuming for each analysis bin the same
                # psf containment radius
                response_data[bin_id] = _compute_quantile_from_hist(
                    psf_hist, containment_radii_level=containment_radii_level
                )

            return response_data

        response_data: PsfContainmentContainer = collections.OrderedDict()
        for bin_id in analysis_bins:
            psf_hist_containment_radius = collections.OrderedDict()
            for dec_bin, _ in enumerate(lower_edges):
                bin_name = str(bin_id).zfill(2) if _is_numeric_name else bin_id
                dec_bin_name = str(dec_bin).zfill(2)

                psf_hist: bh.Histogram = ioresponse[
                    f"dec_{dec_bin_name}/nh_{bin_name}/PSF_dec{dec_bin}_nh{bin_id}"
                ].to_boost()

                psf_hist_containment_radius[dec_bin_name] = _compute_quantile_from_hist(
                    psf_hist, containment_radii_level=containment_radii_level
                )
                response_data[bin_id][dec_bin_name] = psf_hist_containment_radius

        return response_data
