import healpy as hp
import numpy as np

from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64

logger = get_logger(__name__)


def get_fov_filter(min_dec_range: float, max_dec_range: float, nside: int) -> ndarrbool:
    """Generate a filter for the pixels that are within the field of view of the
    experiment

    :param min_dec_range: Lower bound for the field of view of the experiment
    :param max_dec_range: Upper bound for the field of view of the experiment
    :param nside: HEALPix nside should be the same as those of the skymaps to be
    processed
    :return: array of pixels for which to apply a mask according to the healpy/astropy
    convention. To get the pixels that are within the field of view of the experiment,
    simply invert the condition by calling the filter as `~fov_filter`

    Example usage:

    >>> nside = 1024
    >>> min_dec, max_dec = -26.0, 64.0
    >>> fov_filter = get_fov_filter(
    ...     min_dec=min_dec, max_dec=max_dec, nside=nside
    ... )
    """

    _, all_sky_lats = hp.pix2ang(
        nside, np.arange(hp.nside2npix(nside), dtype=int), nest=False, lonlat=True
    )

    # NOTE: normally the definition for selecting the fov for the experiment should
    # be to avoid the pixels outside of the field of view of the experiment. However,
    # healpy follows the definition of what pixels should the mask be applied, which is
    # the opposite of what we intuitively want.

    return ~((all_sky_lats <= max_dec_range) & (all_sky_lats >= min_dec_range))


def get_exp_counts_map(ltdata: ndarrf64, ltbkg: ndarrf64, stbkg: ndarrf64) -> ndarrf64:
    """
    Compute the expected counts map using the ratio of the short term and long term
    background maps as the scaling factor. The array accepts a filter so only the pixels
    that coincide with the field of view of the experiment are considered. Any other pixels
    are ignored as there is no data for them.

    :param hawc_mask: boolean array specifying which pixels are valid
    :param ltdata: long term observed counts
    :param ltbkg: long term background skymap
    :param stbkg: short term background skymap
    :return: skymap containing the expected counts for each pixel
    """

    mask = (stbkg == hp.UNSEEN) | (ltbkg == hp.UNSEEN)

    expcount = np.full_like(ltbkg, fill_value=hp.UNSEEN)
    expcount[~mask] = (ltdata[~mask] * stbkg[~mask]) / ltbkg[~mask]

    return expcount


def get_exp_counts_map_from_exposure(
    ltdata: ndarrf64, exposure_ratio_map: ndarrf64
) -> ndarrf64:
    """
    Estimate the expected counts using the exposure map estimated from the ratio
    of exposures from long-term to short-term.

    :param ltdata: long-term observed counts map
    :param exposure_ratio_map: exposure map (ratio of short to long-term)
    :return: expected counts maps for the period of short-term
    """
    return ltdata * exposure_ratio_map
