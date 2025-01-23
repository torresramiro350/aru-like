import healpy as hp
from numpy import arange
from numpy.ma import MaskedArray

from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64, ndarri64

# logging.config.fileConfig("logging.conf")
# logger = logging.getLogger("ARUCatalog")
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
        nside, arange(hp.nside2npix(nside), dtype=int), nest=False, lonlat=True
    )

    # NOTE: normally the definition for selecting the fov for the experiment should
    # be to avoid the pixels outside of the field of view of the experiment. However,
    # healpy follows the definition of what pixels should the mask be applied, which is
    # the opposite of what we intuitively want.

    return ~((all_sky_lats <= max_dec_range) & (all_sky_lats >= min_dec_range))


def get_exp_counts_map(
    ltdata: ndarri64, ltbkg: ndarrf64, stbkg: ndarrf64, fov_mask: ndarrbool
) -> MaskedArray:
    """compute the expected counts map using the ratio of the short term and long term
    background maps as the scaling factor. The array accepts a filter so only the pixels
    that coincide with the field of view of the experiment are considered. Any other pixels
    are ignored as there is no data for them.

    :param hawc_mask: boolean array specifying which pixels are valid
    :param ltdata: long term observed counts
    :param ltbkg: long term background skymap
    :param stbkg: short term background skymap
    :return: skymap containing the expected counts for each pixel
    """

    # logger.info("Computing the expected counts map")

    ltdata_masked: MaskedArray = hp.ma(ltdata)
    ltdata_masked.mask = fov_mask

    ltbkg_masked: MaskedArray = hp.ma(ltbkg)
    ltbkg_masked.mask = fov_mask

    stbkg_masked: MaskedArray = hp.ma(stbkg)
    stbkg_masked.mask = fov_mask

    expcount = (ltdata_masked * stbkg_masked) / ltbkg_masked  # pyright: ignore
    expcount: MaskedArray = hp.ma(expcount)
    expcount.mask = fov_mask

    return expcount
