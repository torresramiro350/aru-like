from functools import cache

import healpy as hp
import numpy as np

from aru_like import smooth

# from numba import njit
from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


@cache
def _get_all_sky_pos_vecs(nside: int) -> ndarrf64:
    """Get cartesian vectors for all pixels for a given HEALPix nside

    :param nside: HEALPix nside (specifies the number of pixels)
    :return: cartesian vectors for all pixels in the sky

    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> position_vecs = get_all_sky_pos_vecs(nside)
    """
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    position_vecs = hp.ang2vec(theta, phi)

    return position_vecs


def bkg_top_hat(hat_size: float = 5.0, nside: int = 1024) -> ndarrf64:
    """Top hat radius for background counts

    :param hat_size: Size over which to smooth over
    :param nside: HEALPix nside to determine pixel size
    :return: Map with the same dimensions as skymaps filled with smoothing radius
    at each pixel.
    """
    return np.deg2rad(np.full(hp.nside2npix(nside), hat_size))


def smooth_map(
    skymap: ndarrf64, roi_radius: float | ndarrf64, dec_min: float, dec_max: float
) -> ndarrf64:
    """Perform a top-hat smoothing over a counts maps

    :param skymap: Maptree skymap (must be a numpy array)
    :param roi_radius: Single radius or array that stores the size per-pixel of the
    top-hat region over which to sum
    :param dec_min: Minimum declination band for experiment
    :param dec_max: Maximum declination band for experiment
    :return: Smoothed skymap with pixels outside of FOV set as `hp.UNSEEN`
    """
    return smooth(skymap, roi_radius, dec_min, dec_max)
