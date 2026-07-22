from aru_like import smooth

# from numba import njit
from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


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
