from aru_like import smooth

# from numba import njit
from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


def smooth_map(
    skymap: ndarrf64, roi_radius: float | ndarrf64, dec_min: float, dec_max: float
) -> ndarrf64:
    """Apply a top-hat smoothing kernel to a counts map.

    This is a thin wrapper around :func:`top_hat_smooth.smooth`. It sums the
    input pixels inside a disc centered on each output pixel and returns a
    new map of the same length. The output is a sum, not an average, so
    Poisson statistics are preserved for a counts map.

    Only output pixels whose declination lies inside ``[dec_min, dec_max]``
    are computed. Pixels outside that band are set to ``hp.UNSEEN``, as are
    pixels whose disc intersects any UNSEEN input pixel.

    :param skymap: input HEALPix map in RING order, with length
        ``12 * nside**2``
    :type skymap: numpy.ndarray
    :param roi_radius: disc radius in radians. Either a floating-point scalar
        applied to every pixel, or a 1-D array of per-pixel radii with the
        same length as ``skymap``.
    :type roi_radius: float or numpy.ndarray
    :param dec_min: lower declination bound of the valid band, in radians
    :type dec_min: float
    :param dec_max: upper declination bound of the valid band, in radians
    :type dec_max: float
    :returns: smoothed skymap. Pixels outside the field of view are set to
        ``hp.UNSEEN``.
    :rtype: numpy.ndarray
    :raises RuntimeError: if ``skymap`` is not a valid HEALPix map, if the
        declination band is empty, or if ``roi_radius`` is invalid

    **Example**

    .. code-block:: python

        import numpy as np
        from top_hat_smooth import smooth_map

        smoothed = smooth_map(
            counts_map,
            roi_radius=np.deg2rad(2.0),
            dec_min=np.deg2rad(-26.0),
            dec_max=np.deg2rad(64.0),
        )
    """
    return smooth(skymap, roi_radius, dec_min, dec_max)
