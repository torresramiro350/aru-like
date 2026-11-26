import numpy as np

from aru_like import smooth

# from numba import njit
from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64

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


def smooth_h2d(
    skymap: ndarrf64, roi_radius: float, pix_size: float, mask: ndarrbool
) -> ndarrf64:
    """Smooth a 2-D histogram returning SUMS of counts (unnormalized).

    This function uses a top-hat disk kernel WITHOUT normalization.
    It returns the sum of counts within the kernel footprint, preserving
    the Poisson nature of the data (which is required for the likelihood ratio).
    It also wraps the RA axis to avoid artificial edge effects at RA=0/360.

    :param skymap: 2-D array of counts or expected counts to smooth.
    :param roi_radius: angular radius of the circular kernel.
    :param pix_size: pixel size, in the same angular unit as *roi_radius*.
    :param mask: 2-D boolean array, True means "inside the FOV / valid".
    :return: smoothed 2-D array of ``float64``.
    """
    from scipy.ndimage import convolve

    radius = int(np.ceil(roi_radius / pix_size))
    if radius == 0:
        return skymap.copy()

    # 1. Crear el kernel top-hat (disco) SIN normalizar
    # (Asumimos que el eje 0 es RA y el eje 1 es DEC)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (yy * yy + xx * xx <= radius * radius).astype(np.float32)

    # 2. Enmascarar los datos (fuera del FOV -> 0.0)
    # Usamos nan_to_num por si el mapa de entrada contiene NaNs internos
    safe_skymap = np.nan_to_num(skymap, nan=0.0, posinf=0.0, neginf=0.0)
    filled_skymap = np.where(mask, safe_skymap, 0.0).astype(np.float32)

    # 3. Envolver (wrap) en el eje RA (eje 0)
    padded = np.concatenate(
        [filled_skymap[-radius:], filled_skymap, filled_skymap[:radius]], axis=0
    )

    # 4. Convolucionar (mode='constant' asegura que fuera del array el valor sea 0)
    smoothed_padded = convolve(padded, disk, mode="constant", cval=0.0)

    # 5. Quitar el padding
    smoothed = smoothed_padded[radius:-radius].copy()

    # 6. Aplicar el centinela NaN fuera del FOV original
    # (Los bordes del FOV tendrán sumas más bajas porque el disco se salió,
    # pero la función erosion_h2d se encargará de excluir esos píxeles en el TS).
    smoothed[~mask] = np.nan

    return smoothed


def erosion_h2d(mask: ndarrbool, roi_radius: float, pix_size: float) -> ndarrbool:
    """Erode an FOV mask by the smoothing kernel radius.

    The result marks the region where the top-hat kernel lies entirely
    inside the raw FOV. This ensures that the unnormalized sum returned
    by `smooth_h2d` did not suffer from edge truncation. Like `smooth_h2d`,
    the RA axis (axis 0) is treated as periodic, so only real FOV edges
    are eroded, never the RA = 0/360 seam.

    :param mask: 2-D boolean array, True means "inside the FOV".
    :param roi_radius: angular radius of the smoothing kernel.
    :param pix_size: pixel size, in the same angular unit as *roi_radius*.
    :return: 2-D boolean array of the same shape as *mask*.
    """
    from scipy.ndimage import binary_erosion

    radius = int(np.ceil(roi_radius / pix_size))
    if radius == 0:
        return mask.copy()

    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    structuring_element = yy * yy + xx * xx <= radius * radius

    # Wrap the RA axis (axis 0) to match smooth_h2d; Dec edges stay hard borders.
    padded = np.pad(mask, ((radius, radius), (0, 0)), mode="wrap")
    eroded = binary_erosion(padded, structure=structuring_element, border_value=0)

    return eroded[radius:-radius]
