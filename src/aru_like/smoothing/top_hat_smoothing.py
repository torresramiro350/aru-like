import numpy as np
from aru_like import smooth

# from numba import njit
from ..logging import get_logger
from ..typing import ndarrf64,ndarrbool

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

# TODO accelerate the calculation using FFT approach
# def smooth_h2d(
#     skymap: ndarrf64, roi_radius: float, pix_size: float, mask: ndarrbool
# ) -> ndarrf64:
#     """Smooth a 2-D histogram with a circular top-hat kernel, honoring the FOV mask.

#     The map is passed to :func:`astropy.convolution.convolve` as a masked
#     array in which pixels outside the field of view are marked invalid
#     (``mask == False``).  With ``nan_treatment='interpolate'`` and
#     ``normalize_kernel=True``, the convolution ignores those pixels and
#     renormalises the kernel weight that actually fell on valid neighbours.
#     This removes the low-background bias that a zero-filled convolution
#     (e.g. ``scipy.ndimage.convolve`` with ``fill_value=0``) would produce
#     along the FOV boundary.

#     The kernel is a discrete top-hat of angular radius *roi_radius*,
#     converted to a pixel radius ``round(roi_radius / pix_size)``.  This is
#     a **pixel-space** convolution: it does not correct the projection-
#     induced RA compression at high declination, so the effective PSF is
#     slightly elongated in RA near the pole.  The consequence for detection
#     efficiency and FAR calibration is documented in the analysis notes
#     (per-DEC FAR bands).

#     Pixels whose kernel footprint overlaps the FOV boundary contain a
#     model-dependent interpolation and are **not** suitable for the TS
#     likelihood ratio.  Callers should restrict downstream operations to
#     :func:`erosion_h2d` of the same mask.

#     :param skymap: 2-D array of counts or expected counts to smooth.
#     :param roi_radius: angular radius of the circular kernel, in the same
#         angular unit as *pix_size* (e.g. degrees).
#     :param pix_size: pixel size, in the same angular unit as *roi_radius*.
#     :param mask: 2-D boolean array, same shape as *skymap*.  ``True`` means
#         "inside the FOV / valid"; ``False`` means "outside the FOV".  The
#         mask is inverted internally (``mask=~mask``) to build the masked
#         array that astropy expects, because ``np.ma`` uses ``True`` for
#         *invalid*.
#     :return: smoothed 2-D array of ``float64``.  Pixels within
#         ``roi_radius`` of the FOV boundary are filled by interpolation
#         from valid neighbours and should be excluded from the likelihood
#         using :func:`erosion_h2d`.  Pixels whose entire kernel footprint
#         is invalid (isolated pixels in a narrow FOV) remain ``NaN``.
#     """
#     from astropy.convolution import convolve, Tophat2DKernel

#     radius = int(np.ceil(roi_radius / pix_size))
#     kernel = Tophat2DKernel(radius=radius)
#     smoothed_map = convolve(
#         np.ma.masked_array(skymap,mask=~mask),
#         kernel,
#         nan_treatment='interpolate',
#         normalize_kernel=True,
#         boundary='fill',
#         fill_value=np.nan,

#     )

#     return smoothed_map

# def erosion_h2d(
#     mask: ndarrbool,roi_radius: float, pix_size: float
# ) -> ndarrbool:
#     """Erode an FOV mask by the smoothing kernel radius.

#     The result marks the region of the map where the top-hat kernel used
#     by :func:`smooth_h2d` lies entirely inside the raw FOV.  This is the
#     domain where the smoothed maps are finite and unbiased, and where the
#     noise is stationary, so it is the region where the Poisson
#     likelihood ratio is well defined with a single effective ``ndof``.

#     The structuring element is a discrete disk of pixel radius
#     ``round(roi_radius / pix_size)``, matching the kernel built by
#     :func:`smooth_h2d`.  The two functions **must** be called with the
#     same *roi_radius* and *pix_size*; otherwise the eroded mask will not
#     correspond to the set of pixels whose kernel footprint stayed inside
#     the FOV.

#     Pixels outside the array are treated as outside the FOV
#     (``border_value=0``), which is correct for a declination cut near the
#     array edge.  For a mask with RA structure, the RA axis should be
#     padded periodically (``mode='wrap'``) before eroding, so the RA seam
#     is not treated as an edge.

#     :param mask: 2-D boolean array, same shape as the map passed to
#         :func:`smooth_h2d`.  ``True`` means "inside the FOV"; ``False``
#         means "outside the FOV".  Erosion shrinks the ``True`` region, so
#         the output is a subset of the input.
#     :param roi_radius: angular radius of the smoothing kernel, in the
#         same angular unit as *pix_size*.
#     :param pix_size: pixel size, in the same angular unit as *roi_radius*.
#     :return: 2-D boolean array of the same shape as *mask*.  ``True``
#         marks pixels whose full smoothing kernel lies inside the raw FOV.
#         ``False`` marks both the original out-of-FOV region and the
#         boundary ring of width ``round(roi_radius / pix_size)`` pixels.
#     """
#     from astropy.convolution import Tophat2DKernel
#     from scipy.ndimage import binary_erosion

#     radius = int(np.ceil(roi_radius / pix_size))
#     kernel = Tophat2DKernel(radius=radius)
#     structuring_element = kernel.array > 0

#     mask_smoothed = binary_erosion(
#         mask,
#         structure=structuring_element,
#         border_value=0,
#     )

#     return mask_smoothed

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
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = (yy*yy + xx*xx <= radius*radius).astype(np.float32)

    # 2. Enmascarar los datos (fuera del FOV -> 0.0)
    # Usamos nan_to_num por si el mapa de entrada contiene NaNs internos
    safe_skymap = np.nan_to_num(skymap, nan=0.0, posinf=0.0, neginf=0.0)
    filled_skymap = np.where(mask, safe_skymap, 0.0).astype(np.float32)

    # 3. Envolver (wrap) en el eje RA (eje 0)
    padded = np.concatenate([
        filled_skymap[-radius:], 
        filled_skymap, 
        filled_skymap[:radius]
    ], axis=0)

    # 4. Convolucionar (mode='constant' asegura que fuera del array el valor sea 0)
    smoothed_padded = convolve(padded, disk, mode="constant", cval=0.0)
    
    # 5. Quitar el padding
    smoothed = smoothed_padded[radius:-radius].copy()

    # 6. Aplicar el centinela NaN fuera del FOV original
    # (Los bordes del FOV tendrán sumas más bajas porque el disco se salió,
    # pero la función erosion_h2d se encargará de excluir esos píxeles en el TS).
    smoothed[~mask] = np.nan

    return smoothed


def erosion_h2d(
    mask: ndarrbool, roi_radius: float, pix_size: float
) -> ndarrbool:
    """Erode an FOV mask by the smoothing kernel radius.

    The result marks the region where the top-hat kernel lies entirely 
    inside the raw FOV. This ensures that the unnormalized sum returned 
    by `smooth_h2d` did not suffer from edge truncation.

    :param mask: 2-D boolean array, True means "inside the FOV".
    :param roi_radius: angular radius of the smoothing kernel.
    :param pix_size: pixel size, in the same angular unit as *roi_radius*.
    :return: 2-D boolean array of the same shape as *mask*.
    """
    from scipy.ndimage import binary_erosion

    radius = int(np.ceil(roi_radius / pix_size))
    if radius == 0:
        return mask.copy()

    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    structuring_element = (yy*yy + xx*xx <= radius*radius)

    mask_smoothed = binary_erosion(
        mask,
        structure=structuring_element,
        border_value=0,
    )

    return mask_smoothed