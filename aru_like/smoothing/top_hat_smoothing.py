from functools import cache

import astropy.units as u
import healpy as hp
import numpy as np
from numba import njit

from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64, ndarri64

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


def generate_filter(
    nside: int,
    ra: float | u.Quantity,
    dec: float | u.Quantity,
    radius: float | u.Quantity,
    inclusive: bool = False,
) -> ndarrbool:
    """Generate a filter for the pixels within a region of interest. This will regurn a
    boolean array with `true` values for the pixels that coincide with the region of
    interest. Pixels that are set to `false` are ignored during any array operation.

    :param nside: HEALPix nside for map
    :param ra: ra of the region of interest (J2000)
    :param dec: dec of the region of interest (J2000)
    :param radius: radius of the region of interest
    :param inclusive: whether to include pixels whose centers do not lie within the region of
    interest
    :return: filter for the pixels within the region of interest

    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> valid_pixels = generate_filter(nside, ra, dec, radius)
    """
    if isinstance(ra, u.Quantity):
        ra = ra.to(u.degree)  # type: ignore
    if isinstance(dec, u.Quantity):
        dec = dec.to(u.degree)  # type: ignore
    if isinstance(radius, u.Quantity):
        radius = radius.to(u.radian).value  # type: ignore

    theta = (90 * u.deg - dec).to(u.radian).value  # type: ignore
    phi = ra.to(u.radian).value  # type: ignore

    position_vec = hp.ang2vec(theta, phi)
    roi = hp.query_disc(nside, position_vec, radius, inclusive=inclusive)

    original_pixel_map = np.arange(hp.nside2npix(nside))

    return np.isin(original_pixel_map, roi)


@njit("float64(float64[:], int64[:])", nogil=True)
def sum_pixels_within_roi(hpx_map: ndarrf64 | ndarri64, roi: ndarri64) -> float:
    """Utility function to sum the counts of the pixels within a region of interest. The
    numba compiler is used to increase the speed of computations since there is no
    dependence on python objects.

    :param hpx_map: Skymap to be modified
    :param roi: pixels within the region of interest
    :return: sum of the pixels within the region of interest
    """
    return hpx_map[roi].sum()


def get_roi_pixels(
    nside: int, position_vecs: ndarrf64, size: float, inclusive: bool = False
) -> ndarri64:
    """Get the pixels within a region of interest

    :param nside: HEALPix nside for map
    :param position_vecs: cartesian vectors for the active pixels
    :param size: size of the region of interest
    :param inclusive: whether to include pixels whose centers do not lie within the region of
    interest
    :return: pixels within the region of interest
    """
    return hp.query_disc(nside, position_vecs, size, inclusive=inclusive)


def _process_subset_map(
    nside: int,
    pixel_map: ndarri64,
    filter: ndarrbool,
    shm_orig_name: str,
    orig_shape: tuple[int, ...],
    orig_dtype: np.float64,
    shm_radii_name: str,
    radii_shape: tuple[int, ...],
    radii_dtype: np.float64,
    shm_fov_name: str,
    fov_shape: tuple[int, ...],
    fov_dtype: np.float64,
    shm_vecs_name: str,
    vecs_shape: tuple[int, ...],
    vecs_dtype: np.float64,
) -> ndarrf64 | ndarri64:
    """Perform a top-hat smoothing over a skymap slice. A filter is provided as this
    function for parallel processing. The filter designates which pixels to be iterated
    over, those to be ignored are set to `False` with the boolean filter. The array
    is returned within `smooth_map` which thens sums up all the slices into an array
    with the same size as the initial skymap.

    :param nside: HEALPix nside
    :param pixel_map: active pixels over which to smooth over the map
    :param filter: boolean array with the `True` values for the pixels that coincide with
    the range of the subset over which to operate.
    :param shm_orig_name: name of the shared array for the original map.
    :param orig_shape: shape of the original map
    :param orig_dtype: data type of the original map (float64)
    :param shm_radii_name: name of the shared array for the psf containment.
    :param radii_shape: shape of the psf containment array (same as the skymap).
    :param radii_dtype: data type of the containment array.
    :param shm_fov_name: name of the shared array for the fov filter.
    :param fov_shape: shape of fov filter (same as the skymap).
    :param fov_dtype: data type of the fov filter (boolean)
    :param shm_vecs_name: shared array for the position vectors
    :param vecs_shape: dimensions for the position vector [3 cartesian values for every
    pixel within the skymap]
    :param vecs_dtype: data type for the vector shared array (float64)
    :return: Smoothed skymap subset.


    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> filter = generate_filter(nside, ra, dec, radius)
    >>> skymap_segement = process_subset_map(
    ...     nside,
    ...     maptree_skymap,
    ...     maptree_psf_containment_radii,
    ...     filter,
    ... )
    """
    from multiprocessing import shared_memory

    shm_orig = shared_memory.SharedMemory(name=shm_orig_name)
    shared_orig = np.ndarray(orig_shape, dtype=orig_dtype, buffer=shm_orig.buf)
    shm_radii = shared_memory.SharedMemory(name=shm_radii_name)
    shared_radii = np.ndarray(radii_shape, dtype=radii_dtype, buffer=shm_radii.buf)
    shm_fov = shared_memory.SharedMemory(name=shm_fov_name)
    shared_fov = np.ndarray(fov_shape, dtype=fov_dtype, buffer=shm_fov.buf)
    shm_vecs = shared_memory.SharedMemory(name=shm_vecs_name)
    shared_vecs = np.ndarray(vecs_shape, dtype=vecs_dtype, buffer=shm_vecs.buf)
    good_pixel_filter = (filter) & (~shared_fov)

    pixel_map = pixel_map[good_pixel_filter]
    shared_radii = shared_radii[good_pixel_filter]
    shared_vecs = shared_vecs[good_pixel_filter, :]
    # position_vecs = position_vecs[good_pixel_filter, :]
    # logger.info("Size of subset: %d", pixel_map.size)

    placeholder_map: ndarrf64 | ndarri64 = np.zeros_like(shared_orig)
    # for pix_id, vec, radius in zip(pixel_map, position_vecs, psf_containment_radii):
    for pix_id, radius, vec in zip(pixel_map, shared_radii, shared_vecs):
        this_roi = get_roi_pixels(nside, vec, radius, inclusive=False)
        placeholder_map[pix_id] = sum_pixels_within_roi(shared_orig, this_roi)

    # cleanup shared memory attachments
    shm_orig.close()
    shm_radii.close()
    shm_fov.close()
    shm_vecs.close()
    return placeholder_map


def smooth_map(
    nside: int,
    original_map: ndarrf64 | ndarri64,
    psf_containment_radii: ndarrf64,
    experiment_fov_filter: ndarrbool,
) -> ndarrf64 | ndarri64:
    """Perform a top hat smoothing over a skymap

    :param nside: HEALPix nside
    :param original_map: HEALPix map to be smoothed
    :param psf_containment_radii: containment radii for the PSF
    :param experiment_fov_filter: specify the mask to ignore pixels that are outside the
    :return: smoothed map with the same shape as the original map

    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> place_holder_map = np.zeros_like(maptree_skymap)
    >>> smoothed_map = smooth_map(
    ...     nside, maptree_skymap, maptree_psf_containment_radii
    ... )

    """

    import multiprocessing as mp
    from multiprocessing import shared_memory

    position_vecs = _get_all_sky_pos_vecs(nside)
    pixel_map = np.arange(hp.nside2npix(nside))

    shm_original_map = shared_memory.SharedMemory(create=True, size=original_map.nbytes)
    shared_orig = np.ndarray(
        original_map.shape, dtype=original_map.dtype, buffer=shm_original_map.buf
    )
    shared_orig[:] = original_map[:]

    shm_radii = shared_memory.SharedMemory(
        create=True, size=psf_containment_radii.nbytes
    )
    shared_radii = np.ndarray(
        psf_containment_radii.shape,
        dtype=psf_containment_radii.dtype,
        buffer=shm_radii.buf,
    )
    shared_radii[:] = psf_containment_radii[:]

    shm_fov = shared_memory.SharedMemory(create=True, size=experiment_fov_filter.nbytes)
    shared_fov = np.ndarray(
        experiment_fov_filter.shape,
        dtype=experiment_fov_filter.dtype,
        buffer=shm_fov.buf,
    )
    shared_fov[:] = experiment_fov_filter[:]

    shm_vecs = shared_memory.SharedMemory(create=True, size=position_vecs.nbytes)
    shared_vecs = np.ndarray(
        position_vecs.shape, dtype=position_vecs.dtype, buffer=shm_vecs.buf
    )
    shared_vecs[:] = position_vecs[:]

    nsplit = 4  # number of processes (since nside is only allowed to be multiples of 4)
    active_pixels = pixel_map[~experiment_fov_filter]
    subsets = np.array_split(active_pixels, nsplit)

    # boolean arrays to specify which subsets to iterate over
    # this is done to maintain the same dimensions as the original map for the same nside
    filters: list[ndarrbool] = [np.isin(pixel_map, subset) for subset in subsets]

    input_args = [
        (
            nside,
            pixel_map,
            filter,
            shm_original_map.name,
            original_map.shape,
            original_map.dtype,
            shm_radii.name,
            psf_containment_radii.shape,
            psf_containment_radii.dtype,
            shm_fov.name,
            experiment_fov_filter.shape,
            experiment_fov_filter.dtype,
            shm_vecs.name,
            position_vecs.shape,
            position_vecs.dtype,
        )
        for filter in filters
    ]

    with mp.Pool(processes=nsplit) as pool:
        results = list(pool.starmap(_process_subset_map, input_args))

    # del original_map
    # gc.collect()
    shm_original_map.close()
    shm_radii.close()
    shm_fov.close()
    shm_original_map.unlink()
    shm_radii.unlink()
    shm_fov.unlink()
    shm_vecs.close()
    shm_vecs.unlink()

    return np.sum(results, axis=0)
