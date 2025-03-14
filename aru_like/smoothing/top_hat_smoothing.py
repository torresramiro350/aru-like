import astropy.units as u
import healpy as hp
import numpy as np
from numba import njit

from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64, ndarri64

logger = get_logger(__name__)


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


def process_subset_map(
    nside: int,
    original_map: ndarrf64 | ndarri64,
    pixel_map: ndarri64,
    position_vecs: ndarrf64,
    psf_containment_radii: ndarrf64,
    filter: ndarrbool,
    fov_filter: ndarrbool,
) -> ndarrf64 | ndarri64:
    """Perform a top hat smoothing over a skymap. A filter provided as this function is
    called for parallel operations. The filter designates which pixels to iterate over and
    which to ignore with boolean array filter. The array is returned to the method
    `smooth_map` which thens sums up the array subcomponents to the original skymap
    shape.

    :param nside: HEALPix nside
    :param original_map: HEALPix map to be smoothed
    :param pixel_map: active pixels over which to iterate
    :param position_vecs: cartesian vectors for the active pixels
    :param psf_containment_radii: containment radii for the PSF
    :param filter: boolean array with `true` values for the pixels that coincide with the
    range of pixels over which to operate.
    :param fov_filter: boolean array with `true` values for the pixels that are in the
    field of view of the observatory
    :return: an array of the same size as the original map, but with the values that
    pass the criteria, i.e, pixels that match both subset filter and fov filter, modified.
    All other values should be left unchanged to combined the results in the `smooth_map`
    method.


    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> outmap = np.zeros_like(maptree_skymap)
    >>> filter = generate_filter(nside, ra, dec, radius)
    >>> skymap_segement = process_subset_map(
    ...     nside,
    ...     maptree_skymap,
    ...     maptree_pixel_map,
    ...     maptree_position_vecs,
    ...     maptree_psf_containment_radii,
    ...     outmap,
    ...     filter,
    ... )
    """

    placeholder_map: ndarrf64 | ndarri64 = np.zeros_like(original_map)
    good_pixel_filter = (filter) & (~fov_filter)

    pixel_map = pixel_map[good_pixel_filter]
    position_vecs = position_vecs[good_pixel_filter, :]
    psf_containment_radii = psf_containment_radii[good_pixel_filter]

    # logger.info("Size of subset: %d", pixel_map.size)

    for pix_id, vec, radius in zip(pixel_map, position_vecs, psf_containment_radii):
        this_roi = get_roi_pixels(nside, vec, radius, inclusive=False)
        placeholder_map[pix_id] = sum_pixels_within_roi(original_map, this_roi)

    return placeholder_map


def smooth_map(
    nside: int,
    original_map: ndarrf64 | ndarri64,
    psf_containment_radii: ndarrf64,
    experiment_fov_filter: ndarrbool,
    outmap: ndarrf64,
) -> ndarrf64 | ndarri64:
    """Perform a top hat smoothing over a skymap

    :param nside: HEALPix nside
    :param original_map: HEALPix map to be smoothed
    :param pixel_map: active pixels over which to iterate
    :param position_vecs: cartesian vectors for the active pixels
    :param psf_containment_radii: containment radii for the PSF
    :param experiment_fov_filter: specify the mask to ignore pixels that are outside the
    :param outmap: array to contain the result of the smoothed skymap
    fov of the experiment
    :return: smoothed map with the same shape as the original map

    Example usage:

    >>> nside = healpy.npix2nside(maptree_skymap)
    >>> place_holder_map = np.zeros_like(maptree_skymap)
    >>> smoothed_map = smooth_map(
    ...     nside,
    ...     maptree_skymap,
    ...     maptree_pixel_map,
    ...     maptree_position_vecs,
    ...     maptree_psf_containment_radii,
    ...     placeholder_map,
    ... )

    """

    import multiprocessing as mp

    position_vecs = _get_all_sky_pos_vecs(nside)
    pixel_map = np.arange(hp.nside2npix(nside))
    # psf_containment_radii = get_psf_containment_radii(nside)

    nsplit = 4  # number of processes (since nside is only allowed to be multiples of 4)
    subsets = np.array_split(pixel_map, nsplit)

    # boolean arrays to specify which subsets to iterate over
    # this is done to maintain the same dimensions as the original map for the same nside
    filters: list[ndarrbool] = [np.isin(pixel_map, subset) for subset in subsets]

    input_args = [
        (
            nside,
            original_map,
            pixel_map,
            position_vecs,
            psf_containment_radii,
            filter,
            experiment_fov_filter,
        )
        for filter in filters
    ]

    with mp.Pool(processes=nsplit) as pool:
        results = list(pool.starmap(process_subset_map, input_args))

    # combine the summed results and apply the mask for the bad pixels
    # smoothed_map = hp.ma(np.sum(results, axis=0))
    # smoothed_map.mask = experiment_fov_filter
    # return smoothed_map
    np.sum(results, axis=0, out=outmap)
    return outmap
