import healpy as hp
import numpy as np

from ..logging import get_logger
from ..typing import ndarrbool, ndarrf64

logger = get_logger(__name__)


def get_fov_filter(min_dec_range: float, max_dec_range: float, nside: int) -> ndarrbool:
    """Build a boolean mask that identifies pixels outside the experiment's field of view.

    Follows the HEALPix/healpy masking convention: ``True`` means the pixel is
    **masked** (outside the FOV), ``False`` means it is **valid** (inside the FOV).
    To select in-FOV pixels from a skymap, invert the filter with ``~fov_filter``.

    :param min_dec_range: southern declination bound of the FOV [degrees]
    :param max_dec_range: northern declination bound of the FOV [degrees]
    :param nside: HEALPix NSIDE parameter; must match the NSIDE of the skymaps
        that will be masked with the returned filter
    :return: boolean array of length ``hp.nside2npix(nside)`` where ``True``
        flags out-of-FOV pixels

    Example usage:

    .. code-block:: python

        nside = 1024
        fov_filter = get_fov_filter(
            min_dec_range=-26.0, max_dec_range=64.0, nside=nside
        )
        # apply to a skymap: set out-of-FOV pixels to hp.UNSEEN
        skymap[fov_filter] = hp.UNSEEN
        # or select only in-FOV pixels
        in_fov_values = skymap[~fov_filter]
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
    """Compute the expected counts map by rescaling long-term observed counts with the
    short-to-long-term background ratio.

    The expected counts at each pixel are estimated as:

    .. math::

        N_\\mathrm{exp} = N_\\mathrm{lt,data} \\times \\frac{N_\\mathrm{st,bkg}}{N_\\mathrm{lt,bkg}}

    where the background ratio acts as a time-normalisation factor that projects the
    long-term observed counts into the short-term observation window.

    Pixels where any input is ``hp.UNSEEN``, or where ``ltbkg`` is zero
    set to ``hp.UNSEEN`` in the output map.

    :param ltdata: long-term observed counts skymap
    :param ltbkg: long-term background counts skymap
    :param stbkg: short-term background counts skymap
    :return: expected counts skymap for the short-term period, with ``hp.UNSEEN``
        for masked or out-of-FOV pixels
    """

    mask = (
        (ltdata == hp.UNSEEN) | (stbkg == hp.UNSEEN) | (ltbkg == hp.UNSEEN) | (ltbkg == 0)
    )

    expcount = np.full_like(ltbkg, fill_value=hp.UNSEEN)
    expcount[~mask] = (ltdata[~mask] * stbkg[~mask]) / ltbkg[~mask]

    return expcount


def get_exp_counts_map_from_exposure(
    ltdata: ndarrf64, exposure_ratio_map: ndarrf64
) -> ndarrf64:
    """Compute the expected counts map using a pre-computed exposure ratio map.

    An alternative to :func:`get_exp_counts_map` for cases where the short-to-long-term
    exposure ratio has already been derived externally (e.g. from detector live-time or
    transit maps) rather than estimated from the background skymaps directly.  The
    expected counts are simply:

    .. math::

        N_\\mathrm{exp} = N_\\mathrm{lt,data} \\times r_\\mathrm{exposure}

    Pixels where either ``ltdata`` or ``exposure_ratio_map`` is ``hp.UNSEEN`` are set to
    ``hp.UNSEEN`` in the output map.

    :param ltdata: long-term observed counts skymap
    :param exposure_ratio_map: per-pixel ratio of short-term to long-term exposure
    :return: expected counts skymap for the short-term period, with ``hp.UNSEEN``
           for masked or out-of-FOV pixels
    """
    mask = (ltdata == hp.UNSEEN) | (exposure_ratio_map == hp.UNSEEN)
    expcount = np.full_like(ltdata, fill_value=hp.UNSEEN)
    expcount[~mask] = ltdata[~mask] * exposure_ratio_map[~mask]
    return expcount


def get_exp_counts_h2d(
    ltdata: ndarrf64, ltbkg: ndarrf64, stbkg: ndarrf64, mask: ndarrbool
) -> ndarrf64:
    """Expected short-term counts for one bin of a 2-D (LHAASO) histogram.

    2-D equivalent of :func:`get_exp_counts_map`:
    ``exp = ltdata * stbkg / ltbkg``.

    Pixels outside *mask*, and pixels without long-term background
    (``ltbkg <= 0`` or non-finite, i.e. no exposure), get ``0.0`` expected
    counts.

    :param ltdata: long-term observed counts, shape ``(n_ra, n_dec)``.
    :param ltbkg: long-term background counts, same shape.
    :param stbkg: short-term background counts, same shape.
    :param mask: valid-pixel mask, ``True`` = inside the FOV.
    :return: float64 expected-counts map.
    """
    ltdata = np.ma.getdata(ltdata)
    ltbkg = np.ma.getdata(ltbkg)
    stbkg = np.ma.getdata(stbkg)

    valid = mask & np.isfinite(ltbkg) & (ltbkg > 0)
    exp = np.zeros(np.shape(ltdata), dtype=np.float64)
    exp[valid] = ltdata[valid] * stbkg[valid] / ltbkg[valid]
    return exp
