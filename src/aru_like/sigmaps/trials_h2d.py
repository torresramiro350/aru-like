"""Monte Carlo trial generator for ARU background and sensitivity studies.

Two operating modes, selected by whether a second expected-counts map is supplied:

Background-only mode (one map):
  The single map acts as both the null hypothesis and the basis for the
  alternative hypothesis.  The null is smoothed once and held fixed.  Each
  trial Poisson-fluctuates the unsmoothed null map, smooths the result, and
  uses it as the alternative hypothesis.

Injection mode (two maps):
  The first map is the null hypothesis (smoothed once, held fixed).  The
  second map — which encodes a signal injection on top of the background —
  is Poisson-fluctuated and smoothed each trial to form the alternative
  hypothesis.

In both modes the TS map and significance map are computed from the fixed
null and the per-trial smoothed alternative.
"""

import collections
import warnings
from pathlib import Path
from tqdm import tqdm

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS
from photutils.utils.exceptions import NoDetectionsWarning

from aru_like.typing.types_catalog import LHAASOPSFContainer

from ..logging import get_logger
from ..processing import get_exp_counts_h2d
from ..smoothing.top_hat_smoothing import erosion_h2d, smooth_h2d
from ..typing import (
    ExpCountsMaptreeContainer,
    LHAASOMetadataContainer,
    MaptreeContainer,
    ndarrbool,
    ndarrf64,
    ndarri64,
)
from .segmented_search import blind_search_on_h2d
from .ts_and_sig_maps import (
    compute_null_alt_lhaaso,
    get_one_sided_significance_lhaaso,
    get_significance_lhaaso,
    save_th2d,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# 2-D histogram (RA x Dec) convention
#
# Conventions shared with ``smooth_h2d`` and the ``*_lhaaso`` helpers:
#   * maps are 2-D arrays, axis 0 = RA, axis 1 = Dec;
#   * masks are boolean, ``True`` = valid (opposite of healpy);
#   * pixels outside the mask hold ``NaN`` (no ``hp.UNSEEN`` sentinel);
#   * radii and pixel size share one angular unit (degrees for LHAASO).
# ---------------------------------------------------------------------------


def build_analysis_mask_h2d(
    fov_mask: ndarrbool, psf_radii: dict[str, float], pix_size: float
) -> ndarrbool:
    """Build the pixel mask on which the 2-D TS is evaluated.

    ``smooth_h2d`` returns un-normalised sums, so pixels whose kernel
    crosses the FOV edge are biased low.  This function erodes the raw FOV
    by the largest PSF radius among the bins, which is the intersection of
    all per-bin eroded masks, so every bin is edge-free on the result.

    :param fov_mask: raw FOV mask, ``True`` = inside the FOV.  Shape
        ``(n_ra, n_dec)``.
    :param psf_radii: per-bin smoothing radius, same unit as *pix_size*.
    :param pix_size: pixel size, same unit as *psf_radii*.
    :return: boolean mask, ``True`` = pixel used in the TS computation.
    """
    max_radius = max(float(r) for r in psf_radii.values())
    analysis_mask = erosion_h2d(fov_mask, max_radius, pix_size)
    return analysis_mask


def build_exp_counts_h2d(
    short_term_maptree_smoothed: MaptreeContainer,
    long_term_maptree_smoothed: MaptreeContainer,
    long_term_maptree: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
    mask: ndarrbool,
) -> tuple[ExpCountsMaptreeContainer, list[str]]:
    """Build per-bin unsmoothed expected-counts 2-D histograms.

    2-D equivalent of :func:`build_exp_counts_maptree`.  The expected
    counts are ``lt_data * (st_bkg_smooth / lt_bkg_smooth)`` where the data
    come from the original (unsmoothed) long-term maptree.

    :param short_term_maptree_smoothed: smoothed short-term maptree, as
        returned by :func:`read_smoothed_lhaaso_map`.
    :param long_term_maptree_smoothed: smoothed long-term maptree; only its
        ``bkg`` maps are used (exposure ratio).
    :param long_term_maptree: unsmoothed long-term maptree; its ``data``
        maps supply the counts.
    :param low_bins: bin ids treated individually.
    :param high_bins: bin ids summed into a single map keyed by
        ``high_bins[0]``.
    :param mask: raw FOV mask, ``True`` = inside the FOV.
    :return: ``(exp_counts_maptree, bin_id_list)`` with
        ``bin_id_list = low_bins + [high_bins[0]]``.
    """

    def _exp(bin_id: str) -> ndarrf64:
        return get_exp_counts_h2d(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree_smoothed[bin_id]["bkg"],
            stbkg=short_term_maptree_smoothed[bin_id]["bkg"],
            mask=mask,
        )

    exp_counts_maptree: ExpCountsMaptreeContainer = collections.OrderedDict()
    for bin_id in low_bins:
        exp_counts_maptree[bin_id] = _exp(bin_id)

    combined_high = np.zeros(np.shape(mask), dtype=np.float64)
    for bin_id in high_bins:
        exp = _exp(bin_id)
        ok = np.isfinite(exp)
        combined_high[ok] += exp[ok]
    exp_counts_maptree[high_bins[0]] = combined_high

    return exp_counts_maptree, list(low_bins) + [high_bins[0]]


def smooth_maptree_h2d(
    maptree: ExpCountsMaptreeContainer,
    psf_radii: LHAASOPSFContainer,
    pix_size: float,
    fov_mask: ndarrbool,
) -> ExpCountsMaptreeContainer:
    """Apply per-bin top-hat smoothing to a maptree of 2-D histograms.

    2-D equivalent of :func:`smooth_maptree`, built on
    :func:`~aru_like.smoothing.top_hat_smoothing.smooth_h2d` (unnormalised
    sum, RA axis wrapped).  The output is cast to float64 because
    ``smooth_h2d`` works in float32, which is too coarse for the
    ``k*log(mu)`` terms of the log-likelihood.

    :param maptree: ordered dict ``{bin_id: 2-D counts array}``.
    :param psf_radii: per-bin kernel radius, same unit as *pix_size*.
    :param pix_size: pixel size (``metadata.ra_width``).
    :param fov_mask: raw FOV mask, ``True`` = inside the FOV.
    :return: new ordered dict of smoothed float64 maps; pixels outside
        *fov_mask* are ``NaN``.
    """
    smoothed: ExpCountsMaptreeContainer = collections.OrderedDict()
    for bin_id, skymap in maptree.items():
        smoothed[bin_id] = smooth_h2d(
            skymap,
            roi_radius=psf_radii.dec_bin_containment_map[bin_id],
            pix_size=pix_size,
            mask=fov_mask,
        ).astype(np.float64)
    return smoothed


def poisson_sample_h2d(
    exp_counts_maptree: ExpCountsMaptreeContainer,
    fov_mask: ndarrbool,
    rng: np.random.Generator | None = None,
) -> ExpCountsMaptreeContainer:
    """Draw a Poisson realization of a 2-D expected-counts maptree.

    2-D equivalent of :func:`poisson_sample_data`.  For each bin:
    ``data = Poisson(exp)`` on valid pixels, ``NaN`` elsewhere.  Tiny
    negative expectations (from the ``lt_data * st_bkg / lt_bkg`` ratio)
    are clipped to zero before sampling.

    :param exp_counts_maptree: unsmoothed expected counts, one 2-D array
        per bin (null map or injection map).
    :param fov_mask: raw FOV mask, ``True`` = inside the FOV.
    :param rng: random generator; a fresh ``default_rng()`` if ``None``.
    :return: new maptree of float64 Poisson counts; invalid pixels ``NaN``.
    """
    if rng is None:
        rng = np.random.default_rng()

    data_maptree: ExpCountsMaptreeContainer = collections.OrderedDict()
    for bin_id, exp in exp_counts_maptree.items():
        sampled = np.zeros(np.shape(exp), dtype=np.float64)
        # valid = fov_mask & np.isfinite(exp)
        lam = np.clip(exp[fov_mask], 0.0, None)
        sampled[fov_mask] = rng.poisson(lam)
        data_maptree[bin_id] = sampled
    return data_maptree


def ts_and_sig_from_h2d(
    exp_cnts_maptree: ExpCountsMaptreeContainer,
    poisson_sample_cnts_maptree: ExpCountsMaptreeContainer,
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    analysis_mask: ndarrbool,
    ndof_eff: int | None = None,
) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    """Compute the TS and significance 2-D maps for one trial.

    2-D equivalent of :func:`ts_and_sig_from_data`.  The per-bin
    log-likelihoods are reduced by
    :func:`~aru_like.sigmaps.ts_and_sig_maps.compute_null_alt_lhaaso`.
    The TS is converted to significance with :func:`get_significance_lhaaso`,
    evaluated on the valid pixels only, so the three-regime conversion
    keeps high-TS pixels finite (relevant in injection mode).

    :param exp_cnts_maptree: smoothed expected counts (fixed null).
    :param poisson_sample_cnts_maptree: smoothed Poisson sample
        (per-trial alternative).
    :param low_fhit_bins: bin ids processed individually.
    :param high_fhit_bins: bin ids combined before the likelihood.
    :param analysis_mask: ``True`` = pixel used, see
        :func:`build_analysis_mask_h2d`.
    :param ndof_eff: effective DOF; defaults to ``len(low_fhit_bins) + 1``.
    :return: ``(ts_map, sig_map)`` as masked arrays (mask = ``~analysis_mask``).
    """
    exp_obs_maptree = {
        bin_id: (exp_cnts_maptree[bin_id], poisson_sample_cnts_maptree[bin_id])
        for bin_id in low_fhit_bins + high_fhit_bins
    }
    null_map, alt_map, _, _ = compute_null_alt_lhaaso(
        exp_obs_maptree, low_fhit_bins, high_fhit_bins, mask=analysis_mask
    )

    ts_vals = -2 * (null_map - alt_map)

    dof = ndof_eff if ndof_eff is not None else len(low_fhit_bins) + 1
    sig_map = get_significance_lhaaso(ts_vals, mask=analysis_mask, ndof_eff=dof)

    return ts_vals, sig_map


#: Maps computed in every trial, named as in the files written by
#: ``arusigmap`` (``TS`` and ``SIG`` are the primary images of the TS and
#: significance files).
TRIAL_MAP_NAMES: tuple = (
    "TS",
    "TS_EXCESS",
    "TS_DEFICIT",
    "SIG",
    "SIG_EXCESS",
    "SIG_DEFICIT",
)

#: Maps the source finder can run on in the trials: significance maps only,
#: since its seed and count thresholds are in sigma.
SEARCH_MAP_NAMES: tuple = ("SIG", "SIG_EXCESS", "SIG_DEFICIT")


def split_ts_and_sig_from_h2d(
    exp_cnts_maptree: ExpCountsMaptreeContainer,
    poisson_sample_cnts_maptree: ExpCountsMaptreeContainer,
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    analysis_mask: ndarrbool,
    ndof_eff: int | None = None,
) -> dict[str, np.ma.MaskedArray]:
    """Compute the TS, its excess and deficit parts, and their significances
    for one trial.

    Like :func:`ts_and_sig_from_h2d`, with the split of
    :func:`~aru_like.sigmaps.ts_and_sig_maps.compute_null_alt_lhaaso`.  The
    ARU TS is converted with :func:`get_significance_lhaaso` (``ndof_eff``
    DOF); the one-sided parts with
    :func:`~aru_like.sigmaps.ts_and_sig_maps.get_one_sided_significance_lhaaso`
    over ``len(low_fhit_bins) + 1`` terms, as in ``arusigmap``.

    :param exp_cnts_maptree: smoothed expected counts (fixed null).
    :param poisson_sample_cnts_maptree: smoothed Poisson sample
        (per-trial alternative).
    :param low_fhit_bins: bin ids processed individually.
    :param high_fhit_bins: bin ids combined before the likelihood.
    :param analysis_mask: ``True`` = pixel used, see
        :func:`build_analysis_mask_h2d`.
    :param ndof_eff: effective DOF of the ARU TS; defaults to
        ``len(low_fhit_bins) + 1``.
    :return: masked maps (mask = ``~analysis_mask``) keyed by
        :data:`TRIAL_MAP_NAMES`.
    """
    exp_obs_maptree = {
        bin_id: (exp_cnts_maptree[bin_id], poisson_sample_cnts_maptree[bin_id])
        for bin_id in low_fhit_bins + high_fhit_bins
    }
    null_map, alt_map, ts_excess, ts_deficit = compute_null_alt_lhaaso(
        exp_obs_maptree, low_fhit_bins, high_fhit_bins, mask=analysis_mask
    )
    ts_vals = -2 * (null_map - alt_map)

    n_terms = len(low_fhit_bins) + 1
    dof = ndof_eff if ndof_eff is not None else n_terms

    return {
        "TS": ts_vals,
        "TS_EXCESS": ts_excess,
        "TS_DEFICIT": ts_deficit,
        "SIG": get_significance_lhaaso(ts_vals, mask=analysis_mask, ndof_eff=dof),
        "SIG_EXCESS": get_one_sided_significance_lhaaso(
            ts_excess, mask=analysis_mask, n_terms=n_terms
        ),
        "SIG_DEFICIT": get_one_sided_significance_lhaaso(
            ts_deficit, mask=analysis_mask, n_terms=n_terms
        ),
    }


#: Margin [deg] removed at each FOV edge before building declination bands.
#: Matches the 5 deg erosion of the background mask applied in
#: :func:`~aru_like.smoothing.iomaps.save_smoothed_map_lhaaso`.
BKG_EROSION_DEG: float = 5.0


def get_dec_band_edges(
    dec_min: float,
    dec_max: float,
    band_width: float = 5.0,
    edge_margin: float = BKG_EROSION_DEG,
) -> ndarrf64:
    """Build constant-width declination band edges inside the eroded FOV.

    The usable range is ``[dec_min + edge_margin, dec_max - edge_margin]``,
    e.g. ``[-20, 80]`` with the default margin becomes ``[-15, 75]``.  The
    range is split into bands of width *band_width*.  If the range is not a
    multiple of *band_width*, the last band is narrower and a warning is
    logged.

    :param dec_min: lower FOV declination [deg], e.g.
        ``metadata.dec_fov_min``.
    :param dec_max: upper FOV declination [deg], e.g.
        ``metadata.dec_fov_max``.
    :param band_width: width of each band [deg].
    :param edge_margin: margin removed at each FOV edge [deg].
    :return: 1-D array of ``n_bands + 1`` increasing edges [deg].
    :raises ValueError: if *band_width* <= 0 or the eroded range is empty.
    """
    if band_width <= 0:
        raise ValueError("band_width must be > 0")

    lo = float(dec_min) + edge_margin
    hi = float(dec_max) - edge_margin
    if hi <= lo:
        raise ValueError(f"Empty declination range after erosion: [{lo}, {hi}] deg")

    n_full = int(np.floor((hi - lo) / band_width + 1e-9))
    edges = lo + band_width * np.arange(n_full + 1, dtype=np.float64)
    if hi - edges[-1] > 1e-9:
        logger.warning(
            f"Range [{lo}, {hi}] deg is not a multiple of {band_width} deg;"
            f" last band is [{edges[-1]}, {hi}] deg"
        )
        edges = np.append(edges, hi)
    return edges


def get_dec_band_columns(dec_centers: ndarrf64, band_edges: ndarrf64) -> list[ndarrbool]:
    """Select the Dec columns (axis 1) of a 2-D map belonging to each band.

    A column belongs to band ``i`` when its centre satisfies
    ``edges[i] <= dec < edges[i + 1]``; the last band also includes its
    upper edge.

    :param dec_centers: Dec bin centres [deg], ``metadata.dec_centers``.
    :param band_edges: band edges from :func:`get_dec_band_edges`.
    :return: one boolean array of length ``n_dec`` per band.
    """
    dec = np.asarray(dec_centers, dtype=np.float64)
    n_bands = len(band_edges) - 1
    columns = []
    for i in range(n_bands):
        lo, hi = band_edges[i], band_edges[i + 1]
        upper = dec <= hi if i == n_bands - 1 else dec < hi
        columns.append((dec >= lo) & upper)
    return columns


def read_dec_band_edges(table: Table) -> ndarrf64:
    """Recover the declination band edges stored by :func:`run_aru_trials_h2d`.

    :param table: trials table (in memory or read back from FITS).
    :return: 1-D array of ``NDECBND + 1`` band edges [deg].
    """
    n_bands = int(table.meta["NDECBND"])
    return np.array(
        [table.meta[f"DBEDG{i}"] for i in range(n_bands + 1)], dtype=np.float64
    )


def _max_significance_h2d(sig_map: np.ma.MaskedArray, empty_value: float = 0.0) -> float:
    """Return the largest finite unmasked significance of a 2-D map.

    :param sig_map: masked 2-D significance map (or a slice of it).
    :param empty_value: value returned when no finite unmasked pixel exists.
    :return: maximum significance in sigma.
    """
    vals = np.ma.compressed(sig_map)
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if vals.size else empty_value


def _max_significance_per_dec_band_h2d(
    sig_map: np.ma.MaskedArray, band_columns: list[ndarrbool]
) -> ndarrf64:
    """Return the maximum significance inside each declination band.

    :param sig_map: masked 2-D significance map, shape ``(n_ra, n_dec)``.
    :param band_columns: per-band Dec column selections from
        :func:`get_dec_band_columns`.
    :return: array of length ``n_bands``; ``NaN`` for a band without any
        valid pixel (so empty bands are not mistaken for 0 sigma).
    """
    return np.array(
        [
            _max_significance_h2d(sig_map[:, cols], empty_value=np.nan)
            for cols in band_columns
        ],
        dtype=np.float64,
    )


#: Seed threshold [sigma] of the source finder in the trials.  Segments
#: above this level are detected and their peak significance is stored, so
#: any detection threshold >= this value can be applied afterwards.
SEARCH_THRESHOLD_SIGMA: float = 3.0


#: Thresholds [sigma] at which the segments found at the seed threshold
#: are counted (segments whose peak is >= threshold).
FINDER_COUNT_THRESHOLDS: tuple = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)


def make_h2d_wcs(metadata: LHAASOMetadataContainer) -> WCS:
    """Build the CAR WCS of a 2-D (Dec x RA) map image.

    Same WCS as the one written by :func:`save_th2d`, so detections from an
    in-memory map and from a saved trial map have the same coordinates.
    The image orientation is ``(n_dec, n_ra)``, the transpose of the
    ``(n_ra, n_dec)`` arrays used in the trials.

    :param metadata: map metadata (binning and ranges).
    :return: two-axis celestial WCS.
    """
    n_ra = int(metadata.nbins_ra)
    ra_min, ra_max = (float(x) for x in metadata.ra_range)
    dec_min = float(metadata.dec_range[0])
    ra_step = float(metadata.ra_width)
    dec_step = float(metadata.dec_width)

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.cdelt = [ra_step, dec_step]
    wcs.wcs.crval = [0.5 * (ra_min + ra_max), 0.0]
    wcs.wcs.crpix = [0.5 * (n_ra + 1), 0.5 - dec_min / dec_step]
    wcs.wcs.lonpole = 0.0
    return wcs


def search_sources_h2d(
    sig_map: np.ma.MaskedArray,
    wcs: WCS,
    band_edges: ndarrf64,
    src_pix_radii: list[int],
    threshold: float = SEARCH_THRESHOLD_SIGMA,
) -> tuple[ndarri64, ndarri64, ndarrf64, ndarrf64, ndarri64, ndarri64]:
    """Run the 2-D source finder on one trial map for several radii.

    For every radius, :func:`blind_search_on_h2d` is run once at the seed
    *threshold*.  Each detected segment is assigned to a declination band
    by the Dec of its centroid (last band includes its upper edge;
    centroids outside the bands count only in the all-sky numbers), and
    its peak significance (``max_value``) is kept.

    :param sig_map: significance map, shape ``(n_ra, n_dec)``, masked
        outside the analysis region.
    :param wcs: WCS of the transposed image, from :func:`make_h2d_wcs`.
    :param band_edges: Dec band edges [deg].
    :param src_pix_radii: source radii [pixels]; minimum segment area is
        ``ceil(pi * r**2)``.
    :param threshold: seed threshold [sigma].
    :return: ``(n_det, n_det_dec, peak, peak_dec, n_det_thr, n_det_thr_dec)``:

        * ``n_det`` ``(n_rad,)`` and ``n_det_dec`` ``(n_rad, n_bands)``:
          number of segments, all-sky and per band.
        * ``peak`` ``(n_rad,)`` and ``peak_dec`` ``(n_rad, n_bands)``: peak
          significance of the brightest segment (``NaN`` when there is none).
        * ``n_det_thr`` ``(n_rad, n_thr)`` and ``n_det_thr_dec``
          ``(n_rad, n_thr, n_bands)``: segments whose peak is at least each
          of :data:`FINDER_COUNT_THRESHOLDS`.
    """
    n_rad = len(src_pix_radii)
    n_bands = len(band_edges) - 1
    n_det = np.zeros(n_rad, dtype=np.int64)
    n_det_dec = np.zeros((n_rad, n_bands), dtype=np.int64)
    peak = np.full(n_rad, np.nan)
    peak_dec = np.full((n_rad, n_bands), np.nan)
    thr_grid = np.asarray(FINDER_COUNT_THRESHOLDS, dtype=np.float64)
    n_thr = thr_grid.size
    n_det_thr = np.zeros((n_rad, n_thr), dtype=np.int64)
    n_det_thr_dec = np.zeros((n_rad, n_thr, n_bands), dtype=np.int64)

    image = sig_map.T  # (n_dec, n_ra), the orientation of the WCS
    for j, radius in enumerate(src_pix_radii):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDetectionsWarning)
            catalog = blind_search_on_h2d(
                image, wcs, src_pix_radius=int(radius), threshold=threshold
            )
        if catalog is None or len(catalog) == 0:
            continue

        dec = np.asarray(catalog["sky_centroid.dec"], dtype=np.float64)
        val = np.asarray(catalog["max_value"], dtype=np.float64)
        n_det[j] = len(catalog)
        peak[j] = float(np.nanmax(val))
        above = val[:, None] >= thr_grid[None, :]  # (n_segments, n_thr)
        n_det_thr[j] = above.sum(axis=0)

        band_idx = np.searchsorted(band_edges, dec, side="right") - 1
        band_idx[dec == band_edges[-1]] = n_bands - 1
        inside = (band_idx >= 0) & (band_idx < n_bands)
        for b in np.unique(band_idx[inside]):
            sel = inside & (band_idx == b)
            n_det_dec[j, b] = int(sel.sum())
            peak_dec[j, b] = float(np.nanmax(val[sel]))
            n_det_thr_dec[j, :, b] = above[sel].sum(axis=0)

    return n_det, n_det_dec, peak, peak_dec, n_det_thr, n_det_thr_dec


def read_source_radii(table: Table) -> ndarri64:
    """Recover the source radii [pixels] stored by the trials.

    :param table: trials table from :func:`run_aru_trials_h2d` run with
        ``src_pix_radii``.
    :return: radii in the order of the second axis of ``det_max_sigma``.
    :raises KeyError: if the table has no source-finder results.
    """
    n_rad = int(table.meta["NSRCRAD"])
    return np.array([table.meta[f"SRCRAD{j}"] for j in range(n_rad)], dtype=np.int64)


def read_search_maps(table: Table) -> list[str]:
    """Recover the maps searched by the source finder in the trials.

    :param table: trials table from :func:`run_aru_trials_h2d`.
    :return: map names (from :data:`SEARCH_MAP_NAMES`), in the order given to
        the trials; the first one is also the map of ``max_sigma``.
    """
    n_maps = int(table.meta["NSRCHMAP"])
    return [str(table.meta[f"SRCHMAP{i}"]) for i in range(n_maps)]


def finder_column(column: str, search_map: str, search_maps: list[str]) -> str:
    """Name of a source-finder column of the trials table for one map.

    The first searched map uses the plain names (``n_det``,
    ``det_max_sigma``, ...); the others add the map name, e.g.
    ``det_max_sigma_dec_sig_deficit``.

    :param column: plain column name, e.g. ``"det_max_sigma"``.
    :param search_map: searched map, one of *search_maps*.
    :param search_maps: all searched maps, see :func:`read_search_maps`.
    :return: column name.
    :raises ValueError: if *search_map* was not searched.
    """
    if search_map not in search_maps:
        raise ValueError(f"{search_map!r} was not searched, only {search_maps}")
    if search_map == search_maps[0]:
        return column
    return f"{column}_{search_map.lower()}"


def read_finder_thresholds(table: Table) -> ndarrf64:
    """Recover the thresholds at which finder segments were counted.

    :param table: trials table with ``n_det_thr`` columns.
    :return: thresholds [sigma], in the order of the ``n_det_thr`` axis.
    :raises KeyError: if the table has no thresholded counts.
    """
    n_thr = int(table.meta["NFTHR"])
    return np.array([table.meta[f"FTHR{k}"] for k in range(n_thr)], dtype=np.float64)


def _save_trial_maps_h2d(
    outdir: Path,
    trial: int,
    tag: str,
    ts_map: np.ma.MaskedArray,
    sig_map: np.ma.MaskedArray,
    metadata: LHAASOMetadataContainer,
    extra_ts_maps: dict[str, np.ma.MaskedArray] | None = None,
    extra_sig_maps: dict[str, np.ma.MaskedArray] | None = None,
) -> None:
    """Write one trial's TS and significance 2-D maps with ``save_th2d``.

    Files: ``tsmap_h2d_trial_{trial}_{tag}.fits.gz`` and
    ``sigmap_h2d_trial_{trial}_{tag}.fits.gz``.

    :param outdir: output directory.
    :param trial: trial index.
    :param tag: ``"bkg_only"`` or ``"steady_flare"``.
    :param ts_map: masked TS map.
    :param sig_map: masked significance map.
    :param metadata: binning and time metadata of the input maps.
    :param extra_ts_maps: extra HDUs of the TS file, ``{extname: map}``
        (e.g. ``TS_EXCESS``, ``TS_DEFICIT``).
    :param extra_sig_maps: extra HDUs of the significance file
        (e.g. ``SIG_EXCESS``, ``SIG_DEFICIT``).
    """
    common = dict(
        ra_min=metadata.ra_range[0],
        ra_max=metadata.ra_range[1],
        ra_step=metadata.ra_width,
        dec_min=metadata.dec_range[0],
        dec_max=metadata.dec_range[1],
        dec_step=metadata.dec_width,
        start_mjd=metadata.startmjd,
        stop_mjd=metadata.stopmjd,
        transits=metadata.ntransits,
        overwrite=True,
    )
    save_th2d(
        outdir / f"tsmap_h2d_trial_{trial}_{tag}.fits.gz",
        ts_map,
        hist_type="TS",
        bunit="TS",
        extra_maps=extra_ts_maps,
        **common,
    )
    save_th2d(
        outdir / f"sigmap_h2d_trial_{trial}_{tag}.fits.gz",
        sig_map,
        hist_type="significance",
        bunit="sigma",
        extra_maps=extra_sig_maps,
        **common,
    )


def run_aru_trials_h2d(
    original_exp_maptree: ExpCountsMaptreeContainer,
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    n_trials: int,
    psf_radii: LHAASOPSFContainer,
    metadata: LHAASOMetadataContainer,
    ndof_eff: int | None = None,
    source_injected_exp_maptree: ExpCountsMaptreeContainer | None = None,
    dec_band_width: float = 5.0,
    dec_edge_margin: float = BKG_EROSION_DEG,
    src_pix_radii: list[int] | None = None,
    seed: int | None = None,
    disable_progress: bool = False,
    outdir_trial_maps: Path | None = None,
    search_map: str | list[str] = "SIG",
) -> Table:
    """Run ``n_trials`` of the ARU pipeline on 2-D histogram maps.

    2-D equivalent of :func:`run_aru_trials`.  The null hypothesis is
    smoothed once and held fixed.  Each trial Poisson-fluctuates either the
    null map (background-only mode) or the injection map (injection mode),
    smooths it, and computes TS/significance on the analysis mask.  The
    maximum significance is recorded over the whole map and per
    declination band.

    :param original_exp_maptree: unsmoothed expected counts (null), one
        ``(n_ra, n_dec)`` array per bin.
    :param low_fhit_bins: bin ids treated individually.
    :param high_fhit_bins: bin ids combined before the likelihood.
    :param n_trials: number of Monte Carlo trials (> 0).
    :param psf_radii: per-bin kernel radius, same unit as
        ``metadata.ra_width`` (degrees for LHAASO).
    :param metadata: map metadata; provides ``mask``, ``ra_width``,
        ``dec_centers``, ``dec_fov_min/max``, binning and times.
    :param ndof_eff: effective DOF; defaults to ``len(low_fhit_bins) + 1``.
    :param source_injected_exp_maptree: unsmoothed expected counts with a
        signal injection; activates injection mode when given.
    :param src_pix_radii: if given, run the 2-D source finder on every
    trial map at the seed threshold :data:`SEARCH_THRESHOLD_SIGMA`,
    once per radius [pixels] (see :func:`search_sources_h2d`).
    :param dec_band_width: width of the declination bands [deg].
    :param dec_edge_margin: margin removed at each FOV edge before building
        the bands [deg]; defaults to :data:`BKG_EROSION_DEG`.
    :param seed: seed for the random generator.
    :param disable_progress: suppress the tqdm progress bar.
    :param outdir_trial_maps: if given, write per-trial maps there.
    :param search_map: significance map, or list of maps (from
        :data:`SEARCH_MAP_NAMES`), searched by the source finder in every
        trial.  The first one is also stored as ``max_sigma`` /
        ``max_sigma_dec``, the columns read by the FAR outputs.  Its finder
        columns have the plain names; those of the other maps add the map
        name (see :func:`finder_column`).
    :return: table with columns ``trial_id``, ``max_sigma`` and
    ``max_sigma_dec`` ``(n_trials, n_bands)``; with *src_pix_radii*
    also ``n_det`` / ``det_max_sigma`` ``(n_trials, n_rad)`` and
    ``n_det_dec`` / ``det_max_sigma_dec`` ``(n_trials, n_rad,
    n_bands)``.  ``det_max_sigma*`` is the peak significance of the
    brightest segment (``NaN`` = no segment).  Band edges are stored
    as ``DBEDG*``, radii as ``SRCRAD*`` and the seed threshold as
    ``SRCTHR``; see :func:`read_dec_band_edges` and
    :func:`read_source_radii`.
    In every case the all-sky and per-band maxima of every map in
    :data:`TRIAL_MAP_NAMES` are stored as ``max_<name>`` and
    ``max_<name>_dec`` (e.g. ``max_ts_excess``, ``max_sig_deficit_dec``),
    so thresholds on any TS or significance map come from one run.
    ``SRCHMAP`` holds *search_map* and ``NTERMS`` the number of
    likelihood terms of the one-sided significances.
    :raises ValueError: if ``n_trials <= 0``, *search_map* is unknown or the
        analysis mask is empty.
    :raises KeyError: if a requested bin is missing from a maptree.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")

    search_maps = [search_map] if isinstance(search_map, str) else list(search_map)
    search_maps = list(dict.fromkeys(search_maps))  # drop repeated names
    if not search_maps or not set(search_maps) <= set(SEARCH_MAP_NAMES):
        raise ValueError(
            f"search_map must be among {SEARCH_MAP_NAMES}, got {search_map!r}"
        )

    needed = set(low_fhit_bins) | set(high_fhit_bins)
    for name, tree in (
        ("original_exp_maptree", original_exp_maptree),
        ("source_injected_exp_maptree", source_injected_exp_maptree),
    ):
        if tree is not None and not needed <= set(tree):
            missing = sorted(needed - set(tree))
            raise KeyError(f"{name} is missing bins {missing}")

    fov_mask = np.asarray(metadata.mask, dtype=bool)
    pix_size = float(metadata.ra_width)
    rng = np.random.default_rng(seed)

    analysis_mask = build_analysis_mask_h2d(
        fov_mask, {b: psf_radii.dec_bin_containment_map[b] for b in needed}, pix_size
    )
    if not analysis_mask.any():
        raise ValueError("Analysis mask is empty after erosion")

    # Declination bands: computed once, reused in every trial.
    band_edges = get_dec_band_edges(
        metadata.dec_fov_min,
        metadata.dec_fov_max,
        band_width=dec_band_width,
        edge_margin=dec_edge_margin,
    )
    band_columns = get_dec_band_columns(metadata.dec_centers, band_edges)
    n_bands = len(band_columns)
    logger.info(f"Declination bands [deg]: {band_edges.tolist()}")

    # Source finder: set up once, run in every trial.
    do_search = bool(src_pix_radii)
    if do_search:
        radii = sorted({int(r) for r in src_pix_radii})
        n_rad = len(radii)
        wcs = make_h2d_wcs(metadata)
        n_fthr = len(FINDER_COUNT_THRESHOLDS)
        shape = (n_trials, n_rad)
        # Per map, in the order returned by search_sources_h2d.
        finder = {
            name: {
                "n_det": np.zeros(shape, dtype=np.int64),
                "n_det_dec": np.zeros((*shape, n_bands), dtype=np.int64),
                "det_max_sigma": np.full(shape, np.nan),
                "det_max_sigma_dec": np.full((*shape, n_bands), np.nan),
                "n_det_thr": np.zeros((*shape, n_fthr), dtype=np.int64),
                "n_det_thr_dec": np.zeros((*shape, n_fthr, n_bands), dtype=np.int64),
            }
            for name in search_maps
        }
        logger.info(
            f"Source finder: maps {search_maps}, seed {SEARCH_THRESHOLD_SIGMA:g} "
            f"sigma, radii {radii} pixels"
        )
    # Smooth the null once: fixed TS reference for all trials.
    exp_maptree_smoothed = smooth_maptree_h2d(
        original_exp_maptree, psf_radii, pix_size, fov_mask
    )

    if source_injected_exp_maptree is None:
        alt_source, tag = original_exp_maptree, "bkg_only"
    else:
        alt_source, tag = source_injected_exp_maptree, "steady_flare"

    max_maps = {name: np.zeros(n_trials, dtype=np.float64) for name in TRIAL_MAP_NAMES}
    max_maps_dec = {
        name: np.full((n_trials, n_bands), np.nan, dtype=np.float64)
        for name in TRIAL_MAP_NAMES
    }
    for trial in tqdm(range(n_trials), desc="ARU trials (2-D)", disable=disable_progress):
        sample = poisson_sample_h2d(alt_source, fov_mask, rng)
        sample_smoothed = smooth_maptree_h2d(sample, psf_radii, pix_size, fov_mask)
        del sample

        trial_maps = split_ts_and_sig_from_h2d(
            exp_maptree_smoothed,
            sample_smoothed,
            low_fhit_bins,
            high_fhit_bins,
            analysis_mask,
            ndof_eff,
        )
        del sample_smoothed

        if outdir_trial_maps is not None:
            _save_trial_maps_h2d(
                outdir_trial_maps,
                trial,
                tag,
                trial_maps["TS"],
                trial_maps["SIG"],
                metadata,
                extra_ts_maps={k: trial_maps[k] for k in ("TS_EXCESS", "TS_DEFICIT")},
                extra_sig_maps={k: trial_maps[k] for k in ("SIG_EXCESS", "SIG_DEFICIT")},
            )

        for name in TRIAL_MAP_NAMES:
            max_maps[name][trial] = _max_significance_h2d(trial_maps[name])
            max_maps_dec[name][trial] = _max_significance_per_dec_band_h2d(
                trial_maps[name], band_columns
            )

        if do_search:
            for name in search_maps:
                results = search_sources_h2d(trial_maps[name], wcs, band_edges, radii)
                for values, result in zip(finder[name].values(), results):
                    values[trial] = result

    table = Table(
        data={
            "trial_id": np.arange(n_trials, dtype=np.int64),
            "max_sigma": max_maps[search_maps[0]],
            "max_sigma_dec": max_maps_dec[search_maps[0]],
        }
    )
    table["max_sigma"].unit = "sigma"
    table["max_sigma_dec"].unit = "sigma"
    for name in TRIAL_MAP_NAMES:
        column = f"max_{name.lower()}"
        table[column] = max_maps[name]
        table[f"{column}_dec"] = max_maps_dec[name]
        if name.startswith("SIG"):
            table[column].unit = "sigma"
            table[f"{column}_dec"].unit = "sigma"
    table.meta["NTRIALS"] = int(n_trials)
    table.meta["MODE"] = tag
    table.meta["DECMIN"] = float(metadata.dec_fov_min)
    table.meta["DECMAX"] = float(metadata.dec_fov_max)
    table.meta["STARTMJD"] = float(metadata.startmjd)
    table.meta["STOPMJD"] = float(metadata.stopmjd)
    table.meta["NTRANSITS"] = float(metadata.ntransits)
    table.meta["NBINSRA"] = int(metadata.nbins_ra)
    table.meta["NBINSDEC"] = int(metadata.nbins_dec)
    table.meta["RASTEP"] = float(metadata.ra_width)
    table.meta["DECSTEP"] = float(metadata.dec_width)
    table.meta["NDOF"] = int(ndof_eff if ndof_eff is not None else len(low_fhit_bins) + 1)
    table.meta["NTERMS"] = len(low_fhit_bins) + 1
    table.meta["SRCHMAP"] = search_maps[0]
    table.meta["NSRCHMAP"] = len(search_maps)
    for i, name in enumerate(search_maps):
        table.meta[f"SRCHMAP{i}"] = name
    table.meta["NDECBND"] = n_bands
    table.meta["DBWIDTH"] = float(dec_band_width)
    table.meta["DBMARGIN"] = float(dec_edge_margin)
    for i, edge in enumerate(band_edges):
        table.meta[f"DBEDG{i}"] = float(edge)
    if do_search:
        for name in search_maps:
            for base, values in finder[name].items():
                column = finder_column(base, name, search_maps)
                table[column] = values
                if base.startswith("det_max_sigma"):
                    table[column].unit = "sigma"
        table.meta["SRCTHR"] = float(SEARCH_THRESHOLD_SIGMA)
        table.meta["NSRCRAD"] = n_rad
        table.meta["NFTHR"] = n_fthr
        for k, thr in enumerate(FINDER_COUNT_THRESHOLDS):
            table.meta[f"FTHR{k}"] = float(thr)
        for j, radius in enumerate(radii):
            table.meta[f"SRCRAD{j}"] = int(radius)
    return table
