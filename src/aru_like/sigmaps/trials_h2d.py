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
from pathlib import Path

import numpy as np
from astropy.table import Table
from tqdm import tqdm

from aru_like.typing.types_catalog import LHAASOPSFContainer

from ..logging import get_logger
from ..typing import ExpCountsMaptreeContainer, MaptreeContainer, ndarrf64
from .ts_and_sig_maps import get_significance_lhaaso
from ..smoothing.top_hat_smoothing import erosion_h2d, smooth_h2d
from ..typing import LHAASOMetadataContainer, ndarrbool
from .ts_and_sig_maps import compute_null_alt_lhaaso, save_th2d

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
    fov_mask: ndarrbool,
    psf_radii: dict[str, float],
    pix_size: float,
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


def get_exp_counts_h2d(
    ltdata: ndarrf64,
    ltbkg: ndarrf64,
    stbkg: ndarrf64,
    mask: ndarrbool,
) -> ndarrf64:
    """Expected short-term counts for one bin of a 2-D histogram.

    2-D equivalent of :func:`~aru_like.processing.get_exp_counts_map`:
    ``exp = ltdata * stbkg / ltbkg``.

    :param ltdata: long-term observed counts, shape ``(n_ra, n_dec)``.
    :param ltbkg: long-term background counts, same shape.
    :param stbkg: short-term background counts, same shape.
    :param mask: valid-pixel mask, ``True`` = inside the FOV.
    :return: float64 expected-counts map..
    """
    ld = np.ma.masked_array(ltdata,mask=~mask)
    lb = np.ma.masked_array(ltbkg,mask=~mask)
    sb = np.ma.masked_array(stbkg,mask=~mask)
    scale = np.ma.zeros_like(ld,dtype=float)
    np.divide(sb,lb,out=scale,where=mask)
    exp = np.ma.zeros_like(ld,dtype=float)
    exp[mask] = ld[mask] * scale[mask]

    return exp.data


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
    null_map, alt_map = compute_null_alt_lhaaso(
        exp_obs_maptree, low_fhit_bins, high_fhit_bins, mask=analysis_mask
    )

    ts_vals = -2.0 * (np.ma.getdata(null_map) - np.ma.getdata(alt_map))
    # alt is the MLE, so TS >= 0; clip float round-off.
    # ts_vals = np.where(analysis_mask, np.clip(ts_vals, 0.0, None), np.nan)
    ts_map = np.ma.masked_array(ts_vals, mask=~analysis_mask)

    dof = ndof_eff if ndof_eff is not None else len(low_fhit_bins) + 1
    sig_map = get_significance_lhaaso(
        ts_vals, mask=analysis_mask, ndof_eff=dof
    )

    return ts_map, sig_map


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
        raise ValueError(
            f"Empty declination range after erosion: [{lo}, {hi}] deg"
        )

    n_full = int(np.floor((hi - lo) / band_width + 1e-9))
    edges = lo + band_width * np.arange(n_full + 1, dtype=np.float64)
    if hi - edges[-1] > 1e-9:
        logger.warning(
            f"Range [{lo}, {hi}] deg is not a multiple of {band_width} deg;"
            f" last band is [{edges[-1]}, {hi}] deg"
        )
        edges = np.append(edges, hi)
    return edges


def get_dec_band_columns(
    dec_centers: ndarrf64, band_edges: ndarrf64
) -> list[ndarrbool]:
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
        [table.meta[f"DBEDG{i}"] for i in range(n_bands + 1)],
        dtype=np.float64,
    )


def _max_significance_h2d(
    sig_map: np.ma.MaskedArray, empty_value: float = 0.0
) -> float:
    """Return the largest finite unmasked significance of a 2-D map.

    :param sig_map: masked 2-D significance map (or a slice of it).
    :param empty_value: value returned when no finite unmasked pixel exists.
    :return: maximum significance in sigma.
    """
    vals = np.ma.compressed(sig_map)
    # vals = vals[np.isfinite(vals)]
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

def _save_trial_maps_h2d(
    outdir: Path,
    trial: int,
    tag: str,
    ts_map: np.ma.MaskedArray,
    sig_map: np.ma.MaskedArray,
    metadata: LHAASOMetadataContainer,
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
        **common,
    )
    save_th2d(
        outdir / f"sigmap_h2d_trial_{trial}_{tag}.fits.gz",
        sig_map,
        hist_type="significance",
        bunit="sigma",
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
    seed: int | None = None,
    disable_progress: bool = False,
    outdir_trial_maps: Path | None = None,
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
    :param extra_mask: optional mask ANDed into the analysis mask.
    :param dec_band_width: width of the declination bands [deg].
    :param dec_edge_margin: margin removed at each FOV edge before building
        the bands [deg]; defaults to :data:`BKG_EROSION_DEG`.
    :param seed: seed for the random generator.
    :param disable_progress: suppress the tqdm progress bar.
    :param outdir_trial_maps: if given, write per-trial maps there.
    :return: table with columns ``trial_id``, ``max_sigma`` and
        ``max_sigma_dec`` (shape ``(n_trials, n_bands)``).  Band edges are
        stored in the meta as ``DBEDG0 .. DBEDG{n}``; use
        :func:`read_dec_band_edges` to recover them.
    :raises ValueError: if ``n_trials <= 0`` or the analysis mask is empty.
    :raises KeyError: if a requested bin is missing from a maptree.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")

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
        fov_mask,
        {b: psf_radii.dec_bin_containment_map[b] for b in needed},
        pix_size,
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

    # Smooth the null once: fixed TS reference for all trials.
    exp_maptree_smoothed = smooth_maptree_h2d(
        original_exp_maptree, psf_radii, pix_size, fov_mask
    )

    if source_injected_exp_maptree is None:
        alt_source, tag = original_exp_maptree, "bkg_only"
    else:
        alt_source, tag = source_injected_exp_maptree, "steady_flare"

    max_sigmas = np.zeros(n_trials, dtype=np.float64)
    max_sigmas_dec = np.full((n_trials, n_bands), np.nan, dtype=np.float64)
    for trial in tqdm(
        range(n_trials), desc="ARU trials (2-D)", disable=disable_progress
    ):
        sample = poisson_sample_h2d(alt_source, fov_mask, rng)
        sample_smoothed = smooth_maptree_h2d(
            sample, psf_radii, pix_size, fov_mask
        )
        del sample

        ts_map, sig_map = ts_and_sig_from_h2d(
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
                outdir_trial_maps, trial, tag, ts_map, sig_map, metadata
            )

        max_sigmas[trial] = _max_significance_h2d(sig_map)
        max_sigmas_dec[trial] = _max_significance_per_dec_band_h2d(
            sig_map, band_columns
        )

    table = Table(
        data={
            "trial_id": np.arange(n_trials, dtype=np.int64),
            "max_sigma": max_sigmas,
            "max_sigma_dec": max_sigmas_dec,
        }
    )
    table["max_sigma"].unit = "sigma"
    table["max_sigma_dec"].unit = "sigma"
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
    table.meta["NDOF"] = int(
        ndof_eff if ndof_eff is not None else len(low_fhit_bins) + 1
    )
    table.meta["NDECBND"] = n_bands
    table.meta["DBWIDTH"] = float(dec_band_width)
    table.meta["DBMARGIN"] = float(dec_edge_margin)
    for i, edge in enumerate(band_edges):
        table.meta[f"DBEDG{i}"] = float(edge)
    return table
