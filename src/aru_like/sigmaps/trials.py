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

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.figure import Figure
from scipy import stats
from tqdm import tqdm

from ..logging import get_logger
from ..processing import get_exp_counts_map
from ..smoothing import smooth_map
from ..typing import MaptreeContainer, ndarrf64
from .ts_and_sig_maps import get_loglike_map, get_significance_map, save_skymap

logger = get_logger(__name__)


def build_exp_counts_maptree(
    short_term_maptree_smoothed: MaptreeContainer,
    long_term_maptree_smoothed: MaptreeContainer,
    long_term_maptree: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
) -> tuple[collections.OrderedDict[str, ndarrf64], list[str]]:
    """Build per-bin unsmoothed expected-counts maps.

    The expected counts are ``lt_data * (st_bkg_smooth / lt_bkg_smooth)``.
    When *long_term_maptree* is supplied the *data* component comes from that
    original (unsmoothed) maptree; otherwise the smoothed long-term data are
    used.

    :param short_term_maptree_smoothed: smoothed short-term maptree.
    :param long_term_maptree_smoothed: smoothed long-term maptree; its ``bkg``
        maps are always used for the exposure ratio.
    :param low_bins: fhit bin ids treated individually.
    :param high_bins: fhit bin ids whose expected counts are summed into a
        single combined map keyed by ``high_bins[0]``.
    :param long_term_maptree: optional original (unsmoothed) long-term
        maptree.  When provided, its ``data`` maps replace the smoothed data
        for computing the expected counts.
    :return: ``(exp_counts_maptree, bin_id_list)`` where ``bin_id_list`` is
        ``low_bins + [high_bins[0]]``.
    """
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64] = (
        collections.OrderedDict()
    )

    for bin_id in low_bins:
        exp_counts_maptree[bin_id] = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree_smoothed[bin_id]["bkg"],
            stbkg=short_term_maptree_smoothed[bin_id]["bkg"],
        )

    template = short_term_maptree_smoothed[high_bins[0]]["data"]
    combined_high = np.zeros_like(template, dtype=float)
    valid = template != hp.UNSEEN
    for bin_id in high_bins:
        exp = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree_smoothed[bin_id]["bkg"],
            stbkg=short_term_maptree_smoothed[bin_id]["bkg"],
        )
        in_fov = (exp != hp.UNSEEN) & np.isfinite(exp)
        combined_high[in_fov] += exp[in_fov]
    combined_high[~valid] = hp.UNSEEN
    exp_counts_maptree[high_bins[0]] = combined_high

    bin_id_list = list(low_bins) + [high_bins[0]]
    return exp_counts_maptree, bin_id_list


def smooth_maptree(
    maptree: collections.OrderedDict[str, ndarrf64],
    psf_radii_rad: dict[str, float] | dict[str, ndarrf64],
    dec_min_deg: float,
    dec_max_deg: float,
) -> collections.OrderedDict[str, ndarrf64]:
    """Apply per-bin top-hat smoothing to a maptree of count maps.

    :param maptree: ordered dict of ``{bin_id: skymap}`` to smooth in place.
    :param psf_radii_rad: per-bin PSF containment radius in **radians**.
    :param dec_min_deg: southern FOV boundary [degrees].
    :param dec_max_deg: northern FOV boundary [degrees].
    :return: new ordered dict with each bin smoothed; out-of-FOV pixels are
        set to ``hp.UNSEEN`` by the underlying C++ kernel.
    """
    dec_min_rad = np.deg2rad(dec_min_deg)
    dec_max_rad = np.deg2rad(dec_max_deg)
    smoothed: collections.OrderedDict[str, ndarrf64] = collections.OrderedDict()
    for bin_id, skymap in maptree.items():
        smoothed[bin_id] = smooth_map(
            skymap, psf_radii_rad[bin_id], dec_min_rad, dec_max_rad
        )
    return smoothed


def poisson_sample_data(
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64],
) -> collections.OrderedDict[str, ndarrf64]:
    """Draw a Poisson realization of an expected-counts maptree.

    For each bin: ``data = Poisson(exp_counts)`` in the FOV, ``UNSEEN`` outside.
    Tiny numerical negatives in ``exp`` (possible from the ratio
    ``lt_data * st_bkg / lt_bkg``) are clipped to zero before sampling.

    :param exp_counts_maptree: unsmoothed expected-counts maps to fluctuate,
        one per bin.  May be the null hypothesis map (background-only mode) or
        the injection map (injection mode).
    :return: new maptree of integer Poisson counts; out-of-FOV pixels are
        ``hp.UNSEEN``.
    """
    data_maptree: collections.OrderedDict[str, ndarrf64] = collections.OrderedDict()
    for bin_id, exp in exp_counts_maptree.items():
        sampled = np.full_like(exp, fill_value=hp.UNSEEN)
        in_fov = exp != hp.UNSEEN
        lam = np.clip(exp[in_fov], 0.0, None)
        sampled[in_fov] = np.random.poisson(lam)
        data_maptree[bin_id] = sampled
    return data_maptree


def ts_and_sig_from_data(
    null_hypothesis_maptree: collections.OrderedDict[str, ndarrf64],
    alternative_hypothesis_maptree: collections.OrderedDict[str, ndarrf64],
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    ndof_eff: int | None = None,
    disable_progress: bool = False,
) -> tuple[ndarrf64, ndarrf64]:
    """Compute the TS map and significance map for one trial.

    Calls ``get_loglike_map`` per bin, sums the high-fhit bins into a single
    combined log-likelihood map, then derives the TS and significance maps.

    :param null_hypothesis_maptree: smoothed expected-counts maps (fixed null),
        one per bin.
    :param alternative_hypothesis_maptree: smoothed Poisson-fluctuated maps
        (per-trial alternative), one per bin.
    :param low_fhit_bins: bin IDs processed individually in the likelihood.
    :param high_fhit_bins: bin IDs whose log-likelihood maps are summed before
        the TS computation.
    :param ndof_eff: effective degrees of freedom for ``get_significance_map``;
        defaults to ``len(low_fhit_bins) + 1``.
    :param disable_progress: suppress tqdm progress bars when ``True``.
    :return: ``(ts_map, sig_map)`` as HEALPix sky maps.
    """

    eff_bin_list = low_fhit_bins + [high_fhit_bins[0]]
    in_fov = null_hypothesis_maptree[high_fhit_bins[0]] != hp.UNSEEN

    # NOTE: the boundaries of bin combination is bound to change depending on the
    # level of statistics
    low_fhit_null_log_like = np.zeros_like(
        null_hypothesis_maptree[low_fhit_bins[0]], dtype=float
    )

    low_fhit_alt_log_like = np.zeros_like(
        null_hypothesis_maptree[low_fhit_bins[0]], dtype=float
    )

    for bin_id in tqdm(
        low_fhit_bins,
        total=len(low_fhit_bins),
        desc="Computing log-likelihood maps (low)",
        disable=disable_progress,
    ):
        null_hyp, alt_hyp = get_loglike_map(
            null_hypothesis_maptree[bin_id], alternative_hypothesis_maptree[bin_id]
        )
        low_fhit_null_log_like[in_fov] += null_hyp[in_fov]
        low_fhit_alt_log_like[in_fov] += alt_hyp[in_fov]

    low_fhit_null_log_like[~in_fov] = hp.UNSEEN
    low_fhit_alt_log_like[~in_fov] = hp.UNSEEN

    combined_high_fhit_exp_map = np.zeros_like(
        null_hypothesis_maptree[high_fhit_bins[0]], dtype=float
    )
    combined_high_fhit_obs_map = np.zeros_like(
        null_hypothesis_maptree[high_fhit_bins[0]], dtype=float
    )

    for bin_id in tqdm(
        high_fhit_bins,
        total=len(high_fhit_bins),
        desc="Computing log-likelihood maps (high)",
        disable=disable_progress,
    ):
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Since each skymap has been shown to be completely
        # independent, it is possible to combine them with a simple summation.
        combined_high_fhit_exp_map[in_fov] += null_hypothesis_maptree[bin_id][in_fov]
        combined_high_fhit_obs_map[in_fov] += alternative_hypothesis_maptree[bin_id][
            in_fov
        ]

    # out-of-FOV pixels were never accumulated — restore the sentinel
    combined_high_fhit_exp_map[~in_fov] = hp.UNSEEN
    combined_high_fhit_obs_map[~in_fov] = hp.UNSEEN

    high_fhit_null_hyp, high_fhit_alt_hyp = get_loglike_map(
        combined_high_fhit_exp_map, combined_high_fhit_obs_map
    )

    ts_map = np.zeros_like(high_fhit_null_hyp)
    ts_map[in_fov] = -2 * (
        (low_fhit_null_log_like[in_fov] + high_fhit_null_hyp[in_fov])
        - (low_fhit_alt_log_like[in_fov] + high_fhit_alt_hyp[in_fov])
    )
    ts_map[~in_fov] = hp.UNSEEN
    dof = ndof_eff if ndof_eff is not None else len(eff_bin_list)
    sig_map = get_significance_map(ts_map, ndof_eff=dof)

    return ts_map, sig_map


def run_aru_trials(
    original_exp_maptree: collections.OrderedDict[str, ndarrf64],
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    n_trials: int,
    psf_radii_rad: dict[str, float] | dict[str, ndarrf64],
    dec_min_deg: float,
    dec_max_deg: float,
    ndof_eff: int | None = None,
    header_meta: dict | None = None,
    source_injected_exp_maptree: collections.OrderedDict[str, ndarrf64] | None = None,
    disable_progress: bool = False,
    outdir_trial_maps: Path | None = None,
) -> Table:
    """Run ``n_trials`` of the ARU pipeline on Poisson-fluctuated maps.

    The null hypothesis (``original_exp_maptree``) is smoothed once and held
    fixed for all trials.  The alternative hypothesis is constructed per trial:

    * **Background-only** (``source_injected_exp_maptree is None``): the
      unsmoothed null map is Poisson-fluctuated and smoothed each trial.
    * **Injection** (``source_injected_exp_maptree`` provided): the unsmoothed
      injection map is Poisson-fluctuated and smoothed each trial.

    :param original_exp_maptree: unsmoothed expected-counts maps (null
        hypothesis), one per bin.
    :param low_fhit_bins: fhit bin IDs treated individually in the likelihood.
    :param high_fhit_bins: fhit bin IDs combined into a single map for the
        likelihood.
    :param n_trials: number of Monte Carlo trials.
    :param psf_radii_rad: per-bin PSF containment radius [radians].
    :param dec_min_deg: southern FOV boundary [degrees].
    :param dec_max_deg: northern FOV boundary [degrees].
    :param ndof_eff: effective degrees of freedom for the significance map;
        defaults to ``len(low_fhit_bins) + 1``.
    :param header_meta: extra key-value pairs written to the output table meta.
    :param source_injected_exp_maptree: unsmoothed expected-counts maps with a
        signal injection.  When provided, activates injection mode.
    :param disable_progress: suppress tqdm progress bars when ``True``.
    :param outdir_trial_maps: directory in which to write per-trial TS and
        significance sky maps as gzip-compressed FITS files.  Files are named
        ``tsmap_skymap_{trial}_bkg_only.fits.gz`` /
        ``sigmap_skymap_{trial}_bkg_only.fits.gz`` in background-only mode and
        ``tsmap_skymap_{trial}_steady_flare.fits.gz`` /
        ``sigmap_skymap_{trial}_steady_flare.fits.gz`` in injection mode.
        Requires ``header_meta`` to also be set; silently skipped otherwise.
        ``None`` (default) disables map saving.
    :return: one row per trial with columns ``trial_id`` and ``max_sigma``.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")

    # Smooth expected counts once — fixed TS reference for all trials.
    null_hypothesis_smoothed = smooth_maptree(
        original_exp_maptree, psf_radii_rad, dec_min_deg, dec_max_deg
    )

    if source_injected_exp_maptree is not None:
        del original_exp_maptree

    max_sigmas = np.zeros(n_trials, dtype=np.float64)

    # background fluctuations only
    if source_injected_exp_maptree is None:
        for trial in tqdm(range(n_trials), desc="ARU trials"):
            null_fluctuated = poisson_sample_data(original_exp_maptree)
            # NOTE: fluctuated map acts as the alternative hypothesis for bkg
            # fluctuations only
            alternative_hypothesis_smoothed = smooth_maptree(
                null_fluctuated, psf_radii_rad, dec_min_deg, dec_max_deg
            )

            del null_fluctuated

            ts_map, sig_map = ts_and_sig_from_data(
                null_hypothesis_smoothed,
                alternative_hypothesis_smoothed,
                low_fhit_bins,
                high_fhit_bins,
                ndof_eff,
                disable_progress,
            )

            del alternative_hypothesis_smoothed

            if outdir_trial_maps is not None and header_meta is not None:
                save_skymap(
                    outdir_trial_maps / f"tsmap_skymap_trial_{trial}_bkg_only.fits.gz",
                    ts_map,
                    skymap_type="TS",
                    transits=header_meta["NTRANSITS"],
                    start_mjd=header_meta["STARTMJD"],
                    stop_mjd=header_meta["STOPMJD"],
                    overwrite=True,
                )
                save_skymap(
                    outdir_trial_maps / f"sigmap_skymap_trial_{trial}_bkg_only.fits.gz",
                    sig_map,
                    skymap_type="significance",
                    transits=header_meta["NTRANSITS"],
                    start_mjd=header_meta["STARTMJD"],
                    stop_mjd=header_meta["STOPMJD"],
                    overwrite=True,
                )

            valid = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
            max_sigmas[trial] = float(valid.max()) if valid.size else 0.0

    else:
        for trial in tqdm(range(n_trials), desc="ARU trials"):
            fluctuated_with_injections = poisson_sample_data(
                source_injected_exp_maptree
            )
            alternative_hypothesis_smoothed = smooth_maptree(
                fluctuated_with_injections, psf_radii_rad, dec_min_deg, dec_max_deg
            )

            del fluctuated_with_injections

            ts_map, sig_map = ts_and_sig_from_data(
                null_hypothesis_smoothed,
                alternative_hypothesis_smoothed,
                low_fhit_bins,
                high_fhit_bins,
                ndof_eff,
                disable_progress,
            )

            del alternative_hypothesis_smoothed

            valid = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
            max_sigmas[trial] = float(valid.max()) if valid.size else 0.0

            if outdir_trial_maps is not None and header_meta is not None:
                save_skymap(
                    outdir_trial_maps
                    / f"tsmap_skymap_trial_{trial}_steady_flare.fits.gz",
                    ts_map,
                    skymap_type="TS",
                    transits=header_meta["NTRANSITS"],
                    start_mjd=header_meta["STARTMJD"],
                    stop_mjd=header_meta["STOPMJD"],
                    overwrite=True,
                )
                save_skymap(
                    outdir_trial_maps
                    / f"sigmap_skymap_trial_{trial}_steady_flare.fits.gz",
                    sig_map,
                    skymap_type="significance",
                    transits=header_meta["NTRANSITS"],
                    start_mjd=header_meta["STARTMJD"],
                    stop_mjd=header_meta["STOPMJD"],
                    overwrite=True,
                )
    table = Table(
        data={"trial_id": np.arange(n_trials, dtype=np.int64), "max_sigma": max_sigmas}
    )
    table["max_sigma"].unit = "sigma"
    table.meta["NTRIALS"] = int(n_trials)
    table.meta["DECMIN"] = float(dec_min_deg)
    table.meta["DECMAX"] = float(dec_max_deg)
    if header_meta:
        for k, v in header_meta.items():
            table.meta.setdefault(k, v)

    return table


def display_trial_distribution(max_sig_arr: ndarrf64) -> Figure:

    fig, ax = plt.subplots(figsize=(7, 5))
    hist, edges = np.histogram(max_sig_arr, density=True)

    # survival probability
    ecdf = stats.ecdf(max_sig_arr)
    sf = ecdf.sf

    sf.plot(color="black", label="Empirical SF")
    ax.stairs(hist, edges, fill=True, color="#56B4E9", label="Bkg Fluctuations")
    ax.stairs(hist, edges, color="#009E73", linewidth=2.0, linestyle="-")
    ax.set_title(f"Trials number: {max_sig_arr.size}")

    ax.set_xlabel(r"Max. $\sigma_{\rm ARU}$")
    ax.legend()

    return fig
