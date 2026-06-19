"""Monte Carlo trial generator for ARU background studies.

The aru-like null hypothesis is `short_term_data ~ Poisson(exp_counts)` with
`exp_counts = lt_original_data * (st_bkg_smooth / lt_bkg_smooth)`. For each
trial this module:
  1. Poisson-resamples the *unsmoothed* expected counts;
  2. smooths the fluctuated map;
  3. runs the TS / significance pipeline on the smoothed result.
"""

import collections

import healpy as hp
import numpy as np
from astropy.table import Table
from tqdm import tqdm

from ..logging import get_logger
from ..processing import get_exp_counts_map
from ..smoothing import smooth_map
from ..typing import MaptreeContainer, ndarrf64
from .ts_and_sig_maps import get_loglike_map, get_significance_map, get_ts_map

logger = get_logger(__name__)


def build_exp_counts_maptree(
    short_term_maptree_smoothed: MaptreeContainer,
    long_term_maptree_smoothed: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
    *,
    long_term_maptree: MaptreeContainer | None = None,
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
        ltdata = (
            long_term_maptree[bin_id]["data"]
            if long_term_maptree is not None
            else long_term_maptree_smoothed[bin_id]["data"]
        )
        exp_counts_maptree[bin_id] = get_exp_counts_map(
            ltdata=ltdata,
            ltbkg=long_term_maptree_smoothed[bin_id]["bkg"],
            stbkg=short_term_maptree_smoothed[bin_id]["bkg"],
        )

    template = short_term_maptree_smoothed[high_bins[0]]["data"]
    combined_high = np.zeros_like(template, dtype=float)
    valid = template != hp.UNSEEN
    for bin_id in high_bins:
        ltdata = (
            long_term_maptree[bin_id]["data"]
            if long_term_maptree is not None
            else long_term_maptree_smoothed[bin_id]["data"]
        )
        exp = get_exp_counts_map(
            ltdata=ltdata,
            ltbkg=long_term_maptree_smoothed[bin_id]["bkg"],
            stbkg=short_term_maptree_smoothed[bin_id]["bkg"],
        )
        in_fov = exp != hp.UNSEEN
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


def sample_null_data(
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64], rng: np.random.Generator
) -> collections.OrderedDict[str, ndarrf64]:
    """Draw a per-bin smoothed data map under the null hypothesis.

    For each bin: ``data = Poisson(exp_counts)`` in the FOV, `UNSEEN` outside.
    Tiny numerical negatives in `exp` (possible from the division
    `lt_data * st_bkg / lt_bkg`) are clipped to zero before sampling.
    """
    data_maptree: collections.OrderedDict[str, ndarrf64] = collections.OrderedDict()
    for bin_id, exp in exp_counts_maptree.items():
        sampled = np.full_like(exp, fill_value=hp.UNSEEN)
        in_fov = exp != hp.UNSEEN
        lam = np.clip(exp[in_fov], 0.0, None)
        sampled[in_fov] = rng.poisson(lam).astype(np.float64)
        data_maptree[bin_id] = sampled
    return data_maptree


def ts_and_sig_from_data(
    data_maptree: collections.OrderedDict[str, ndarrf64],
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64],
    bin_id_list: list[str],
    ndof_eff: int | None = None,
) -> tuple[ndarrf64, ndarrf64]:
    """Run `get_loglike_map` + `get_ts_map` + `get_significance_map` for one trial."""
    null_maptree: dict[str, ndarrf64] = collections.OrderedDict()
    alt_maptree: dict[str, ndarrf64] = collections.OrderedDict()
    for bin_id in bin_id_list:
        null_maptree[bin_id], alt_maptree[bin_id] = get_loglike_map(
            exp_counts_maptree[bin_id], data_maptree[bin_id]
        )
    ts_map = get_ts_map(null_maptree, alt_maptree, bin_id_list)
    dof = ndof_eff if ndof_eff is not None else len(bin_id_list)
    sig_map = get_significance_map(ts_map, ndof_eff=dof)
    return ts_map, sig_map


def run_aru_trials(
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64],
    bin_id_list: list[str],
    n_trials: int,
    psf_radii_rad: dict[str, float] | dict[str, ndarrf64],
    dec_min_deg: float,
    dec_max_deg: float,
    seed: int,
    ndof_eff: int | None = None,
    header_meta: dict | None = None,
) -> Table:
    """Run ``n_trials`` of the ARU pipeline on Poisson-fluctuated maps.

    Per trial:

    1. Draw a Poisson realization of the *unsmoothed* expected counts.
    2. Smooth the realization with the per-bin PSF radii.
    3. Compute the TS map and significance map against the smoothed
       expected counts.

    :param exp_counts_maptree: unsmoothed expected-counts maps, one per bin.
    :param bin_id_list: ordered list of bin IDs passed to ``get_ts_map``.
    :param n_trials: number of Monte Carlo trials.
    :param psf_radii_rad: per-bin PSF containment radius [radians].
    :param dec_min_deg: southern FOV boundary [degrees].
    :param dec_max_deg: northern FOV boundary [degrees].
    :param seed: RNG seed.
    :param ndof_eff: effective degrees of freedom for the significance map;
        defaults to ``len(bin_id_list)``.
    :param header_meta: extra key-value pairs written to the output table meta.
    :return: one row per trial with columns ``trial_id`` and ``max_sigma``.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")

    rng = np.random.default_rng(seed)

    # Smooth expected counts once — fixed TS reference for all trials.
    exp_counts_smooth = smooth_maptree(
        exp_counts_maptree, psf_radii_rad, dec_min_deg, dec_max_deg
    )

    max_sigmas = np.zeros(n_trials, dtype=np.float64)

    for trial in tqdm(range(n_trials), desc="ARU trials"):
        null_raw = sample_null_data(exp_counts_maptree, rng)
        data_smooth = smooth_maptree(null_raw, psf_radii_rad, dec_min_deg, dec_max_deg)
        _, sig_map = ts_and_sig_from_data(
            data_smooth, exp_counts_smooth, bin_id_list, ndof_eff
        )
        valid = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
        max_sigmas[trial] = float(valid.max()) if valid.size else 0.0

    table = Table(
        data={"trial_id": np.arange(n_trials, dtype=np.int64), "max_sigma": max_sigmas}
    )
    table["max_sigma"].unit = "sigma"
    table.meta["NTRIALS"] = int(n_trials)
    table.meta["SEED"] = int(seed)
    table.meta["DECMIN"] = float(dec_min_deg)
    table.meta["DECMAX"] = float(dec_max_deg)
    if header_meta:
        for k, v in header_meta.items():
            table.meta.setdefault(k, v)

    return table
