"""Monte Carlo trial generator for FAR / FDR studies of the blind search.

The aru-like null hypothesis is `short_term_data ~ Poisson(exp_counts)` with
`exp_counts = lt_data * st_bkg / lt_bkg`. This module Poisson-resamples the
already-smoothed expected counts so each trial flows through the existing
TS / significance pipeline (and the blind search) without redoing the
expensive C++ smoothing step.
"""

import collections

import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from tqdm import tqdm

from ..logging import get_logger
from ..processing import get_exp_counts_map
from ..typing import MaptreeContainer, ndarrf64
from .blind_search import blind_search_on_array
from .ts_and_sig_maps import get_loglike_map, get_significance_map, get_ts_map

logger = get_logger(__name__)


def build_exp_counts_maptree(
    short_term_maptree: MaptreeContainer,
    long_term_maptree: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
) -> tuple[collections.OrderedDict[str, ndarrf64], list[str]]:
    """Mirror the per-bin expected-counts construction in `scripts/aru_sigmaps.py`.

    :return: (exp_counts_maptree, bin_id_list). The map has low_bins keyed
        1:1 to per-bin expected counts, plus one combined entry keyed by
        ``high_bins[0]`` whose value is the pixelwise sum of expected counts
        over all high-fHit bins. ``bin_id_list`` is `low_bins + [high_bins[0]]`
        in the order used by `get_ts_map`.
    """
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64] = (
        collections.OrderedDict()
    )

    for bin_id in low_bins:
        exp_counts_maptree[bin_id] = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )

    template = short_term_maptree[high_bins[0]]["data"]
    combined_high = np.zeros_like(template, dtype=float)
    valid = np.zeros_like(combined_high, dtype=bool)
    for bin_id in high_bins:
        exp = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        in_fov = exp != hp.UNSEEN
        combined_high[in_fov] += exp[in_fov]
        valid |= in_fov
    combined_high[~valid] = hp.UNSEEN
    exp_counts_maptree[high_bins[0]] = combined_high

    bin_id_list = list(low_bins) + [high_bins[0]]
    return exp_counts_maptree, bin_id_list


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


def inject_source(
    data_maptree: collections.OrderedDict[str, ndarrf64],
    ra_deg: float,
    dec_deg: float,
    counts_per_pixel: float,
    psf_radius_deg: float,
    nside: int,
    bin_weights: dict[str, float] | None = None,
) -> None:
    """In-place: add a point-source-like excess to each bin's smoothed data.

    For every in-FOV pixel within a disc of ``psf_radius_deg`` around
    (ra,dec), adds ``counts_per_pixel * bin_weights[bin_id]`` to the smoothed
    data. The flat-disc model matches the top-hat smoothing kernel: a
    delta-function source at (ra,dec) raises the smoothed map by a constant
    inside its PSF disc.

    :param bin_weights: per-bin multiplicative weight; default is 1.0 for
        every bin present in ``data_maptree``.
    """
    vec = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    disc = hp.query_disc(nside, vec, np.deg2rad(psf_radius_deg), inclusive=True)
    for bin_id, data in data_maptree.items():
        w = 1.0 if bin_weights is None else bin_weights.get(bin_id, 0.0)
        if w == 0.0:
            continue
        in_fov = data[disc] != hp.UNSEEN
        if in_fov.any():
            data[disc[in_fov]] += counts_per_pixel * w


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


def run_far_trials(
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64],
    bin_id_list: list[str],
    n_trials: int,
    thresholds: list[float],
    min_separation_deg: float,
    seed: int,
    header_meta: dict | None = None,
    ndof_eff: int | None = None,
) -> tuple[Table, Table]:
    """Drive `n_trials` background-only realizations.

    For each trial: sample null data, build TS + sig, run blind_search at the
    *lowest* threshold (other thresholds are derived by post-filtering).

    :return: (candidates_table, per_trial_table)
        - candidates_table: every candidate above ``min(thresholds)`` across
          all trials, with a ``trial_id`` column added.
        - per_trial_table: one row per trial; columns ``trial_id``,
          ``max_sigma``, ``n_above_<t>sigma`` for each threshold ``t``.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if not thresholds:
        raise ValueError("thresholds must be non-empty")

    rng = np.random.default_rng(seed)
    min_thresh = float(min(thresholds))

    all_cands: list[Table] = []
    max_sigmas = np.zeros(n_trials, dtype=np.float64)
    n_above: dict[float, np.ndarray] = {
        float(t): np.zeros(n_trials, dtype=np.int64) for t in thresholds
    }

    for trial in tqdm(range(n_trials), desc="FAR trials"):
        data_maptree = sample_null_data(exp_counts_maptree, rng)
        _, sig_map = ts_and_sig_from_data(
            data_maptree, exp_counts_maptree, bin_id_list, ndof_eff
        )
        cand = blind_search_on_array(
            sig_map,
            threshold=min_thresh,
            min_separation_deg=min_separation_deg,
            header_meta=header_meta,
            name_prefix=f"NULL_{trial:05d}",
            quiet=True,
        )
        if len(cand) > 0:
            cand["trial_id"] = np.full(len(cand), trial, dtype=np.int64)
            all_cands.append(cand)

        valid = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
        max_sigmas[trial] = float(valid.max()) if valid.size else 0.0

        if len(cand) > 0:
            sigs = np.asarray(cand["significance"])
            for t in thresholds:
                n_above[float(t)][trial] = int(np.sum(sigs >= t))

    candidates_table = vstack(all_cands) if all_cands else Table()

    per_trial_cols: dict[str, np.ndarray] = {
        "trial_id": np.arange(n_trials, dtype=np.int64),
        "max_sigma": max_sigmas,
    }
    for t in thresholds:
        per_trial_cols[f"n_above_{t:g}sigma"] = n_above[float(t)]
    per_trial_table = Table(data=per_trial_cols)
    per_trial_table["max_sigma"].unit = "sigma"

    per_trial_table.meta["NTRIALS"] = int(n_trials)
    per_trial_table.meta["SEED"] = int(seed)
    per_trial_table.meta["MINSEPDEG"] = float(min_separation_deg)
    per_trial_table.meta["THRESHLO"] = float(min_thresh)
    if header_meta:
        for k, v in header_meta.items():
            per_trial_table.meta.setdefault(k, v)

    return candidates_table, per_trial_table


def _uniform_in_fov(
    rng: np.random.Generator, dec_min_deg: float, dec_max_deg: float
) -> tuple[float, float]:
    """Sample (ra, dec) uniformly on the sphere within the declination band."""
    ra = float(rng.uniform(0.0, 360.0))
    sin_dec_min = np.sin(np.deg2rad(dec_min_deg))
    sin_dec_max = np.sin(np.deg2rad(dec_max_deg))
    dec = float(np.rad2deg(np.arcsin(rng.uniform(sin_dec_min, sin_dec_max))))
    return ra, dec


def run_injection_trials(
    exp_counts_maptree: collections.OrderedDict[str, ndarrf64],
    bin_id_list: list[str],
    n_trials: int,
    flux_grid: list[float],
    psf_radius_deg: float,
    match_radius_deg: float,
    dec_min_deg: float,
    dec_max_deg: float,
    detection_threshold: float,
    min_separation_deg: float,
    seed: int,
    bin_weights: dict[str, float] | None = None,
    ndof_eff: int | None = None,
    header_meta: dict | None = None,
) -> Table:
    """Inject one source per (trial, flux) at a uniformly random in-FOV
    position; rerun TS + significance + blind_search; tag detections.

    Each trial reuses one null realization across the flux grid (paired
    comparisons) so the efficiency curve has reduced trial-to-trial variance.

    :return: one row per (trial_id, flux) with columns trial_id, flux,
        ra_inj, dec_inj, detected, recovered_sigma, sep_deg,
        n_false_alarms. Meta carries NTRIALS, SEED, PSFRAD, MATCHRAD,
        DETTHRESH, and any header_meta keys.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if not flux_grid:
        raise ValueError("flux_grid must be non-empty")

    rng = np.random.default_rng(seed)
    nside = hp.npix2nside(next(iter(exp_counts_maptree.values())).size)

    n_fluxes = len(flux_grid)
    n_rows = n_trials * n_fluxes
    trial_ids = np.zeros(n_rows, dtype=np.int64)
    fluxes = np.zeros(n_rows, dtype=np.float64)
    ra_injs = np.zeros(n_rows, dtype=np.float64)
    dec_injs = np.zeros(n_rows, dtype=np.float64)
    detected = np.zeros(n_rows, dtype=bool)
    recovered_sigma = np.full(n_rows, np.nan, dtype=np.float64)
    sep_deg = np.full(n_rows, np.nan, dtype=np.float64)
    n_false_alarms = np.zeros(n_rows, dtype=np.int64)

    row = 0
    for trial in tqdm(range(n_trials), desc="Injection trials"):
        data0 = sample_null_data(exp_counts_maptree, rng)
        ra_inj, dec_inj = _uniform_in_fov(rng, dec_min_deg, dec_max_deg)
        inj_coord = SkyCoord(ra=ra_inj, dec=dec_inj, unit="deg")

        for flux in flux_grid:
            data = collections.OrderedDict((k, v.copy()) for k, v in data0.items())
            inject_source(
                data,
                ra_deg=ra_inj,
                dec_deg=dec_inj,
                counts_per_pixel=float(flux),
                psf_radius_deg=psf_radius_deg,
                nside=nside,
                bin_weights=bin_weights,
            )
            _, sig_map = ts_and_sig_from_data(
                data, exp_counts_maptree, bin_id_list, ndof_eff
            )
            cand = blind_search_on_array(
                sig_map,
                threshold=detection_threshold,
                min_separation_deg=min_separation_deg,
                header_meta=header_meta,
                name_prefix=f"INJ_{trial:05d}_{flux:.3g}",
                quiet=True,
            )

            trial_ids[row] = trial
            fluxes[row] = float(flux)
            ra_injs[row] = ra_inj
            dec_injs[row] = dec_inj

            if len(cand) > 0:
                cand_coords = SkyCoord(
                    ra=np.asarray(cand["ra"]), dec=np.asarray(cand["dec"]), unit="deg"
                )
                seps = inj_coord.separation(cand_coords).deg
                matched = seps <= match_radius_deg
                if matched.any():
                    best = int(np.argmin(seps))
                    detected[row] = True
                    recovered_sigma[row] = float(cand["significance"][best])
                    sep_deg[row] = float(seps[best])
                n_false_alarms[row] = int(np.sum(~matched))

            row += 1

    table = Table(
        data={
            "trial_id": trial_ids,
            "flux": fluxes,
            "ra_inj": ra_injs,
            "dec_inj": dec_injs,
            "detected": detected,
            "recovered_sigma": recovered_sigma,
            "sep_deg": sep_deg,
            "n_false_alarms": n_false_alarms,
        }
    )
    table["ra_inj"].unit = "deg"
    table["dec_inj"].unit = "deg"
    table["recovered_sigma"].unit = "sigma"
    table["sep_deg"].unit = "deg"

    table.meta["NTRIALS"] = int(n_trials)
    table.meta["SEED"] = int(seed)
    table.meta["PSFRAD"] = float(psf_radius_deg)
    table.meta["MATCHRAD"] = float(match_radius_deg)
    table.meta["DETTHRESH"] = float(detection_threshold)
    table.meta["MINSEPDEG"] = float(min_separation_deg)
    table.meta["DECMIN"] = float(dec_min_deg)
    table.meta["DECMAX"] = float(dec_max_deg)
    if header_meta:
        for k, v in header_meta.items():
            table.meta.setdefault(k, v)

    return table
