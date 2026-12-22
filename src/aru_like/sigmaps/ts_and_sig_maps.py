from pathlib import Path

import healpy as hp
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc, gammaln, xlogy
from scipy.stats import binom, chi2, norm

from aru_like.processing.skymap_processing import get_exp_counts_h2d, get_exp_counts_map

from ..color_palette import gamma_color_map
from ..logging import get_logger
from ..typing import MaptreeContainer, ndarrbool, ndarrf64

logger = get_logger(__name__)


def get_loglike_map(
    expected_obs_map: ndarrf64, short_term_map: ndarrf64
) -> tuple[ndarrf64, ...]:
    """Compute the per-pixel Poisson log-likelihood under two hypotheses.

    The two hypotheses are:

    * **Null**: the short-term counts are drawn from a Poisson distribution
      whose mean equals the expected counts, that is, constant steady
      emission.
    * **Alternative**: the most favorable Poisson mean equals the observed
      counts themselves, which is the maximum-likelihood estimator. This
      absorbs any potential flaring excess.

    Pixels that are masked with ``hp.UNSEEN`` in either input map are set to
    ``hp.UNSEEN`` in both output arrays.

    :param expected_obs_map: expected counts per pixel from the background
        model
    :type expected_obs_map: numpy.ndarray
    :param short_term_map: observed counts per pixel in the short-term sky
        map
    :type short_term_map: numpy.ndarray
    :returns: a ``(null_loglike, alt_loglike)`` tuple of per-pixel
        log-likelihood arrays under the null and alternative hypotheses,
        respectively
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """

    mask = (expected_obs_map == hp.UNSEEN) | (short_term_map == hp.UNSEEN)

    null_hypothesis = np.full_like(short_term_map, fill_value=hp.UNSEEN)
    alternative_hypothesis = np.full_like(null_hypothesis, fill_value=hp.UNSEEN)

    k = short_term_map[~mask]
    mu = expected_obs_map[~mask]
    log_fact_k = gammaln(k + 1.0)

    # xlogy(k, mu) returns 0 when k == 0, even if mu == 0, matching the
    # k*log(mu) -> 0 limit and avoiding the 0 * -inf = nan case pmf-then-log hits.
    null_hypothesis[~mask] = xlogy(k, mu) - mu - log_fact_k
    alternative_hypothesis[~mask] = xlogy(k, k) - k - log_fact_k

    return null_hypothesis, alternative_hypothesis


def get_loglike_lhaaso(
    expected_obs_map: ndarrf64, short_term_map: ndarrf64, mask: ndarrbool
) -> tuple[ndarrf64, ...]:
    """Compute the per-pixel Poisson log-likelihood under the null and alternative
    hypotheses.

    * **Null hypothesis**: the short-term counts are drawn from a Poisson distribution
      whose mean equals the expected counts (constant, steady emission).
    * **Alternative hypothesis**: the most favourable Poisson mean equals the observed
      counts themselves (i.e. the maximum-likelihood estimator), which absorbs any
      potential flaring excess.

    :param expected_obs_map: expected counts per pixel from the background model
    :param short_term_map: observed counts per pixel in the short-term sky map
    :return: ``(null_loglike, alt_loglike)`` — per-pixel log-likelihood arrays under
        the null and alternative hypotheses, respectively
    """
    null, alt = get_loglike_map(
        _to_unseen(expected_obs_map, mask), _to_unseen(short_term_map, mask)
    )
    return _to_masked(null, mask), _to_masked(alt, mask)


def _to_unseen(h2d: ndarrf64, mask: ndarrbool) -> ndarrf64:
    """2-D map -> plain array with ``hp.UNSEEN`` outside *mask*, for the HEALPix helpers."""
    return np.where(mask, np.ma.getdata(h2d), hp.UNSEEN)


def _to_masked(h2d: ndarrf64, mask: ndarrbool) -> np.ma.MaskedArray:
    """Plain array -> masked array, ``0.0`` and masked outside *mask*."""
    return np.ma.masked_array(np.where(mask, h2d, 0.0), mask=~mask)


def compute_null_alt_maps(
    obs_and_exp_bin_maps: dict[str, tuple[ndarrf64, ndarrf64]],
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
) -> tuple[ndarrf64, ndarrf64]:
    """Sum per-bin log-likelihoods into total null and alternative maps.

    This is the shared reduction behind :func:`get_ts_map` and
    ``ts_and_sig_from_data``. Low-fhit bins are summed individually.
    High-fhit bins are summed into one combined ``(exp, obs)`` pair before
    its log-likelihood is computed and added in. Callers differ only in how
    the per-bin ``(exp, obs)`` pairs are produced.

    :param obs_and_exp_bin_maps: per-bin
        ``(expected_counts_map, observed_map)`` pairs, keyed by bin id. Must
        contain an entry for every id in ``low_fhit_bins`` and
        ``high_fhit_bins``.
    :type obs_and_exp_bin_maps: dict[str, tuple[numpy.ndarray, numpy.ndarray]]
    :param low_fhit_bins: bin ids processed individually
    :type low_fhit_bins: list[str]
    :param high_fhit_bins: bin ids combined into a single ``(exp, obs)``
        pair before their log-likelihood is computed
    :type high_fhit_bins: list[str]
    :returns: a ``(null_loglike_tot, alt_loglike_tot)`` tuple of summed
        log-likelihood maps, over in-FOV pixels only. Out-of-FOV pixels are
        left at ``0.0``; the caller applies its own ``hp.UNSEEN`` mask.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    valid = obs_and_exp_bin_maps[low_fhit_bins[0]][1] != hp.UNSEEN
    null_tot = np.zeros_like(obs_and_exp_bin_maps[low_fhit_bins[0]][1], dtype=float)
    alt_tot = np.zeros_like(null_tot)
    for bin_id in low_fhit_bins:
        exp_map, obs_map = obs_and_exp_bin_maps[bin_id]
        null, alt = get_loglike_map(exp_map, obs_map)
        null_tot[valid] += null[valid]
        alt_tot[valid] += alt[valid]

    combined_exp = np.zeros_like(null_tot)
    combined_obs = np.zeros_like(null_tot)
    for bin_id in high_fhit_bins:
        exp_map, obs_map = obs_and_exp_bin_maps[bin_id]
        combined_obs[valid] += obs_map[valid]
        combined_exp[valid] += exp_map[valid]
    high_null, high_alt = get_loglike_map(combined_exp, combined_obs)

    null_tot[valid] += high_null[valid]
    alt_tot[valid] += high_alt[valid]

    return null_tot, alt_tot


def _split_term_lhaaso(
    exp_map: ndarrf64, obs_map: ndarrf64, mask: ndarrbool
) -> tuple[ndarrf64, ...]:
    """Log-likelihoods of one term and its TS split by the sign of the excess.

    The term TS is ``TS_t = -2 (ln L_null - ln L_alt)``, the Poisson
    deviance of the term. It goes to the excess part where ``obs > exp``
    and to the deficit part where ``obs < exp``; where ``obs == exp`` the
    TS is ``0``. Pixels with an undefined TS (``NaN``) are ``NaN`` in both
    parts.

    :param exp_map: expected counts of the term, ``hp.UNSEEN`` outside
        *mask*.
    :param obs_map: observed counts of the term, ``hp.UNSEEN`` outside
        *mask*.
    :param mask: valid-pixel mask, ``True`` = pixel used.
    :return: ``(null, alt, ts_excess, ts_deficit)`` for the pixels in
        *mask* only (1-D arrays, in the order of ``exp_map[mask]``).
    """
    null, alt = get_loglike_map(exp_map, obs_map)
    null, alt = null[mask], alt[mask]
    exp_vals, obs_vals = exp_map[mask], obs_map[mask]

    ts_term = -2 * (null - alt)
    ts_excess = np.where(obs_vals > exp_vals, ts_term, 0.0)
    ts_deficit = np.where(obs_vals < exp_vals, ts_term, 0.0)
    undefined = np.isnan(ts_term)
    ts_excess[undefined] = np.nan
    ts_deficit[undefined] = np.nan

    return null, alt, ts_excess, ts_deficit


def compute_null_alt_lhaaso(
    obs_and_exp_bin_maps: dict[str, tuple[ndarrf64, ndarrf64]],
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
    mask: ndarrbool,
) -> tuple[np.ma.MaskedArray, ...]:
    """Sum per-bin log-likelihoods into total null/alternative maps and split
    the TS into its excess and deficit parts.

    The terms are the same as in :func:`compute_null_alt_maps`: low-fhit
    bins are used individually, high-fhit bins are summed into one combined
    ``(exp, obs)`` pair before its log-likelihood is computed. For every
    term ``t``, its TS ``TS_t = -2 (ln L_null,t - ln L_alt,t)`` is also
    added to

    * ``ts_excess`` where ``obs_t > exp_t``, and
    * ``ts_deficit`` where ``obs_t < exp_t``,

    so that ``ts_excess + ts_deficit = -2 (null_tot - alt_tot)``, the ARU
    TS. ``ts_excess`` is the likelihood ratio with the normalisation of
    every term constrained to ``a_t >= 1`` (``ts_deficit``: ``a_t <= 1``):
    the sign of the change is kept and no spectral shape is assumed.

    :param obs_and_exp_bin_maps: per-bin ``(expected_counts_map, observed_map)``
        pairs, keyed by bin id. Must contain an entry for every id in
        *low_fhit_bins* and *high_fhit_bins*.
    :param low_fhit_bins: bin ids processed individually.
    :param high_fhit_bins: bin ids combined into a single ``(exp, obs)`` pair
        before their log-likelihood is computed.
    :param mask: valid-pixel mask, ``True`` = pixel used (e.g. the eroded
        mask from the bkg smoothing).
    :return: ``(null_loglike_tot, alt_loglike_tot, ts_excess, ts_deficit)``
        masked maps (masked and ``0.0`` outside *mask*).
    """
    pairs = {
        bin_id: (_to_unseen(exp_map, mask), _to_unseen(obs_map, mask))
        for bin_id, (exp_map, obs_map) in obs_and_exp_bin_maps.items()
    }
    null_tot = np.zeros(np.shape(mask), dtype=float)
    alt_tot = np.zeros_like(null_tot)
    ts_excess = np.zeros_like(null_tot)
    ts_deficit = np.zeros_like(null_tot)

    def _accumulate(exp_map: ndarrf64, obs_map: ndarrf64) -> None:
        """Add one term to the four running maps."""
        null, alt, excess, deficit = _split_term_lhaaso(exp_map, obs_map, mask)
        null_tot[mask] += null
        alt_tot[mask] += alt
        ts_excess[mask] += excess
        ts_deficit[mask] += deficit

    for bin_id in low_fhit_bins:
        _accumulate(*pairs[bin_id])

    # NOTE: as in compute_null_alt_maps, the high fHit bins (low statistics)
    # are combined into one term before the log-likelihood is computed.
    combined_exp = np.zeros_like(null_tot)
    combined_obs = np.zeros_like(null_tot)
    for bin_id in high_fhit_bins:
        exp_map, obs_map = pairs[bin_id]
        combined_exp[mask] += exp_map[mask]
        combined_obs[mask] += obs_map[mask]
    _accumulate(_to_unseen(combined_exp, mask), _to_unseen(combined_obs, mask))

    return (
        _to_masked(null_tot, mask),
        _to_masked(alt_tot, mask),
        _to_masked(ts_excess, mask),
        _to_masked(ts_deficit, mask),
    )


def get_signed_significance_lhaaso(
    obs_and_exp_bin_maps: dict[str, tuple[ndarrf64, ndarrf64]],
    bin_ids: list[str],
    mask: ndarrbool,
) -> np.ma.MaskedArray:
    """Signed significance of the summed counts of some fhit bins.

    The observed and expected counts of *bin_ids* are summed into one
    ``(exp, obs)`` pair (one common normalisation for those bins) and

    .. math::

        S = \\mathrm{sign}(N_\\mathrm{obs} - N_\\mathrm{exp})\\,\\sqrt{\\mathrm{TS}},
        \\quad \\mathrm{TS} = -2\\,(\\ln\\mathcal{L}_\\mathrm{null}
        - \\ln\\mathcal{L}_\\mathrm{alt})

    with the log-likelihoods of :func:`get_loglike_map`: positive for an
    excess, negative for a deficit, ``N(0, 1)`` under the null when the
    counts are large. For the high-fhit bins ``S**2`` is the TS of the
    combined high-fhit term of :func:`compute_null_alt_lhaaso`; with few
    counts per pixel it is discrete (a pixel without counts gives
    ``-sqrt(2 N_exp)``), so it is a diagnostic, not a significance to
    threshold on.

    :param obs_and_exp_bin_maps: per-bin ``(expected_counts_map, observed_map)``
        pairs, keyed by bin id.
    :param bin_ids: bin ids whose counts are summed.
    :param mask: valid-pixel mask, ``True`` = pixel used.
    :return: masked signed-significance map (masked and ``0.0`` outside *mask*).
    """
    exp_sum = np.zeros(np.shape(mask), dtype=float)
    obs_sum = np.zeros_like(exp_sum)
    for bin_id in bin_ids:
        exp_map, obs_map = obs_and_exp_bin_maps[bin_id]
        exp_sum[mask] += np.ma.getdata(exp_map)[mask]
        obs_sum[mask] += np.ma.getdata(obs_map)[mask]

    null, alt = get_loglike_map(_to_unseen(exp_sum, mask), _to_unseen(obs_sum, mask))
    # TS >= 0 by construction; clip float round-off before the square root.
    ts_sum = np.clip(-2 * (null[mask] - alt[mask]), 0.0, None)
    signed = np.zeros_like(exp_sum)
    signed[mask] = np.sign(obs_sum[mask] - exp_sum[mask]) * np.sqrt(ts_sum)

    return _to_masked(signed, mask)


def get_ts_map(
    short_term_maptree: MaptreeContainer,
    long_term_maptree: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
    disable_progress: bool = False,
) -> ndarrf64:
    """Compute the per-pixel test statistic (TS) map across all analysis bins.

    The TS is a log-likelihood ratio over every analysis bin:

    .. math::

        \\mathrm{TS} = 2\\,(\\ln\\mathcal{L}_\\mathrm{alt} - \\ln\\mathcal{L}_\\mathrm{null})

    A positive TS means the data favor the alternative (flaring) hypothesis
    over the null (steady emission) hypothesis. Out-of-FOV pixels are
    preserved as ``hp.UNSEEN``.

    Per-bin expected-counts maps are derived from ``short_term_maptree`` and
    ``long_term_maptree`` through
    :func:`~aru_like.processing.get_exp_counts_map`, then reduced to the TS
    map by :func:`compute_null_alt_maps`. Low-fhit bins are each processed
    individually. High-fhit bins, which have low statistics, are summed into
    a single combined map before their log-likelihood is computed, then
    added to the running total alongside the low-fhit bins.

    :param short_term_maptree: per-bin short-term ``{"data": .., "bkg": ..}``
        maps keyed by bin id
    :type short_term_maptree: MaptreeContainer
    :param long_term_maptree: per-bin long-term ``{"data": .., "bkg": ..}``
        maps keyed by bin id
    :type long_term_maptree: MaptreeContainer
    :param low_bins: ordered list of low-fhit bin ids, processed individually
    :type low_bins: list[str]
    :param high_bins: ordered list of high-fhit bin ids, combined into one
        map before use
    :type high_bins: list[str]
    :param disable_progress: disable the tqdm progress bars. Defaults to
        ``False``.
    :type disable_progress: bool
    :returns: TS map with ``hp.UNSEEN`` for out-of-FOV pixels
    :rtype: numpy.ndarray
    """
    from tqdm import tqdm

    valid = short_term_maptree[low_bins[0]]["data"] != hp.UNSEEN

    obs_exp_maptree = {}
    for bin_id in tqdm(
        low_bins,
        total=len(low_bins),
        desc="Estimating log-likelihood maps (low bins)",
        disable=disable_progress,
    ):
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        obs_exp_maptree[bin_id] = (exp_counts_map, short_term_maptree[bin_id]["data"])

    for bin_id in tqdm(
        high_bins,
        total=len(high_bins),
        desc="Computing log-likelihood maps (high)",
        disable=disable_progress,
    ):
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Since each skymap has been shown to be completely
        # independent, it is possible to combine them with a simple summation.
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        obs_exp_maptree[bin_id] = (exp_counts_map, short_term_maptree[bin_id]["data"])

    null_hyp_map_tot, alt_hyp_map_tot = compute_null_alt_maps(
        obs_exp_maptree, low_bins, high_bins
    )
    llratio = np.zeros_like(null_hyp_map_tot)
    llratio[valid] = -2 * (null_hyp_map_tot[valid] - alt_hyp_map_tot[valid])
    llratio[~valid] = hp.UNSEEN

    return llratio


def get_ts_lhaaso(
    short_term_maptree: MaptreeContainer,
    long_term_maptree: MaptreeContainer,
    low_bins: list[str],
    high_bins: list[str],
    mask: ndarrbool,
    disable_progress: bool = False,
) -> tuple[ndarrf64, ...]:
    """Compute the per-pixel test statistic (TS) map as a log-likelihood ratio over all
    analysis bins, its excess and deficit parts, and the signed significances of the
    low and high fhit bins.

    The TS is defined as:

    .. math::

        \\mathrm{TS} = 2\\,(\\ln\\mathcal{L}_\\mathrm{alt} - \\ln\\mathcal{L}_\\mathrm{null})

    where the log-likelihoods are summed over every analysis bin.  A positive TS indicates
    that the data favour the alternative (flaring) hypothesis over the null (steady
    emission) hypothesis.

    Per-bin expected-counts maps are derived from *short_term_maptree* and
    *long_term_maptree* via :func:`~aru_like.processing.get_exp_counts_h2d`,
    then reduced by :func:`compute_null_alt_lhaaso`: low-fhit bins are each
    processed individually, high-fhit bins (low statistics) are summed into a
    single combined map before their log-likelihood is computed. The TS of
    each term is also added to the excess map (more counts than expected) or
    to the deficit map (fewer counts), so ``ts_excess + ts_deficit = TS``.

    The signed significances of the summed low-fhit and summed high-fhit
    counts (:func:`get_signed_significance_lhaaso`) tell whether a change is
    at low or high fhit; they are diagnostics, not used in the TS.

    :param short_term_maptree: per-bin short-term ``{"data": .., "bkg": ..}`` maps keyed by
        bin id
    :param long_term_maptree: per-bin long-term ``{"data": .., "bkg": ..}`` maps keyed by
        bin id
    :param low_bins: ordered list of low-fhit bin ids, processed individually
    :param high_bins: ordered list of high-fhit bin ids, combined into one map before use
    :param mask: valid-pixel mask, ``True`` = pixel used
    :param disable_progress: disable the tqdm progress bars
    :return: ``(ts, ts_excess, ts_deficit, sig_low, sig_high)`` masked maps (masked
        outside *mask*)
    """
    from tqdm import tqdm

    obs_exp_maptree = {}
    fhit_bins = low_bins + high_bins
    for bin_id in tqdm(
        fhit_bins,
        total=len(fhit_bins),
        desc="Estimating log-likelihood maps (fhit bins)",
        disable=disable_progress,
    ):
        exp = get_exp_counts_h2d(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
            mask=mask,
        )
        obs_exp_maptree[bin_id] = (exp, short_term_maptree[bin_id]["data"])

    null_hyp_map_tot, alt_hyp_map_tot, ts_excess, ts_deficit = compute_null_alt_lhaaso(
        obs_exp_maptree, low_fhit_bins=low_bins, high_fhit_bins=high_bins, mask=mask
    )
    llratio = -2 * (null_hyp_map_tot - alt_hyp_map_tot)

    sig_low = get_signed_significance_lhaaso(obs_exp_maptree, low_bins, mask)
    sig_high = get_signed_significance_lhaaso(obs_exp_maptree, high_bins, mask)

    return llratio, ts_excess, ts_deficit, sig_low, sig_high


def get_ts_map_fava(null_hyp_map: ndarrf64, alt_hyp_map: ndarrf64) -> ndarrf64:
    """Compute the per-pixel test statistic (TS) map for energy-binned maps.

    Unlike :func:`get_ts_map`, which sums log-likelihoods across fhit
    analysis bins, this function operates on maps built from gamma-ray events
    selected within a single energy range. There is no fhit-bin dimension.
    The input maps already hold the full log-likelihood contribution for that
    energy selection, so no further summation is needed.

    The TS is a log-likelihood ratio:

    .. math::

        \\mathrm{TS} = 2\\,(\\ln\\mathcal{L}_\\mathrm{alt} - \\ln\\mathcal{L}_\\mathrm{null})

    Out-of-FOV pixels, marked with ``hp.UNSEEN`` in ``null_hyp_map``, are
    preserved.

    :param null_hyp_map: null-hypothesis log-likelihood map for the
        energy-selected events
    :type null_hyp_map: numpy.ndarray
    :param alt_hyp_map: alternative-hypothesis log-likelihood map for the
        energy-selected events
    :type alt_hyp_map: numpy.ndarray
    :returns: TS map with ``hp.UNSEEN`` for out-of-FOV pixels
    :rtype: numpy.ndarray
    """
    valid = null_hyp_map != hp.UNSEEN
    llratio = -2 * (null_hyp_map - alt_hyp_map)
    llratio[~valid] = hp.UNSEEN
    return llratio


def get_significance_map(
    llratio: ndarrf64,
    ndof_eff: int = 22,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> ndarrf64:
    """Convert a TS map to a significance map in Gaussian standard deviations.

    The conversion is split into three TS regimes so that extreme chi-squared
    quantiles can be mapped through the normal inverse CDF without numerical
    infinities.

    * **Low**, TS <= ``low_ts_threshold``: exact conversion through
      ``norm.isf(chi2.sf(TS, ndof_eff))``.
    * **Mid**, ``low_ts_threshold`` < TS <= ``high_threshold``: remaps through
      a 1-DOF chi-squared. This avoids overflow while preserving the p-value
      ordering.
    * **High**, TS > ``high_threshold``: linear approximation
      ``0.968 * sqrt(TS)``, valid in the tail where the chi-squared becomes
      approximately Gaussian.

    Out-of-FOV pixels, marked with ``hp.UNSEEN`` in ``llratio``, are
    preserved.

    :param llratio: TS map (log-likelihood ratio) for the full sky
    :type llratio: numpy.ndarray
    :param ndof_eff: effective degrees of freedom of the chi-squared
        distribution. Ideally this equals the number of analysis bins, but
        bins with very low statistics contribute less than a full degree of
        freedom. Defaults to ``22``.
    :type ndof_eff: int
    :param low_ts_threshold: upper bound of the low-TS regime. Defaults to
        ``110``.
    :type low_ts_threshold: float
    :param high_threshold: lower bound of the high-TS regime, where the
        linear approximation is used. Defaults to ``1200``.
    :type high_threshold: float
    :returns: significance map in Gaussian sigmas, with ``hp.UNSEEN`` for
        masked pixels
    :rtype: numpy.ndarray
    """
    significance: ndarrf64 = np.full_like(llratio, fill_value=hp.UNSEEN)
    valid = llratio != hp.UNSEEN
    significance[valid] = _ts_to_significance(
        llratio[valid], ndof_eff, low_ts_threshold, high_threshold
    )
    return significance


def _ts_to_significance(
    ts: ndarrf64, ndof_eff: int, low_ts_threshold: float, high_threshold: float
) -> ndarrf64:
    """Three-regime TS -> sigma conversion shared by the HEALPix and 2-D variants.

    See :func:`get_significance_map` for the regimes. *ts* holds valid pixels only.
    """
    # NOTE: some pixels tend to yield infinite significance and therefore require
    # special care. We break the computation of the significance into three realms.
    # TS >= 0 by construction; clip float round-off so TS=0 does not give -inf sigma.
    ts = np.clip(np.asarray(ts, dtype=np.float64), 0.0, None)
    significance = np.empty_like(ts)
    low_ts_regime = ts <= low_ts_threshold
    mid_ts_regime = (ts > low_ts_threshold) & (ts <= high_threshold)
    high_ts_regime = ts > high_threshold

    significance[low_ts_regime] = norm.isf(
        np.minimum(chi2.sf(ts[low_ts_regime], ndof_eff), 1 - 1e-15)
    )
    significance[mid_ts_regime] = np.sqrt(
        chi2.isf(chi2.sf(ts[mid_ts_regime], ndof_eff), 1)
    )
    # for very high ts values, we simply take the sqrt of the llratio
    significance[high_ts_regime] = 0.968 * np.sqrt(ts[high_ts_regime])

    return significance


def _chibar_sf(ts: ndarrf64, n_terms: int) -> ndarrf64:
    """Tail probability of a one-sided (excess or deficit) TS.

    Under the null, each of the *n_terms* likelihood terms deviates upwards
    or downwards with probability 1/2, so the sum of the TS of the terms on
    one side follows the chi-bar-squared distribution:

    .. math::

        P(\\mathrm{TS} \\geq t) = \\sum_{k=1}^{N} \\binom{N}{k} 2^{-N}\\,
        P(\\chi^2_k \\geq t), \\quad t > 0

    with an atom ``P(TS = 0) = 2^-N`` (every term on the other side). For
    ``TS <= 0`` the probability is ``1``; ``NaN`` stays ``NaN``.

    :param ts: one-sided TS values (valid pixels only).
    :param n_terms: number of likelihood terms ``N``
        (``len(low_fhit_bins) + 1``).
    :return: tail probabilities, same shape as *ts*.
    """
    ts = np.asarray(ts, dtype=np.float64)
    pvalue = np.ones_like(ts)
    positive = ts > 0
    # Closed forms of the chi2 tails for integer dof (exact; chi2.sf is very
    # slow for 1 dof), with x = t / 2: Q_1 = erfc(sqrt(x)), Q_2 = exp(-x),
    # Q_{k+2} = Q_k + x^(k/2) exp(-x) / Gamma(k/2 + 1).
    x = 0.5 * ts[positive]
    exp_x = np.exp(-x)
    # Tail Q_k and step Q_{k+2} - Q_k of the odd and even chains.
    odd = [erfc(np.sqrt(x)), 2.0 / np.sqrt(np.pi) * np.sqrt(x) * exp_x]
    even = [exp_x, x * exp_x]
    tail = np.zeros_like(x)
    for k in range(1, n_terms + 1):
        chain = odd if k % 2 else even
        tail += binom.pmf(k, n_terms, 0.5) * chain[0]
        chain[0] = chain[0] + chain[1]
        chain[1] = chain[1] * x / (0.5 * k + 1.0)
    pvalue[positive] = tail
    pvalue[np.isnan(ts)] = np.nan
    return pvalue


def _one_sided_ts_to_significance(
    ts: ndarrf64, n_terms: int, low_ts_threshold: float, high_threshold: float
) -> ndarrf64:
    """Three-regime one-sided TS -> sigma conversion (excess or deficit TS).

    Same regimes as :func:`_ts_to_significance`, with the chi-bar-squared
    tail probability of :func:`_chibar_sf` in place of the chi-squared one.
    A one-sided TS is ``0`` whenever no term deviates in the tested
    direction (about ``2^-N`` of the pixels under the null), so the
    significance is clipped at ``0``: ``0`` means no excess (deficit) at
    all, and the significance does not decrease with the TS. *ts* holds
    valid pixels only; ``NaN`` stays ``NaN``.
    """
    ts = np.clip(np.asarray(ts, dtype=np.float64), 0.0, None)
    significance = np.full_like(ts, np.nan)
    low_ts_regime = ts <= low_ts_threshold
    mid_ts_regime = (ts > low_ts_threshold) & (ts <= high_threshold)
    high_ts_regime = ts > high_threshold

    significance[low_ts_regime] = norm.isf(_chibar_sf(ts[low_ts_regime], n_terms))
    significance[mid_ts_regime] = np.sqrt(
        chi2.isf(_chibar_sf(ts[mid_ts_regime], n_terms), 1)
    )
    # for very high ts values, we simply take the sqrt of the llratio
    significance[high_ts_regime] = 0.968 * np.sqrt(ts[high_ts_regime])

    return np.clip(significance, 0.0, None)


def get_one_sided_significance_lhaaso(
    llratio: ndarrf64,
    mask: ndarrbool,
    n_terms: int = 5,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> np.ma.MaskedArray:
    """Convert an excess or deficit TS map to a significance map in Gaussian
    standard deviations.

    2-D one-sided counterpart of :func:`get_significance_lhaaso`, for the
    ``ts_excess`` and ``ts_deficit`` maps of :func:`get_ts_lhaaso`. The tail
    probability of a one-sided TS follows a chi-bar-squared distribution
    over the *n_terms* likelihood terms (see :func:`_chibar_sf`); it is
    converted with the same three regimes as :func:`get_significance_lhaaso`.
    The significance is clipped at ``0`` (``0`` = no excess, or deficit, in
    any term).

    The chi-bar-squared assumes Gaussian terms; with the few counts of the
    combined high-fhit term the true tails are somewhat lower, so these are
    nominal significances, to be calibrated with trials.

    Pixels outside *mask* are masked in the output.

    :param llratio: 2-D one-sided TS map (``ts_excess`` or ``ts_deficit``)
    :param mask: ``True`` = pixel used in the analysis
    :param n_terms: number of likelihood terms, ``len(low_fhit_bins) + 1``
        (the high-fhit bins form one term)
    :param low_ts_threshold: upper bound of the low-TS regime
    :param high_threshold: lower bound of the high-TS (linear) regime
    :return: masked significance map in Gaussian sigmas
    """
    significance = np.ma.masked_array(np.zeros(np.shape(llratio)), mask=~mask)
    significance[mask] = _one_sided_ts_to_significance(
        np.ma.getdata(llratio)[mask], n_terms, low_ts_threshold, high_threshold
    )

    return significance


def get_significance_lhaaso(
    llratio: ndarrf64,
    mask: ndarrbool,
    ndof_eff: int = 4,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> np.ma.MaskedArray:
    """Convert a TS map to a significance map in Gaussian standard deviations.

    The conversion is split into three TS regimes to avoid numerical infinities that
    arise when mapping extreme chi-squared quantiles through the normal inverse CDF:

    * **Low** (TS ≤ ``low_ts_threshold``): exact conversion via
      ``norm.isf(chi2.sf(TS, ndof_eff))``.
    * **Mid** (``low_ts_threshold`` < TS ≤ ``high_threshold``): re-maps through a
      1-DOF chi-squared to avoid overflow while preserving the p-value ordering.
    * **High** (TS > ``high_threshold``): linear approximation
      ``0.968 * sqrt(TS)``, valid in the tail where the chi-squared becomes
      approximately Gaussian.

    Pixels outside *mask* are masked in the output.

    :param llratio: 2-D TS map (log-likelihood ratio)
    :param mask: ``True`` = pixel used in the analysis
    :param ndof_eff: effective degrees of freedom of the chi-squared distribution.
        Ideally equals the number of analysis bins, but bins with very low statistics
        contribute less than a full degree of freedom.
    :param low_ts_threshold: upper bound of the low-TS regime
    :param high_threshold: lower bound of the high-TS (linear) regime
    :return: masked significance map in Gaussian sigmas
    """
    significance = np.ma.masked_array(np.zeros(np.shape(llratio)), mask=~mask)
    significance[mask] = _ts_to_significance(
        np.ma.getdata(llratio)[mask], ndof_eff, low_ts_threshold, high_threshold
    )

    return significance


def save_skymap(
    path_to_file: Path,
    ts_map: ndarrf64,
    start_mjd: float,
    stop_mjd: float,
    transits: float,
    energy_min: float | None = None,
    energy_max: float | None = None,
    overwrite: bool = True,
    skymap_type: str = "TS",
) -> None:
    """Write a processed skymap to a FITS file using HEALPix RING ordering.

    The map is saved through ``healpy``. The primary HDU header is extended
    with observation metadata: ``STARTMJD``, ``STOPMJD``, ``TRANSITS``,
    ``NSIDE``, ``ORDERING``, ``COORDSYS``, and ``DATE``. When both
    ``energy_min`` and ``energy_max`` are given, the header also gets
    ``ENERGY_MIN`` and ``ENERGY_MAX``.

    :param path_to_file: destination path for the output FITS file
    :type path_to_file: pathlib.Path
    :param ts_map: skymap array to store. May hold TS or significance values.
    :type ts_map: numpy.ndarray
    :param start_mjd: start of the observation window, in MJD
    :type start_mjd: float
    :param stop_mjd: end of the observation window, in MJD
    :type stop_mjd: float
    :param transits: number of source transits within the observation window
    :type transits: float
    :param energy_min: lower bound of the energy range, if applicable.
        Defaults to ``None``.
    :type energy_min: float or None
    :param energy_max: upper bound of the energy range, if applicable.
        Defaults to ``None``.
    :type energy_max: float or None
    :param overwrite: overwrite an existing file at ``path_to_file`` when
        ``True``. Defaults to ``True``.
    :type overwrite: bool
    :param skymap_type: label for the stored column. ``"TS"`` writes a TS map
        with unit ``--``. Any other value writes a significance map with
        column name ``Significance`` and unit ``sigmas``. Defaults to
        ``"TS"``.
    :type skymap_type: str
    :returns: None
    :rtype: None
    """
    from datetime import datetime

    from astropy.io import fits

    hp.fitsfunc.write_map(
        path_to_file,
        [ts_map],
        column_names=["TS" if skymap_type == "TS" else "Significance"],
        column_units=["--" if skymap_type == "TS" else "sigmas"],
        partial=False,
        overwrite=overwrite,
        fits_IDL=True,
        nest=False,
        coord="C",
        dtype=np.float32,
    )

    with fits.open(path_to_file, mode="update") as hdul:
        primary_hdu = hdul[0]
        header = primary_hdu.header

        header["SIMPLE"] = (True, "FITS (Flexible Image Transport System)")
        header["BITPIX"] = (-32, "32-bit floating point")
        header["NAXIS"] = (1, "Number of axes")
        header["NAXIS1"] = (ts_map.shape[0], "Number of axes")
        header["STARTMJD"] = (start_mjd, "Starting observation time [MJD]")
        header["STOPMJD"] = (stop_mjd, "Stopping observation time [MJD]")
        header["TRANSITS"] = (transits, "Number of transits")
        header["NSIDE"] = (hp.npix2nside(ts_map.size), "Healpix nside")
        header["ORDERING"] = ("RING", "Healpix ordering scheme (RING or NEST)")
        header["COORDSYS"] = ("C", "Coordinate system (C for equatorial, G for galactic)")
        if energy_min is not None and energy_max is not None:
            header["ENERGY_MIN"] = energy_min
            header["ENERGY_MAX"] = energy_max
        header["DATE"] = (datetime.now().strftime("%Y-%m-%d"), "File creation date")

    logger.info(f"Saved {path_to_file}")


def save_th2d(
    path_to_file: Path,
    hist2d: ndarrf64 | np.ma.MaskedArray,  # <- now accepts masked arrays too
    ra_min: float,
    ra_max: float,
    ra_step: float,
    dec_min: float,
    dec_max: float,
    dec_step: float,
    start_mjd: float,
    stop_mjd: float,
    transits: float,
    energy_min: float | None = None,
    energy_max: float | None = None,
    overwrite: bool = True,
    hist_type: str = "counts",
    bunit: str = "counts",
    add_coverage_hdu: bool = True,
    coverage_hdu_name: str = "COVERAGE",
    extra_maps: dict[str, ndarrf64 | np.ma.MaskedArray] | None = None,
) -> None:
    """Write a 2D (RA, DEC) histogram to a FITS image with an equatorial CAR WCS.

    ... (existing docstring) ...

    Masked-array support
    --------------------
    If ``hist2d`` is a ``numpy.ma.MaskedArray``, masked pixels are written
    as ``NaN`` in the primary image, and the **combined invalid mask**
    (``hist2d.mask | ~np.isfinite(hist2d)``) is stored in a companion
    ``uint8`` image HDU (default name ``COVERAGE``, with ``1 = valid`` and
    ``0 = masked/NaN``).  ``COVERAGE`` is therefore ``~mask`` in the
    ``numpy.ma`` sense.  If your downstream tool prefers the ``MASK``
    convention (``1 = invalid``), set ``coverage_hdu_name="MASK"`` and
    invert the values in the reader — the function still writes
    ``1 = valid`` because that matches the existing convention in this
    codebase.

    Extra maps
    ----------
    ``extra_maps`` (``{extname: 2-D map}``) are written as image HDUs after
    the primary one, with the same binning and WCS, the same ``BUNIT`` and
    ``HISTTYPE = extname``; masked pixels become ``NaN``.  The primary
    image and ``COVERAGE`` are unchanged, so readers of the primary image
    are not affected.  Read one with
    ``astropy.io.fits.getdata(path, extname=extname)``.
    """
    from datetime import datetime

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    # --- 1. Normalise input ---------------------------------------------
    # A masked array's underlying data is NOT what we want: masked pixels
    # must become NaN in the FITS image so readers that only understand
    # NaN still see "no data".
    if np.ma.isMaskedArray(hist2d):
        filled = np.ma.filled(hist2d, np.nan)
    else:
        filled = np.asarray(hist2d)

    hist2d_arr = np.asarray(filled, dtype=np.float32)
    if hist2d_arr.ndim != 2:
        raise ValueError(f"hist2d must be 2-D, got shape {hist2d_arr.shape}")

    n_ra, n_dec = hist2d_arr.shape
    n_ra_expected = int(round((ra_max - ra_min) / ra_step))
    n_dec_expected = int(round((dec_max - dec_min) / dec_step))
    if (n_ra, n_dec) != (n_ra_expected, n_dec_expected):
        raise ValueError(
            f"hist2d shape (n_ra={n_ra}, n_dec={n_dec}) does not match the "
            f"requested binning (n_ra={n_ra_expected}, n_dec={n_dec_expected})"
        )

    # FITS wants NAXIS1 = RA (fastest) and NAXIS2 = DEC
    data = hist2d_arr.T

    # Combined invalid set: masked in the input, OR non-finite in the data
    invalid = ~np.isfinite(data)
    n_invalid = int(np.count_nonzero(invalid))
    if n_invalid:
        logger.warning(
            "%d/%d bins of %s are masked or NaN (written as NaN + COVERAGE=0)",
            n_invalid,
            data.size,
            path_to_file.name,
        )

    # --- 2. WCS (unchanged) ---------------------------------------------
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.cdelt = [ra_step, dec_step]
    wcs.wcs.crval = [0.5 * (ra_min + ra_max), 0.0]
    wcs.wcs.crpix = [0.5 * (n_ra + 1), 0.5 - dec_min / dec_step]
    wcs.wcs.lonpole = 0.0

    # --- 3. Primary HDU -------------------------------------------------
    primary_hdu = fits.PrimaryHDU(data=data)
    header = primary_hdu.header
    header.update(wcs.to_header())

    header["STARTMJD"] = (start_mjd, "Starting observation time [MJD]")
    header["STOPMJD"] = (stop_mjd, "Stopping observation time [MJD]")
    header["TRANSITS"] = (transits, "Number of transits")

    header["RAMIN"] = (ra_min, "Lower edge of first RA bin [deg]")
    header["RAMAX"] = (ra_max, "Upper edge of last RA bin [deg]")
    header["RASTEP"] = (ra_step, "RA bin width [deg]")
    header["DECMIN"] = (dec_min, "Lower edge of first DEC bin [deg]")
    header["DECMAX"] = (dec_max, "Upper edge of last DEC bin [deg]")
    header["DECSTEP"] = (dec_step, "DEC bin width [deg]")
    header["NBINSRA"] = (n_ra, "Number of RA bins (NAXIS1)")
    header["NBINSDEC"] = (n_dec, "Number of DEC bins (NAXIS2)")
    header["HISTTYPE"] = (hist_type, "Histogram content type")
    header["BUNIT"] = (bunit, "Physical unit of pixel values")
    header["COORDSYS"] = ("C", "Coordinate system (C for equatorial)")

    if energy_min is not None and energy_max is not None:
        header["ENERGY_MIN"] = (energy_min, "Minimum energy")
        header["ENERGY_MAX"] = (energy_max, "Maximum energy")

    header["DATE"] = (datetime.now().strftime("%Y-%m-%d"), "File creation date")

    # --- 4. Extra maps (same binning and WCS) ---------------------------
    hdus = [primary_hdu]
    for extname, extra_map in (extra_maps or {}).items():
        if np.ma.isMaskedArray(extra_map):
            extra_filled = np.ma.filled(extra_map, np.nan)
        else:
            extra_filled = np.asarray(extra_map)
        extra_arr = np.asarray(extra_filled, dtype=np.float32)
        if extra_arr.shape != hist2d_arr.shape:
            raise ValueError(
                f"extra map {extname} has shape {extra_arr.shape}, "
                f"expected {hist2d_arr.shape}"
            )
        extra_hdu = fits.ImageHDU(data=extra_arr.T, header=wcs.to_header(), name=extname)
        extra_hdu.header["HISTTYPE"] = (extname, "Histogram content type")
        extra_hdu.header["BUNIT"] = (bunit, "Physical unit of pixel values")
        hdus.append(extra_hdu)

    # --- 5. Companion mask HDU ------------------------------------------
    if add_coverage_hdu and n_invalid:
        coverage = (~invalid).astype(np.uint8)  # 1=valid, 0=masked/NaN
        mask_hdu = fits.ImageHDU(data=coverage, name=coverage_hdu_name)
        mask_hdu.header["BUNIT"] = ("1", "1 = valid, 0 = masked or NaN")
        mask_hdu.header["COMMENT"] = "Per-pixel validity mask; COVERAGE = ~mask_numpy_ma"
        mask_hdu.header["COMMENT"] = (
            "Set coverage_hdu_name='MASK' in save_th2d to write 1=invalid"
        )
        hdus.append(mask_hdu)

    fits.HDUList(hdus).writeto(path_to_file, overwrite=overwrite)
    logger.info(f"Saved {path_to_file}")


def display_ts_dist(
    ts_map: ndarrf64,
    outdir: Path,
    outname: str,
    dof: int = 1,
    fit_chi2: bool = False,
    is_h2D: bool = False,
) -> None:
    """Plot the TS distribution for in-FOV pixels and save it to a PNG file.

    The figure overlays the expected chi-squared PDF with ``dof`` degrees of
    freedom. When ``fit_chi2`` is ``True``, a fitted chi-squared whose
    effective DOF are estimated from the data is added as well. The figure is
    saved to ``outdir/tsmap_{outname}.png``.

    :param ts_map: TS skymap. Pixels equal to ``hp.UNSEEN`` and non-finite
        pixels are excluded.
    :type ts_map: numpy.ndarray
    :param outdir: directory where the figure will be saved
    :type outdir: pathlib.Path
    :param outname: filename stem used to construct the output path
    :param dof: nominal degrees of freedom for the expected chi-squared overlay;
        ideally equals the number of analysis bins, but low-statistics bins
        contribute less than a full degree of freedom
    :param fit_chi2: if ``True``, fit an effective DOF to the data and add the
        fitted chi-squared curve to the plot
    :param is_h2D: if ``True``, assumes the data is a 2D histogram
    """
    logger.info(f"Degrees of freedom {dof}")

    if is_h2D:
        finite_ts = ts_map.compressed()
        finite_ts = finite_ts[np.isfinite(finite_ts)]
    else:
        finite_ts = ts_map[(ts_map != hp.UNSEEN) & np.isfinite(ts_map)]
    ts_max = finite_ts.max()

    vals, vbins = np.histogram(finite_ts, bins="auto", density=True, range=(0, ts_max))
    ts_curve = np.linspace(0.0, ts_max, 500)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.stairs(
        vals,
        vbins,
        fill=True,
        color="#56B4E9",
        alpha=0.6,
        linewidth=0,
        label="TS distribution",
    )
    ax.stairs(vals, vbins, fill=False, color="#0072B2", linewidth=1.2)

    ax.plot(
        ts_curve,
        chi2.pdf(ts_curve, df=dof),
        color="#D55E00",
        linewidth=2.0,
        linestyle="--",
        label=r"$\chi^2_{\nu=" + f"{dof}" + r"}$ (expected)",
    )

    if fit_chi2:
        logger.info("Fitting the degrees of freedom")

        dof_eff, loc, scale = chi2.fit(finite_ts, floc=0, fscale=1)
        logger.info(
            f"Chi square with DOF: {dof_eff:.3f} with loc: {loc:.3f} and scale: {scale:.3f}"
        )
        ax.plot(
            ts_curve,
            chi2.pdf(ts_curve, df=dof_eff, loc=loc, scale=scale),
            color="#009E73",
            linewidth=2.0,
            linestyle="-",
            label=r"$\chi^2_{\nu_\mathrm{eff}=" + f"{dof_eff:.1f}" + r"}$ (fitted)",
        )

    ax.set_xlabel("TS", fontsize=14)
    ax.set_ylabel("Probability density", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=12, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / f"tsmap_{outname}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_ts_map(
    ts_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    rot: float | list[float] | None = None,
    coord: str | list[str] = ["C", "G"],
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render the TS skymap in Mollweide projection and save it to a PNG file.

    Pixels equal to ``hp.UNSEEN`` are masked before plotting. The figure is
    saved to ``outdir/{outname}_2d.png``.

    :param ts_map: full-sky TS map. Out-of-FOV pixels must be set to
        ``hp.UNSEEN``.
    :type ts_map: numpy.ndarray
    :param outname: filename stem used to construct the output path
    :type outname: str
    :param outdir: directory where the figure will be saved
    :type outdir: pathlib.Path
    :param start_time: approximate start of the observation window, in MJD.
        Shown in the title.
    :type start_time: float
    :param stop_time: approximate end of the observation window, in MJD.
        Shown in the title.
    :type stop_time: float
    :param rot: rotation applied to the map before projection, passed directly
        to ``healpy.mollview`` as longitude, latitude, and psi in degrees.
        Defaults to ``None``.
    :type rot: float, list[float], or None
    :param coord: coordinate system chain for the map. ``["C", "G"]``
        transforms from equatorial to galactic before plotting. Defaults to
        ``["C", "G"]``.
    :type coord: str or list[str]
    :param vmin: lower bound of the colorbar. Defaults to the data minimum.
    :type vmin: float or None
    :param vmax: upper bound of the colorbar. Defaults to the data maximum.
    :type vmax: float or None
    :returns: None
    :rtype: None
    """
    ts_map_masked = hp.ma(ts_map)
    ts_map_masked.mask = ts_map == hp.UNSEEN

    fig = plt.figure(figsize=(14, 7))
    hp.mollview(
        ts_map_masked,
        fig=fig,
        rot=rot,
        coord=coord,
        unit="TS",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="magma",
        min=vmin,
        max=vmax,
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_ts_h2d(
    ts_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    ra_lim: list[float] | None = None,
    dec_lim: list[float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render the TS skymap in Mollweide projection and save to a PNG file.

    ``hp.UNSEEN`` pixels are masked before plotting.  The figure is saved to
    ``outdir/{outname}_2d.png``.

    :param ts_map: full-sky TS map; out-of-FOV pixels must be set to ``hp.UNSEEN``
    :param outname: filename stem used to construct the output path
    :param outdir: directory where the figure will be saved
    :param start_time: approximate start of the observation window [MJD], shown in title
    :param stop_time: approximate end of the observation window [MJD], shown in title
    :param ra_lim: limtis of RA axis (deg)
    :param dec_lim: limtis of DEC axis (deg)
    :param vmin: lower bound of the colorbar; defaults to the data minimum
    :param vmax: upper bound of the colorbar; defaults to the data maximum
    """
    _display_h2d(
        ts_map, outname, outdir, start_time, stop_time, ra_lim, dec_lim, vmin, vmax, "TS"
    )


def _display_h2d(
    h2d: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    ra_lim: list[float] | None,
    dec_lim: list[float] | None,
    vmin: float | None,
    vmax: float | None,
    cbar_label: str,
) -> None:
    """Shared body of :func:`display_ts_h2d` / :func:`display_sig_h2d`."""
    if ra_lim is not None and dec_lim is not None:
        extent = [ra_lim[0], ra_lim[1], dec_lim[0], dec_lim[1]]
    else:
        extent = [0.0, 360.0, -90.0, 90.0]

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(
        h2d.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(f"{start_time:.2f} to {stop_time:.2f} [MJD]", fontsize=20)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label, fontsize=24)

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_dist(
    sig_map: ndarrf64, outdir: Path, outname: str, is_h2D: bool = False
) -> None:
    """Plot the significance distribution for all in-FOV pixels and save to a PNG file.

    The figure overlays the standard normal PDF, ``N(0, 1)``, as the expected
    background-only distribution. The histogram legend is annotated with the
    fitted mean and standard deviation from a Gaussian fit to the data. The
    figure is saved to ``outdir/sigmap_{outname}.png`` with a log-scaled
    y-axis.

    :param sig_map: significance skymap in Gaussian sigmas. Pixels equal to
        ``hp.UNSEEN`` and non-finite pixels are excluded.
    :type sig_map: numpy.ndarray
    :param outdir: directory where the figure will be saved
    :type outdir: pathlib.Path
    :param outname: filename stem used to construct the output path
    :param ish2D: if ``True`` assumes the data is a 2D histogram
    """
    if is_h2D:
        finite_sig = sig_map.compressed()
        finite_sig = finite_sig[np.isfinite(finite_sig)]
    else:
        finite_sig = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
    sig_min, sig_max = finite_sig.min(), finite_sig.max()

    vals, vbins = np.histogram(
        finite_sig, bins="auto", density=True, range=(sig_min, sig_max)
    )
    mu, sigma = norm.fit(finite_sig)
    sig_curve = np.linspace(sig_min, sig_max, 500)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.stairs(
        vals,
        vbins,
        fill=True,
        color="#56B4E9",
        alpha=0.5,
        linewidth=0,
        label=r"$\mathcal{N}(\mu)$=" + f"{mu:.2f} " + r"$\sigma$=" + f"{sigma:.2f}",
    )
    ax.stairs(vals, vbins, fill=False, color="#0072B2", linewidth=1.2)

    ax.plot(
        sig_curve,
        norm.pdf(sig_curve),
        color="#D55E00",
        linewidth=2.0,
        linestyle="--",
        label=r"$\mathcal{N}(0,\,1)$ (expected)",
    )

    ax.set_xlabel(r"Significance $(\sigma)$", fontsize=14)
    ax.set_ylabel("Probability density", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")
    ax.legend(fontsize=12, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / f"sigmap_{outname}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_map(
    sig_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    rot: float | list[float] | None = None,
    coord: str | list[str] = ["C", "G"],
    vmin: float = 0,
    vmax: float = 5.0,
) -> None:
    """Render the significance skymap in Mollweide projection and save it to a PNG.

    Pixels equal to ``hp.UNSEEN`` are masked before plotting. The figure is
    saved to ``outdir/{outname}_2d.png``.

    :param sig_map: full-sky significance map in Gaussian sigmas. Out-of-FOV
        pixels must be set to ``hp.UNSEEN``.
    :type sig_map: numpy.ndarray
    :param outname: filename stem used to construct the output path
    :type outname: str
    :param outdir: directory where the figure will be saved
    :type outdir: pathlib.Path
    :param start_time: approximate start of the observation window, in MJD.
        Shown in the title.
    :type start_time: float
    :param stop_time: approximate end of the observation window, in MJD.
        Shown in the title.
    :type stop_time: float
    :param rot: rotation applied to the map before projection, passed directly
        to ``healpy.mollview`` as longitude, latitude, and psi in degrees.
        Defaults to ``None``.
    :type rot: float, list[float], or None
    :param coord: coordinate system chain for the map. ``["C", "G"]``
        transforms from equatorial to galactic before plotting. Defaults to
        ``["C", "G"]``.
    :type coord: str or list[str]
    :param vmin: lower bound of the colorbar, in sigma. Defaults to ``0``.
    :type vmin: float
    :param vmax: upper bound of the colorbar, in sigma. Defaults to ``5.0``.
    :type vmax: float
    :returns: None
    :rtype: None
    """
    sig_map_masked = hp.ma(sig_map)
    sig_map_masked.mask = sig_map == hp.UNSEEN
    fig = plt.figure(figsize=(14, 7))

    hp.mollview(
        sig_map_masked,
        fig=fig,
        rot=rot,
        coord=coord,
        unit=r"$\sigma$",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="RdBu_r",
        min=vmin,
        max=vmax,
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_h2d(
    sig_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    ra_lim: list[float] | None = None,
    dec_lim: list[float] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render the TS skymap in Mollweide projection and save to a PNG file.

    ``hp.UNSEEN`` pixels are masked before plotting.  The figure is saved to
    ``outdir/{outname}_2d.png``.

    :param ts_map: full-sky TS map; out-of-FOV pixels must be set to ``hp.UNSEEN``
    :param outname: filename stem used to construct the output path
    :param outdir: directory where the figure will be saved
    :param start_time: approximate start of the observation window [MJD], shown in title
    :param stop_time: approximate end of the observation window [MJD], shown in title
    :param ra_lim: limtis of RA axis (deg)
    :param dec_lim: limtis of DEC axis (deg)
    :param vmin: lower bound of the colorbar; defaults to the data minimum
    :param vmax: upper bound of the colorbar; defaults to the data maximum
    """
    _display_h2d(
        sig_map,
        outname,
        outdir,
        start_time,
        stop_time,
        ra_lim,
        dec_lim,
        vmin,
        vmax,
        r"$\sigma_\text{ARU}$",
    )


def display_sig_source(
    sig_map_file: Path,
    outdir: Path,
    ra: float = 83.63,
    dec: float = 22.02,
    source_name: str = "Crab",
    **catalog_args: list[str] | list[float],
) -> None:
    """Render a 10 by 10 degree Cartesian cutout of the significance map around a source.

    The function reads the significance map and the ``STARTMJD`` metadata
    from ``sig_map_file``, reprojects the region with ``healpy.cartview`` at
    NSIDE 1024 in equatorial coordinates, and renders it with a custom gamma
    color map. The figure is saved to
    ``outdir/{sig_map_file.stem}_{source_name}_cart.png``.

    When catalog arguments are supplied, sources that fall inside the cutout
    are overlaid as markers with labels. Their significance is logged at INFO
    level.

    :param sig_map_file: path to the FITS file holding the all-sky
        significance map
    :type sig_map_file: pathlib.Path
    :param outdir: directory where the figure will be saved
    :type outdir: pathlib.Path
    :param ra: right ascension of the target source in J2000, in degrees.
        Defaults to ``83.63``, the Crab.
    :type ra: float
    :param dec: declination of the target source in J2000, in degrees.
        Defaults to ``22.02``, the Crab.
    :type dec: float
    :param source_name: display name of the target source. Used in the figure
        title and the output filename. Defaults to ``"Crab"``.
    :type source_name: str
    :param catalog_args: optional keyword arguments for overlaying additional
        sources. Expected keys are ``sources`` (list of source name strings),
        ``source_ras`` (list of RA values in degrees), and ``source_decs``
        (list of Dec values in degrees). Sources outside the cutout window
        are skipped silently.
    :type catalog_args: list[str] or list[float]
    :returns: None
    :rtype: None
    """
    from astropy.io import fits

    with fits.open(sig_map_file) as hdul:
        header = hdul[0].header  # pyright: ignore
        start_mjd: float = header["STARTMJD"]

    # NOTE: the healpy convention requires the range of longitudes to be between
    # [-180., 180.]. That is, for any right ascencion value above 180, subtract 360
    # to ensure the same convention.
    lon = (ra - 360.0) if ra > 180.0 else ra
    sigmap = hp.read_map(sig_map_file, field=0)
    sigmap_nside = hp.get_nside(sigmap)

    lonra: list[float] = [lon - 5.0, lon + 5.0]
    latra: list[float] = [dec - 5.0, dec + 5.0]

    # pix_at_source = hp.ang2pix(sigmap_nside, lon, dec, lonlat=True)

    sigmap_arr = hp.cartview(
        sigmap,
        coord="C",
        unit="sigma",
        xsize=180,
        ysize=180,
        lonra=lonra,
        latra=latra,
        nest=False,
        return_projected_map=True,
    )

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)

    roi_sig = ax.imshow(
        sigmap_arr,
        cmap=gamma_color_map(),
        extent=(lonra[1], lonra[0], latra[0], latra[1]),
        vmin=0.0,
        vmax=5.0,
        interpolation="bilinear",
        aspect="equal",
    )

    # NOTE: add source labels only if the catalog file is provided
    if catalog_args:
        ra_pos: list[float] = catalog_args["source_ras"]  # ty: ignore[invalid-assignment]
        dec_pos: list[float] = catalog_args["source_decs"]  # ty: ignore[invalid-assignment]
        src_names: list[str] = catalog_args["sources"]  # ty: ignore[invalid-assignment]

        for src_name, src_ra, src_dec in zip(src_names, ra_pos, dec_pos):
            lon = (src_ra - 360.0) if src_ra > 180.0 else src_ra

            # only plot the sources that are within the vicinity of the source
            if (lon < lonra[1] and lon > lonra[0]) and (
                src_dec > latra[0] and src_dec < latra[1]
            ):
                ax.scatter(
                    lon, src_dec, marker="P", edgecolor="white", facecolor="black", s=120
                )
                ax.text(
                    lon + 0.25,
                    src_dec + 0.25,
                    src_name,
                    color="white",
                    rotation=30,
                    fontdict={"size": 14, "weight": "bold"},
                    path_effects=[pe.withStroke(linewidth=3, foreground="black")],
                )

                # retrieve the significance at the current sky position
                pix_at_source = hp.ang2pix(sigmap_nside, lon, src_dec, lonlat=True)
                logger.info(
                    f"Significance at source: {sigmap[pix_at_source]} for MJD: {start_mjd:.2f}"
                )

    # adjust some parameters for better readibility
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.set_xlabel(r"$\alpha$", fontsize=16)
    ax.set_ylabel(r"$\delta$", fontsize=16)
    ax.set_title(f"{source_name} [T: {start_mjd:.2f} MJD]", fontsize=18)

    # Control the appearance of the colorbar
    cbar = plt.colorbar(roi_sig, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(r"$\sigma$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    outmap_name = sig_map_file.stem.split(".fits")
    logger.info("Saving %s", outdir / f"{outmap_name[0]}_{source_name}_cart.png")
    fig.savefig(outdir / f"{outmap_name[0]}_{source_name}_cart.png", dpi=300)

    # close some figures to prevent high memory usage
    plt.close(fig)


def display_sig_source_h2d(
    hist_map_file: Path,
    outdir: Path,
    ra: float,
    dec: float,
    source_name: str = "source",
    half_size: float = 5.0,
    vmin: float | None = None,
    vmax: float | None = None,
    **catalog_args,
) -> None:
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS

    with fits.open(hist_map_file) as hdul:
        header = hdul[0].header
        start_mjd: float = header["STARTMJD"]
        data = np.asarray(hdul[0].data, dtype=float)
        full_wcs = WCS(header).celestial  # drop any degenerate axes

    ny, nx = data.shape

    if "RA" in full_wcs.wcs.ctype[0].upper():
        # Determine the RA range the WCS actually covers
        corners = full_wcs.calc_footprint()
        ra_lo, ra_hi = np.nanmin(corners[:, 0]), np.nanmax(corners[:, 0])
        if ra_lo >= 0.0 and ra_hi <= 360.5:
            ra = ra % 360.0  # map is [0, 360)
        elif ra_lo >= -180.5 and ra_hi <= 180.5:
            ra = ((ra + 180.0) % 360.0) - 180.0  # map is [-180, 180)

    center = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")

    px, py = full_wcs.all_world2pix(center.ra.deg, center.dec.deg, 0)
    logger.debug(
        "Source (%.4f, %.4f) -> pixel (%.2f, %.2f) on shape (%d, %d)",
        ra,
        dec,
        px,
        py,
        ny,
        nx,
    )

    if not np.isfinite(px) or not np.isfinite(py):
        raise ValueError(
            f"WCS projection of ({ra:.3f}, {dec:.3f}) returned NaN. "
            f"CTYPE={full_wcs.wcs.ctype}. Is this really a CAR map?"
        )

    if "RA" in full_wcs.wcs.ctype[0].upper():
        half_px_x = abs(half_size / full_wcs.wcs.cdelt[0])
        half_px_y = abs(half_size / full_wcs.wcs.cdelt[1])
    else:
        half_px_x = half_px_y = abs(half_size / max(abs(full_wcs.wcs.cdelt)))

    if not (-half_px_x <= px <= nx + half_px_x and -half_px_y <= py <= ny + half_px_y):
        corners = full_wcs.calc_footprint()
        raise ValueError(
            f"Source ({ra:.3f}, {dec:.3f}) maps to pixel ({px:.1f}, {py:.1f}), "
            f"which is outside the map [{nx} x {ny}]. "
            f"Map footprint RA=[{corners[:, 0].min():.2f}, {corners[:, 0].max():.2f}], "
            f"DEC=[{corners[:, 1].min():.2f}, {corners[:, 1].max():.2f}]. "
            f"Check RA convention and the save_th2d arguments."
        )

    cutout = Cutout2D(
        data,
        center,
        (2 * half_size * u.deg, 2 * half_size * u.deg),
        wcs=full_wcs,
        mode="partial",
        fill_value=np.nan,
    )

    cutout_data = cutout.data
    ny, nx = cutout_data.shape

    (ra_bl, dec_bl), (ra_tr, dec_tr) = cutout.wcs.all_pix2world(
        [[-0.5, -0.5], [nx - 0.5, ny - 0.5]], 0
    )

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)

    cmap = gamma_color_map()
    cmap.set_bad("white", 1.0)

    if ra_bl < ra_tr:
        display_data = cutout_data[:, ::-1]
        extent = (ra_tr, ra_bl, dec_bl, dec_tr)
    else:
        display_data = cutout_data
        extent = (ra_bl, ra_tr, dec_bl, dec_tr)

    interp = "nearest" if np.any(~np.isfinite(display_data)) else "bilinear"

    roi_sig = ax.imshow(
        display_data,
        origin="lower",
        cmap=cmap,
        extent=extent,
        vmin=vmin,
        vmax=vmax,
        interpolation=interp,
        aspect="equal",
    )

    if catalog_args:
        ra_pos: list[float] = catalog_args["source_ras"]
        dec_pos: list[float] = catalog_args["source_decs"]
        src_names: list[str] = catalog_args["sources"]

        for src_name, src_ra, src_dec in zip(src_names, ra_pos, dec_pos):
            if not (
                min(ra_bl, ra_tr) <= src_ra <= max(ra_bl, ra_tr)
                and dec_bl <= src_dec <= dec_tr
            ):
                continue

            ax.scatter(
                src_ra, src_dec, marker="P", edgecolor="white", facecolor="black", s=120
            )
            ax.text(
                src_ra + 0.25,
                src_dec + 0.25,
                src_name,
                color="white",
                rotation=30,
                fontdict={"size": 14, "weight": "bold"},
                path_effects=[pe.withStroke(linewidth=3, foreground="black")],
            )

            px, py = full_wcs.all_world2pix(src_ra, src_dec, 0)
            pix_val = data[int(round(py)), int(round(px))]
            logger.info(
                f"Value at source {src_name}: {pix_val:.3f} for MJD: {start_mjd:.2f}"
            )

    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.set_xlabel(r"$\alpha$", fontsize=16)
    ax.set_ylabel(r"$\delta$", fontsize=16)
    ax.set_title(f"{source_name} [T: {start_mjd:.2f} MJD]", fontsize=18)

    cbar = plt.colorbar(roi_sig, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(r"$\sigma$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    outmap_name = hist_map_file.stem.split(".fits")
    outfile = outdir / f"{outmap_name[0]}_{source_name}_cart.png"
    logger.info("Saving %s", outfile)
    fig.savefig(outfile, dpi=300)

    plt.close(fig)
