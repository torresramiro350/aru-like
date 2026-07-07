"""Plotting helpers for FAR / FDR ensemble products built by `trials`."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy import stats
from scipy.stats import norm

from aru_like.typing.types_catalog import ndarri64

from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


def plot_far_curve(
    thresholds: ndarrf64,
    n_below_threshold: ndarri64,
    n_trials: int,
    transits_per_trial: float | None = None,
    mark_thresholds: list[float] | None = None,
    show_ci: bool = True,
) -> "Figure":
    """Plot the false-alarm rate (FAR) vs significance threshold.

    Assumes one test statistic per trial (e.g. the maximum ARU significance
    found anywhere in a single Monte Carlo realization of the null
    hypothesis), so trials are i.i.d. and binomial statistics on the FAR are
    valid without an effective-trials correction.

    Always overlays the single-trial Gaussian tail probability
    (``scipy.stats.norm.sf``) as a reference curve, consistent with the
    no-effective-trials-correction assumption above.

    :param thresholds: significance thresholds (sigma) at which the FAR is
        evaluated. Must be strictly increasing.
    :param n_below_threshold: per-threshold count of trials whose maximum
        significance is at or below that threshold, e.g. from
        ``np.searchsorted(sorted_max_sigma, thresholds, side="right")``.
    :param n_trials: total number of Monte Carlo trials used to normalise the
        FAR; also the binomial sample size for the confidence band.
    :param transits_per_trial: number of sky transits per trial. When
        positive, adds a twin y-axis showing the FAR rescaled to candidates
        per transit.
    :param mark_thresholds: optional sigma values to mark with vertical
        reference lines (e.g. an analysis's adopted detection threshold);
        also logged at INFO level with their empirical FAR.
    :param show_ci: overlay a 68% Wilson score confidence band on the
        empirical FAR, using ``n_trials`` as the binomial sample size.
    :raises ValueError: if ``thresholds``/``n_below_threshold`` shapes
        mismatch, ``thresholds`` is not strictly increasing, or
        ``n_trials <= 0``.
    :return: a matplotlib ``figure``.
    """
    thr = np.asarray(thresholds, dtype=float)
    n_below = np.asarray(n_below_threshold, dtype=float)

    if thr.shape != n_below.shape:
        raise ValueError(
            f"thresholds and n_below_threshold must match shapes, got "
            f"{thr.shape} vs {n_below.shape}"
        )
    if np.any(np.diff(thr) <= 0):
        raise ValueError("thresholds must be strictly increasing")
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")

    n_exceed = n_trials - n_below
    far = n_exceed / n_trials
    mc_floor = 1.0 / n_trials

    if mark_thresholds is not None:
        for t in mark_thresholds:
            idx = np.searchsorted(thresholds, t, side="left")
            if idx >= len(thresholds):
                idx = len(thresholds) - 1
            empirical_far = far[idx]
            logger.info(f"False alarm rate for {t} is: {empirical_far}")

    fig, ax = plt.subplots(figsize=(7, 5))

    # Plot empirical MC rate, clipping 0 counts to the resolution floor
    ax.plot(
        thr,
        np.clip(far, mc_floor, None),
        "-",
        color="#0072B2",
        linewidth=2,
        label="Empirical (MC)",
    )

    if show_ci:
        # Wilson score interval, valid even as far -> 0 (unlike normal approx).
        z = 1.0  # ~68% CI
        p = far
        denom = 1 + z**2 / n_trials
        centre = (p + z**2 / (2 * n_trials)) / denom
        halfwidth = (
            z * np.sqrt(p * (1 - p) / n_trials + z**2 / (4 * n_trials**2)) / denom
        )
        lo = np.clip(centre - halfwidth, mc_floor, None)
        hi = np.clip(centre + halfwidth, mc_floor, None)
        ax.fill_between(
            thr, lo, hi, color="#0072B2", alpha=0.2, linewidth=0, label="68% Wilson CI"
        )

    # Shaded Monte Carlo sensitivity resolution limit
    ax.axhspan(0, mc_floor, color="grey", alpha=0.15, linewidth=0)
    ax.text(
        thr[0] + 0.05,
        mc_floor * 1.1,
        "Monte Carlo Resolution Limit",
        va="bottom",
        ha="left",
        fontsize=9,
        color="grey",
        style="italic",
    )

    # NOTE: visualizes the single-pixel probability under the null hypothesis
    # Helps visualize the expected false alarm rate per sky direction. Separation between
    # the null Gaussian distribution and the FAR curve shows the trial factor penalty
    ax.plot(thr, stats.norm.sf(thr), linestyle="--", color="black", label=r"Gaussian")

    # Threshold markers
    for m in mark_thresholds or ():
        ax.axvline(m, color="red", ls=":", lw=1.5, alpha=0.8)
        ax.text(
            m + 0.05,
            0.95,  # Placed neatly at the top of the axes
            rf"${m:g}\sigma$",
            color="red",
            fontsize=9,
            rotation=90,
            va="top",
            ha="left",
            transform=ax.get_xaxis_transform(),
            bbox={
                "boxstyle": "round,pad=0.2",
                "fc": "white",
                "ec": "none",
                "alpha": 0.7,
            },
        )

    ax.set_yscale("log")
    ax.set_xlabel(r"Significance threshold $(\sigma)$", fontsize=13)
    ax.set_ylabel("Per-trial False Alarm Rate", fontsize=13)

    # Stabilize display bounds
    ax.set_ylim(mc_floor * 0.2, 1.5)
    ax.grid(True, which="both", alpha=0.3, linestyle=":")
    ax.tick_params(axis="both", labelsize=11)
    ax.legend(fontsize=10, loc="upper left")

    # Linked secondary axis for transits
    if transits_per_trial is not None and transits_per_trial > 0:

        def forward(x):
            return x / transits_per_trial

        def inverse(x):
            return x * transits_per_trial

        ax2 = ax.secondary_yaxis("right", functions=(forward, inverse))
        ax2.set_ylabel("Candidates per transit", fontsize=13)
        ax2.tick_params(labelsize=11)

    fig.tight_layout()
    return fig


def plot_max_significance_distribution(
    max_sigmas: ndarrf64,
    cl: float = 0.95,
    threshold_lines: tuple[float, ...] | None = None,
) -> Figure:
    """Histogram and empirical survival function of the brightest per-trial
    candidate significance.

    Left panel: density histogram of ``max_sigmas`` with ``threshold_lines``
    marked. Right panel: the empirical survival function (via
    ``scipy.stats.ecdf``) with a Wilson score confidence band, on a log
    y-axis whose lower bound adapts to the ``1/N`` trial-count floor. Also
    logs, at INFO level, the empirical survival probability at each of
    ``threshold_lines``.

    :param max_sigmas: per-trial maximum significance values; non-finite
        entries are dropped before plotting.
    :param threshold_lines: sigma values marked on the histogram and reported,
        via the empirical survival function, as per-trial exceedance
        probabilities.
    :param cl: confidence level for the Wilson score interval drawn around
        the empirical survival function.
    :raises ValueError: if ``max_sigmas`` has no finite entries.
    :return: a matplotlib ``figure`` with the two panels described above.
    """

    finite = max_sigmas[np.isfinite(max_sigmas)]
    if finite.size == 0:
        logger.warning("plot_max_significance_distribution: no finite values")
        raise ValueError("No finite values found in the significance distribution!")

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))
    hist, edges = np.histogram(finite, bins="auto", density=True)

    # survival probability
    ecdf = stats.ecdf(finite)
    sf = ecdf.sf

    ax[0].stairs(hist, edges, fill=True, color="#56B4E9", label="Bkg Fluctuations")
    ax[0].stairs(hist, edges, color="#009E73", linewidth=2.0, linestyle="-")

    if threshold_lines is not None:
        for t in threshold_lines:
            logger.info(
                f"Survival probability for significance above {t:g} sigma is "
                f"{sf.evaluate(t):.3e}"
            )
            ax[0].axvline(t, color="#D55E00", linestyle="--", linewidth=1.2, alpha=0.6)
            ax[0].text(
                t,
                ax[0].get_ylim()[1] * 0.95,
                f"{t:g}",
                color="#D55E00",
                ha="center",
                va="top",
                fontsize=10,
            )

    ax[0].set_xlabel(r"Max. $\sigma_{\rm ARU}$")
    ax[0].set_ylabel("Density")
    ax[0].legend(fontsize=9)

    x_vals = sf.quantiles
    sf_vals = sf.probabilities
    sf.plot(color="black", label="Empirical SF", ax=ax[1])

    N = finite.size
    z = stats.norm.ppf(1 - (1 - cl) / 2)
    k = sf_vals * N
    denom = 1 + z**2 / N
    center = (k / N + z**2 / (2 * N)) / denom
    halfwidth = (z / denom) * np.sqrt((k / N) * (1 - k / N) / N + z**2 / (4 * N**2))
    lower = np.clip(center - halfwidth, 0, 1)
    upper = np.clip(center + halfwidth, 0, 1)

    cl_str = cl * 100.0
    ax[1].fill_between(
        x_vals,
        lower,
        upper,
        color="black",
        alpha=0.2,
        step="post",
        label=f"Wilson {cl_str:g}% CI",
    )
    ax[1].axhline(
        1 / N,
        color="gray",
        linestyle=":",
        linewidth=1,
        label=r"Floor (1/$N_{\rm trials}$)",
    )
    ax[1].set_yscale("log")
    ax[1].set_ylim(bottom=min(1e-3, 0.5 / N), top=1.1)
    ax[1].set_xlim(left=finite.min())
    ax[1].set_xlabel(r"Max. $\sigma_{\rm ARU}$")
    ax[1].set_ylabel("Survival Probability")
    ax[1].legend(fontsize=9)

    fig.tight_layout()
    return fig


def plot_null_sig_distribution(stacked_sigmas: ndarrf64) -> Figure:
    """Stacked per-pixel significance distribution from null trials vs N(0,1).

    Pools every finite pixel value across all null-hypothesis trials into one
    histogram, overlaid with a Gaussian fit to the pooled data and the
    standard normal for reference.

    :param stacked_sigmas: per-pixel significance values pooled across all
        null trials (e.g. every in-FOV pixel from every background-only
        significance map, concatenated).
    :param outdir: unlike the other ``plot_*`` helpers in this module, this
        parameter is currently unused — the figure is returned rather than
        saved to disk. Kept for signature parity.
    :param outname: unused, for the same reason as ``outdir``.
    :raises ValueError: if ``stacked_sigmas`` has no finite entries.
    :return: a matplotlib ``figure`` with the pooled histogram and the
        fitted/standard normal curves.
    """
    finite = stacked_sigmas[np.isfinite(stacked_sigmas)]
    if finite.size == 0:
        logger.warning("plot_null_sig_distribution: no finite values")
        raise ValueError("No finite values found in the significance distribution!")

    vals, vbins = np.histogram(finite, bins="auto", density=True)
    mu, sigma = norm.fit(finite)
    curve = np.linspace(finite.min(), finite.max(), 500)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.stairs(
        vals,
        vbins,
        fill=True,
        color="#56B4E9",
        alpha=0.5,
        linewidth=0,
        label=r"Null pixels: $\mu$=" + f"{mu:.2f}, " + r"$\sigma$=" + f"{sigma:.2f}",
    )
    ax.stairs(vals, vbins, fill=False, color="#0072B2", linewidth=1.2)
    ax.plot(
        curve,
        norm.pdf(curve),
        color="#D55E00",
        linewidth=2.0,
        linestyle="--",
        label=r"$\mathcal{N}(0,\,1)$",
    )
    ax.set_xlabel(r"Significance $(\sigma)$", fontsize=14)
    ax.set_ylabel("Probability density", fontsize=14)
    ax.set_yscale("log")
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(fontsize=11, frameon=True, framealpha=0.9)
    fig.tight_layout()

    return fig


# def plot_efficiency_vs_flux(fluxes: ndarrf64, detected: ndarrf64) -> Figure:
#     """Detection efficiency vs injected flux, with Wilson 1σ band.

#     Groups injections by their unique flux value and computes the fraction
#     detected at each, with a ~68% Wilson score interval (``z=1``) as the
#     uncertainty band. Saves the figure to
#     ``outdir/efficiency_{outname}.png`` and closes it.

#     :param fluxes: per-injection flux values (length N).
#     :param detected: per-injection boolean detected flag (length N).
#     :param outdir: directory the rendered PNG is written to.
#     :param outname: filename stem used to build the output path.
#     :return: a matplotlib ``figure`` with detection efficiency vs injected flux
#     """
#     fluxes = np.asarray(fluxes, dtype=float)
#     detected = np.asarray(detected, dtype=bool)
#     unique_fluxes = np.unique(fluxes)

#     eff = np.zeros(unique_fluxes.size)
#     eff_lo = np.zeros(unique_fluxes.size)
#     eff_hi = np.zeros(unique_fluxes.size)
#     counts = np.zeros(unique_fluxes.size, dtype=int)
#     for i, f in enumerate(unique_fluxes):
#         mask = fluxes == f
#         n = int(mask.sum())
#         k = int(detected[mask].sum())
#         counts[i] = n
#         p = k / n if n else 0.0
#         eff[i] = p
#         if n > 0:
#             # Wilson interval, z=1
#             z = 1.0
#             denom = 1.0 + z * z / n
#             center = (p + z * z / (2 * n)) / denom
#             half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
#             eff_lo[i] = max(0.0, center - half)
#             eff_hi[i] = min(1.0, center + half)

#     fig, ax = plt.subplots(figsize=(7, 5))
#     ax.fill_between(
#         unique_fluxes, eff_lo, eff_hi, color="#56B4E9", alpha=0.35, linewidth=0
#     )
#     ax.plot(unique_fluxes, eff, "o-", color="#0072B2", linewidth=2)
#     ax.set_xlabel("Injected flux (counts/pixel)", fontsize=14)
#     ax.set_ylabel("Detection efficiency", fontsize=14)
#     ax.set_ylim(-0.02, 1.02)
#     ax.grid(True, alpha=0.3)
#     ax.tick_params(axis="both", labelsize=12)
#     fig.tight_layout()

#     return fig


# def plot_position_recovery(fluxes: ndarrf64, sep_deg: ndarrf64) -> Figure:
#     """Box-style summary of position recovery accuracy per flux level.

#     Only injections with a successful match (finite ``sep_deg``) contribute.
#     Saves the figure to ``outdir/position_recovery_{outname}.png`` and closes
#     it.

#     :param fluxes: per-injection flux values (length N).
#     :param sep_deg: per-injection angular separation between the injected and
#         recovered source position [degrees]; non-finite entries mark a
#         failed match and are excluded.
#     :param outdir: directory the rendered PNG is written to.
#     :param outname: filename stem used to build the output path.
#     :return: a matplotlib ``figure`` with summary of position recovery accuracy per flux level.
#     """
#     fluxes = np.asarray(fluxes, dtype=float)
#     sep_deg = np.asarray(sep_deg, dtype=float)
#     unique_fluxes = np.unique(fluxes)

#     samples_per_flux: list[ndarrf64] = []
#     medians: list[float] = []
#     for f in unique_fluxes:
#         mask = (fluxes == f) & np.isfinite(sep_deg)
#         sample = sep_deg[mask]
#         samples_per_flux.append(sample)
#         medians.append(float(np.median(sample)) if sample.size else np.nan)

#     fig, ax = plt.subplots(figsize=(7, 5))
#     positions = np.arange(unique_fluxes.size)
#     nonempty = [(p, s) for p, s in zip(positions, samples_per_flux) if s.size > 0]
#     if nonempty:
#         ax.boxplot(
#             [s for _, s in nonempty],
#             positions=[p for p, _ in nonempty],
#             widths=0.6,
#             showfliers=False,
#             patch_artist=True,
#             boxprops={"facecolor": "#56B4E9", "alpha": 0.6},
#         )
#     ax.set_xticks(positions)
#     ax.set_xticklabels([f"{f:.3g}" for f in unique_fluxes])
#     ax.set_xlabel("Injected flux (counts/pixel)", fontsize=14)
#     ax.set_ylabel("Separation injection - recovered (deg)", fontsize=14)
#     ax.grid(True, axis="y", alpha=0.3)
#     ax.tick_params(axis="both", labelsize=12)
#     fig.tight_layout()
#     return fig
