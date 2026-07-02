"""Plotting helpers for FAR / FDR ensemble products built by `trials`."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import norm

from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


def plot_far_curve(
    thresholds: list[float],
    n_candidates_per_threshold: list[int],
    n_trials: int,
    transits_per_trial: float | None = None,
) -> Figure:
    """Plot the false-alarm rate (FAR) vs significance threshold.

    The FAR at each threshold is the fraction of trials whose maximum
    significance exceeds it: ``(n_trials - n_candidates_per_threshold) /
    n_trials``, plotted on a log y-axis. When ``transits_per_trial`` is given,
    also overlays candidates per transit on a twin y-axis.

    :param thresholds: significance thresholds (sigma) at which the FAR is
        evaluated.
    :param n_candidates_per_threshold: per-threshold count of trials whose
        maximum significance is at or below that threshold, e.g. from
        ``np.searchsorted(sorted_max_sigma, thresholds, side="right")``.
    :param n_trials: total number of Monte Carlo trials used to normalise the
        FAR.
    :param transits_per_trial: number of sky transits per trial. When
        positive, adds a twin y-axis showing the FAR rescaled to candidates
        per transit.
    :return: the FAR-vs-threshold figure.
    """
    thr = np.asarray(thresholds, dtype=float)
    far = (n_trials - np.asarray(n_candidates_per_threshold, dtype=float)) / float(
        n_trials
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(thr, np.clip(far, 1e-12, None), "o-", color="#0072B2", linewidth=2)
    ax.set_xlabel(r"Significance threshold $(\sigma)$", fontsize=14)
    ax.set_ylabel("Per-trial False Alarm Rate", fontsize=14)
    ax.grid(True, which="both", alpha=0.3)
    ax.tick_params(axis="both", labelsize=12)

    if transits_per_trial is not None and transits_per_trial > 0:
        ax2 = ax.twinx()
        ax2.set_yscale("log")
        ax2.set_ylim(np.asarray(ax.get_ylim()) / transits_per_trial)
        ax2.set_ylabel("Candidates per transit", fontsize=14)
        ax2.tick_params(axis="y", labelsize=12)
    return fig


def plot_max_significance_distribution(
    max_sigmas: ndarrf64,
    outdir: Path,
    outname: str,
    threshold_lines: tuple[float, ...] = (4.0, 5.0, 6.0, 7.0),
) -> None:
    """Histogram of the brightest per-trial candidate significance."""
    fig, ax = plt.subplots(figsize=(7, 5))
    finite = max_sigmas[np.isfinite(max_sigmas)]
    if finite.size == 0:
        logger.warning("plot_max_significance_distribution: no finite values")
        plt.close(fig)
        return

    ax.hist(
        finite,
        bins="auto",
        color="#56B4E9",
        alpha=0.7,
        edgecolor="#0072B2",
        linewidth=1.0,
    )
    for t in threshold_lines:
        ax.axvline(t, color="#D55E00", linestyle="--", linewidth=1.2, alpha=0.6)
        ax.text(
            t,
            ax.get_ylim()[1] * 0.95,
            f"{t:g}",
            color="#D55E00",
            ha="center",
            va="top",
            fontsize=10,
        )
    ax.set_xlabel(r"Max significance per trial $(\sigma)$", fontsize=14)
    ax.set_ylabel("Trials", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    fig.tight_layout()
    out = outdir / f"max_sigma_{outname}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_null_sig_distribution(
    stacked_sigmas: ndarrf64, outdir: Path, outname: str
) -> None:
    """Stacked per-pixel significance distribution from null trials vs N(0,1)."""
    finite = stacked_sigmas[np.isfinite(stacked_sigmas)]
    if finite.size == 0:
        logger.warning("plot_null_sig_distribution: no finite values")
        return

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
    out = outdir / f"null_sigdist_{outname}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_efficiency_vs_flux(
    fluxes: ndarrf64, detected: ndarrf64, outdir: Path, outname: str
) -> None:
    """Detection efficiency vs injected flux, with Wilson 1σ band.

    :param fluxes: per-injection flux values (length N).
    :param detected: per-injection boolean detected flag (length N).
    """
    fluxes = np.asarray(fluxes, dtype=float)
    detected = np.asarray(detected, dtype=bool)
    unique_fluxes = np.unique(fluxes)

    eff = np.zeros(unique_fluxes.size)
    eff_lo = np.zeros(unique_fluxes.size)
    eff_hi = np.zeros(unique_fluxes.size)
    counts = np.zeros(unique_fluxes.size, dtype=int)
    for i, f in enumerate(unique_fluxes):
        mask = fluxes == f
        n = int(mask.sum())
        k = int(detected[mask].sum())
        counts[i] = n
        p = k / n if n else 0.0
        eff[i] = p
        if n > 0:
            # Wilson interval, z=1
            z = 1.0
            denom = 1.0 + z * z / n
            center = (p + z * z / (2 * n)) / denom
            half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
            eff_lo[i] = max(0.0, center - half)
            eff_hi[i] = min(1.0, center + half)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(
        unique_fluxes, eff_lo, eff_hi, color="#56B4E9", alpha=0.35, linewidth=0
    )
    ax.plot(unique_fluxes, eff, "o-", color="#0072B2", linewidth=2)
    ax.set_xlabel("Injected flux (counts/pixel)", fontsize=14)
    ax.set_ylabel("Detection efficiency", fontsize=14)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=12)
    fig.tight_layout()
    out = outdir / f"efficiency_{outname}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_position_recovery(
    fluxes: ndarrf64, sep_deg: ndarrf64, outdir: Path, outname: str
) -> None:
    """Box-style summary of position recovery accuracy per flux level.

    Only injections with a successful match (finite `sep_deg`) contribute.
    """
    fluxes = np.asarray(fluxes, dtype=float)
    sep_deg = np.asarray(sep_deg, dtype=float)
    unique_fluxes = np.unique(fluxes)

    samples_per_flux: list[ndarrf64] = []
    medians: list[float] = []
    for f in unique_fluxes:
        mask = (fluxes == f) & np.isfinite(sep_deg)
        sample = sep_deg[mask]
        samples_per_flux.append(sample)
        medians.append(float(np.median(sample)) if sample.size else np.nan)

    fig, ax = plt.subplots(figsize=(7, 5))
    positions = np.arange(unique_fluxes.size)
    nonempty = [(p, s) for p, s in zip(positions, samples_per_flux) if s.size > 0]
    if nonempty:
        ax.boxplot(
            [s for _, s in nonempty],
            positions=[p for p, _ in nonempty],
            widths=0.6,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#56B4E9", "alpha": 0.6},
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{f:.3g}" for f in unique_fluxes])
    ax.set_xlabel("Injected flux (counts/pixel)", fontsize=14)
    ax.set_ylabel("Separation injection - recovered (deg)", fontsize=14)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="both", labelsize=12)
    fig.tight_layout()
    out = outdir / f"position_recovery_{outname}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")
