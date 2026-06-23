"""arufar — false-alarm-rate study for the blind search.

Generates `n_trials` background-only realizations by Poisson-resampling the
smoothed expected counts, runs the existing TS + significance + blind_search
pipeline on each, and produces a FAR-vs-threshold curve plus the
distribution of the brightest candidate per trial.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table

from aru_like.logging import get_logger
from aru_like.sigmaps import (
    build_exp_counts_maptree,
    plot_far_curve,
    plot_max_significance_distribution,
    plot_null_sig_distribution,
    poisson_sample_data,
    run_far_trials,
    ts_and_sig_from_data,
)
from aru_like.smoothing import read_smoothed_map

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="False-alarm-rate study of the aru-like blind search."
    )
    parser.add_argument(
        "input_smoothed_map_short_term",
        type=Path,
        help="Smoothed short-term maptree (HDF5).",
    )
    parser.add_argument(
        "input_smoothed_map_long_term",
        type=Path,
        help="Smoothed long-term maptree (HDF5).",
    )
    parser.add_argument(
        "--low-bins", dest="low_bins", type=str, nargs="+", required=True
    )
    parser.add_argument(
        "--high-bins", dest="high_bins", type=str, nargs="+", required=True
    )
    parser.add_argument(
        "--n-trials", type=int, default=1000, help="Number of null realizations."
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[3.0, 4.0, 5.0, 6.0, 7.0],
        help="Significance thresholds for the FAR curve.",
    )
    parser.add_argument(
        "--min-separation-deg",
        type=float,
        default=1.0,
        help="Minimum angular separation between candidates after dedup.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--figs",
        action="store_true",
        help="Generate FAR curve and max-sigma distribution figures.",
    )
    parser.add_argument(
        "--save-pixel-sigma",
        action="store_true",
        help=(
            "Also stack one extra null trial's in-FOV per-pixel significance "
            "distribution against N(0,1) (diagnostic only)."
        ),
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading short-term smoothed maptree")
    short_meta, short_maptree = read_smoothed_map(args.input_smoothed_map_short_term)
    logger.info("Reading long-term smoothed maptree")
    _, long_maptree = read_smoothed_map(args.input_smoothed_map_long_term)

    logger.info("Building expected-counts maptree")
    exp_counts_maptree, bin_id_list = build_exp_counts_maptree(
        short_maptree, long_maptree, args.low_bins, args.high_bins
    )

    header_meta = {
        "STARTMJD": float(short_meta["startmjd"]),
        "STOPMJD": float(short_meta["stopmjd"]),
        "NTRANSITS": float(short_meta["ntransits"]),
        "NSIDE": int(short_meta["nside"]),
    }

    name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info(f"Running {args.n_trials} FAR trials (seed={args.seed})")
    candidates, per_trial = run_far_trials(
        exp_counts_maptree=exp_counts_maptree,
        bin_id_list=bin_id_list,
        n_trials=args.n_trials,
        thresholds=list(args.thresholds),
        min_separation_deg=args.min_separation_deg,
        seed=args.seed,
        header_meta=header_meta,
    )

    cand_path = args.outdir / f"far_candidates_{name}.fits"
    if len(candidates) > 0:
        candidates.write(cand_path, format="fits", overwrite=True)
        logger.info(f"Saved {cand_path} ({len(candidates)} candidates)")
    else:
        logger.info("No candidates above the lowest threshold across all trials")

    pertrial_path = args.outdir / f"far_per_trial_{name}.fits"
    per_trial.write(pertrial_path, format="fits", overwrite=True)
    logger.info(f"Saved {pertrial_path}")

    summary_rows = []
    for t in args.thresholds:
        col = f"n_above_{t:g}sigma"
        total = int(np.sum(per_trial[col]))
        trials_with_any = int(np.sum(np.asarray(per_trial[col]) > 0))
        summary_rows.append(
            {
                "threshold": float(t),
                "n_candidates_total": total,
                "n_trials_with_any": trials_with_any,
                "far_per_trial": total / float(args.n_trials),
                "frac_trials_with_any": trials_with_any / float(args.n_trials),
            }
        )
    summary = Table(rows=summary_rows)
    summary["threshold"].unit = "sigma"
    summary.meta.update(header_meta)
    summary.meta["NTRIALS"] = int(args.n_trials)
    summary.meta["SEED"] = int(args.seed)
    summary_path = args.outdir / f"far_summary_{name}.fits"
    summary.write(summary_path, format="fits", overwrite=True)
    logger.info(f"Saved {summary_path}")
    logger.info("FAR summary:\n" + str(summary))

    if args.figs:
        plot_far_curve(
            thresholds=list(args.thresholds),
            n_candidates_per_threshold=[r["n_candidates_total"] for r in summary_rows],
            n_trials=args.n_trials,
            outdir=args.outdir,
            outname=name,
            transits_per_trial=float(short_meta["ntransits"]),
        )
        plot_max_significance_distribution(
            np.asarray(per_trial["max_sigma"], dtype=np.float64),
            args.outdir,
            name,
            threshold_lines=tuple(float(t) for t in args.thresholds),
        )

        if args.save_pixel_sigma:
            import healpy as hp

            rng = np.random.default_rng(args.seed + 10_000)
            data = poisson_sample_data(exp_counts_maptree, rng)
            _, sig_map = ts_and_sig_from_data(data, exp_counts_maptree, bin_id_list)
            valid = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
            plot_null_sig_distribution(valid, args.outdir, name)

    logger.info("Done")
