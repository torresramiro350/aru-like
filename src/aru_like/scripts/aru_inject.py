"""aruinject — source injection study for FDR / detection efficiency.

For each trial, draw one null realization, then for every flux on the grid
inject a point-source-like excess at a uniformly random in-FOV position,
rerun TS + significance + blind_search, and tag candidates as TP / FP based
on their separation from the injection.
"""

import argparse
from pathlib import Path

import numpy as np

from aru_like.logging import get_logger
from aru_like.sigmaps import (
    build_exp_counts_maptree,
    plot_efficiency_vs_flux,
    plot_position_recovery,
    run_injection_trials,
)
from aru_like.smoothing import read_smoothed_map

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Injection / FDR study of the aru-like blind search."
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
    parser.add_argument("--n-trials", type=int, default=500)
    parser.add_argument(
        "--flux-grid",
        type=float,
        nargs="+",
        required=True,
        help=(
            "Injected amplitude per smoothed pixel (counts/pixel) inside the "
            "PSF disc. Each value gets one injection per trial."
        ),
    )
    parser.add_argument(
        "--psf-radius-deg",
        type=float,
        default=0.5,
        help="Radius of the top-hat disc used to mock the PSF-smoothed source.",
    )
    parser.add_argument(
        "--match-radius-deg",
        type=float,
        default=0.5,
        help="A candidate within this radius of the injection counts as a TP.",
    )
    parser.add_argument(
        "--dec-min", type=float, required=True, help="FOV lower declination [deg]."
    )
    parser.add_argument(
        "--dec-max", type=float, required=True, help="FOV upper declination [deg]."
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=5.0,
        help="Significance threshold for the blind_search candidate list.",
    )
    parser.add_argument(
        "--min-separation-deg",
        type=float,
        default=1.0,
        help="Minimum angular separation between candidates after dedup.",
    )
    parser.add_argument(
        "--bin-weight",
        nargs=2,
        action="append",
        metavar=("BIN_ID", "WEIGHT"),
        help=(
            "Per-bin injection weight, e.g. `--bin-weight 5 1.0 --bin-weight 6 0.5`. "
            "Bins not listed get weight 1.0."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path.cwd())
    parser.add_argument("--figs", action="store_true")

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

    bin_weights: dict[str, float] | None = None
    if args.bin_weight:
        bin_weights = {b: 1.0 for b in bin_id_list}
        for bin_id, w in args.bin_weight:
            bin_weights[bin_id] = float(w)
        logger.info(f"Per-bin injection weights: {bin_weights}")

    header_meta = {
        "STARTMJD": float(short_meta["startmjd"]),
        "STOPMJD": float(short_meta["stopmjd"]),
        "NTRANSITS": float(short_meta["ntransits"]),
        "NSIDE": int(short_meta["nside"]),
    }

    name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info(
        f"Running {args.n_trials} injection trials across {len(args.flux_grid)} fluxes"
    )
    table = run_injection_trials(
        exp_counts_maptree=exp_counts_maptree,
        bin_id_list=bin_id_list,
        n_trials=args.n_trials,
        flux_grid=list(args.flux_grid),
        psf_radius_deg=args.psf_radius_deg,
        match_radius_deg=args.match_radius_deg,
        dec_min_deg=args.dec_min,
        dec_max_deg=args.dec_max,
        detection_threshold=args.detection_threshold,
        min_separation_deg=args.min_separation_deg,
        seed=args.seed,
        bin_weights=bin_weights,
        header_meta=header_meta,
    )

    out_path = args.outdir / f"injection_results_{name}.fits"
    table.write(out_path, format="fits", overwrite=True)
    logger.info(f"Saved {out_path}")

    fluxes_arr = np.asarray(table["flux"], dtype=np.float64)
    detected_arr = np.asarray(table["detected"], dtype=bool)
    sep_arr = np.asarray(table["sep_deg"], dtype=np.float64)
    n_false_arr = np.asarray(table["n_false_alarms"], dtype=np.int64)

    logger.info("Per-flux summary:")
    for f in sorted(set(args.flux_grid)):
        mask = fluxes_arr == f
        n = int(mask.sum())
        n_det = int(detected_arr[mask].sum())
        eff = n_det / n if n else 0.0
        false_total = int(n_false_arr[mask].sum())
        fdr = false_total / max(n_det + false_total, 1)
        logger.info(
            f"  flux={f:g}: eff={eff:.3f} ({n_det}/{n}), "
            f"false_alarms={false_total}, FDR={fdr:.3f}"
        )

    if args.figs:
        plot_efficiency_vs_flux(fluxes_arr, detected_arr, args.outdir, name)
        plot_position_recovery(fluxes_arr, sep_arr, args.outdir, name)

    logger.info("Done")
