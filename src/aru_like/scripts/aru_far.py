"""arufar — false-alarm-rate study for the blind search.

Generates `n_trials` background-only realizations by Poisson-resampling the
smoothed expected counts, runs the existing TS + significance + blind_search
pipeline on each, and produces a FAR-vs-threshold curve plus the
distribution of the brightest candidate per trial.
"""

import argparse
import collections
from pathlib import Path

import numpy as np

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import get_logger
from aru_like.maptrees import (
    load_maphd5_data,
    load_maphd5_metadata,
    load_maptree_data,
    load_maptree_metadata,
)
from aru_like.response import (
    get_all_dec_bins,
    get_psf_containment_radii,
    get_psf_containment_radii_single_dec_bin,
)
from aru_like.sigmaps import run_aru_trials
from aru_like.sigmaps.far_figures import plot_far_curve
from aru_like.typing.types_catalog import MaptreeMetadataContainer, ndarrf64

logger = get_logger(__name__)


def _load_maptree(
    path: Path, bin_ids: list[str]
) -> tuple[MaptreeMetadataContainer, collections.OrderedDict[str, ndarrf64]]:
    """Load selected bins from a ROOT or HDF5 maptree into a MaptreeContainer."""
    container = collections.OrderedDict()
    is_root = path.name.lower().endswith(".root")
    if is_root:
        metadata = load_maptree_metadata(path)
    else:
        metadata = load_maphd5_metadata(path)
    for bin_id in bin_ids:
        if is_root:
            data_map, _ = load_maptree_data(path, bin_id)
        else:
            data_map, _ = load_maphd5_data(path, bin_id)
        # container[bin_id] = collections.OrderedDict({"data": data_map, "bkg": bkg_map})
        container[bin_id] = data_map
    return metadata, container


def main() -> None:
    parser = argparse.ArgumentParser(
        description="False-alarm-rate study of the aru-like blind search."
    )
    parser.add_argument(
        "expected_counts_map",
        type=Path,
        help="Expected short-term counts; used as the null hypothesis (ROOT or HDF5)",
    )
    parser.add_argument(
        "expected_counts_map_injected",
        type=Path,
        nargs="?",
        default=None,
        help=(
            "Expected short-term counts with source injection (ROOT or HDF5). "
            "If omitted, the null hypothesis map is Poisson-fluctuated each trial "
            "and used as the alternative hypothesis (background-only mode)."
        ),
    )
    parser.add_argument(
        "--response",
        type=Path,
        required=True,
        help="Detector response file (ROOT) used to derive per-bin PSF smoothing radii.",
    )
    parser.add_argument(
        "--low-bins", dest="low_bins", type=str, nargs="+", required=True
    )
    parser.add_argument(
        "--high-bins", dest="high_bins", type=str, nargs="+", required=True
    )
    parser.add_argument(
        "--dec-min", type=float, required=True, help="FOV lower declination [deg]."
    )
    parser.add_argument(
        "--dec-max", type=float, required=True, help="FOV upper declination [deg]."
    )
    parser.add_argument(
        "--dec",
        dest="source_declination",
        type=float,
        default=None,
        help="Optimal declination band value. "
        "Smoothing assumes a single the declination band to estimate the "
        "PSFs per bin according to the provided declination coordinate.",
    )
    parser.add_argument(
        "--n-trials", type=int, default=1000, help="Number of null realizations."
    )
    parser.add_argument(
        "--threshold-boundaries",
        dest="thresholds",
        type=float,
        nargs=2,
        default=[2, 6],
        help="Significance thresholds for the FAR curve.",
    )
    parser.add_argument(
        "--nworkers", type=int, default=1, help="Number of OpenMP threads for smoothing"
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path.cwd(),
        help="Output directory for the summary table, distribution plot, and (if "
        "--save-maps is set) per-trial sky maps.",
    )
    parser.add_argument(
        "--save-maps",
        dest="save_maps",
        action="store_true",
        default=False,
        help="Write per-trial TS and significance sky maps to --outdir. "
        "Produces 2 × n_trials gzip-compressed FITS files.",
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    all_bins = list(args.low_bins) + list(args.high_bins)

    logger.info("Reading null hypothesis map")
    metadata, original_exp_maptree = _load_maptree(args.expected_counts_map, all_bins)

    src_inj_exp_maptree = None
    if args.expected_counts_map_injected is not None:
        logger.info("Reading alternative hypothesis map")
        _, src_inj_exp_maptree = _load_maptree(
            args.expected_counts_map_injected, all_bins
        )

    src_dec = args.source_declination
    # Note: if the PSF is proven to not variate across the FOV, then a single declination band
    # is selected.
    psf_radii_rad: dict[str, float] | dict[str, ndarrf64] = {}
    if src_dec is not None:
        logger.info(
            f"Computing per-bin PSF radii from response file (mid-dec={src_dec:.1f} deg)"
        )
        _radii_from_response = get_psf_containment_radii_single_dec_bin(
            args.response, source_declination=src_dec
        )
        # Response files with numeric bin IDs zero-pad to two digits (e.g. "09");
        # CLI bin IDs may not be padded. Try both forms so the lookup is robust.
        for bin_id in all_bins:
            key = bin_id if bin_id in _radii_from_response else bin_id.zfill(2)
            if key not in _radii_from_response:
                raise ValueError(
                    f"PSF radius not found in response file for bin '{bin_id}'. "
                    f"Available keys: {list(_radii_from_response)[:10]}"
                )
            psf_radii_rad[bin_id] = float(_radii_from_response[key])
    else:
        logger.info("Computing per-pixel PSF radii from response file (all-sky mode)")
        _radii_from_response, lower_edges = get_psf_containment_radii(args.response)
        all_dec_bins = get_all_dec_bins(int(metadata["nside"]), lower_edges)
        for bin_id in all_bins:
            key = bin_id if bin_id in _radii_from_response else bin_id.zfill(2)
            if key not in _radii_from_response:
                raise ValueError(
                    f"PSF radius not found in response file for bin '{bin_id}'. "
                    f"Available keys: {list(_radii_from_response)[:10]}"
                )
            psf_radii_rad[bin_id] = _radii_from_response[key][all_dec_bins]  # ty:ignore[invalid-assignment, not-subscriptable]

    header_meta = {
        "STARTMJD": float(metadata["startmjd"]),
        "STOPMJD": float(metadata["stopmjd"]),
        "NTRANSITS": float(metadata["ntransits"]),
        "NSIDE": int(metadata["nside"]),
    }

    logger.info(f"Running {args.n_trials} ARU trials")
    per_trial = run_aru_trials(
        original_exp_maptree=original_exp_maptree,
        low_fhit_bins=args.low_bins,
        high_fhit_bins=args.high_bins,
        n_trials=args.n_trials,
        psf_radii_rad=psf_radii_rad,
        dec_min_deg=args.dec_min,
        dec_max_deg=args.dec_max,
        header_meta=header_meta,
        source_injected_exp_maptree=src_inj_exp_maptree,
        disable_progress=True,
        outdir_trial_maps=args.outdir if args.save_maps else None,
    )

    out_path = args.outdir / f"aru_far_bkg_only_ntrials_{args.n_trials}.fits"
    per_trial.write(out_path, format="fits", overwrite=True)
    logger.info(f"Saved {out_path}")

    # search for trials about threshold
    thresholds = np.linspace(args.thresholds[0], args.thresholds[1], 200)
    sorted_max_sigma = np.sort(np.asarray(per_trial["max_sigma"]))
    below_threshold = np.searchsorted(sorted_max_sigma, thresholds, side="right")
    fig = plot_far_curve(
        thresholds=thresholds,
        n_below_threshold=below_threshold,
        n_trials=len(sorted_max_sigma),
        transits_per_trial=header_meta["NTRANSITS"],
    )

    out = args.outdir / f"far_curve_ntrials_{len(sorted_max_sigma)}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    logger.info(f"Saved {out}")

    logger.info("Done")
