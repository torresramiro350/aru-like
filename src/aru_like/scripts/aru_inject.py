"""aruinject — ARU sensitivity study via Poisson realizations.

Workflow
--------
1. Read the short-term smoothed maptree, long-term smoothed maptree, and the
   original (unsmoothed) long-term maptree.
2. Estimate the expected counts as
   ``lt_original_data * (st_bkg_smooth / lt_bkg_smooth)``.
3. For each trial, draw a Poisson realization of those unsmoothed expected
   counts, smooth the realization through the C++ top-hat kernel, and
   compute the ARU TS and significance maps.
4. Record the per-trial maximum significance for downstream sensitivity
   analysis.
"""

import argparse
import collections
from pathlib import Path

import numpy as np

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import get_logger
from aru_like.maptrees import load_maphd5_data, load_maptree_data
from aru_like.response import (
    get_all_dec_bins,
    get_psf_containment_radii,
    get_psf_containment_radii_single_dec_bin,
)
from aru_like.sigmaps import (
    build_exp_counts_maptree,
    display_trial_distribution,
    run_aru_trials,
)
from aru_like.smoothing import read_smoothed_map
from aru_like.typing import MaptreeContainer
from aru_like.typing.types_catalog import ndarrf64

logger = get_logger(__name__)


def _load_maptree(path: Path, bin_ids: list[str]) -> MaptreeContainer:
    """Load selected bins from a ROOT or HDF5 maptree into a MaptreeContainer."""
    container: MaptreeContainer = collections.OrderedDict()
    is_root = path.name.lower().endswith(".root")
    for bin_id in bin_ids:
        if is_root:
            data_map, bkg_map = load_maptree_data(path, bin_id)
        else:
            data_map, bkg_map = load_maphd5_data(path, bin_id)
        container[bin_id] = collections.OrderedDict({"data": data_map, "bkg": bkg_map})
    return container


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ARU sensitivity study: Poisson draw → smooth → TS + significance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # TODO: add energy-maps convention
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
        "input_map_long_term",
        type=Path,
        help="Original (unsmoothed) long-term maptree (ROOT or HDF5).",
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
    parser.add_argument("--n-trials", type=int, default=500)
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
        "--nworkers", type=int, default=1, help="Number of OpenMP threads for smoothing"
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path.cwd(), help="Output path to trial maps"
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    logger.info("Reading short-term smoothed maptree")
    short_meta, short_maptree = read_smoothed_map(args.input_smoothed_map_short_term)
    logger.info("Reading long-term smoothed maptree")
    _, long_maptree = read_smoothed_map(args.input_smoothed_map_long_term)

    all_bins = list(args.low_bins) + list(args.high_bins)
    logger.info("Reading long-term original maptree")
    lt_original = _load_maptree(args.input_map_long_term, all_bins)

    logger.info("Building expected-counts maptree from original long-term data")
    exp_counts_maptree, bin_id_list = build_exp_counts_maptree(
        short_maptree,
        long_maptree,
        args.low_bins,
        args.high_bins,
        long_term_maptree=lt_original,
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
        for bin_id in bin_id_list:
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
        all_dec_bins = get_all_dec_bins(int(short_meta["nside"]), lower_edges)
        for bin_id in bin_id_list:
            key = bin_id if bin_id in _radii_from_response else bin_id.zfill(2)
            if key not in _radii_from_response:
                raise ValueError(
                    f"PSF radius not found in response file for bin '{bin_id}'. "
                    f"Available keys: {list(_radii_from_response)[:10]}"
                )
            psf_radii_rad[bin_id] = _radii_from_response[key][all_dec_bins]

    header_meta = {
        "STARTMJD": float(short_meta["startmjd"]),
        "STOPMJD": float(short_meta["stopmjd"]),
        "NTRANSITS": float(short_meta["ntransits"]),
        "NSIDE": int(short_meta["nside"]),
    }

    name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info(f"Running {args.n_trials} ARU trials")
    per_trial = run_aru_trials(
        exp_counts_maptree=exp_counts_maptree,
        bin_id_list=bin_id_list,
        n_trials=args.n_trials,
        psf_radii_rad=psf_radii_rad,
        dec_min_deg=args.dec_min,
        dec_max_deg=args.dec_max,
        header_meta=header_meta,
    )

    out_path = args.outdir / f"aru_trials_{name}.fits"
    per_trial.write(out_path, format="fits", overwrite=True)
    logger.info(f"Saved {out_path}")

    max_sigmas = np.asarray(per_trial["max_sigma"], dtype=np.float64)
    logger.info(
        f"max_sigma: mean={max_sigmas.mean():.3f}, "
        f"median={np.median(max_sigmas):.3f}, "
        f"p99={np.percentile(max_sigmas, 99):.3f}"
    )

    fig = display_trial_distribution(per_trial["max_sigma"])
    fig.savefig(args.outdir / "aru_trials_distribution.png", dpi=300)

    logger.info("Done")
