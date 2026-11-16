"""arutrials — ARU trial runner for background studies and sensitivity estimates.

Accepts one or two pre-computed expected-counts maps and runs Monte Carlo
trials to characterise the TS / significance distribution.

Workflow
--------
1. Load the null hypothesis expected-counts map (required).
2. Optionally load a second expected-counts map that encodes a signal
   injection on top of the background.
3. Smooth the null hypothesis map once; it is held fixed for all trials.
4. Per trial:
   a. **Background-only mode** (no injection map): Poisson-fluctuate the
      unsmoothed null map and smooth the result → alternative hypothesis.
   b. **Injection mode** (injection map provided): Poisson-fluctuate the
      unsmoothed injection map and smooth the result → alternative hypothesis.
5. Compute the ARU TS and significance maps from the fixed null and the
   per-trial alternative.
6. Record the per-trial maximum significance for downstream analysis.
7. Optionally write the per-trial TS and significance sky maps to disk
   (enabled with ``--save-maps``).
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
    load_lhaasomap_data,
    load_lhaasomap_metadata,
)
from aru_like.response import (
    get_all_dec_bins,
    get_psf_containment_radii,
    get_psf_containment_radii_single_dec_bin,
)
from aru_like.sigmaps import plot_max_significance_distribution, run_aru_trials
from aru_like.sigmaps.far_figures import plot_far_curve
from aru_like.typing.types_catalog import (
    ExpCountsMaptreeContainer,
    MaptreeMetadataContainer,
    ndarrf64,
)

logger = get_logger(__name__)


def _is_lhaaso(path: Path) -> bool:
    import uproot as up
    try:
        with up.open(path, handler=up.MemmapSource) as f:
            return any(k.startswith("hon_") for k in f.keys())
    except (FileNotFoundError, OSError, up.DeserializationError):
        return False


def _load_maptree(
    path: Path, bin_ids: list[str]
) -> tuple[MaptreeMetadataContainer, ExpCountsMaptreeContainer]:
    """Load selected bins from a ROOT or HDF5 maptree into a MaptreeContainer."""
    container = collections.OrderedDict()
    is_root = path.name.lower().endswith(".root")
    is_lhaaso = _is_lhaaso(path)
    if is_root:
        if is_lhaaso:
            metadata = load_lhaasomap_metadata(path)
        else:
            metadata = load_maptree_metadata(path)
    else:
        metadata = load_maphd5_metadata(path)
    for bin_id in bin_ids:
        if is_root:
            if is_lhaaso:
                data_map, _ = load_lhaasomap_data(path, bin_id)
            else:
                data_map, _ = load_maptree_data(path, bin_id)
        else:
            data_map, _ = load_maphd5_data(path, bin_id)
        # container[bin_id] = collections.OrderedDict({"data": data_map, "bkg": bkg_map})
        container[bin_id] = data_map
    return metadata, container


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ARU sensitivity study: Poisson draw → smooth → TS + significance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # TODO: add energy-maps convention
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
    parser.add_argument(
        "--cl",
        default=0.90,
        dest="confidence_level",
        help="Specify the confidence level of survival function as function of maximum significance. "
        "Must be in the range of [0, 1]",
    )
    parser.add_argument(
        "--far",
        action="store_true",
        default=False,
        help="Also compute and plot the FAR-vs-threshold curve.",
    )
    parser.add_argument(
        "--threshold-boundaries",
        dest="thresholds",
        type=float,
        nargs=2,
        default=[2, 6],
        help="Significance thresholds for the FAR curve (only used with --far).",
    )

    subparsers = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    subparsers.required = True

    # Use fhit maps
    fhit_parser = subparsers.add_parser(
        "fhit-maps",
        help="Use fhit convention",
        parents=[parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    fhit_parser.add_argument(
        "--low-bins", dest="low_bins", type=str, nargs="+", required=True
    )
    fhit_parser.add_argument(
        "--high-bins", dest="high_bins", type=str, nargs="+", required=True
    )

    lhaaso_parser = subparsers.add_parser(
        "lhaaso-maps",
        help="Use LHAASO layout",
        parents=[parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    lhaaso_parser.add_argument(
        "--fhit-bins",
        dest="fhit_bins",
        type=str,
        nargs="+",
        required=True,
        help="fHit bins",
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
    psf_radii_rad: dict[str, float] | dict[str, ndarrf64] = collections.OrderedDict()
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
            key = (
                bin_id
                if bin_id in _radii_from_response.dec_bin_containment_map
                else bin_id.zfill(2)
            )
            if key not in _radii_from_response.dec_bin_containment_map:
                raise ValueError(
                    f"PSF radius not found in response file for bin '{bin_id}'. "
                    f"Available keys: {list(_radii_from_response.dec_bin_containment_map.keys())[:10]}"
                )
            psf_radii_rad[bin_id] = float(
                _radii_from_response.dec_bin_containment_map[key]
            )
    else:
        logger.info("Computing per-pixel PSF radii from response file (all-sky mode)")
        _radii_from_response = get_psf_containment_radii(args.response)
        all_dec_bins = get_all_dec_bins(metadata.nside, _radii_from_response.lower_edges)
        for bin_id in all_bins:
            key = (
                bin_id
                if bin_id in _radii_from_response.dec_bin_containment_map
                else bin_id.zfill(2)
            )
            if key not in _radii_from_response.dec_bin_containment_map:
                raise ValueError(
                    f"PSF radius not found in response file for bin '{bin_id}'. "
                    f"Available keys: {list(_radii_from_response.dec_bin_containment_map.keys())[:10]}"
                )
            psf_radii_rad[bin_id] = _radii_from_response.dec_bin_containment_map[key][
                all_dec_bins
            ]

    header_meta = {
        "STARTMJD": float(metadata.startmjd),
        "STOPMJD": float(metadata.stopmjd),
        "NTRANSITS": float(metadata.ntransits),
        "NSIDE": int(metadata.nside),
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

    out_path = (
        args.outdir / f"aru_bkg_only_ntrials_{args.n_trials}.fits"
        if src_inj_exp_maptree is None
        else args.outdir / f"aru_src_inject_ntrials_{args.n_trials}.fits"
    )
    per_trial.write(out_path, format="fits", overwrite=True)
    logger.info(f"Saved {out_path}")

    max_sigmas = np.asarray(per_trial["max_sigma"], dtype=np.float64)
    logger.info(
        f"max_sigma: mean={max_sigmas.mean():.3f}, "
        f"median={np.median(max_sigmas):.3f}, "
        f"p99={np.percentile(max_sigmas, 99):.3f}"
    )

    fig = plot_max_significance_distribution(
        max_sigmas, cl=args.cl, threshold_lines=(5, 6)
    )
    fig.savefig(args.outdir / "aru_trials_distribution.png", dpi=300)

    if args.far:
        thresholds = np.linspace(args.thresholds[0], args.thresholds[1], 200)
        sorted_max_sigma = np.sort(max_sigmas)
        below_threshold = np.searchsorted(sorted_max_sigma, thresholds, side="right")
        far_fig = plot_far_curve(
            thresholds=thresholds,
            n_below_threshold=below_threshold,
            n_trials=len(sorted_max_sigma),
            transits_per_trial=header_meta["NTRANSITS"],
        )
        far_out = args.outdir / f"far_curve_ntrials_{len(sorted_max_sigma)}.png"
        far_fig.savefig(far_out, dpi=300, bbox_inches="tight")
        logger.info(f"Saved {far_out}")

    logger.info("Done")
