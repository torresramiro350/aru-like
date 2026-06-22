"""arusigmap - Estimate ARU TS and significance maps

Worflow
-------
1. Read the short-term smoothed maptree, long-term smoothed maptree
2. Estimate the expected counts as
    ``lt_smoothed_data*(st_bkg_smooth / lt_bkg_smooth)``.
3. Compute the ARU TS and significance maps
4. Save TS/significance maps with corresponding distributions for all sky
"""

import argparse
import collections
from pathlib import Path

import healpy as hp
import numpy as np
from tqdm import tqdm

from aru_like.logging import get_logger
from aru_like.maptrees import load_exposure_map
from aru_like.processing import get_exp_counts_map, get_exp_counts_map_from_exposure
from aru_like.sigmaps import (
    display_sig_dist,
    display_sig_map,
    display_ts_dist,
    display_ts_map,
    get_loglike_map,
    get_significance_map,
    get_ts_map,
    get_ts_map_fava,
    save_skymap,
)
from aru_like.smoothing import read_smoothed_map
from aru_like.smoothing.save_smoothed_map import read_smoothed_map_energy
from aru_like.typing import ndarrf64

logger = get_logger(__name__)


def _estimate_ts_and_significance_from_fhit_maptree(args: argparse.Namespace) -> None:
    low_fhit_bins = args.low_bins
    high_fhit_bins = args.high_bins

    logger.info(f"Low fHit bins: {low_fhit_bins}")
    logger.info(f"High fHit bins: {high_fhit_bins}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading the short term maptree data")
    short_term_metadata, short_term_maptree = read_smoothed_map(
        args.input_smoothed_map_short_term
    )
    logger.info("Reading the long term maptree data")
    _, long_term_maptree = read_smoothed_map(args.input_smoothed_map_long_term)

    null_hypothesis_maptree: dict[str, ndarrf64] = collections.OrderedDict()
    alt_hypothesis_maptree: dict[str, ndarrf64] = collections.OrderedDict()

    # NOTE: the boundaries of bin combination is bound to change depending on the
    # level of statistics
    for bin_id in tqdm(
        low_fhit_bins, total=len(low_fhit_bins), desc="Computing log-likelihood maps"
    ):
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )

        null_hypothesis_maptree[bin_id], alt_hypothesis_maptree[bin_id] = (
            get_loglike_map(
                exp_counts_map,
                short_term_maptree[bin_id]["data"],  # pyright: ignore
            )
        )

    logger.info("High fHit bins require special care")

    combined_high_fhit_exp_long_term = np.zeros_like(
        short_term_maptree[high_fhit_bins[0]]["data"], dtype=float
    )
    combined_high_fhit_short_term = np.zeros_like(
        short_term_maptree[high_fhit_bins[0]]["data"], dtype=float
    )

    in_fov = short_term_maptree[high_fhit_bins[0]]["data"] != hp.UNSEEN

    for bin_id in tqdm(
        high_fhit_bins, total=len(high_fhit_bins), desc="Processing high fHit bins"
    ):
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Since each skymap has been shown to be completely
        # independent, it is possible to combine them with a simple summation.
        exp = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        combined_high_fhit_exp_long_term[in_fov] += exp[in_fov]
        combined_high_fhit_short_term[in_fov] += short_term_maptree[bin_id]["data"][
            in_fov
        ]

    # out-of-FOV pixels were never accumulated — restore the sentinel
    combined_high_fhit_exp_long_term[~in_fov] = hp.UNSEEN
    combined_high_fhit_short_term[~in_fov] = hp.UNSEEN

    (
        null_hypothesis_maptree[high_fhit_bins[0]],
        alt_hypothesis_maptree[high_fhit_bins[0]],
    ) = get_loglike_map(combined_high_fhit_exp_long_term, combined_high_fhit_short_term)

    bin_id_list = list(null_hypothesis_maptree.keys())
    tsmap_name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info("All bins - combined the highest fHit bins")
    logger.info(f"Number of bins: {len(bin_id_list)}")

    logger.info("Computing the TS map for all bins")
    ts_map_all = get_ts_map(
        null_hypothesis_maptree, alt_hypothesis_maptree, bin_id_list
    )

    save_skymap(
        args.outdir / f"ts_skymap_{tsmap_name}_all_bins.fits.gz",
        ts_map_all,
        skymap_type="TS",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        overwrite=True,
    )

    logger.info("Evaluating the significance map")
    sigmap_all = get_significance_map(ts_map_all, ndof_eff=len(bin_id_list))

    save_skymap(
        args.outdir / f"sigmap_skymap_{tsmap_name}_all_bins.fits.gz",
        sigmap_all,
        skymap_type="significance",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        overwrite=True,
    )

    if args.generate_figures:
        logger.info("Generating distributions")
        display_ts_dist(
            ts_map_all, args.outdir, tsmap_name, dof=len(bin_id_list), fit_chi2=True
        )
        display_sig_dist(sigmap_all, args.outdir, tsmap_name)

        logger.info("Plotting the TS map")
        display_ts_map(
            ts_map=ts_map_all,
            outname=f"ts_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
        )

        logger.info("Plotting the significance map")
        display_sig_map(
            sig_map=sigmap_all,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
        )

    logger.info("Done")


def _estimate_ts_and_significance_from_energy_map(args: argparse.Namespace) -> None:

    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading short-term map data")

    logger.info("Reading the short term maptree data")
    short_term_metadata, short_term_map = read_smoothed_map_energy(
        args.input_smoothed_map_short_term
    )
    logger.info("Reading the long term maptree data")
    _, long_term_map = read_smoothed_map_energy(args.input_smoothed_map_long_term)

    in_fov = long_term_map != hp.UNSEEN

    exposure_map = load_exposure_map(args.exposure_map)
    exp_counts_map = get_exp_counts_map_from_exposure(long_term_map, exposure_map)

    null_hypothesis_map, alternative_hypothesis_map = get_loglike_map(
        exp_counts_map, short_term_map
    )

    null_hypothesis_map[~in_fov] = hp.UNSEEN
    alternative_hypothesis_map[~in_fov] = hp.UNSEEN
    tsmap_name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info("Estimating the TS map")
    ts_map = get_ts_map_fava(null_hypothesis_map, alternative_hypothesis_map)

    logger.info("Estimating the significance map")
    sig_map = get_significance_map(ts_map, ndof_eff=1)

    save_skymap(
        args.outdir / f"ts_skymap_{tsmap_name}_all_bins.fits.gz",
        ts_map,
        skymap_type="TS",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        energy_min=short_term_metadata["energy_min"],
        energy_max=short_term_metadata["energy_max"],
        overwrite=True,
    )

    save_skymap(
        args.outdir / f"sigmap_skymap_{tsmap_name}_all_bins.fits.gz",
        sig_map,
        skymap_type="significance",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        energy_min=short_term_metadata["energy_min"],
        energy_max=short_term_metadata["energy_max"],
        overwrite=True,
    )

    if args.generate_figures:
        logger.info("Generating distributions")
        display_ts_dist(ts_map, args.outdir, tsmap_name, dof=1, fit_chi2=True)
        display_sig_dist(sig_map, args.outdir, tsmap_name)

        logger.info("Plotting the TS map")
        display_ts_map(
            ts_map=ts_map,
            outname=f"ts_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
        )

        logger.info("Plotting the significance map")
        display_sig_map(
            sig_map=sig_map,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
        )

    logger.info("Done")


def main() -> None:
    """
    Estimate TS signifcance according to the definition of the ARU methodology for
    transient catalog
    """

    # global options
    global_parser = argparse.ArgumentParser(add_help=False)
    global_parser.add_argument(
        "--outdir", type=Path, default=Path.cwd(), help="Path to output directory"
    )
    global_parser.add_argument(
        "--ra",
        dest="ra_coord",
        type=float,
        default=83.63,
        help="Right ascension of the center of the map [degree]",
    )
    global_parser.add_argument(
        "--dec",
        dest="dec_coord",
        type=float,
        default=22.02,
        help="Declination of the center of the map [degree]",
    )
    global_parser.add_argument(
        "--figs", dest="generate_figures", action="store_true", help="Generate 2D maps"
    )

    parser = argparse.ArgumentParser(
        description="Generate the TS and significance sky maps"
    )

    subparsers = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    subparsers.required = True

    # Use fhit maps
    fhit_parser = subparsers.add_parser(
        "fhit-maps",
        help="Use fhit convention",
        parents=[global_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    fhit_parser.add_argument(
        "input_smoothed_map_short_term",
        type=Path,
        help="Path to short term smoothed map",
    )
    fhit_parser.add_argument(
        "input_smoothed_map_long_term", type=Path, help="Path to long term smoothed map"
    )
    fhit_parser.add_argument(
        "--low-bins",
        dest="low_bins",
        type=str,
        nargs="+",
        required=True,
        help="Low fHit bins",
    )
    fhit_parser.add_argument(
        "--high-bins",
        dest="high_bins",
        type=str,
        nargs="+",
        required=True,
        help="High fHit bins",
    )

    energy_parser = subparsers.add_parser(
        "energy-maps",
        help="Use energy-binned maps",
        parents=[global_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    energy_parser.add_argument(
        "input_smoothed_map_short_term",
        type=Path,
        help="Path to short-term energy-binned smoothed map",
    )
    energy_parser.add_argument(
        "input_smoothed_map_long_term",
        type=Path,
        help="Path to long-term energy-binned smoothed map",
    )
    energy_parser.add_argument(
        "--exposure-map", type=Path, help="Exposure map to estimate expected counts map"
    )

    fhit_parser.set_defaults(handler=_estimate_ts_and_significance_from_fhit_maptree)
    energy_parser.set_defaults(handler=_estimate_ts_and_significance_from_energy_map)
    args = parser.parse_args()
    args.handler(args)

    logger.info("Finished estimating TS and signifance map")
