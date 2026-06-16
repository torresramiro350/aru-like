"""CLI entry point for ARU sensitivity studies

Usage
-----
    arublind <scaled_counts_map_a> <scaled_counts_map_b> [options]

Module is designed to study and validate the ARU null hypothesis distribution
by correctly measuring the statistical significance from Poisson fluctuations
in the scaled expected counts maps.
"""

import argparse
import collections
from pathlib import Path

import healpy as hp
import numpy as np
from tqdm import tqdm

from aru_like.logging import get_logger
from aru_like.sigmaps import (
    display_sig_dist,
    display_sig_map,
    display_ts_dist,
    display_ts_map,
    get_loglike_map,
    get_significance_map,
    get_ts_map,
    save_skymap,
)
from aru_like.smoothing import read_smoothed_map
from aru_like.typing import ndarrf64

logger = get_logger(__name__)


def main() -> None:
    """
    Perform simulation studies with the definition of the ARU methodology for
    transient catalog
    """
    parser = argparse.ArgumentParser(
        description="Validate the ARU null hypothesis distribution by correctly "
        "sampling Poisson fluctuations of the scaled expected counts maps"
    )
    parser.add_argument(
        "input_smoothed_map_short_term_a",
        type=Path,
        help="Path to first scaled counts smoothed map",
    )
    parser.add_argument(
        "input_smoothed_map_short_term_b",
        type=Path,
        help="Path to second scaled counts smoothed map",
    )
    parser.add_argument(
        "--low-bins",
        dest="low_bins",
        type=str,
        nargs="+",
        required=True,
        help="Low fHit bins",
    )
    parser.add_argument(
        "--high-bins",
        dest="high_bins",
        type=str,
        nargs="+",
        required=True,
        help="High fHit bins",
    )
    parser.add_argument(
        "--ra",
        dest="ra_coord",
        type=float,
        default=83.63,
        help="Right ascension of the center of the map [degree]",
    )
    parser.add_argument(
        "--dec",
        dest="dec_coord",
        type=float,
        default=22.02,
        help="Declination of the center of the map [degree]",
    )
    parser.add_argument(
        "--figs", dest="generate_figures", action="store_true", help="Generate 2D maps"
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path.cwd(), help="Path to output directory"
    )

    args = parser.parse_args()

    low_fhit_bins = args.low_bins
    high_fhit_bins = args.high_bins

    logger.info(f"Low fHit bins: {low_fhit_bins}")
    logger.info(f"High fHit bins: {high_fhit_bins}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading first short-term maptree data")
    short_term_metadata, short_term_maptree_a = read_smoothed_map(
        args.input_smoothed_map_short_term_a
    )
    logger.info("Reading second short-term maptree data")
    _, short_term_maptree_b = read_smoothed_map(args.input_smoothed_map_short_term_b)

    null_hypothesis_maptree: dict[str, ndarrf64] = collections.OrderedDict()
    alt_hypothesis_maptree: dict[str, ndarrf64] = collections.OrderedDict()

    # NOTE: the boundaries of bin combination is bound to change depending on the
    # level of statistics
    for bin_id in tqdm(
        low_fhit_bins, total=len(low_fhit_bins), desc="Computing log-likelihood maps"
    ):
        null_hypothesis_maptree[bin_id], alt_hypothesis_maptree[bin_id] = (
            get_loglike_map(
                short_term_maptree_a[bin_id]["data"],
                short_term_maptree_b[bin_id]["data"],
            )
        )

    logger.info("High fHit bins require special care")

    combined_high_fhit_short_term_a = np.zeros_like(
        short_term_maptree_a[high_fhit_bins[0]]["data"], dtype=float
    )
    combined_high_fhit_short_term_b = np.zeros_like(
        short_term_maptree_a[high_fhit_bins[0]]["data"], dtype=float
    )

    in_fov = short_term_maptree_a[high_fhit_bins[0]]["data"] != hp.UNSEEN
    for bin_id in tqdm(
        high_fhit_bins, total=len(high_fhit_bins), desc="Processing high fHit bins"
    ):
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Here, we simply combine the maps into one and treat the
        # combined map as a degree of freedom
        combined_high_fhit_short_term_a[in_fov] += short_term_maptree_a[bin_id]["data"][
            in_fov
        ]
        combined_high_fhit_short_term_b[in_fov] += short_term_maptree_b[bin_id]["data"][
            in_fov
        ]

    # out-of-FOV pixels were never accumulated — restore the sentinel
    combined_high_fhit_short_term_a[~in_fov] = hp.UNSEEN
    combined_high_fhit_short_term_b[~in_fov] = hp.UNSEEN

    (
        null_hypothesis_maptree[high_fhit_bins[0]],
        alt_hypothesis_maptree[high_fhit_bins[0]],
    ) = get_loglike_map(
        combined_high_fhit_short_term_a, combined_high_fhit_short_term_b
    )

    bin_id_list = list(null_hypothesis_maptree.keys())
    tsmap_name = args.input_smoothed_map_short_term_a.stem.replace("_smoothed", "")

    logger.info("All bins - combined the highest fHit bins")
    logger.info(f"Number of bins: {len(bin_id_list)}")

    logger.info("Computing the TS map for all bins")
    ts_map_all = get_ts_map(
        null_hypothesis_maptree, alt_hypothesis_maptree, bin_id_list
    )

    save_skymap(
        args.outdir / f"ts_simu_skymap_{tsmap_name}_all_bins.fits.gz",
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
        args.outdir / f"sigmap_simu_skymap_{tsmap_name}_all_bins.fits.gz",
        sigmap_all,
        skymap_type="significance",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        overwrite=True,
    )

    if args.generate_figures:
        logger.info("Generating distributions for simulations")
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
