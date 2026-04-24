import argparse
import collections
from pathlib import Path

import healpy as hp
import numpy as np
from tqdm import tqdm

from aru_like.logging import logger
from aru_like.processing import get_exp_counts_map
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


def display_power_spectrum(ts_map: ndarrf64, outdir: Path) -> None:
    import matplotlib.pyplot as plt

    LMAX = 1024
    cl = hp.anafast(ts_map, lmax=LMAX)
    ell = np.arange(len(cl))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(ell, ell * (ell + 1) * cl)
    ax.set_xlabel(r"$\ell$", fontsize=18)
    ax.set_ylabel(r"$\ell(\ell+1)C_{\ell}$", fontsize=18)
    ax.set_ylim(0, 5)
    ax.grid()
    fig.tight_layout()
    fig.savefig(outdir / "angularpowerspectrum.png", dpi=300)
    plt.close(fig)


def main() -> None:
    """
    Example showing how to compute a ts map using the definition of the ARU methodology for
    transient catalog
    """
    parser = argparse.ArgumentParser(
        description="Generate the TS and significance sky maps"
    )
    parser.add_argument(
        "input_smoothed_map_short_term",
        type=Path,
        help="Path to short term smoothed map",
    )
    parser.add_argument(
        "input_smoothed_map_long_term", type=Path, help="Path to long term smoothed map"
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
        valid = exp != hp.UNSEEN
        combined_high_fhit_exp_long_term[valid] += exp[valid]
        combined_high_fhit_short_term[valid] += short_term_maptree[bin_id]["data"][
            valid
        ]

    # out-of-FOV pixels were never accumulated — restore the sentinel
    combined_high_fhit_exp_long_term[~valid] = hp.UNSEEN
    combined_high_fhit_short_term[~valid] = hp.UNSEEN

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
            ra=args.ra_coord,
            dec=args.dec_coord,
        )

        logger.info("Plotting the significance map")
        display_sig_map(
            sig_map=sigmap_all,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
            ra=args.ra_coord,
            dec=args.dec_coord,
        )

    logger.info("Done")
