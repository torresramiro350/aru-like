"""arusigmap - Estimate ARU TS and significance maps

Worflow
-------
1. Read the short-term smoothed maptree, long-term smoothed maptree
2. Estimate the expected counts as
    ``lt_smoothed_data*(st_bkg_smooth / lt_bkg_smooth)``.
3. Compute the ARU TS and significance maps
4. Save TS/significance maps with corresponding distributions for all sky
   (LHAASO: the TS file also holds the excess and deficit parts of the TS
   as the ``TS_EXCESS`` and ``TS_DEFICIT`` HDUs; the significance file
   holds their one-sided significances, ``SIG_EXCESS`` and ``SIG_DEFICIT``,
   and the signed significances of the summed low and high fHit bins,
   ``SIG_LOW`` and ``SIG_HIGH``)
"""

import argparse
from pathlib import Path

import healpy as hp
import numpy as np

from aru_like.logging import get_logger, setup_logging
from aru_like.maptrees import load_exposure_map
from aru_like.processing import get_exp_counts_map_from_exposure
from aru_like.sigmaps import (
    display_sig_dist,
    display_sig_h2d,
    display_sig_map,
    display_ts_dist,
    display_ts_h2d,
    display_ts_map,
    get_loglike_map,
    get_one_sided_significance_lhaaso,
    get_significance_lhaaso,
    get_significance_map,
    get_ts_lhaaso,
    get_ts_map,
    get_ts_map_fava,
    save_skymap,
    save_th2d,
)
from aru_like.smoothing import read_smoothed_map
from aru_like.smoothing.iomaps import read_smoothed_lhaaso_map, read_smoothed_map_energy

setup_logging()
logger = get_logger(__name__)


def _estimate_ts_and_significance_from_fhit_maptree(args: argparse.Namespace) -> None:
    """
    ARU pipeline to estimate TS and signifance maps with fHit definition

    :param args: Options for short, long-term maptrees along with the low and high
    high_fhit_bins
    """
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

    ts_map_all = get_ts_map(
        short_term_maptree=short_term_maptree,
        long_term_maptree=long_term_maptree,
        low_bins=low_fhit_bins,
        high_bins=high_fhit_bins,
    )

    eff_bin_list = low_fhit_bins + [high_fhit_bins[0]]

    tsmap_name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    save_skymap(
        args.outdir / f"ts_skymap_{tsmap_name}_all_bins.fits.gz",
        ts_map_all,
        skymap_type="TS",
        transits=short_term_metadata.ntransits,
        start_mjd=short_term_metadata.startmjd,
        stop_mjd=short_term_metadata.stopmjd,
        overwrite=True,
    )

    logger.info("Evaluating the significance map")
    sigmap_all = get_significance_map(ts_map_all, ndof_eff=len(eff_bin_list))

    save_skymap(
        args.outdir / f"sigmap_skymap_{tsmap_name}_all_bins.fits.gz",
        sigmap_all,
        skymap_type="significance",
        transits=short_term_metadata.ntransits,
        start_mjd=short_term_metadata.startmjd,
        stop_mjd=short_term_metadata.stopmjd,
        overwrite=True,
    )

    if args.generate_figures:
        logger.info("Generating distributions")
        display_ts_dist(
            ts_map_all, args.outdir, tsmap_name, dof=len(eff_bin_list), fit_chi2=True
        )
        display_sig_dist(sigmap_all, args.outdir, tsmap_name)

        logger.info("Plotting the TS map")
        display_ts_map(
            ts_map=ts_map_all,
            outname=f"ts_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata.startmjd,
            stop_time=short_term_metadata.stopmjd,
        )

        logger.info("Plotting the significance map")
        display_sig_map(
            sig_map=sigmap_all,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata.startmjd,
            stop_time=short_term_metadata.stopmjd,
        )

    logger.info("Done")


def _estimate_ts_and_significance_from_energy_map(args: argparse.Namespace) -> None:
    """
    ARU pipeline to estimate TS and significance maps from energy-binned maps

    :param args: Options for short, long-term energy-binned maps and the exposure map
    """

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


def _estimate_ts_and_significance_from_lhaaso_maptree(args: argparse.Namespace) -> None:
    """
    ARU pipeline to estimate TS and signifance maps with fHit definition

    :param args: Options for short, long-term maptrees along with the low and high
    high_fhit_bins
    """
    from scipy.stats import chi2

    low_fhit_bins = args.low_bins
    high_fhit_bins = args.high_bins

    logger.info(f"fHit bins: {low_fhit_bins + high_fhit_bins}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading the short term maptree data")
    short_term_metadata, short_term_maptree = read_smoothed_lhaaso_map(
        args.input_smoothed_map_short_term
    )
    logger.info("Reading the long term maptree data")
    _, long_term_maptree = read_smoothed_lhaaso_map(args.input_smoothed_map_long_term)
    bkg_mask = short_term_metadata.mask

    ts_map_all, ts_excess, ts_deficit, sigmap_low, sigmap_high = get_ts_lhaaso(
        short_term_maptree=short_term_maptree,
        long_term_maptree=long_term_maptree,
        low_bins=low_fhit_bins,
        high_bins=high_fhit_bins,
        mask=bkg_mask,
    )

    finite_ts = ts_map_all.compressed()
    finite_ts = finite_ts[np.isfinite(finite_ts)]
    dof_eff, _, _ = chi2.fit(finite_ts, floc=0, fscale=1)

    tsmap_name = args.input_smoothed_map_short_term.stem.replace("_smoothed", "")

    save_th2d(
        args.outdir / f"ts_skymap_{tsmap_name}_all_bins.fits.gz",
        ts_map_all,
        ra_min=short_term_metadata.ra_range[0],
        ra_max=short_term_metadata.ra_range[1],
        ra_step=short_term_metadata.ra_width,
        dec_min=short_term_metadata.dec_range[0],
        dec_max=short_term_metadata.dec_range[1],
        dec_step=short_term_metadata.dec_width,
        start_mjd=short_term_metadata.startmjd,
        stop_mjd=short_term_metadata.stopmjd,
        transits=short_term_metadata.ntransits,
        overwrite=True,
        hist_type="TS",
        bunit="TS",
        extra_maps={"TS_EXCESS": ts_excess, "TS_DEFICIT": ts_deficit},
    )

    expected_dof = len(low_fhit_bins) + 1
    logger.info("Evaluating the significance map")
    sigmap_all = get_significance_lhaaso(ts_map_all, mask=bkg_mask, ndof_eff=expected_dof)

    # NOTE: the excess and deficit TS are one-sided, so their tail follows a
    # chi-bar-squared over the same terms (low bins + combined high bins).
    logger.info("Evaluating the excess and deficit significance maps")
    sigmap_excess = get_one_sided_significance_lhaaso(
        ts_excess, mask=bkg_mask, n_terms=expected_dof
    )
    sigmap_deficit = get_one_sided_significance_lhaaso(
        ts_deficit, mask=bkg_mask, n_terms=expected_dof
    )

    save_th2d(
        args.outdir / f"sigmap_skymap_{tsmap_name}_all_bins.fits.gz",
        sigmap_all,
        ra_min=short_term_metadata.ra_range[0],
        ra_max=short_term_metadata.ra_range[1],
        ra_step=short_term_metadata.ra_width,
        dec_min=short_term_metadata.dec_range[0],
        dec_max=short_term_metadata.dec_range[1],
        dec_step=short_term_metadata.dec_width,
        start_mjd=short_term_metadata.startmjd,
        stop_mjd=short_term_metadata.stopmjd,
        transits=short_term_metadata.ntransits,
        overwrite=True,
        hist_type="significance",
        bunit="sigma",
        extra_maps={
            "SIG_EXCESS": sigmap_excess,
            "SIG_DEFICIT": sigmap_deficit,
            "SIG_LOW": sigmap_low,
            "SIG_HIGH": sigmap_high,
        },
    )

    if args.generate_figures:
        logger.info("Generating distributions")
        display_ts_dist(
            ts_map_all,
            args.outdir,
            tsmap_name,
            dof=round(dof_eff),
            fit_chi2=True,
            is_h2D=True,
        )
        display_sig_dist(sigmap_all, args.outdir, tsmap_name, is_h2D=True)

        logger.info("Plotting the TS map")
        display_ts_h2d(
            ts_map=ts_map_all,
            outname=f"ts_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata.startmjd,
            stop_time=short_term_metadata.stopmjd,
            vmin=0,
            vmax=25.0,
        )

        logger.info("Plotting the significance map")
        display_sig_h2d(
            sig_map=sigmap_all,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=args.outdir,
            start_time=short_term_metadata.startmjd,
            stop_time=short_term_metadata.stopmjd,
            vmin=0,
            vmax=5.0,
        )

    logger.info("Done")


def main() -> None:
    """
    CLI entry point (``arumap``): parses ``fhit-maps``/``energy-maps`` subcommands
    and dispatches to the matching TS/significance handler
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
        "input_smoothed_map_short_term", type=Path, help="Path to short term smoothed map"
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
        "--exposure-map",
        type=Path,
        required=True,
        help="Exposure map to estimate expected counts map",
    )

    # Use lhaaso maps
    lhaaso_parser = subparsers.add_parser(
        "lhaaso-maps",
        help="Use LHAASO layout",
        parents=[global_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    lhaaso_parser.add_argument(
        "input_smoothed_map_short_term", type=Path, help="Path to short term smoothed map"
    )
    lhaaso_parser.add_argument(
        "input_smoothed_map_long_term", type=Path, help="Path to long term smoothed map"
    )
    lhaaso_parser.add_argument(
        "--low-bins",
        dest="low_bins",
        type=str,
        nargs="+",
        required=True,
        help="Low fHit bins",
    )
    lhaaso_parser.add_argument(
        "--high-bins",
        dest="high_bins",
        type=str,
        nargs="+",
        required=True,
        help="High fHit bins",
    )

    fhit_parser.set_defaults(handler=_estimate_ts_and_significance_from_fhit_maptree)
    energy_parser.set_defaults(handler=_estimate_ts_and_significance_from_energy_map)
    lhaaso_parser.set_defaults(handler=_estimate_ts_and_significance_from_lhaaso_maptree)
    args = parser.parse_args()
    args.handler(args)

    logger.info("Finished estimating TS and signifance map")
