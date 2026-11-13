import argparse
from pathlib import Path

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import get_logger, setup_logging
from aru_like.smoothing import (
    save_smoothed_map,
    save_smoothed_map_energy,
    save_smoothed_map_lhaaso,
)

setup_logging()
logger = get_logger(__name__)


def generate_outdir(outdir: Path) -> None:
    """Generate the output directory if doesn't already exists

    :param outdir: path to output directory
    """
    outdir.mkdir(parents=True, exist_ok=True)


def _smooth_fhit_maps(args: argparse.Namespace) -> None:

    generate_outdir(args.outdir)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    logger.info("Reading maptree and response files")
    save_smoothed_map(
        Path(args.maptree_infile),
        Path(args.response_infile),
        args.outdir / f"{Path(args.maptree_infile).stem}_smoothed.hd5",
        declination_range_min=args.declination_range_min,
        declination_range_max=args.declination_range_max,
        source_declination=args.source_declination,
    )


def _smooth_energy_maps(args: argparse.Namespace) -> None:

    generate_outdir(args.outdir)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    logger.info("Smoothing energy-binned map")

    save_smoothed_map_energy(
        args.map_infile,
        args.psf_radius,
        declination_range_min=args.declination_range_min,
        declination_range_max=args.declination_range_max,
        outfile_path=args.outdir / f"{args.map_infile.name.split('.')[0]}_smoothed.hd5",
    )


def _smooth_lhaaso_maps(args: argparse.Namespace) -> None:

    generate_outdir(args.outdir)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    logger.info("Reading maptree and response files")
    save_smoothed_map_lhaaso(
        Path(args.maptree_infile),
        Path(args.response_infile),
        declination_range_min=args.declination_range_min,
        declination_range_max=args.declination_range_max,
        outfile_path=args.outdir / f"{Path(args.maptree_infile).stem}_smoothed.hd5",
    )


def main() -> None:
    """Perform top-hat smoothing over a counts maptree (using the format of wide-field-of
    view gamma-ray observatories) using the 68% containment of the detector's response
    function as the radius of the hat.
    """
    global_parser = argparse.ArgumentParser(add_help=False)
    global_parser.add_argument(
        "--min-dec",
        dest="declination_range_min",
        type=float,
        default=-20,
        help="Minimum declination from experiment's FOV",
    )
    global_parser.add_argument(
        "--max-dec",
        dest="declination_range_max",
        type=float,
        default=80,
        help="Maximum declination from experiment's FOV",
    )
    global_parser.add_argument(
        "--outdir", type=Path, default=Path.cwd(), help="Path to output directory"
    )
    global_parser.add_argument(
        "--nworkers", type=int, default=1, help="Number of OpenMP threads for smoothing"
    )

    parser = argparse.ArgumentParser(
        description="Apply a top-hat smoothing to gamma-ray maps"
    )

    subparsers = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    subparsers.required = True

    # Use fhit maps
    fhit_parser = subparsers.add_parser(
        "fhit-maps",
        help="Use fhit maps either from a ROOT or HDF5 maptree",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[global_parser],
    )
    fhit_parser.add_argument("maptree_infile", type=str, help="Path to daily maptree")
    fhit_parser.add_argument("response_infile", type=str, help="Path to response file")
    fhit_parser.add_argument(
        "--dec",
        dest="source_declination",
        type=float,
        default=None,
        help="Optimal declination band value. "
        "Smoothing assumes a single the declination band to estimate the "
        "PSFs per bin according to the provided declination coordinate.",
    )

    # Use energy maps
    energy_parser = subparsers.add_parser(
        "energy-maps",
        help="Use energy maps with FITS convention",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[global_parser],
    )
    energy_parser.add_argument(
        "map_infile",
        type=Path,
        help="Path to daily map with events groupped by energy range",
    )
    energy_parser.add_argument(
        "--psf-radius",
        dest="psf_radius",
        type=float,
        required=True,
        help="PSF radius for energy range of map",
    )
    lhaaso_parser = subparsers.add_parser(
        "lhaaso-maps",
        help="Use LHAASO maps either from a ROOT maptree",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[global_parser],
    )
    lhaaso_parser.add_argument("maptree_infile", type=str, help="Path to daily maptree")
    lhaaso_parser.add_argument("response_infile", type=str, help="Path to response file")

    fhit_parser.set_defaults(handler=_smooth_fhit_maps)
    energy_parser.set_defaults(handler=_smooth_energy_maps)
    lhaaso_parser.set_defaults(handler=_smooth_lhaaso_maps)
    args = parser.parse_args()
    args.handler(args)

    logger.info("Smoothing completed successfully.")
