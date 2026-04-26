import argparse
from pathlib import Path

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import get_logger, setup_logging
from aru_like.smoothing import save_smoothed_map

setup_logging()
logger = get_logger(__name__)


def generate_outdir(outdir: Path) -> None:
    """Generate the output directory if doesn't already exists

    :param outdir: path to output directory
    """
    outdir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Perform top-hat smoothing over a counts maptree (using the format of wide-field-of
    view gamma-ray observatories) using the 68% containment of the detector's response
    function as the radius of the hat.
    """
    parser = argparse.ArgumentParser(description="Smoothing map example")
    parser.add_argument("maptree_infile", type=str, help="Path to daily maptree")
    parser.add_argument("response_infile", type=str, help="Path to response file")
    parser.add_argument(
        "--dec",
        dest="source_declination",
        type=float,
        default=None,
        help="Declination of the source",
    )
    parser.add_argument(
        "--min-dec",
        dest="declination_range_min",
        type=float,
        default=-20,
        help="Minimum declination from experiment's FOV",
    )
    parser.add_argument(
        "--max-dec",
        dest="declination_range_max",
        type=float,
        default=80,
        help="Maximum declination from experiment's FOV",
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path.cwd(), help="Path to output directory"
    )
    parser.add_argument(
        "--nworkers",
        type=int,
        default=1,
        help="Number of OpenMP threads for smoothing (default: 1)",
    )

    args = parser.parse_args()

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} parallel workers")

    generate_outdir(args.outdir)

    logger.info("Reading maptree and response files")

    save_smoothed_map(
        Path(args.maptree_infile),
        Path(args.response_infile),
        args.outdir / f"{Path(args.maptree_infile).stem}_smoothed.hd5",
        declination_range_min=args.declination_range_min,
        declination_range_max=args.declination_range_max,
        source_declination=args.source_declination,
    )

    logger.info("Smoothing completed successfully.")
