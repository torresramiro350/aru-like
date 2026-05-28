"""CLI entry point for blind source search on significance sky maps.

Usage
-----
    arublind healpix  <sigmap_file> [options]
    arublind segmentation <sigmap_file> [options]

The ``healpix`` subcommand uses a greedy disk-deduplication algorithm
(:func:`~aru_like.sigmaps.blind_search.blind_search`) that is fast and suitable
for Monte Carlo sensitivity studies.

The ``segmentation`` subcommand uses photutils connected-component labelling
(:func:`~aru_like.sigmaps.blind_search.blind_search_segmentation`) to detect
and characterise extended sources.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import astropy.units as u

from aru_like.logging import get_logger

logger = get_logger(__name__)


def _run_segmentation(args: argparse.Namespace) -> int:
    """Run the photutils segmentation blind search and print/write the result."""
    from aru_like.sigmaps.blind_search import blind_search

    t0 = time.perf_counter()
    try:
        table = blind_search(
            skymap_filepath=args.sigmap_file,
            src_pix_radius=args.src_radius,
            threshold=args.threshold,
            test_radius=args.test_radius * u.deg,
            resolution=args.resolution * u.arcmin,
        )
    except Exception as exc:
        logger.error(f"blind_search_segmentation failed: {exc}", exc_info=True)
        return 1

    elapsed = time.perf_counter() - t0

    if table is None:
        logger.warning(f"No sources detected (completed in {elapsed:.2f} s).")
        return 0

    logger.info(f"Completed in {elapsed:.2f} s — {len(table)} candidate(s) found.")

    if args.outfile is not None:
        table.write(args.outfile, format="fits", overwrite=True)
        logger.info(f"Saved {args.outfile}")
    else:
        table.pprint_all()

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arublind",
        description="Blind source search on HEALPix significance sky maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    subparsers.required = True

    seg_parser = subparsers.add_parser(
        "segmentation",
        help="Photutils connected-component segmentation search.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    seg_parser.add_argument(
        "sigmap_file", type=Path, help="Path to a HEALPix significance FITS map."
    )
    seg_parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=5.0,
        metavar="SIGMA",
        help="Detection threshold in map units (sigma).",
    )
    seg_parser.add_argument(
        "--src-radius",
        type=int,
        default=3,
        metavar="PIX",
        dest="src_radius",
        help="Expected source radius in projected pixels.",
    )
    seg_parser.add_argument(
        "--test-radius",
        type=float,
        default=10.0,
        metavar="DEG",
        dest="test_radius",
        help="Angular half-size of each reprojection patch [deg].",
    )
    seg_parser.add_argument(
        "--resolution",
        type=float,
        default=3.0,
        metavar="ARCMIN",
        dest="resolution",
        help="Angular size of one projected pixel [arcmin].",
    )
    seg_parser.add_argument(
        "--outfile",
        "-o",
        type=Path,
        default=None,
        metavar="FILE",
        help="Write results to this FITS file instead of stdout.",
    )
    seg_parser.set_defaults(handler=_run_segmentation)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    sys.exit(args.handler(args))
