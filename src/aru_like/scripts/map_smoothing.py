from pathlib import Path

import typer
from typing_extensions import Annotated

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import logger
from aru_like.smoothing import save_smoothed_map

app = typer.Typer(help="Smoothing map example")


def generate_outdir(outdir: Path) -> None:
    """Generate the output directory if doesn't already exists

    :param outdir: path to output directory
    """
    outdir.mkdir(parents=True, exist_ok=True)


@app.command()
def main(
    maptree_infile: Annotated[str, typer.Argument(help="Path to daily maptree")],
    response_infile: Annotated[str, typer.Argument(help="Path to response file")],
    remote: Annotated[
        bool, typer.Option(help="Remote location for smoothed maptree")
    ] = False,
    nside: Annotated[int, typer.Option("--nside", help="HEALPix nside")] = 1024,
    source_declination: Annotated[
        float | None, typer.Option("--dec", help="Declination of the source")
    ] = None,
    declination_range_min: Annotated[
        float,
        typer.Option("--min-dec", help="Minimum declination from experiment's FOV"),
    ] = -20,
    declination_range_max: Annotated[
        float,
        typer.Option("--max-dec", help="Maximum declination from experiment's FOV"),
    ] = 80,
    outdir: Annotated[Path, typer.Option(help="Path to output directory")] = Path.cwd(),
    nworkers: Annotated[
        int,
        typer.Option(
            "--nworkers", help="Number of OpenMP threads for smoothing (default: 1)"
        ),
    ] = 1,
) -> None:
    """Perform top-hat smoothing over a counts maptree (using the format of wide-field-of
    view gamma-ray observatories) using the 68% containment of the detector's response
    function as the radius of the hat.
    """

    set_num_threads(nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()}")

    # generate the output directory to store the results
    generate_outdir(outdir)

    logger.info("Reading maptree and response files")

    save_smoothed_map(
        Path(maptree_infile),
        Path(response_infile),
        outdir / f"{Path(maptree_infile).stem}_smoothed.hd5",
        declination_range_min=declination_range_min,
        declination_range_max=declination_range_max,
        source_declination=source_declination,
    )

    logger.info("Smoothing completed successfully.")


# if __name__ == "__main__":
#     app()
