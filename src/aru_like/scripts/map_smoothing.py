from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import typer
from tqdm import tqdm
from typing_extensions import Annotated

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import logger
from aru_like.maptrees import write_smoothed_map
from aru_like.maptrees.read_short_term_maps import (
    load_maptree_data,
    load_maptree_metadata,
)
from aru_like.response import get_all_dec_bins, get_psf_containment_radii
from aru_like.smoothing import smooth_map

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
    maptree_metadata = load_maptree_metadata(Path(maptree_infile))

    analysis_bins: list[str] = maptree_metadata["analysis_bins"]

    # a bit of prepartion to smooth the map
    radii_per_dec, lower_edges = get_psf_containment_radii(
        Path(response_infile),
        source_declination=source_declination,
        nside=maptree_metadata["nside"],
    )

    # NOTE: for LHAASO the PSF is fit to the Crab, and this is used for all
    # declination bins within the LHAASO FOV. In the case of HAWC, this is not
    # the case, and the whole declination bin range must be computed
    with h5py.File(
        outdir / f"{Path(maptree_infile).stem}_smoothed.hd5", "w", libver="latest"
    ) as iohd5:
        outmaptree = iohd5.create_group("maptree")
        obs_group = outmaptree.create_group("data")
        bkg_group = outmaptree.create_group("bkg")

        outmaptree.attrs["nside"] = maptree_metadata["nside"]
        outmaptree.attrs["startmjd"] = maptree_metadata["startmjd"]
        outmaptree.attrs["stopmjd"] = maptree_metadata["stopmjd"]
        outmaptree.attrs["ntransits"] = maptree_metadata["ntransits"]

        for bin_id in tqdm(
            analysis_bins,
            total=len(analysis_bins),
            desc="Smoothing data and background maps",
        ):
            data_map, bkg_map = load_maptree_data(Path(maptree_infile), bin_id)
            # NOTE: compute psf map on the fly (avoids high memory usage)
            if source_declination is None:
                all_dec_bins = get_all_dec_bins(
                    hp.npix2nside(data_map.size),
                    lower_edges,  # ty:ignore[invalid-argument-type]
                )
                psf_radius_map = radii_per_dec[bin_id][all_dec_bins]  # ty:ignore[not-subscriptable]
            else:
                psf_radius_map = radii_per_dec[bin_id]

            smoothed_data = smooth_map(
                data_map,
                roi_radius=psf_radius_map,  # ty:ignore[invalid-argument-type]
                dec_min=np.deg2rad(declination_range_min),
                dec_max=np.deg2rad(declination_range_max),
            )

            write_smoothed_map(
                bin_id,
                obs_group,
                smoothed_data,
                data_attrs={"Maptype": "Observation Counts (Smoothed)"},
            )
            del smoothed_data

            smoothed_bkg = smooth_map(
                bkg_map,
                roi_radius=np.deg2rad(5.0),
                dec_min=np.deg2rad(declination_range_min),
                dec_max=np.deg2rad(declination_range_max),
            )
            write_smoothed_map(
                bin_id,
                bkg_group,
                smoothed_bkg,
                data_attrs={"Maptype": "Background Counts (Smoothed)"},
            )
            del smoothed_bkg

    logger.info("Smoothing completed successfully.")


# if __name__ == "__main__":
#     app()
