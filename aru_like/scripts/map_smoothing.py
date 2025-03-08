import collections
from pathlib import Path

import healpy as hp
import numpy as np
import typer
from tqdm import tqdm
from typing_extensions import Annotated

from aru_like.logging import get_logger
from aru_like.maptrees import (
    load_maptree,
    load_maptree_remote,
    read_maptree_metadata,
    read_maptree_metadata_remote,
    save_smoothed_map,
)
from aru_like.processing import get_fov_filter
from aru_like.response import get_psf_containment_radii
from aru_like.smoothing import get_all_sky_pos_vecs, smooth_map
from aru_like.typing import SkyMapList, UnmaskedMaptreeContainer

logger = get_logger(__name__)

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
        float, typer.Option("--dec", help="Declination of the source")
    ] = 22,
    declination_range_min: Annotated[
        float,
        typer.Option("--min-dec", help="Minimum declination from experiment's FOV"),
    ] = -20,
    declination_range_max: Annotated[
        float,
        typer.Option("--max-dec", help="Maximum declination from experiment's FOV"),
    ] = 80,
    outdir: Annotated[Path, typer.Option(help="Path to output directory")] = Path.cwd(),
) -> None:
    """Perform top-hat smoothing over a counts maptree (using the format of wide-field-of
    view gamma-ray observatories) using the 68% containment of the detector's response
    function as the radius of the hat.
    """

    # generate the output directory to store the results
    generate_outdir(outdir)

    # get the experiment fov filter which is defined by the reported minimum and maximum
    # declination bands
    experiment_fov_filter = get_fov_filter(
        declination_range_min, declination_range_max, nside=nside
    )

    logger.info("Reading maptree and response files")
    if not remote:
        logger.info("Reading local maptree")
        maptree_metadata = read_maptree_metadata(Path(maptree_infile))
        maptree_data = load_maptree(Path(maptree_infile))
        # psf_containment_radii = get_psf_containment_radii(
        #     Path(response_infile), source_declination=source_declination
        # )
    else:
        logger.info("Reading remotely")
        maptree_metadata = read_maptree_metadata_remote(maptree_infile)
        maptree_data = load_maptree_remote(maptree_infile)
        # psf_containment_radii = get_psf_containment_radii(
        #     Path(response_infile), source_declination=source_declination
        # )

    # TODO: Generate an example that operates over different declination bands (this is
    # not applicable for LHAASO, but it is the case for the HAWC experiment)
    # Need to perform the declination matching with the psf containment for the HAWC PSF

    # _, all_sky_lats = hp.pix2ang(
    #     maptree_metadata["nside"],
    #     np.arange(hp.nside2npix(maptree_metadata["nside"])),
    #     nest=False,
    #     lonlat=True,
    # )

    # declination_bins = get_declination_bin(
    #     response_infile, declination=all_sky_lats, fov_filter=experiment_fov_filter
    # )

    # NOTE: for LHAASO the PSF is fit to the Crab, and this is used for all declination bins
    # within the LHAASO FOV. In the case of HAWC, this is not the case, and the whole
    # declination bin range must be computed

    # a bit of prepartion to smooth the map
    pixel_map = np.arange(hp.nside2npix(nside))
    all_sky_vecs = get_all_sky_pos_vecs(nside)

    # declination_containment = collections.OrderedDict(
    #     {
    #         bin_id: np.deg2rad(
    #             np.full(
    #                 maptree_data[bin_id]["data"].size,
    #                 psf_containment_radii[bin_id],  # pyright: ignore
    #             )
    #         )
    #         for bin_id in maptree_data.keys()
    #     }
    # )
    declination_containment = get_psf_containment_radii(
        Path(response_infile), source_declination=source_declination
    )
    # NOTE: the smoothing for background maps is 5 degrees and it is the same for all bins
    # so we only need one instance of it
    bkg_containment = np.deg2rad(np.full(pixel_map.size, 5))

    # store the smoothed map data

    data_smoothed_maps: SkyMapList = {}
    bkg_smoothed_maps: SkyMapList = {}
    for bin_id in tqdm(
        list(maptree_data.keys()),
        total=len(list(maptree_data.keys())),
        desc="Smoothing data map",
    ):
        data_smoothed_maps[bin_id] = smooth_map(
            nside,
            maptree_data[bin_id]["data"],
            pixel_map,
            all_sky_vecs,
            psf_containment_radii=declination_containment[bin_id],
            experiment_fov_filter=experiment_fov_filter,
        )

    for bin_id in tqdm(
        list(maptree_data.keys()),
        total=len(list(maptree_data.keys())),
        desc="Smoothing bkg map",
    ):
        bkg_smoothed_maps[bin_id] = smooth_map(
            nside,
            maptree_data[bin_id]["bkg"],
            pixel_map,
            all_sky_vecs,
            psf_containment_radii=bkg_containment,
            experiment_fov_filter=experiment_fov_filter,
        )

    smoothed_data: UnmaskedMaptreeContainer = collections.OrderedDict(
        {
            bin_id: {
                "data": data_smoothed_maps[bin_id],
                "bkg": bkg_smoothed_maps[bin_id],
            }
            for bin_id in maptree_data.keys()
        }
    )

    logger.info("Saving smoothed")
    save_smoothed_map(
        list(smoothed_data.keys()),
        Path(maptree_infile).stem,
        maptree_metadata,
        smoothed_data,
        experiment_fov_filter=experiment_fov_filter,
        outdir=outdir,
    )


# if __name__ == "__main__":
#     app()
