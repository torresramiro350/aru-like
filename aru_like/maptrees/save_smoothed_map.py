import collections
from pathlib import Path

import h5py
import healpy as hp

from ..logging import get_logger
from ..typing import (
    MaptreeContainer,
    MaptreeMetadataContainer,
    MaskedSkyMap,
    UnmaskedMaptreeContainer,
    ndarrbool,
)

logger = get_logger(__name__)


def save_smoothed_map(
    analysis_bins: list[str],
    output_maptree_name: str,
    maptree_metadata: MaptreeMetadataContainer,
    maptree_map_data: UnmaskedMaptreeContainer,
    experiment_fov_filter: ndarrbool,
    outdir: Path,
) -> None:
    """Load the simulated maps for different region of interests and add them to the
    original maptree which is later saved to an hd5 file

    :param analysis_bins: list of analysis bins
    :param output_maptree_name: name of the maptree
    :param maptree_metadata: metadata for the maptree that specifies the information for
    time of observations, duration, etc.
    :param experiment_fov_filter: specify the mask that specifies which pixels are to
    be ignored for the analysis
    :param outdir: path to the output directory

    Example usage:

    >>> maptree_metadata = collections.OrderedDict(
    ...     {
    ...         "nside": 1024,
    ...         "startmjd": 0,
    ...         "stopmjd": 0,
    ...         "ntransits": 0,
    ...     }
    ... )
    >>> maptree_map_data = collections.OrderedDict(
    ...     {
    ...         "0": {"data": [0.0, 0.0], "bkg": [0.1, 0.2]},
    ...         "1": {"data": [1, 0], "bkg": [0.2, 0.1]},
    ...     }
    ... )
    >>> filter = generate_filter(1024, -26.0, 64.0)
    >>> save_smoothed_map(
    ...     ["0", "1"],
    ...     "test_maptree",
    ...     maptree_metadata=maptree_metadata,
    ...     maptree_map_data=maptree_map_data,
    ...     experiment_fov_filter=filter,
    ...     outdir=Path.cwd(),
    ... )
    """
    from tqdm import tqdm

    logger.info(
        f"Saving smoothed maptree to {outdir / f'{output_maptree_name}_smoothed.hd5'}"
    )
    with h5py.File(
        outdir / f"{output_maptree_name}_smoothed.hd5", "w", libver="latest"
    ) as iohd5:
        outmaptree = iohd5.create_group("maptree")

        outmaptree.attrs["nside"] = maptree_metadata["nside"]
        outmaptree.attrs["startmjd"] = maptree_metadata["startmjd"]
        outmaptree.attrs["stopmjd"] = maptree_metadata["stopmjd"]
        outmaptree.attrs["ntransits"] = maptree_metadata["ntransits"]

        outdata = outmaptree.create_group("data")
        outdatabkg = outmaptree.create_group("bkg")

        for bin_id in tqdm(
            analysis_bins, total=len(analysis_bins), desc=" Writing analysis bins"
        ):
            # mask the arrays to avoid pixels that are outside of the fov of the experiment
            data_map: MaskedSkyMap = hp.ma(maptree_map_data[bin_id]["data"])
            data_map.mask = experiment_fov_filter
            bkg_map: MaskedSkyMap = hp.ma(maptree_map_data[bin_id]["bkg"])
            bkg_map.mask = experiment_fov_filter

            dset_data = outdata.create_dataset(
                bin_id,
                data=data_map,
                shape=data_map.shape,
                compression="gzip",
                compression_opts=4,
                chunks=(hp.npix2nside(data_map.shape[0]),),
                shuffle=True,
            )
            dset_data.attrs["Maptype"] = "Observation Counts"

            dset_bkg = outdatabkg.create_dataset(
                bin_id,
                data=bkg_map,
                shape=data_map.shape,
                compression="gzip",
                compression_opts=4,
                chunks=(hp.npix2nside(data_map.shape[0]),),
                shuffle=True,
            )

            dset_bkg.attrs["Maptype"] = "Background Counts"


def read_smoothed_map(
    smoothed_map_filepath: Path,
) -> tuple[MaptreeMetadataContainer, MaptreeContainer]:
    """Load the smoothed maptree generated

    :param smoothed_map_filepath: Path to hd5 file with smoothed maps for data and bkg
    :return: Organized dictionary for both data and bkg

    Example usage:

    >>> metadata, smoothed_map_data = read_smoothed_map(
    ...     Path.cwd() / "test_maptree_smoothed.hd5"
    ... )
    >>> print(
    ...     metadata["nside"]
    ... )  # should return the nside of the skymap
    >>> # read a specific bin
    >>> print(smoothed_map_data["0"]["data"])
    >>> # or the background
    >>> print(smoothed_map_data["0"]["bkg"])
    """
    outmaptree_map_data: MaptreeContainer = collections.OrderedDict()
    outmaptree_metadata = collections.OrderedDict()
    with h5py.File(smoothed_map_filepath, "r") as iohd5:
        # read the data
        outmaptree_metadata["nside"] = iohd5["maptree"].attrs["nside"]
        outmaptree_metadata["startmjd"] = iohd5["maptree"].attrs["startmjd"]
        outmaptree_metadata["stopmjd"] = iohd5["maptree"].attrs["stopmjd"]
        outmaptree_metadata["ntransits"] = iohd5["maptree"].attrs["ntransits"]

        for bin_id in iohd5["maptree"]["data"].keys():  # pyright: ignore[reportIndexIssue]
            outmaptree_map_data[bin_id] = collections.OrderedDict(
                {
                    "data": iohd5["maptree"]["data"][bin_id][:],
                    "bkg": iohd5["maptree"]["bkg"][bin_id][:],
                }
            )
    return outmaptree_metadata, outmaptree_map_data
