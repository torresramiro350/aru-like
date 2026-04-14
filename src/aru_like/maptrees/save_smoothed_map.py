import collections
from pathlib import Path

import h5py
import healpy as hp

from ..logging import get_logger
from ..typing import MaptreeContainer, MaptreeMetadataContainer, ndarrf64

logger = get_logger(__name__)


def write_smoothed_map(
    bin_id: str, data_group: h5py.Group, map_data: ndarrf64, data_attrs: dict
) -> None:
    """Organize a skymap into an HDF5 dataset

    :param bin_id: Analysis bin id
    :param data_group: Data group (observation or background)
    :param map_data: Skymap data
    :param data_attrs: Attributes to identify the skymap
    """

    dset_data = data_group.create_dataset(
        bin_id,
        data=map_data,
        shape=map_data.shape,
        compression="gzip",
        compression_opts=4,
        chunks=(hp.npix2nside(map_data.shape[0]),),
        shuffle=True,
    )
    for key, val in data_attrs.items():
        dset_data.attrs[key] = val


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
