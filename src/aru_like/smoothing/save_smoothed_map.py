import collections
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from tqdm import tqdm

from ..logging import get_logger, setup_logging
from ..maptrees import load_maptree_data, load_maptree_metadata
from ..maptrees import load_maphd5_data,load_maphd5_metadata
from ..response import get_all_dec_bins, get_psf_containment_radii
from ..typing import MaptreeContainer, MaptreeMetadataContainer, ndarrf64
from .top_hat_smoothing import smooth_map

setup_logging()
logger = get_logger(__name__)


def _write_smoothed_map_bin(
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


def save_smoothed_map(
    maptree_infile: Path,
    response_infile: Path,
    outfile_path: Path,
    declination_range_min: float,
    declination_range_max: float,
    source_declination: float | None = None,
):

    # Assuming that the user always pass a file

    if str(maptree_infile).lower().endswith(".root"):

        maptree_metadata = load_maptree_metadata(maptree_infile)

    if str(maptree_infile).lower().endswith(("hd5","hdf5")):

        maptree_metadata = load_maphd5_metadata(maptree_infile)

    radii_per_dec, lower_edges = get_psf_containment_radii(
        response_infile,
        source_declination=source_declination,
        nside=maptree_metadata["nside"],
    )

    with h5py.File(outfile_path, "w", libver="latest") as iohd5:
        outmaptree = iohd5.create_group("maptree")
        obs_group  = outmaptree.create_group("data")
        bkg_group  = outmaptree.create_group("bkg")

        outmaptree.attrs["nside"]     = maptree_metadata["nside"]
        outmaptree.attrs["startmjd"]  = maptree_metadata["startmjd"]
        outmaptree.attrs["stopmjd"]   = maptree_metadata["stopmjd"]
        outmaptree.attrs["ntransits"] = maptree_metadata["ntransits"]

        for bin_id in tqdm(
            maptree_metadata["analysis_bins"],
            total=len(maptree_metadata["analysis_bins"]),
            desc="Smoothing data and background maps",
        ):

            if str(maptree_infile).lower().endswith(".root"):

                data_map,bkg_map = load_maptree_data(Path(maptree_infile),bin_id)

            if str(maptree_infile).lower().endswith(("hd5","hdf5")):

                data_map,bkg_map = load_maphd5_data(Path(maptree_infile),bin_id)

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

            _write_smoothed_map_bin(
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
            _write_smoothed_map_bin(
                bin_id,
                bkg_group,
                smoothed_bkg,
                data_attrs={"Maptype": "Background Counts (Smoothed)"},
            )
            del smoothed_bkg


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
