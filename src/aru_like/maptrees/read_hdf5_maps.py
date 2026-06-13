import collections
from pathlib import Path

import healpy as hp
import h5py

from ..typing import MaptreeMetadataContainer, ndarrf64

def load_maphd5_metadata(dailymap_path:Path) -> MaptreeMetadataContainer:
    """Load the metadata from a maptree and organize it into a dictionary

    :param dailymap_path: Daily maptree in HDF5 format
    :return: Dictionary of maptree metadata with startmjd, stopmjd and ntransits
    """

    outmetadata: collections.OrderedDict[str,float] = collections.OrderedDict()

    with h5py.File(dailymap_path,"r") as iohd5:

        outmetadata["analysis_bins"] = [bid for bid in iohd5["data"].keys()]
        outmetadata["nside"]         = iohd5["data"].attrs["nside"]
        outmetadata["startmjd"]      = iohd5["data"].attrs["startmjd"]
        outmetadata["stopmjd"]       = iohd5["data"].attrs["stopmjd"]
        outmetadata["ntransits"]     = iohd5["data"].attrs["ntransits"]

    return outmetadata

def load_maphd5_data(dailymap_path:Path,binid:str) -> tuple[ndarrf64,...]:
    """Load the information from a maptree and organize it into a dictionary

    :param dailymap_path: Maptree in HDF5 format
    :return: dictionary of binned data (both for data and bkg)
    """

    with h5py.File(dailymap_path,"r") as iohd5:
            
        data_map = iohd5["data"][binid][:]
        bkg_map  = iohd5["bkg"][binid][:]

    return data_map, bkg_map
