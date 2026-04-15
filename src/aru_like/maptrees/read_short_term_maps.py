import collections
from pathlib import Path

import healpy as hp
import uproot as up

from ..typing import MaptreeMetadataContainer, ndarrf64


def load_maptree_metadata(dailymap_path: Path) -> MaptreeMetadataContainer:
    """Load the metadata from a maptree and organize it into a dictionary

    :param dailymap_path: Daily maptree in ROOT format
    :param num_workers: number of processes/cpus to use for the loading of maptree
    :return: Dictionary of maptree metadata with startmjd, stopmjd and ntransits
    """
    outmaptree_metadata: collections.OrderedDict[str, float] = collections.OrderedDict()
    with up.open(dailymap_path, handler=up.MemmapSource) as f:
        analysis_bins: list[str] = (
            f["BinInfo/name"].array(library="np").astype(str).tolist()
        )

        # this should handle the cases for which the bin number follows the numeric
        # convention. otherwise the bin name will be used
        if f.get(f"nHit{analysis_bins[0].zfill(2)}/data/count", None) is not None:
            bin_name = str(analysis_bins[0]).zfill(2)
        else:
            bin_name = analysis_bins[0]

        outmaptree_metadata["nside"] = hp.npix2nside(
            f[f"nHit{bin_name}/data/count"].member("fEntries")
        )
        outmaptree_metadata["startmjd"] = f["BinInfo/startMJD"].array(library="np")[0]
        outmaptree_metadata["stopmjd"] = f["BinInfo/stopMJD"].array(library="np")[0]
        outmaptree_metadata["ntransits"] = (
            f["BinInfo/totalDuration"].array(library="np")[0] / 24.0
        )
        outmaptree_metadata["analysis_bins"] = analysis_bins

    return outmaptree_metadata


def load_maptree_data(dailymap_path: Path, bin_id: str) -> tuple[ndarrf64, ...]:
    """Load the information from a maptree and organize it into a dictionary

    :param dailymap_path: Maptree for short period observation in ROOT format
    :param nworkers: Number of workers to use for multiprocessing
    :return: dictionary of binned data (both for data and bkg)
    """

    with up.open(dailymap_path, handler=up.MemmapSource) as f:
        skymap_entry_key = f"nHit{bin_id.zfill(2)}/data/count"
        if f.get(skymap_entry_key, None) is not None:
            bin_name = str(bin_id).zfill(2)
        else:
            bin_name = bin_id
        data_map = f[f"nHit{bin_name}/data/count"].array(library="np")
        bkg_map = f[f"nHit{bin_name}/bkg/count"].array(library="np")

    return data_map, bkg_map
