import collections
from pathlib import Path

import healpy as hp
import uproot as up

from ..logging import get_logger
from ..typing import MaptreeContainer, MaptreeMetadataContainer, ndarrf64

logger = get_logger(__name__)


def load_maptree_data(
    maptree_path: Path, num_workers: int = 5
) -> tuple[MaptreeMetadataContainer, MaptreeContainer]:
    """Load a maptree ROOT file

    :param maptree_path: Path to the maptree (local/remote) in ROOT format.
    :param num_workers: Number of processes/threads to use for the loading of the data
    :return: Maptree metadata and the combined skymaps organized by analysis bin
    """
    if _is_remote(str(maptree_path)):
        return _read_maptree_metadata_remote(
            str(maptree_path), num_workers
        ), _load_maptree_local(maptree_path, num_workers)
    return _read_maptree_metadata_local(maptree_path, num_workers), _load_maptree_local(
        maptree_path, num_workers
    )


def _is_remote(maptree_path: str) -> bool:
    """Check whether a maptree path is local or remote

    :param maptree_path: Path to maptree file.
    :return: True if the maptree is remote, else False
    """
    _remote_prefixes: tuple[str, ...] = ("http://", "https://", "root://")
    return any(maptree_path.startswith(prefix) for prefix in _remote_prefixes)


# TODO: rework the loading of loading the remote data so that the code becomes a
# bit more concise
def _read_maptree_metadata_remote(
    dailymap_path: str, num_workers: int = 5
) -> MaptreeMetadataContainer:
    """Load the metadata from a maptree and organize it into a dictionary. Use this
    function when dealing with remote xrootd file systems.

    :param dailymap_path: Daily maptree in ROOT format
    :param num_workers: number of processes/cpus to use for the loading of maptree
    :return: Dictionary of maptree metadata with startmjd, stopmjd and ntransits
    """
    outmaptree_metadata: collections.OrderedDict[str, float] = collections.OrderedDict()
    # with up.open(dailymap_path, handler=up.MemmapSource) as iomaptree:  # pyright: ignore
    with up.open(
        dailymap_path,
        xrootd_handler=up.MultithreadedXRootDSource,
        num_workers=num_workers,
    ) as iomaptree:  # pyright: ignore
        analysis_bins: list[str] = (
            iomaptree["BinInfo/name"].array(library="np").astype(str).tolist()  # pyright: ignore
        )

        # this should handle the cases for which the bin number follows the numeric
        # convention. otherwise the bin name will be used
        if (
            iomaptree.get(f"nHit{analysis_bins[0].zfill(2)}/data/count", None)
            is not None
        ):
            bin_name = str(analysis_bins[0]).zfill(2)
        else:
            bin_name = analysis_bins[0]

        outmaptree_metadata["nside"] = hp.npix2nside(
            iomaptree[f"nHit{bin_name}/data/count"].array(library="np").size  # pyright: ignore
        )
        outmaptree_metadata["startmjd"] = iomaptree["BinInfo/startMJD"].array(  # pyright: ignore
            library="np"
        )[0]
        outmaptree_metadata["stopmjd"] = iomaptree["BinInfo/stopMJD"].array(  # pyright: ignore
            library="np"
        )[0]
        outmaptree_metadata["ntransits"] = (
            iomaptree["BinInfo/totalDuration"].array(library="np")[0] / 24.0  # pyright: ignore
        )

    return outmaptree_metadata


def _load_maptree_remote(dailymap_path: str, nworkers: int = 4) -> MaptreeContainer:
    """Load the information from a maptree and organize it into a dictionary. Use this
    function when dealing with remote xrootd file systems.

    :param dailymap_path: Daily maptree in ROOT format
    :param nworkers: Number of workers to use for multiprocessing
    :return: dictionary of binned data (both for data and bkg)
    """

    from tqdm import tqdm

    with up.open(  # pyright: ignore[reportGeneralTypeIssues]
        dailymap_path, xrootd_handler=up.MultithreadedXRootDSource, num_workers=nworkers
    ) as iomaptree:
        logger.info("Reading the maptree data")
        analysis_bins: list[str] = (
            iomaptree["BinInfo/name"].array(library="np").astype(str).tolist()
        )

        bin_name = str(analysis_bins[0]).zfill(2)
        skymap_entry_key = f"nHit{bin_name}/data/count"
        if iomaptree.get(skymap_entry_key, None) is not None:
            analysis_bin_names = [str(bin_id).zfill(2) for bin_id in analysis_bins]
        else:
            analysis_bin_names = analysis_bins

        maptree_data: MaptreeContainer = collections.OrderedDict().fromkeys(
            analysis_bins
        )
        for k, bin_id in tqdm(
            enumerate(analysis_bin_names),
            total=len(analysis_bin_names),
            desc="Reading remote maptree",
        ):
            maptree_data[f"{analysis_bins[k]}"] = collections.OrderedDict(
                {
                    "data": iomaptree[f"nHit{bin_id}/data/count"].array(library="np"),  # pyright: ignore[reportAttributeAccessIssue]
                    "bkg": iomaptree[f"nHit{bin_id}/bkg/count"].array(library="np"),  # pyright: ignore[reportAttributeAccessIssue]
                }
            )

        return maptree_data


def _read_maptree_metadata_local(
    dailymap_path: Path, num_workers: int = 5
) -> MaptreeMetadataContainer:
    """Load the metadata from a maptree and organize it into a dictionary

    :param dailymap_path: Daily maptree in ROOT format
    :param num_workers: number of processes/cpus to use for the loading of maptree
    :return: Dictionary of maptree metadata with startmjd, stopmjd and ntransits
    """
    outmaptree_metadata: collections.OrderedDict[str, float] = collections.OrderedDict()
    with up.open(dailymap_path, handler=up.MemmapSource) as iomaptree:  # pyright: ignore
        analysis_bins: list[str] = (
            iomaptree["BinInfo/name"].array(library="np").astype(str).tolist()  # pyright: ignore
        )

        # this should handle the cases for which the bin number follows the numeric
        # convention. otherwise the bin name will be used
        if (
            iomaptree.get(f"nHit{analysis_bins[0].zfill(2)}/data/count", None)
            is not None
        ):
            bin_name = str(analysis_bins[0]).zfill(2)
        else:
            bin_name = analysis_bins[0]

        outmaptree_metadata["nside"] = hp.npix2nside(
            iomaptree[f"nHit{bin_name}/data/count"].array(library="np").size  # pyright: ignore
        )
        outmaptree_metadata["startmjd"] = iomaptree["BinInfo/startMJD"].array(  # pyright: ignore
            library="np"
        )[0]
        outmaptree_metadata["stopmjd"] = iomaptree["BinInfo/stopMJD"].array(  # pyright: ignore
            library="np"
        )[0]
        outmaptree_metadata["ntransits"] = (
            iomaptree["BinInfo/totalDuration"].array(library="np")[0] / 24.0  # pyright: ignore
        )

    return outmaptree_metadata


def _retrieve_skymap_per_bin(
    bin_id: str, maptree_directory: up.ReadOnlyDirectory, data_to_retrieve: str
) -> tuple[str, ndarrf64]:
    """Retrieve a skymap indicated by its analysis bin id

    :param bin_id: Analysis bin name for the skymap to retrieve
    :param maptree_directory: Maptree dictionary for reading
    :param data_to_retrieve: Array with values specified by `data_to_retrieve` where there
    are two possible values `bkg` or `data`
    :return:
    """

    # Quick check to see if the analysis bin exists
    skymap_entry_key = f"nHit{bin_id.zfill(2)}/{data_to_retrieve}/count"

    if maptree_directory.get(skymap_entry_key, None) is not None:
        bin_name = str(bin_id).zfill(2)
    else:
        bin_name = bin_id

    skymap_entry_key_corrected = f"nHit{bin_name}/{data_to_retrieve}/count"
    return (bin_id, maptree_directory[skymap_entry_key_corrected].array(library="np"))  # pyright: ignore


def _load_maptree_local(dailymap_path: Path, nworkers: int = 4) -> MaptreeContainer:
    """Load the information from a maptree and organize it into a dictionary

    :param dailymap_path: Maptree for short period observation in ROOT format
    :param nworkers: Number of workers to use for multiprocessing
    :return: dictionary of binned data (both for data and bkg)
    """

    import multiprocessing as mp

    with (
        mp.Pool(nworkers) as pool,
        up.open(dailymap_path, handler=up.MemmapSource) as iomaptree,  # pyright: ignore
    ):
        logger.info("Reading the maptree data")
        analysis_bins: list[str] = (
            iomaptree["BinInfo/name"].array(library="np").astype(str).tolist()  # type: ignore
        )

        input_args_data = [(bin_id, iomaptree, "data") for bin_id in analysis_bins]
        input_args_bkg = [(bin_id, iomaptree, "bkg") for bin_id in analysis_bins]

        results_data = collections.OrderedDict(
            pool.starmap(_retrieve_skymap_per_bin, input_args_data)
        )
        results_bkg = collections.OrderedDict(
            pool.starmap(_retrieve_skymap_per_bin, input_args_bkg)
        )

    maptree_data: MaptreeContainer = collections.OrderedDict().fromkeys(
        analysis_bins  # pyright: ignore
    )
    for bin_id in analysis_bins:
        maptree_data[f"{bin_id}"] = collections.OrderedDict(
            {"data": results_data[bin_id], "bkg": results_bkg[bin_id]}
        )

    return maptree_data
