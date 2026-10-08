from pathlib import Path

import healpy as hp
import uproot as up

from ..typing import MaptreeMetadataContainer, ndarrf64


def load_maptree_metadata(dailymap_path: Path) -> MaptreeMetadataContainer:
    """Read observation metadata from a ROOT maptree file.

    Extracts the HEALPix resolution, observation window, number of transits, and
    the list of fhit analysis bins from the ``BinInfo`` tree.  The ``ntransits``
    value is derived by dividing the total observation duration (stored in hours)
    by 24.

    Bin names are normalised automatically: if the ROOT file uses zero-padded numeric
    keys (e.g. ``nHit01``), the bin id is zero-padded to two digits; otherwise the
    raw bin name string is used as-is.

    :param dailymap_path: path to the short-term maptree in ROOT format
    :return: ordered dict with keys:

        * ``nside`` — HEALPix NSIDE of the skymaps
        * ``startmjd`` — start of the observation window [MJD]
        * ``stopmjd`` — end of the observation window [MJD]
        * ``ntransits`` — number of source transits in the observation window
        * ``analysis_bins`` — list of fhit bin id strings
    """
    # outmaptree_metadata: MaptreeMetadataContainer = collections.OrderedDict()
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

        outmaptree_metadata = MaptreeMetadataContainer(
            nside=hp.npix2nside(f[f"nHit{bin_name}/data/count"].member("fEntries")),
            ntransits=f["BinInfo/totalDuration"].array(library="np")[0] / 24.0,
            startmjd=f["BinInfo/startMJD"].array(library="np")[0],
            stopmjd=f["BinInfo/stopMJD"].array(library="np")[0],
            analysis_bins=analysis_bins,
        )

        # outmaptree_metadata["nside"] = hp.npix2nside(
        #     f[f"nHit{bin_name}/data/count"].member("fEntries")
        # )
        # outmaptree_metadata["startmjd"] = f["BinInfo/startMJD"].array(library="np")[0]
        # outmaptree_metadata["stopmjd"] = f["BinInfo/stopMJD"].array(library="np")[0]
        # outmaptree_metadata["ntransits"] = (
        #     f["BinInfo/totalDuration"].array(library="np")[0] / 24.0
        # )
        # outmaptree_metadata["analysis_bins"] = analysis_bins

    return outmaptree_metadata


def load_maptree_data(dailymap_path: Path, bin_id: str) -> tuple[ndarrf64, ...]:
    """Read the observed and background count skymaps for a single fhit bin from a
    ROOT maptree file.

    Applies the same bin-name normalisation as :func:`load_maptree_metadata`: tries
    the zero-padded key (e.g. ``nHit01``) first, and falls back to the raw ``bin_id``
    string when zero-padding is not used in the file.

    :param dailymap_path: path to the short-term maptree in ROOT format
    :param bin_id: fhit analysis bin identifier (e.g. ``"1"`` or ``"GP"``); must
        match an entry in the ``BinInfo/name`` array of the file
    :return: ``(data_map, bkg_map)`` — observed counts and background counts skymaps
        as flat HEALPix arrays of length ``hp.nside2npix(nside)``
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
