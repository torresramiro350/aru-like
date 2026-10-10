import collections
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from tqdm import tqdm

from ..logging import get_logger
from ..maptrees import (
    load_energy_map,
    load_maphd5_data,
    load_maphd5_metadata,
    load_maptree_data,
    load_maptree_metadata,
)
from ..response import (
    get_all_dec_bins,
    get_psf_containment_radii,
    get_psf_containment_radii_single_dec_bin,
)
from ..typing import MaptreeContainer, MaptreeMetadataContainer, ndarrf64
from .top_hat_smoothing import smooth_map

logger = get_logger(__name__)


def _is_root(path: Path) -> bool:
    """Return True if ``path`` has a ``.root`` suffix, case-insenstive."""
    return str(path).lower().endswith(".root")


def _is_hdf5(path: Path) -> bool:
    """Return True if ``path`` has a ``.hd5`` or ``.hdf5`` suffix, case-insenstive."""
    return str(path).lower().endswith((".hd5", ".hdf5"))


def _select_maptree_loaders(matpree_infile: Path) -> tuple[Callable, Callable]:
    """Return the metadata and data loaders for a maptree file.

    The file format is inferred from the suffix. ROOT files use
    :func:`load_maptree_metadata` and :func:`load_maptree_data`; HDF5 files
    use :func:`load_maphd5_metadata` and :func:`load_maphd5_data`.

    :param maptree_infile: input maptree file
    :type maptree_infile: pathlib.Path
    :returns: a ``(load_metadata, load_data)`` pair of callables
    :rtype: tuple[Callable, Callable]
    :raises ValueError: if the suffix is not ``.root``, ``.hd5``, or ``.hdf5``
    """
    if _is_root(matpree_infile):
        return load_maptree_metadata, load_maptree_data
    if _is_hdf5(matpree_infile):
        return load_maphd5_metadata, load_maphd5_data

    raise ValueError(
        f"Unsupported maptree format:  {matpree_infile!s} "
        "expected one of: .root, .hd5, .hdf5"
    )


def _write_smoothed_map_bin(
    bin_id: str, data_group: h5py.Group, map_data: ndarrf64, data_attrs: dict
) -> None:
    """Write one smoothed skymap as a compressed HDF5 dataset inside a group.

    The dataset is named after ``bin_id`` and stored with gzip compression
    (level 4) and byte shuffling. The chunk size is ``npix // 12``, which
    aligns the chunks with HEALPix base pixels. Each key and value pair in
    ``data_attrs`` is written as a dataset attribute.

    :param bin_id: analysis bin identifier, used as the dataset name
    :type bin_id: str
    :param data_group: open HDF5 group to write into, for example
        ``maptree/data`` or ``maptree/bkg``
    :type data_group: h5py.Group
    :param map_data: smoothed skymap array to store
    :type map_data: numpy.ndarray
    :param data_attrs: metadata attributes attached to the dataset, for
        example ``{"Maptype": "Observation Counts (Smoothed)"}``
    :type data_attrs: dict
    :returns: None
    :rtype: None
    """

    dset_data = data_group.create_dataset(
        bin_id,
        data=map_data,
        shape=map_data.shape,
        compression="gzip",
        compression_opts=4,
        chunks=(map_data.shape[0] // 12,),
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
    """Smooth fhit-binned data and background skymaps and write them to an HDF5 file.

    Iterates over every fhit analysis bin in the maptree and applies a top-hat
    smoothing kernel.  The smoothing radius for the data map is derived from the PSF
    68% containment radius at each pixel's declination bin (per-pixel radius map).
    When ``source_declination`` is given, a single radius evaluated at that declination
    replaces the per-pixel map, which is faster and appropriate for pointed analyses.
    Background maps are always smoothed with a fixed 5° radius regardless of
    ``source_declination``.

    Both ROOT (``.root``) and HDF5 (``.hd5`` / ``.hdf5``) maptree formats are
    supported.  The output HDF5 file has the following structure::

        maptree/
          attrs: nside, startmjd, stopmjd, ntransits
          data/<bin_id>  smoothed observation counts per fhit bin
          bkg/<bin_id>   smoothed background counts per fhit bin

    The file is read by :func:`read_smoothed_map`.

    :param maptree_infile: input maptree file (``.root``, ``.hd5``, or ``.hdf5``)
    :param response_infile: detector response file used to derive PSF containment
        radii per declination bin
    :param outfile_path: destination path for the output HDF5 file
    :param declination_range_min: lower bound of the declination ROI [degrees]
    :param declination_range_max: upper bound of the declination ROI [degrees]
    :param source_declination: if given, use a single PSF radius evaluated at this
        declination [degrees] for all pixels rather than a per-pixel radius map

    Example usage:

    .. code-block:: python

        # All-sky analysis: per-pixel PSF radius from the response file
        save_smoothed_map(
            maptree_infile=Path("maptree.root"),
            response_infile=Path("detector_response.root"),
            outfile_path=Path("smoothed_maptree.hd5"),
            declination_range_min=-26.0,
            declination_range_max=64.0,
        )

        # Pointed analysis: single radius at the source declination
        save_smoothed_map(
            maptree_infile=Path("maptree.hd5"),
            response_infile=Path("detector_response.root"),
            outfile_path=Path("smoothed_maptree_crab.hd5"),
            declination_range_min=-26.0,
            declination_range_max=64.0,
            source_declination=22.02,  # Crab Nebula dec [deg]
        )
    """

    # Assuming that the user always pass a file

    load_metadata, load_data = _select_maptree_loaders(maptree_infile)

    maptree_metadata = load_metadata(maptree_infile)

    with h5py.File(outfile_path, "w", libver="latest") as iohd5:
        outmaptree = iohd5.create_group("maptree")
        obs_group = outmaptree.create_group("data")
        bkg_group = outmaptree.create_group("bkg")

        outmaptree.attrs["nside"] = maptree_metadata.nside
        outmaptree.attrs["startmjd"] = maptree_metadata.startmjd
        outmaptree.attrs["stopmjd"] = maptree_metadata.stopmjd
        outmaptree.attrs["ntransits"] = maptree_metadata.ntransits

        if source_declination is None:
            radii_per_dec = get_psf_containment_radii(response_infile)
            all_dec_bins = get_all_dec_bins(
                maptree_metadata.nside, radii_per_dec.lower_edges
            )
        else:
            radii_per_dec = get_psf_containment_radii_single_dec_bin(
                response_infile, source_declination=source_declination
            )

        for bin_id in tqdm(
            maptree_metadata.analysis_bins,
            total=len(maptree_metadata.analysis_bins),
            desc="Smoothing data and background maps",
        ):
            data_map, bkg_map = load_data(maptree_infile, bin_id)

            # NOTE: compute psf map on the fly (avoids high memory usage)
            if source_declination is None:
                psf_radius_map = radii_per_dec.dec_bin_containment_map[bin_id][
                    all_dec_bins
                ]
            else:
                psf_radius_map = radii_per_dec.dec_bin_containment_map[bin_id]

            smoothed_data = smooth_map(
                data_map,
                roi_radius=psf_radius_map,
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
    """Load a smoothed fhit-binned maptree produced by :func:`save_smoothed_map`.

    Reads the HDF5 file and returns the observation metadata and the per-bin smoothed
    maps as nested ordered dicts.  Both the data (observation counts) and background
    counts are loaded for every fhit bin present in the file.

    :param smoothed_map_filepath: path to the HDF5 file written by
        :func:`save_smoothed_map`
    :return: a ``(metadata, map_data)`` tuple where

        * ``metadata`` ordered dict with keys ``nside``, ``startmjd``,
          ``stopmjd``, ``ntransits``
        * ``map_data`` ordered dict keyed by bin id; each value is an ordered dict
          with keys ``"data"`` (smoothed observation counts) and ``"bkg"``
          (smoothed background counts)

    Example usage:

    .. code-block:: python

        metadata, smoothed_map_data = read_smoothed_map(
            Path.cwd() / "test_maptree_smoothed.hd5"
        )
        print(metadata["nside"])
        print(
            smoothed_map_data["0"]["data"]
        )  # observation counts for bin "0"
        print(
            smoothed_map_data["0"]["bkg"]
        )  # background counts for bin "0"
    """
    outmaptree_map_data: MaptreeContainer = collections.OrderedDict()
    with h5py.File(smoothed_map_filepath, "r") as iohd5:
        outmaptree_metadata = MaptreeMetadataContainer(
            nside=iohd5["maptree"].attrs["nside"],
            ntransits=iohd5["maptree"].attrs["ntransits"],
            startmjd=iohd5["maptree"].attrs["startmjd"],
            stopmjd=iohd5["maptree"].attrs["stopmjd"],
            analysis_bins=list(iohd5["maptree"]["data"].keys()),
        )

        for bin_id in iohd5["maptree"]["data"].keys():
            outmaptree_map_data[bin_id] = collections.OrderedDict(
                {
                    "data": iohd5["maptree"]["data"][bin_id][:],
                    "bkg": iohd5["maptree"]["bkg"][bin_id][:],
                }
            )
    return outmaptree_metadata, outmaptree_map_data


def save_smoothed_map_energy(
    map_filepath: Path,
    psf_radius: float,
    declination_range_min: float,
    declination_range_max: float,
    outfile_path: Path,
):
    """Smooth an energy-binned gamma-ray skymap and write it to an HDF5 file.

    Unlike :func:`save_smoothed_map`, which iterates over fhit analysis bins,
    this function operates on a single map built from gamma-ray events selected
    within an energy range.  There is no fhit-bin dimension; a single fixed PSF
    radius applies uniformly to all pixels (no per-declination radius map is used).

    The output HDF5 file has the following structure::

        map/
          attrs: nside, startmjd, stopmjd, energy_min, energy_max, ntransits
          data   smoothed observation counts

    The file is read by :func:`read_smoothed_map_energy`.

    :param map_filepath: path to the input energy-binned map file
    :param psf_radius: top-hat smoothing radius [degrees]
    :param declination_range_min: lower bound of the declination ROI [degrees]
    :param declination_range_max: upper bound of the declination ROI [degrees]
    :param outfile_path: destination path for the output HDF5 file

    Example usage:

    .. code-block:: python

        save_smoothed_map_energy(
            map_filepath=Path("energy_map_1-10TeV.hd5"),
            psf_radius=0.5,  # 0.5° top-hat smoothing radius
            declination_range_min=-26.0,
            declination_range_max=64.0,
            outfile_path=Path("smoothed_energy_map_1-10TeV.hd5"),
        )
    """
    metadata, data_map = load_energy_map(map_filepath)
    with h5py.File(outfile_path, "w", libver="latest") as iohd5:
        outmap: h5py.Group = iohd5.create_group("map")
        outmap.attrs["nside"] = metadata["nside"]
        outmap.attrs["startmjd"] = metadata["startmjd"]
        outmap.attrs["stopmjd"] = metadata["stopmjd"]
        outmap.attrs["energy_min"] = metadata["energy_min"]
        outmap.attrs["energy_max"] = metadata["energy_max"]
        outmap.attrs["ntransits"] = metadata["ntransits"]

        smoothed_map = smooth_map(
            data_map,
            roi_radius=np.deg2rad(psf_radius),
            dec_min=np.deg2rad(declination_range_min),
            dec_max=np.deg2rad(declination_range_max),
        )

        outmap.create_dataset(
            "data",
            data=smoothed_map,
            shape=data_map.shape,
            compression="gzip",
            compression_opts=4,
            chunks=(smoothed_map.shape[0] // 12,),
            shuffle=True,
        )


def read_smoothed_map_energy(
    smoothed_map_filepath: Path,
) -> tuple[dict[str, float], ndarrf64]:
    """Load a smoothed energy-binned skymap produced by :func:`save_smoothed_map_energy`.

    :param smoothed_map_filepath: path to the HDF5 file written by
        :func:`save_smoothed_map_energy`
    :return: a ``(metadata, data)`` tuple where

        * ``metadata``:  ordered dict with keys ``nside``, ``startmjd``,
          ``stopmjd``, ``energy_min``, ``energy_max``, ``ntransits``
        * ``data`` smoothed observation counts array

    Example usage:

    .. code-block:: python

        metadata, data = read_smoothed_map_energy(
            Path("smoothed_energy_map_1-10TeV.hd5")
        )
        print(
            metadata["energy_min"], metadata["energy_max"]
        )  # energy range [TeV]
        print(data.shape)  # (npix,)
    """
    outmap_metadata = collections.OrderedDict()
    with h5py.File(smoothed_map_filepath) as iohd5:
        # read the metadata
        outmap_metadata["nside"] = iohd5["map"].attrs["nside"]
        outmap_metadata["startmjd"] = iohd5["map"].attrs["startmjd"]
        outmap_metadata["stopmjd"] = iohd5["map"].attrs["stopmjd"]
        outmap_metadata["energy_min"] = iohd5["map"].attrs["energy_min"]
        outmap_metadata["energy_max"] = iohd5["map"].attrs["energy_max"]
        outmap_metadata["ntransits"] = iohd5["map"].attrs["ntransits"]

        outmap_data = iohd5["map"]["data"][:]

    return outmap_metadata, outmap_data
