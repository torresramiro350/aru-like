import collections
import contextlib
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import uproot as up
from tqdm import tqdm

from ..logging import get_logger
from ..maptrees import (
    load_energy_map,
    load_lhaasomap_data,
    load_lhaasomap_metadata,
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
from ..typing import (
    LHAASOMetadataContainer,
    MaptreeContainer,
    MaptreeMetadataContainer,
    ndarrbool,
    ndarrf64,
)
from .top_hat_smoothing import erosion_h2d, smooth_h2d, smooth_map

logger = get_logger(__name__)


@contextlib.contextmanager
def _atomic_h5_writer(outfile_path: Path):
    """Write HDF5 to a temp file and rename on success, so a killed job leaves no partial output."""
    tmp = Path(outfile_path).with_name(Path(outfile_path).name + ".tmp")
    with h5py.File(tmp, "w", libver="latest") as iohd5:
        yield iohd5
    tmp.replace(outfile_path)


def _is_root(path: Path) -> bool:
    """Return True if ``path`` has a ``.root`` suffix, case-insenstive."""
    return str(path).lower().endswith(".root")


def _is_hdf5(path: Path) -> bool:
    """Return True if ``path`` has a ``.hd5`` or ``.hdf5`` suffix, case-insenstive."""
    return str(path).lower().endswith((".hd5", ".hdf5"))


def _is_lhaaso(path: Path) -> bool:
    try:
        with up.open(path, handler=up.MemmapSource) as f:
            return any(k.startswith("hon_") for k in f.keys())
    except (FileNotFoundError, OSError, up.DeserializationError):
        return False


def _select_maptree_loaders(maptree_infile: Path) -> tuple[Callable, Callable]:
    if _is_root(maptree_infile):
        if _is_lhaaso(maptree_infile):
            return load_lhaasomap_metadata, load_lhaasomap_data
        return load_maptree_metadata, load_maptree_data
    if _is_hdf5(maptree_infile):
        return load_maphd5_metadata, load_maphd5_data

    raise ValueError(
        f"Unsupported maptree format:  {maptree_infile!s} "
        "expected one of: .root, .hd5, .hdf5"
    )


def _write_smoothed_map_bin(
    bin_id: str, data_group: h5py.Group, map_data: ndarrf64 | ndarrbool, data_attrs: dict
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

    shape = map_data.shape
    ndim = map_data.ndim

    if ndim == 1:
        chunks = (max(1, shape[0] // 12),)

    elif ndim == 2:
        chunks = (max(1, shape[0] // 12), shape[1])

    else:
        chunks = tuple(
            max(1, shape[0] // 12) if i == 0 else s for i, s in enumerate(shape)
        )

    dset_data = data_group.create_dataset(
        bin_id,
        data=map_data,
        shape=map_data.shape,
        compression="gzip",
        compression_opts=4,
        chunks=chunks,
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
    """Smooth fhit-binned data and background skymaps and write them to HDF5.

    The function iterates over every fhit analysis bin in the maptree and
    applies a top-hat smoothing kernel. The radius for the data map comes
    from the PSF 68 percent containment radius at each pixel's declination
    bin, which produces a per-pixel radius map. When ``source_declination``
    is given, a single radius evaluated at that declination replaces the
    per-pixel map. This is faster and suits pointed analyses. Background
    maps are always smoothed with a fixed 5 degree radius, regardless of
    ``source_declination``.

    Both ROOT (``.root``) and HDF5 (``.hd5`` or ``.hdf5``) maptree formats
    are supported. The output HDF5 file has this structure::

        maptree/
          attrs: nside, startmjd, stopmjd, ntransits
          data/<bin_id>  smoothed observation counts per fhit bin
          bkg/<bin_id>   smoothed background counts per fhit bin

    The file is read by :func:`read_smoothed_map`.

    :param maptree_infile: input maptree file (``.root``, ``.hd5``, or
        ``.hdf5``)
    :type maptree_infile: pathlib.Path
    :param response_infile: detector response file used to derive PSF
        containment radii per declination bin
    :type response_infile: pathlib.Path
    :param outfile_path: destination path for the output HDF5 file
    :type outfile_path: pathlib.Path
    :param declination_range_min: lower bound of the declination ROI, in
        degrees
    :type declination_range_min: float
    :param declination_range_max: upper bound of the declination ROI, in
        degrees
    :type declination_range_max: float
    :param source_declination: if given, use a single PSF radius evaluated at
        this declination, in degrees, for all pixels instead of a per-pixel
        radius map. Defaults to ``None``.
    :type source_declination: float or None
    :returns: None
    :rtype: None

    **Example: all-sky analysis with a per-pixel PSF radius**

    .. code-block:: python

        save_smoothed_map(
            maptree_infile=Path("maptree.root"),
            response_infile=Path("detector_response.root"),
            outfile_path=Path("smoothed_maptree.hd5"),
            declination_range_min=-26.0,
            declination_range_max=64.0,
        )

    **Example: pointed analysis with a single radius at the source declination**

    .. code-block:: python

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

    with _atomic_h5_writer(outfile_path) as iohd5:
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
    """Load a smoothed fhit-binned maptree written by :func:`save_smoothed_map`.

    The function reads the HDF5 file and returns the observation metadata
    and the per-bin smoothed maps as nested ordered dicts. Both the data
    (observation counts) and the background counts are loaded for every
    fhit bin present in the file.

    :param smoothed_map_filepath: path to the HDF5 file written by
        :func:`save_smoothed_map`
    :type smoothed_map_filepath: pathlib.Path
    :returns: a ``(metadata, map_data)`` tuple, where

        * ``metadata`` is an ordered dict with keys ``nside``, ``startmjd``,
          ``stopmjd``, and ``ntransits``
        * ``map_data`` is an ordered dict keyed by bin id. Each value is an
          ordered dict with keys ``"data"`` (smoothed observation counts) and
          ``"bkg"`` (smoothed background counts).
    :rtype: tuple[MaptreeMetadataContainer, MaptreeContainer]

    **Example**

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
    this function operates on a single map built from gamma-ray events
    selected within an energy range. There is no fhit-bin dimension, and a
    single fixed PSF radius applies to all pixels. No per-declination radius
    map is used.

    The output HDF5 file has this structure::

        map/
          attrs: nside, startmjd, stopmjd, energy_min, energy_max, ntransits
          data   smoothed observation counts

    The file is read by :func:`read_smoothed_map_energy`.

    :param map_filepath: path to the input energy-binned map file
    :type map_filepath: pathlib.Path
    :param psf_radius: top-hat smoothing radius, in degrees
    :type psf_radius: float
    :param declination_range_min: lower bound of the declination ROI, in
        degrees
    :type declination_range_min: float
    :param declination_range_max: upper bound of the declination ROI, in
        degrees
    :type declination_range_max: float
    :param outfile_path: destination path for the output HDF5 file
    :type outfile_path: pathlib.Path
    :returns: None
    :rtype: None

    **Example**

    .. code-block:: python

        save_smoothed_map_energy(
            map_filepath=Path("energy_map_1-10TeV.hd5"),
            psf_radius=0.5,  # 0.5 deg top-hat smoothing radius
            declination_range_min=-26.0,
            declination_range_max=64.0,
            outfile_path=Path("smoothed_energy_map_1-10TeV.hd5"),
        )
    """
    metadata, data_map = load_energy_map(map_filepath)
    with _atomic_h5_writer(outfile_path) as iohd5:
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
    """Load a smoothed energy-binned skymap written by :func:`save_smoothed_map_energy`.

    :param smoothed_map_filepath: path to the HDF5 file written by
        :func:`save_smoothed_map_energy`
    :type smoothed_map_filepath: pathlib.Path
    :returns: a ``(metadata, data)`` tuple, where

        * ``metadata`` is an ordered dict with keys ``nside``, ``startmjd``,
          ``stopmjd``, ``energy_min``, ``energy_max``, and ``ntransits``
        * ``data`` is the smoothed observation counts array
    :rtype: tuple[dict[str, float], numpy.ndarray]

    **Example**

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


def save_smoothed_map_lhaaso(
    map_filepath: Path, response_infile: Path, outfile_path: Path
):
    """Smooth a LHAASO gamma-ray skymap and write it to an HDF5 file.

    This is specific to LHAASO format

    The output HDF5 file has the following structure::

        map/
          attrs: nside, startmjd, stopmjd, energy_min, energy_max, ntransits
          data  — smoothed observation counts

    The file is read by :func:`read_smoothed_map_lhaaso`.

    :param map_filepath: path to the input energy-binned map file
    :param response_infile path to the response file:
    :param outfile_path: destination path for the output HDF5 file

    Example usage:

    .. code-block:: python

        save_smoothed_map_lhaaso(
            map_filepath=Path("lhhaso_map.hd5"),
            psf_radius=0.5,  # 0.5° top-hat smoothing radius
            declination_range_min=-20.0,
            declination_range_max=80.0,
            outfile_path=Path("smoothed_energy_map_1-10TeV.hd5"),
        )
    """
    load_metadata, load_data = _select_maptree_loaders(map_filepath)
    maptree_metadata = load_metadata(map_filepath)

    smoothed_bkg_mask = erosion_h2d(
        maptree_metadata.mask, roi_radius=5.0, pix_size=maptree_metadata.ra_width
    )

    with _atomic_h5_writer(outfile_path) as iohd5:
        outmaptree = iohd5.create_group("maptree")
        obs_group = outmaptree.create_group("data")
        bkg_group = outmaptree.create_group("bkg")
        mask_group = outmaptree.create_group("mask")

        outmaptree.attrs["nbins_ra"] = maptree_metadata.nbins_ra
        outmaptree.attrs["nbins_dec"] = maptree_metadata.nbins_dec
        outmaptree.attrs["ra_centers"] = maptree_metadata.ra_centers
        outmaptree.attrs["dec_centers"] = maptree_metadata.dec_centers
        outmaptree.attrs["dec_fov_min"] = maptree_metadata.dec_fov_min
        outmaptree.attrs["dec_fov_max"] = maptree_metadata.dec_fov_max
        outmaptree.attrs["ntransits"] = maptree_metadata.ntransits
        outmaptree.attrs["startmjd"] = maptree_metadata.startmjd
        outmaptree.attrs["stopmjd"] = maptree_metadata.stopmjd
        outmaptree.attrs["ra_width"] = maptree_metadata.ra_width
        outmaptree.attrs["dec_width"] = maptree_metadata.dec_width
        outmaptree.attrs["ra_range"] = maptree_metadata.ra_range
        outmaptree.attrs["dec_range"] = maptree_metadata.dec_range
        outmaptree.attrs["analysis_bins"] = maptree_metadata.analysis_bins
        outmaptree.attrs["mask_bkg_smoothed"] = smoothed_bkg_mask

        radii_per_dec = get_psf_containment_radii(response_infile)
        for bin_id in tqdm(
            maptree_metadata.analysis_bins,
            total=len(maptree_metadata.analysis_bins),
            desc="Smoothing data maps",
        ):
            data_map, bkg_map = load_data(map_filepath, bin_id)

            # NOTE: compute psf map on the fly (avoids high memory usage)
            psf_radius = radii_per_dec.dec_bin_containment_map[bin_id]

            smoothed_data = smooth_h2d(
                data_map,
                roi_radius=psf_radius,
                pix_size=maptree_metadata.ra_width,
                mask=maptree_metadata.mask,
            )

            _write_smoothed_map_bin(
                bin_id,
                obs_group,
                smoothed_data,
                data_attrs={"Maptype": "Observation Counts (Smoothed)"},
            )
            del smoothed_data

            smoothed_bkg = smooth_h2d(
                bkg_map,
                roi_radius=5.0,
                pix_size=maptree_metadata.ra_width,
                mask=maptree_metadata.mask,
            )

            _write_smoothed_map_bin(
                bin_id,
                bkg_group,
                smoothed_bkg,
                data_attrs={"Maptype": "Background Counts (Smoothed)"},
            )
            del smoothed_bkg

            smoothed_mask = erosion_h2d(
                maptree_metadata.mask,
                roi_radius=psf_radius,
                pix_size=maptree_metadata.ra_width,
            )

            _write_smoothed_map_bin(
                bin_id, mask_group, smoothed_mask, data_attrs={"Maptype": "Mask (Eroded)"}
            )
            del smoothed_mask


def read_smoothed_lhaaso_map(
    smoothed_map_filepath: Path,
) -> tuple[LHAASOMetadataContainer, MaptreeContainer]:
    """Load a smoothed fhit-binned maptree produced by :func:`save_smoothed_map`.

    Reads the HDF5 file and returns the observation metadata and the per-bin smoothed
    maps as nested ordered dicts.  Both the data (observation counts) and background
    counts are loaded for every fhit bin present in the file.

    :param smoothed_map_filepath: path to the HDF5 file written by
        :func:`save_smoothed_map`
    :return: a ``(metadata, map_data)`` tuple where

        * ``metadata`` — ordered dict with keys ``nside``, ``startmjd``,
          ``stopmjd``, ``ntransits``
        * ``map_data`` — ordered dict keyed by bin id; each value is an ordered dict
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
    outmaptree_map_data = collections.OrderedDict()
    with h5py.File(smoothed_map_filepath, "r") as iohd5:
        outmaptree_metadata = LHAASOMetadataContainer(
            nbins_ra=iohd5["maptree"].attrs["nbins_ra"],
            nbins_dec=iohd5["maptree"].attrs["nbins_dec"],
            ra_centers=iohd5["maptree"].attrs["ra_centers"],
            dec_centers=iohd5["maptree"].attrs["dec_centers"],
            dec_fov_min=iohd5["maptree"].attrs["dec_fov_min"],
            dec_fov_max=iohd5["maptree"].attrs["dec_fov_max"],
            ntransits=iohd5["maptree"].attrs["ntransits"],
            startmjd=iohd5["maptree"].attrs["startmjd"],
            stopmjd=iohd5["maptree"].attrs["stopmjd"],
            ra_width=iohd5["maptree"].attrs["ra_width"],
            dec_width=iohd5["maptree"].attrs["dec_width"],
            ra_range=iohd5["maptree"].attrs["ra_range"],
            dec_range=iohd5["maptree"].attrs["dec_range"],
            analysis_bins=list(iohd5["maptree"]["data"].keys()),
            mask=iohd5["maptree"].attrs["mask_bkg_smoothed"],
        )

        for bin_id in iohd5["maptree"]["data"].keys():
            outmaptree_map_data[bin_id] = collections.OrderedDict(
                {
                    "data": iohd5["maptree"]["data"][bin_id][:],
                    "bkg": iohd5["maptree"]["bkg"][bin_id][:],
                    "mask": iohd5["maptree"]["mask"][bin_id][:],
                }
            )
    return outmaptree_metadata, outmaptree_map_data
