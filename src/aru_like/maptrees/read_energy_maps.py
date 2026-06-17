from pathlib import Path

import healpy as hp
from astropy.io import fits

from aru_like.typing.types_catalog import ndarrf64


def load_exposure_map(file_path: Path) -> ndarrf64:
    """Load exposure map to perform scaling of long-term observations"""
    exp_hpx_map = hp.read_map(file_path)
    return exp_hpx_map


def load_energy_map(file_path: Path) -> tuple[dict, ndarrf64]:
    """Load an energy-binned HEALPix skymap from a FITS file.

    Reads the map pixel data via healpy and extracts metadata from the FITS
    header. ``ntransits`` is derived as ``stop_mjd - start_mjd``.

    :param file_path: Path to the FITS HEALPix file.
    :return: A tuple ``(metadata, map_data)`` where ``metadata`` is a dict with
        keys ``nside``, ``start_mjd``, ``stop_mjd``, ``ntransits``,
        ``energy_min``, and ``energy_max``, and ``map_data`` is the
        flat pixel array of photon counts.
    """
    map_metadata = {}

    hpx_energy_map = hp.read_map(file_path)

    with fits.open(file_path) as ihdu:
        map_metadata["start_mjd"] = ihdu[1].header["STARTMJD"]
        map_metadata["stop_mjd"] = ihdu[1].header["STOPMJD"]
        map_metadata["nside"] = hp.npix2nside(hpx_energy_map)
        map_metadata["ntransits"] = map_metadata["stop_mjd"] - map_metadata["start_mjd"]
        map_metadata["energy_min"] = ihdu[1].header["ENERGY_MIN"]
        map_metadata["energy_max"] = ihdu[1].header["ENERGY_MAX"]
    return map_metadata, hpx_energy_map
