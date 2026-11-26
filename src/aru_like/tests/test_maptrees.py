from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pytest
import uproot

from aru_like.maptrees import (
    load_energy_map,
    load_exposure_map,
    load_maphd5_data,
    load_maphd5_metadata,
    load_maptree_data,
    load_maptree_metadata,
)


def _write_root_maptree(
    path: Path,
    bin_names: list[str],
    data_maps: dict[str, np.ndarray],
    bkg_maps: dict[str, np.ndarray],
    startmjd: float = 59000.0,
    stopmjd: float = 59001.0,
    duration_hours: float = 24.0,
) -> None:
    """Write a minimal ROOT maptree matching the layout ``load_maptree_*`` expects:
    a ``BinInfo`` TTree (one row per bin) plus one ``nHit<name>/data`` and
    ``nHit<name>/bkg`` TTree per bin, each holding a single ``count`` branch with
    one entry per HEALPix pixel.
    """
    n = len(bin_names)
    with uproot.recreate(path) as f:
        f.mktree(
            "BinInfo",
            {
                "name": "str",
                "startMJD": np.float64,
                "stopMJD": np.float64,
                "totalDuration": np.float64,
            },
        )
        f["BinInfo"].extend(
            {
                "name": bin_names,
                "startMJD": [startmjd] * n,
                "stopMJD": [stopmjd] * n,
                "totalDuration": [duration_hours] * n,
            }
        )
        for name in bin_names:
            f.mktree(f"nHit{name}/data", {"count": np.float64})
            f[f"nHit{name}/data"].extend({"count": data_maps[name]})
            f.mktree(f"nHit{name}/bkg", {"count": np.float64})
            f[f"nHit{name}/bkg"].extend({"count": bkg_maps[name]})


def _write_hdf5_maptree(
    path: Path,
    data_maps: dict[str, np.ndarray],
    bkg_maps: dict[str, np.ndarray],
    nside: int,
    startmjd: float = 59000.0,
    stopmjd: float = 59001.0,
    ntransits: float = 1.0,
) -> None:
    with h5py.File(path, "w") as f:
        data_grp = f.create_group("data")
        data_grp.attrs["nside"] = nside
        data_grp.attrs["startmjd"] = startmjd
        data_grp.attrs["stopmjd"] = stopmjd
        data_grp.attrs["ntransits"] = ntransits
        bkg_grp = f.create_group("bkg")
        for bin_id, arr in data_maps.items():
            data_grp.create_dataset(bin_id, data=arr)
        for bin_id, arr in bkg_maps.items():
            bkg_grp.create_dataset(bin_id, data=arr)


def _write_energy_map(
    path: Path,
    skymap: np.ndarray,
    startmjd: float = 59000.0,
    stopmjd: float = 59001.0,
    emin: float = 1.0,
    emax: float = 10.0,
) -> None:
    extra_header = [
        ("STARTMJD", startmjd),
        ("STOPMJD", stopmjd),
        ("TRANSITS", stopmjd - startmjd),
        ("EMIN", emin),
        ("EMAX", emax),
    ]
    hp.write_map(
        path, skymap, extra_header=extra_header, overwrite=True, dtype=np.float64
    )


@pytest.fixture
def root_maptree(tmp_path, nside):
    """A padded-bin-name ROOT maptree: file stores ``nHit01``, queried as bin id ``"1"``."""
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(0)
    data = rng.poisson(5.0, size=npix).astype(np.float64)
    bkg = rng.poisson(4.0, size=npix).astype(np.float64)
    path = tmp_path / "maptree.root"
    _write_root_maptree(path, ["01"], {"01": data}, {"01": bkg})
    return path, data, bkg


@pytest.fixture
def hdf5_maptree(tmp_path, nside):
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(1)
    data = rng.poisson(5.0, size=npix).astype(np.float64)
    bkg = rng.poisson(4.0, size=npix).astype(np.float64)
    path = tmp_path / "maptree.hd5"
    _write_hdf5_maptree(path, {"01": data}, {"01": bkg}, nside)
    return path, data, bkg


@pytest.fixture
def energy_map(tmp_path, nside):
    npix = hp.nside2npix(nside)
    skymap = np.arange(npix, dtype=np.float64)
    path = tmp_path / "energy_map.fits.gz"
    _write_energy_map(path, skymap)
    return path, skymap


# --------------------------------------------------------------------------- #
# ROOT maptree
# --------------------------------------------------------------------------- #


def test_load_maptree_metadata_root(root_maptree, nside):
    path, _, _ = root_maptree
    meta = load_maptree_metadata(path)
    assert meta.nside == nside
    assert meta.startmjd == pytest.approx(59000.0)
    assert meta.stopmjd == pytest.approx(59001.0)
    assert meta.ntransits == pytest.approx(1.0)
    assert meta.analysis_bins == ["01"]


def test_load_maptree_data_with_padded_bin_id(root_maptree):
    path, data, bkg = root_maptree
    data_map, bkg_map = load_maptree_data(path, "1")
    np.testing.assert_array_equal(data_map, data)
    np.testing.assert_array_equal(bkg_map, bkg)


def test_load_maptree_data_falls_back_to_unpadded_bin_name(tmp_path, nside):
    # File stores the raw bin name "5" (not zero-padded "05"); "5".zfill(2)
    # misses "nHit05" so the loader must fall back to the raw "nHit5" key.
    npix = hp.nside2npix(nside)
    data = np.arange(npix, dtype=np.float64)
    bkg = np.zeros(npix, dtype=np.float64)
    path = tmp_path / "maptree_unpadded.root"
    _write_root_maptree(path, ["5"], {"5": data}, {"5": bkg})

    data_map, bkg_map = load_maptree_data(path, "5")
    np.testing.assert_array_equal(data_map, data)
    np.testing.assert_array_equal(bkg_map, bkg)


# --------------------------------------------------------------------------- #
# HDF5 maptree
# --------------------------------------------------------------------------- #


def test_load_maphd5_metadata(hdf5_maptree, nside):
    path, _, _ = hdf5_maptree
    meta = load_maphd5_metadata(path)
    assert meta.analysis_bins == ["01"]
    assert meta.nside == nside
    assert meta.startmjd == pytest.approx(59000.0)
    assert meta.stopmjd == pytest.approx(59001.0)
    assert meta.ntransits == pytest.approx(1.0)


def test_load_maphd5_data(hdf5_maptree):
    path, data, bkg = hdf5_maptree
    data_map, bkg_map = load_maphd5_data(path, "01")
    np.testing.assert_array_equal(data_map, data)
    np.testing.assert_array_equal(bkg_map, bkg)


# --------------------------------------------------------------------------- #
# Energy / exposure FITS maps
# --------------------------------------------------------------------------- #


def test_load_energy_map_metadata_and_data(energy_map, nside):
    path, skymap = energy_map
    meta, data_map = load_energy_map(path)
    assert meta["nside"] == nside
    assert meta["startmjd"] == pytest.approx(59000.0)
    assert meta["stopmjd"] == pytest.approx(59001.0)
    assert meta["ntransits"] == pytest.approx(1.0)
    assert meta["energy_min"] == pytest.approx(1.0)
    assert meta["energy_max"] == pytest.approx(10.0)
    np.testing.assert_array_equal(data_map, skymap)


def test_load_exposure_map_returns_written_values(tmp_path, nside):
    skymap = np.arange(hp.nside2npix(nside), dtype=np.float64)
    path = tmp_path / "exposure.fits.gz"
    hp.write_map(path, skymap, overwrite=True, dtype=np.float64)

    np.testing.assert_array_equal(load_exposure_map(path), skymap)
