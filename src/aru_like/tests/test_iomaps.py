"""Unit tests for ``aru_like.smoothing.iomaps``.

Covers:

* ``_write_smoothed_map_bin``  : HDF5 dataset + attributes + compression
* ``_is_root`` / ``_is_hdf5`` / ``_select_maptree_loaders`` : format dispatch
* ``save_smoothed_map``        : all (format x source_declination) branches
* ``read_smoothed_map``        : non-empty and empty round-trips
* ``save_smoothed_map_energy`` / ``read_smoothed_map_energy`` : round-trip

All heavy dependencies (maptree loaders, response helpers, smoothing kernel)
are monkeypatched so the tests are fast and hermetic.
"""

from __future__ import annotations

import collections
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

import aru_like.smoothing.iomaps as ssm
from aru_like.typing import MaptreeMetadataContainer, PsfContainmentContainer

# --------------------------------------------------------------------------- #
# Constants and fixtures
# --------------------------------------------------------------------------- #

NSIDE = 1
NPIX = 12 * NSIDE**2
BINS = ["0", "1"]
DEC_MIN, DEC_MAX = -26.0, 64.0

ENERGY_META = {
    "nside": NSIDE,
    "startmjd": 59000.0,
    "stopmjd": 59001.0,
    "energy_min": 1.0,
    "energy_max": 10.0,
    "ntransits": 42,
}


@pytest.fixture(autouse=True)
def _silence_tqdm(monkeypatch):
    """Stop tqdm from spamming test output."""
    monkeypatch.setattr(ssm, "tqdm", lambda x, **kw: x)


@pytest.fixture
def fake_metadata():
    return MaptreeMetadataContainer(
        nside=NSIDE,
        ntransits=42,
        startmjd=59000.0,
        stopmjd=59001.0,
        analysis_bins=list(BINS),
    )


@pytest.fixture
def fake_map():
    """Small deterministic skymap array."""
    return np.arange(NPIX, dtype=np.float64)


@pytest.fixture
def fake_radii_per_dec():
    """``dec_bin_containment_map[bin_id]`` is a per-pixel radius array."""
    return PsfContainmentContainer(
        upper_edges=np.array([0.0, 1.0, 2.0]),
        lower_edges=np.array([-1.0, 0.0, 1.0]),
        dec_bin_containment_map=collections.OrderedDict(
            (bid, np.full(NPIX, 0.5 + 0.1 * i)) for i, bid in enumerate(BINS)
        ),
    )


@pytest.fixture
def smooth_spy(monkeypatch):
    """Make ``smooth_map`` a recording passthrough so outputs equal inputs."""
    spy = MagicMock(side_effect=lambda m, **kw: m)
    monkeypatch.setattr(ssm, "smooth_map", spy)
    return spy


@pytest.fixture
def response_spies(monkeypatch, fake_radii_per_dec):
    """Patch the response helpers used by ``save_smoothed_map``."""
    spies = SimpleNamespace(
        per_pixel=MagicMock(return_value=fake_radii_per_dec),
        single=MagicMock(return_value=fake_radii_per_dec),
    )
    monkeypatch.setattr(ssm, "get_psf_containment_radii", spies.per_pixel)
    monkeypatch.setattr(ssm, "get_psf_containment_radii_single_dec_bin", spies.single)
    # Index array used as ``dec_bin_containment_map[bin_id][all_dec_bins]``.
    monkeypatch.setattr(
        ssm, "get_all_dec_bins", lambda *a, **kw: np.zeros(NPIX, dtype=int)
    )
    return spies


@pytest.fixture
def patch_maptree_loaders(monkeypatch, fake_metadata, fake_map):
    """Every ROOT/HDF5 maptree loader returns the fake metadata and map."""
    for fmt in ("maptree", "maphd5"):
        monkeypatch.setattr(ssm, f"load_{fmt}_metadata", lambda *a: fake_metadata)
        monkeypatch.setattr(ssm, f"load_{fmt}_data", lambda *a: (fake_map, fake_map))


@pytest.fixture
def patch_energy_loader(monkeypatch, fake_map):
    monkeypatch.setattr(ssm, "load_energy_map", lambda *a: (dict(ENERGY_META), fake_map))


def _save_smoothed(tmp_path, suffix=".hd5", **kwargs):
    outfile = tmp_path / "smoothed.hd5"
    ssm.save_smoothed_map(
        maptree_infile=tmp_path / f"maptree{suffix}",
        response_infile=tmp_path / "response.root",
        outfile_path=outfile,
        declination_range_min=DEC_MIN,
        declination_range_max=DEC_MAX,
        **kwargs,
    )
    return outfile


def _save_smoothed_energy(tmp_path):
    outfile = tmp_path / "smoothed_energy.hd5"
    ssm.save_smoothed_map_energy(
        map_filepath=tmp_path / "energy.hd5",
        psf_radius=0.5,
        declination_range_min=DEC_MIN,
        declination_range_max=DEC_MAX,
        outfile_path=outfile,
    )
    return outfile


# --------------------------------------------------------------------------- #
# Format-dispatch helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name, expected",
    [
        ("x.root", True),
        ("X.ROOT", True),
        ("path/to/x.root", True),
        ("x.hd5", False),
        ("x.hdf5", False),
        ("x.fits", False),
        ("xroot", False),
    ],
)
def test_is_root(name, expected):
    assert ssm._is_root(Path(name)) is expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("x.hd5", True),
        ("x.hdf5", True),
        ("x.HDF5", True),
        ("x.root", False),
        ("x.fits", False),
        ("xhd5", False),  # no leading dot -- must NOT match
    ],
)
def test_is_hdf5(name, expected):
    assert ssm._is_hdf5(Path(name)) is expected


def test_select_maptree_loaders_root():
    meta, data = ssm._select_maptree_loaders(Path("x.root"))
    assert meta is ssm.load_maptree_metadata
    assert data is ssm.load_maptree_data


@pytest.mark.parametrize("suffix", [".hd5", ".hdf5", ".HDF5"])
def test_select_maptree_loaders_hdf5(suffix):
    meta, data = ssm._select_maptree_loaders(Path(f"x{suffix}"))
    assert meta is ssm.load_maphd5_metadata
    assert data is ssm.load_maphd5_data


@pytest.mark.parametrize("suffix", [".fits", ".txt", "", ".roothd5", "hd5"])
def test_select_maptree_loaders_unsupported(suffix):
    with pytest.raises(ValueError, match="Unsupported maptree format"):
        ssm._select_maptree_loaders(Path(f"x{suffix}"))


# --------------------------------------------------------------------------- #
# _write_smoothed_map_bin
# --------------------------------------------------------------------------- #


def test_write_smoothed_map_bin_writes_dataset_and_attrs(tmp_path, fake_map):
    out = tmp_path / "out.hd5"
    attrs = {"Maptype": "Test Map", "Other": 1}

    with h5py.File(out, "w") as f:
        grp = f.create_group("data")
        ssm._write_smoothed_map_bin("bin0", grp, fake_map, attrs)

    with h5py.File(out, "r") as f:
        ds = f["data"]["bin0"]
        np.testing.assert_array_equal(ds[:], fake_map)
        assert ds.attrs["Maptype"] == "Test Map"
        assert ds.attrs["Other"] == 1
        assert ds.compression == "gzip"
        assert ds.compression_opts == 4
        assert ds.shuffle is True


# --------------------------------------------------------------------------- #
# save_smoothed_map
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("suffix", [".root", ".hd5", ".hdf5"])
@pytest.mark.parametrize("source_dec", [None, 22.0], ids=["per-pixel", "single-dec"])
@pytest.mark.usefixtures("patch_maptree_loaders", "smooth_spy", "response_spies")
def test_save_smoothed_map_roundtrip(tmp_path, suffix, source_dec, fake_map):
    outfile = _save_smoothed(tmp_path, suffix, source_declination=source_dec)

    with h5py.File(outfile, "r") as f:
        grp = f["maptree"]
        assert set(grp.keys()) >= {"data", "bkg"}
        assert set(grp["data"].keys()) == set(BINS)
        assert set(grp["bkg"].keys()) == set(BINS)
        assert grp.attrs["nside"] == NSIDE
        assert grp.attrs["ntransits"] == 42
        assert grp.attrs["startmjd"] == 59000.0
        assert grp.attrs["stopmjd"] == 59001.0
        for bid in BINS:
            assert grp["data"][bid].attrs["Maptype"] == "Observation Counts (Smoothed)"
            assert grp["bkg"][bid].attrs["Maptype"] == "Background Counts (Smoothed)"

    meta, data = ssm.read_smoothed_map(outfile)
    assert meta.nside == NSIDE
    assert meta.ntransits == 42
    assert sorted(data.keys()) == sorted(BINS)
    for bid in BINS:
        np.testing.assert_array_equal(data[bid]["data"], fake_map)
        np.testing.assert_array_equal(data[bid]["bkg"], fake_map)


def test_save_smoothed_map_unsupported_format_raises(tmp_path):
    """The public entry point surfaces the ValueError before opening output."""
    with pytest.raises(ValueError, match="Unsupported maptree format"):
        _save_smoothed(tmp_path, suffix=".fits")
    assert not (tmp_path / "smoothed.hd5").exists()


@pytest.mark.usefixtures("patch_maptree_loaders", "smooth_spy")
def test_save_smoothed_map_per_pixel_response_without_source_dec(
    tmp_path, response_spies
):
    _save_smoothed(tmp_path)
    response_spies.per_pixel.assert_called_once()
    response_spies.single.assert_not_called()


@pytest.mark.usefixtures("patch_maptree_loaders", "smooth_spy")
def test_save_smoothed_map_single_dec_response_with_source_dec(tmp_path, response_spies):
    _save_smoothed(tmp_path, source_declination=22.0)
    response_spies.single.assert_called_once_with(
        tmp_path / "response.root", source_declination=22.0
    )
    response_spies.per_pixel.assert_not_called()


@pytest.mark.usefixtures("patch_maptree_loaders", "response_spies")
def test_save_smoothed_map_passes_radians(tmp_path, smooth_spy):
    """Degree->radian conversion in the data and bkg ``smooth_map`` calls."""
    _save_smoothed(tmp_path)

    # Two smooth_map calls per bin: data + bkg.
    assert smooth_spy.call_count == 2 * len(BINS)
    for call in smooth_spy.call_args_list:
        assert call.kwargs["dec_min"] == pytest.approx(np.deg2rad(DEC_MIN))
        assert call.kwargs["dec_max"] == pytest.approx(np.deg2rad(DEC_MAX))

    # Background calls always use 5 degrees.
    bkg_calls = [
        c
        for c in smooth_spy.call_args_list
        if c.kwargs["roi_radius"] == pytest.approx(np.deg2rad(5.0))
    ]
    assert len(bkg_calls) == len(BINS)


# --------------------------------------------------------------------------- #
# read_smoothed_map
# --------------------------------------------------------------------------- #


def test_read_smoothed_map_empty_file(tmp_path):
    """Exercises the loop body with zero analysis bins."""
    p = tmp_path / "empty.hd5"
    with h5py.File(p, "w") as f:
        g = f.create_group("maptree")
        g.attrs["nside"] = NSIDE
        g.attrs["startmjd"] = 0.0
        g.attrs["stopmjd"] = 1.0
        g.attrs["ntransits"] = 0
        g.create_group("data")
        g.create_group("bkg")

    meta, data = ssm.read_smoothed_map(p)
    assert data == {}
    assert meta.nside == NSIDE
    assert meta.ntransits == 0


# --------------------------------------------------------------------------- #
# Energy map save / read
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("patch_energy_loader", "smooth_spy")
def test_save_smoothed_map_energy_roundtrip(tmp_path, fake_map):
    outfile = _save_smoothed_energy(tmp_path)

    with h5py.File(outfile, "r") as f:
        assert "data" in f["map"]
        for key in ("nside", "energy_min", "energy_max", "ntransits"):
            assert f["map"].attrs[key] == ENERGY_META[key]

    out_meta, out_data = ssm.read_smoothed_map_energy(outfile)
    assert out_meta == ENERGY_META
    np.testing.assert_array_equal(out_data, fake_map)


@pytest.mark.usefixtures("patch_energy_loader")
def test_save_smoothed_map_energy_passes_deg2rad(tmp_path, smooth_spy):
    _save_smoothed_energy(tmp_path)

    kwargs = smooth_spy.call_args.kwargs
    assert kwargs["roi_radius"] == pytest.approx(np.deg2rad(0.5))
    assert kwargs["dec_min"] == pytest.approx(np.deg2rad(DEC_MIN))
    assert kwargs["dec_max"] == pytest.approx(np.deg2rad(DEC_MAX))
