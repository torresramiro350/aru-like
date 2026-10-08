"""Unit tests for ``save_smoothed_map``.

Covers:

* ``_write_smoothed_map_bin``  : HDF5 dataset + attributes + compression
* ``_is_root`` / ``_is_hdf5`` / ``_select_maptree_loaders`` : format dispatch
* ``save_smoothed_map``        : all four (format x source_declination) branches
* ``read_smoothed_map``        : non-empty and empty round-trips
* ``save_smoothed_map_energy`` / ``read_smoothed_map_energy`` : round-trip

All heavy dependencies (maptree loaders, response helpers, smoothing kernel)
are mocked so the tests are fast and hermetic.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# Make the package importable when tests are run from ``tests/`` without the
# package being pip-installed.  REPO_ROOT should be the directory that
# *contains* the top-level package directory.
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ssm = importlib.import_module("aru_like.smoothing.save_smoothed_map")

# --------------------------------------------------------------------------- #
# Constants and fixtures
# --------------------------------------------------------------------------- #

NSIDE = 1
NPIX = 12 * NSIDE**2
BINS = ["0", "1"]


@pytest.fixture(autouse=True)
def _silence_tqdm():
    """Stop tqdm from spamming test output."""
    with patch.object(ssm, "tqdm", side_effect=lambda x, **kw: x):
        yield


@pytest.fixture
def fake_metadata():
    """Stand-in for the maptree metadata object (attribute-style access)."""
    md = MagicMock()
    md.nside = NSIDE
    md.startmjd = 59000.0
    md.stopmjd = 59001.0
    md.ntransits = 42
    md.analysis_bins = list(BINS)
    return md


@pytest.fixture
def fake_map():
    """Small deterministic skymap array."""
    return np.arange(NPIX, dtype=np.float64)


@pytest.fixture
def fake_radii_per_dec():
    """Stand-in for the object returned by the response helpers.

    ``dec_bin_containment_map[bin_id]`` is a per-pixel radius array.
    """
    r = MagicMock()
    r.lower_edges = np.array([-1.0, 0.0, 1.0])
    r.dec_bin_containment_map = {
        bid: np.full(NPIX, 0.5 + 0.1 * i, dtype=np.float64) for i, bid in enumerate(BINS)
    }
    return r


@pytest.fixture
def patch_smooth_map():
    """Make ``smooth_map`` a passthrough so output arrays equal input arrays."""
    with patch.object(ssm, "smooth_map", side_effect=lambda m, **kw: m):
        yield


@pytest.fixture
def patch_response(fake_radii_per_dec):
    """Patch all three response-side helpers used by ``save_smoothed_map``."""
    with (
        patch.object(ssm, "get_psf_containment_radii", return_value=fake_radii_per_dec),
        patch.object(
            ssm,
            "get_psf_containment_radii_single_dec_bin",
            return_value=fake_radii_per_dec,
        ),
        patch.object(
            ssm,
            "get_all_dec_bins",
            # Index array used as ``dec_bin_containment_map[bin_id][all_dec_bins]``.
            return_value=np.zeros(NPIX, dtype=int),
        ),
    ):
        yield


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
# save_smoothed_map (round-trip, all code paths)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("suffix", [".root", ".hd5", ".hdf5"])
@pytest.mark.parametrize("source_dec", [None, 22.0], ids=["per-pixel", "single-dec"])
def test_save_smoothed_map_roundtrip(
    tmp_path,
    suffix,
    source_dec,
    fake_metadata,
    fake_map,
    patch_smooth_map,
    patch_response,
):
    infile = tmp_path / f"maptree{suffix}"
    response = tmp_path / "response.root"
    outfile = tmp_path / "smoothed.hd5"

    if suffix == ".root":
        meta_patch = patch.object(
            ssm, "load_maptree_metadata", return_value=fake_metadata
        )
        data_patch = patch.object(
            ssm, "load_maptree_data", return_value=(fake_map, fake_map)
        )
    else:
        meta_patch = patch.object(ssm, "load_maphd5_metadata", return_value=fake_metadata)
        data_patch = patch.object(
            ssm, "load_maphd5_data", return_value=(fake_map, fake_map)
        )

    with meta_patch, data_patch:
        ssm.save_smoothed_map(
            maptree_infile=infile,
            response_infile=response,
            outfile_path=outfile,
            declination_range_min=-26.0,
            declination_range_max=64.0,
            source_declination=source_dec,
        )

    # --- output structure ---
    with h5py.File(outfile, "r") as f:
        assert "maptree" in f
        assert set(f["maptree"].keys()) >= {"data", "bkg"}
        assert set(f["maptree"]["data"].keys()) == set(BINS)
        assert set(f["maptree"]["bkg"].keys()) == set(BINS)
        assert f["maptree"].attrs["nside"] == NSIDE
        assert f["maptree"].attrs["ntransits"] == 42
        assert f["maptree"].attrs["startmjd"] == 59000.0
        assert f["maptree"].attrs["stopmjd"] == 59001.0

        for bid in BINS:
            assert (
                f["maptree"]["data"][bid].attrs["Maptype"]
                == "Observation Counts (Smoothed)"
            )
            assert (
                f["maptree"]["bkg"][bid].attrs["Maptype"]
                == "Background Counts (Smoothed)"
            )

    # --- round-trip through the reader ---
    meta, data = ssm.read_smoothed_map(outfile)
    # If MaptreeMetadataContainer uses attribute access instead of __getitem__,
    # swap these two lines to ``meta.nside`` / ``meta.ntransits``.
    assert meta.nside == NSIDE
    assert meta.ntransits == 42
    assert sorted(data.keys()) == sorted(BINS)
    for bid in BINS:
        np.testing.assert_array_equal(data[bid]["data"], fake_map)
        np.testing.assert_array_equal(data[bid]["bkg"], fake_map)


def test_save_smoothed_map_unsupported_format_raises(tmp_path):
    """The public entry point surfaces the ValueError before opening output."""
    with pytest.raises(ValueError, match="Unsupported maptree format"):
        ssm.save_smoothed_map(
            maptree_infile=tmp_path / "not_a_maptree.fits",
            response_infile=tmp_path / "r.root",
            outfile_path=tmp_path / "out.hd5",
            declination_range_min=-26.0,
            declination_range_max=64.0,
        )
    # No half-written output should have been created.
    assert not (tmp_path / "out.hd5").exists()


def test_save_smoothed_map_calls_correct_response_helper(
    tmp_path, fake_metadata, fake_map, patch_smooth_map, fake_radii_per_dec
):
    """``source_declination=None`` -> per-pixel helper; otherwise -> single-dec."""
    infile = tmp_path / "maptree.hd5"
    outfile = tmp_path / "smoothed.hd5"

    with (
        patch.object(ssm, "load_maphd5_metadata", return_value=fake_metadata),
        patch.object(ssm, "load_maphd5_data", return_value=(fake_map, fake_map)),
        patch.object(
            ssm, "get_psf_containment_radii", return_value=fake_radii_per_dec
        ) as per_pixel,
        patch.object(ssm, "get_all_dec_bins", return_value=np.zeros(NPIX, dtype=int)),
        patch.object(
            ssm,
            "get_psf_containment_radii_single_dec_bin",
            return_value=fake_radii_per_dec,
        ) as single,
    ):
        # Per-pixel path
        ssm.save_smoothed_map(
            maptree_infile=infile,
            response_infile=tmp_path / "r.root",
            outfile_path=outfile,
            declination_range_min=-26.0,
            declination_range_max=64.0,
        )
        per_pixel.assert_called_once()
        single.assert_not_called()
        per_pixel.reset_mock()

        # Single-dec path
        ssm.save_smoothed_map(
            maptree_infile=infile,
            response_infile=tmp_path / "r.root",
            outfile_path=outfile,
            declination_range_min=-26.0,
            declination_range_max=64.0,
            source_declination=22.0,
        )
        single.assert_called_once_with(tmp_path / "r.root", source_declination=22.0)
        per_pixel.assert_not_called()


def test_save_smoothed_map_passes_radians(
    tmp_path, fake_metadata, fake_map, fake_radii_per_dec
):
    """Confirm degree->radian conversion in the data and bkg smooth_map calls."""
    infile = tmp_path / "maptree.hd5"
    outfile = tmp_path / "smoothed.hd5"

    with (
        patch.object(ssm, "load_maphd5_metadata", return_value=fake_metadata),
        patch.object(ssm, "load_maphd5_data", return_value=(fake_map, fake_map)),
        patch.object(ssm, "get_psf_containment_radii", return_value=fake_radii_per_dec),
        patch.object(ssm, "get_all_dec_bins", return_value=np.zeros(NPIX, dtype=int)),
        patch.object(ssm, "smooth_map", side_effect=lambda m, **kw: m) as sm,
    ):
        ssm.save_smoothed_map(
            maptree_infile=infile,
            response_infile=tmp_path / "r.root",
            outfile_path=outfile,
            declination_range_min=-26.0,
            declination_range_max=64.0,
        )

    # Two smooth_map calls per bin: data + bkg.  One bin here (BINS has two,
    # so 4 calls total; adjust if you change BINS).
    n_bins = len(BINS)
    assert sm.call_count == 2 * n_bins

    for call in sm.call_args_list:
        _, kwargs = call
        assert kwargs["dec_min"] == pytest.approx(np.deg2rad(-26.0))
        assert kwargs["dec_max"] == pytest.approx(np.deg2rad(64.0))

    # Background calls always use 5 degrees.
    bkg_calls = [
        c
        for c in sm.call_args_list
        if c.kwargs["roi_radius"] == pytest.approx(np.deg2rad(5.0))
    ]
    assert len(bkg_calls) == n_bins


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


def test_save_smoothed_map_energy_roundtrip(tmp_path, fake_map, patch_smooth_map):
    infile = tmp_path / "energy.hd5"
    outfile = tmp_path / "smoothed_energy.hd5"
    meta = {
        "nside": NSIDE,
        "startmjd": 59000.0,
        "stopmjd": 59001.0,
        "energy_min": 1.0,
        "energy_max": 10.0,
        "ntransits": 42,
    }

    with patch.object(ssm, "load_energy_map", return_value=(meta, fake_map)):
        ssm.save_smoothed_map_energy(
            map_filepath=infile,
            psf_radius=0.5,
            declination_range_min=-26.0,
            declination_range_max=64.0,
            outfile_path=outfile,
        )

    with h5py.File(outfile, "r") as f:
        assert "map" in f
        assert "data" in f["map"]
        assert f["map"].attrs["nside"] == NSIDE
        assert f["map"].attrs["energy_min"] == 1.0
        assert f["map"].attrs["energy_max"] == 10.0
        assert f["map"].attrs["ntransits"] == 42

    out_meta, out_data = ssm.read_smoothed_map_energy(outfile)
    assert out_meta["nside"] == NSIDE
    assert out_meta["startmjd"] == 59000.0
    assert out_meta["stopmjd"] == 59001.0
    assert out_meta["energy_min"] == 1.0
    assert out_meta["energy_max"] == 10.0
    assert out_meta["ntransits"] == 42
    np.testing.assert_array_equal(out_data, fake_map)


def test_save_smoothed_map_energy_passes_deg2rad(tmp_path, fake_map):
    """Ensure degrees->radians conversion for the radius and ROI bounds."""
    infile = tmp_path / "energy.hd5"
    outfile = tmp_path / "out.hd5"
    meta = {
        "nside": NSIDE,
        "startmjd": 0.0,
        "stopmjd": 1.0,
        "energy_min": 1.0,
        "energy_max": 10.0,
        "ntransits": 0,
    }

    with (
        patch.object(ssm, "load_energy_map", return_value=(meta, fake_map)),
        patch.object(ssm, "smooth_map", side_effect=lambda m, **kw: m) as sm,
    ):
        ssm.save_smoothed_map_energy(
            map_filepath=infile,
            psf_radius=0.5,
            declination_range_min=-26.0,
            declination_range_max=64.0,
            outfile_path=outfile,
        )

    _, kwargs = sm.call_args
    assert kwargs["roi_radius"] == pytest.approx(np.deg2rad(0.5))
    assert kwargs["dec_min"] == pytest.approx(np.deg2rad(-26.0))
    assert kwargs["dec_max"] == pytest.approx(np.deg2rad(64.0))
