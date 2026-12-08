"""CLI smoke tests for ``arumap`` (``aru_like.scripts.aru_sigmaps``).

The smoothed-map readers are monkeypatched to return synthetic maps; the rest of
each pipeline (TS, significance, FITS output, figures) runs for real.
"""

import collections
import sys

import healpy as hp
import numpy as np
import pytest
from astropy.io import fits

import aru_like.scripts.aru_sigmaps as aru_sigmaps
from aru_like.typing.types_catalog import MaptreeMetadataContainer

BINS = ["0", "1", "2"]


def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["arumap", *argv])
    aru_sigmaps.main()


def test_fhit_maps_writes_ts_and_sig_maps(tmp_path, monkeypatch, nside, maptree_factory):
    st_data = maptree_factory(BINS, lam=5.0, seed=1)
    bkg = maptree_factory(BINS, lam=5.0, seed=2)
    meta = MaptreeMetadataContainer(
        nside=nside, ntransits=1.0, startmjd=59000.0, stopmjd=59001.0, analysis_bins=BINS
    )
    tree = collections.OrderedDict((b, {"data": st_data[b], "bkg": bkg[b]}) for b in BINS)
    monkeypatch.setattr(aru_sigmaps, "read_smoothed_map", lambda path: (meta, tree))

    _run_main(
        monkeypatch, "fhit-maps", "st_smoothed.hd5", "lt_smoothed.hd5",
        "--low-bins", "0", "1", "--high-bins", "2", "--outdir", str(tmp_path), "--figs",
    )  # fmt: skip

    assert (tmp_path / "ts_skymap_st_all_bins.fits.gz").exists()
    sig = hp.read_map(tmp_path / "sigmap_skymap_st_all_bins.fits.gz")
    assert np.isfinite(sig[sig != hp.UNSEEN]).all()


def test_energy_maps_requires_exposure_map(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "energy-maps", "st.hd5", "lt.hd5")


def test_energy_maps_writes_ts_and_sig_maps(tmp_path, monkeypatch, maptree_factory):
    (st_map,) = maptree_factory(["0"], lam=5.0, seed=1).values()
    (lt_map,) = maptree_factory(["0"], lam=500.0, seed=2).values()
    meta = {
        "ntransits": 1.0,
        "startmjd": 59000.0,
        "stopmjd": 59001.0,
        "energy_min": 1.0,
        "energy_max": 10.0,
    }
    maps = {"st_smoothed.hd5": st_map, "lt_smoothed.hd5": lt_map}
    monkeypatch.setattr(
        aru_sigmaps, "read_smoothed_map_energy", lambda path: (meta, maps[path.name])
    )
    monkeypatch.setattr(
        aru_sigmaps, "load_exposure_map", lambda path: np.full(st_map.size, 0.01)
    )

    _run_main(
        monkeypatch, "energy-maps", "st_smoothed.hd5", "lt_smoothed.hd5",
        "--exposure-map", "exposure.fits", "--outdir", str(tmp_path),
    )  # fmt: skip

    assert (tmp_path / "ts_skymap_st_all_bins.fits.gz").exists()
    assert (tmp_path / "sigmap_skymap_st_all_bins.fits.gz").exists()


def test_lhaaso_maps_writes_ts_and_sig_maps(tmp_path, monkeypatch, lhaaso_metadata):
    shape = (lhaaso_metadata.nbins_ra, lhaaso_metadata.nbins_dec)
    rng = np.random.default_rng(0)
    st_tree = collections.OrderedDict()
    lt_tree = collections.OrderedDict()
    for b in BINS:
        st_data = rng.poisson(2.0, size=shape).astype(np.float64)
        st_data[0, 0] = 2.0  # obs == exp: TS = 0, which used to give -inf sigma
        st_tree[b] = {"data": st_data, "bkg": np.full(shape, 2.0)}
        lt_tree[b] = {"data": np.full(shape, 200.0), "bkg": np.full(shape, 200.0)}
    trees = {"st_smoothed.hd5": st_tree, "lt_smoothed.hd5": lt_tree}
    monkeypatch.setattr(
        aru_sigmaps,
        "read_smoothed_lhaaso_map",
        lambda path: (lhaaso_metadata, trees[path.name]),
    )

    _run_main(
        monkeypatch, "lhaaso-maps", "st_smoothed.hd5", "lt_smoothed.hd5",
        "--low-bins", "0", "1", "--high-bins", "2", "--outdir", str(tmp_path), "--figs",
    )  # fmt: skip

    assert (tmp_path / "ts_skymap_st_all_bins.fits.gz").exists()
    header = fits.getheader(tmp_path / "sigmap_skymap_st_all_bins.fits.gz")
    assert header["HISTTYPE"] == "significance"
    assert header["BUNIT"] == "sigma"
