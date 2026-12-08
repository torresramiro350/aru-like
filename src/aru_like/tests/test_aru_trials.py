"""CLI smoke tests for ``arutrials`` (``aru_like.scripts.aru_trials``).

File loaders and PSF lookups are monkeypatched; the LHAASO trials run for real on
a coarse synthetic grid, the HEALPix trial runner is replaced by a stub table.
"""

import collections
import sys

import numpy as np
from astropy.table import Table

import aru_like.scripts.aru_trials as aru_trials
from aru_like.typing import LHAASOPSFContainer
from aru_like.typing.types_catalog import MaptreeMetadataContainer

BINS = ["0", "1", "2"]
COMMON_ARGS = ["--low-bins", "0", "1", "--high-bins", "2", "--n-trials", "2", "--far"]


def _run_main(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(
        sys,
        "argv",
        ["arutrials", *argv, "null.root", "--response", "resp.root",
         *COMMON_ARGS, "--outdir", str(tmp_path)],
    )  # fmt: skip
    aru_trials.main()


def test_fhit_maps_writes_trials_products(tmp_path, monkeypatch, nside, maptree_factory):
    meta = MaptreeMetadataContainer(
        nside=nside, ntransits=1.0, startmjd=59000.0, stopmjd=59001.0, analysis_bins=BINS
    )
    monkeypatch.setattr(
        aru_trials, "_load_maptree", lambda path, bins: (meta, maptree_factory(bins))
    )
    monkeypatch.setattr(
        aru_trials, "_get_psf_radii_healpix", lambda *args: {b: 0.01 for b in BINS}
    )
    monkeypatch.setattr(
        aru_trials, "run_aru_trials", lambda **kwargs: Table({"max_sigma": [3.0, 4.5]})
    )

    _run_main(monkeypatch, tmp_path, "fhit-maps", "--dec-min", "-20", "--dec-max", "20")

    assert (tmp_path / "aru_bkg_only_ntrials_2.fits").exists()
    assert (tmp_path / "aru_trials_distribution.png").exists()
    assert (tmp_path / "far_curve_ntrials_2.png").exists()


def test_lhaaso_maps_writes_trials_products(tmp_path, monkeypatch, lhaaso_metadata):
    shape = (lhaaso_metadata.nbins_ra, lhaaso_metadata.nbins_dec)
    tree = collections.OrderedDict((b, np.full(shape, 20.0)) for b in BINS)
    monkeypatch.setattr(
        aru_trials, "_load_h2d_maptree", lambda path, bins: (lhaaso_metadata, tree)
    )
    psf = LHAASOPSFContainer(collections.OrderedDict((b, 5.0) for b in BINS))
    monkeypatch.setattr(aru_trials, "_get_psf_container_h2d", lambda *args: psf)

    _run_main(monkeypatch, tmp_path, "lhaaso-maps", "--seed", "0")

    table = Table.read(tmp_path / "aru_h2d_bkg_only_ntrials_2.fits")
    assert len(table) == 2
    assert np.isfinite(table["max_sigma"]).all()
    assert (tmp_path / "aru_h2d_trials_distribution.png").exists()
    assert (tmp_path / "far_curve_h2d_ntrials_2.png").exists()
