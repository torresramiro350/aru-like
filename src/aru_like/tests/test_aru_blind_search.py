"""CLI smoke tests for ``arublind`` (``aru_like.scripts.aru_blind_search``).

``blind_search`` is tested in ``test_segmented_search.py``; here it is replaced
to check argument wiring, exit codes and the FITS output.
"""

import sys

import astropy.units as u
import pytest
from astropy.table import Table

import aru_like.scripts.aru_blind_search as aru_blind_search


def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["arublind", *argv])
    with pytest.raises(SystemExit) as exc:
        aru_blind_search.main()
    return exc.value.code


def test_writes_catalog_to_outfile(tmp_path, monkeypatch):
    calls = []

    def _fake_blind_search(**kwargs):
        calls.append(kwargs)
        return Table({"sky_centroid.ra": [10.0], "sky_centroid.dec": [20.0]})

    monkeypatch.setattr(aru_blind_search, "blind_search", _fake_blind_search)
    outfile = tmp_path / "sources.fits"

    code = _run_main(
        monkeypatch, "sigmap.fits.gz", "--test-radius", "8", "-o", str(outfile)
    )

    assert code == 0
    assert calls[0]["test_radius"] == 8 * u.deg
    assert len(Table.read(outfile)) == 1


def test_returns_error_code_when_search_fails(monkeypatch):
    def _raise(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(aru_blind_search, "blind_search", _raise)
    assert _run_main(monkeypatch, "sigmap.fits.gz") == 1
