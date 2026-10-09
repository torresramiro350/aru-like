"""Unit tests for ``aru_like.response``.

Covers:

* ``get_all_dec_bins``                          — pixel -> declination-bin mapping
* ``_compute_quantile_from_hist``               — histogram -> containment radius
* ``get_psf_containment_radii``                 — numeric-id and named-id paths
* ``get_psf_containment_radii_single_dec_bin``  — single declination bin

ROOT I/O is faked via a small context-manager stub, so no detector response
file is required on disk and the tests run fast and hermetically.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import boost_histogram as bh
import healpy as hp
import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# Make the package importable when tests are run from ``src/aru_like/tests/``
# without the package being pip-installed.  See test_save_smoothed_map.py for
# the same shim and layout assumptions.
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

response = importlib.import_module("aru_like.response.response")


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# A 4-bin histogram on [0, 4] degrees with uniform counts has
#     centers = [0.5, 1.5, 2.5, 3.5]
#     ECDF    = [0.25, 0.5, 0.75, 1.0]
# np.interp(0.68, ECDF, centers) -> 2.22 degrees.
UNIFORM_QUANTILE_AT_068_DEG = 2.22


# --------------------------------------------------------------------------- #
# Helpers / fakes
# --------------------------------------------------------------------------- #


def _uniform_hist(counts, lo=0.0, hi=1.0):
    """A 1-D boost-histogram with the given per-bin counts (left -> right)."""
    n = len(counts)
    hist = bh.Histogram(bh.axis.Regular(n, lo, hi))
    hist.fill(hist.axes[0].centers, weight=np.asarray(counts, dtype=float))
    return hist


class _FakeBranch:
    """Mimics the ``uproot`` branch API for ``.array(library="np")``."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def array(self, library="np"):
        assert library == "np"
        return self._arr


class _FakeHistBranch:
    """Mimics a TH1 branch exposing ``.to_boost()``."""

    def __init__(self, hist):
        self._hist = hist

    def to_boost(self):
        return self._hist


def _psf_key(bin_id: str, dec_bin: int, numeric_ids: bool) -> str:
    """Reconstruct the branch key used by the production code."""
    bin_name = str(bin_id).zfill(2) if numeric_ids else bin_id
    dec_bin_name = str(dec_bin).zfill(2)
    return f"dec_{dec_bin_name}/nh_{bin_name}/PSF_dec{dec_bin}_nh{bin_id}"


def _fake_upopen(analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids):
    """Return a context manager that stands in for ``uproot.open(...)``.

    The fake file object is a plain dict exposing ``.get`` and ``[key]``, which
    is all the production code touches.
    """
    data = {}
    data["AnalysisBins/id" if numeric_ids else "AnalysisBins/name"] = _FakeBranch(
        analysis_bins
    )
    data["DecBins/lowerEdge"] = _FakeBranch(lower_edges)
    data["DecBins/upperEdge"] = _FakeBranch(upper_edges)
    for key, hist in hist_lookup.items():
        data[key] = _FakeHistBranch(hist)

    class _CM:
        def __enter__(self_inner):
            return data

        def __exit__(self_inner, *exc):
            return False

    return _CM()


@pytest.fixture
def containment_hist():
    """Uniform 4-bin histogram on [0, 4] degrees (see module constants)."""
    return _uniform_hist([1, 1, 1, 1], lo=0.0, hi=4.0)


@pytest.fixture
def dec_edges():
    """Three declination bins spanning [-30, 30], [0, 30], [30, 90] degrees."""
    return np.array([-30.0, 0.0, 30.0]), np.array([0.0, 30.0, 90.0])


# --------------------------------------------------------------------------- #
# get_all_dec_bins
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("nside", [1, 2, 4])
def test_get_all_dec_bins_returns_one_index_per_pixel(nside):
    lower_edges = np.array([-30.0, 0.0, 30.0])
    result = response.get_all_dec_bins(nside, lower_edges)

    assert result.dtype.kind == "i"
    assert result.shape == (hp.nside2npix(nside),)
    assert result.min() >= 0
    assert result.max() < len(lower_edges)


def test_get_all_dec_bins_clips_below_lowest_edge():
    """Pixels with declination below the lowest edge are clipped to bin 0."""
    # No pixel at nside=1 has dec >= 89 deg, so every pixel gets clipped.
    lower_edges = np.array([89.0])
    result = response.get_all_dec_bins(1, lower_edges)
    assert np.all(result == 0)


def test_get_all_dec_bins_matches_manual_searchsorted():
    """Spot-check the mapping against ``np.searchsorted`` on pixel decs."""
    nside = 2
    lower_edges = np.array([-30.0, 0.0, 30.0])
    result = response.get_all_dec_bins(nside, lower_edges)

    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    dec_deg = np.rad2deg(np.pi / 2 - theta)

    expected = np.clip(
        np.searchsorted(lower_edges, dec_deg, side="right") - 1, 0, len(lower_edges) - 1
    )
    np.testing.assert_array_equal(result, expected)


# --------------------------------------------------------------------------- #
# _compute_quantile_from_hist
# --------------------------------------------------------------------------- #


def test_compute_quantile_from_hist_uniform(containment_hist):
    """Uniform counts -> quantile is the linear interpolation of the ECDF."""
    q = response._compute_quantile_from_hist(
        containment_hist, containment_radii_level=0.68
    )
    assert q == pytest.approx(UNIFORM_QUANTILE_AT_068_DEG)


def test_compute_quantile_from_hist_default_level(containment_hist):
    """Default containment level is 0.68."""
    q_default = response._compute_quantile_from_hist(containment_hist)
    q_explicit = response._compute_quantile_from_hist(
        containment_hist, containment_radii_level=0.68
    )
    assert q_default == pytest.approx(q_explicit)


def test_compute_quantile_from_hist_low_level(containment_hist):
    """Level 0.25 returns the first bin centre."""
    q = response._compute_quantile_from_hist(
        containment_hist, containment_radii_level=0.25
    )
    assert q == pytest.approx(0.5)


def test_compute_quantile_from_hist_rejects_non_histogram():
    """Non-histogram input raises ``TypeError`` with a helpful message."""
    with pytest.raises(TypeError, match="Expected a histogram"):
        response._compute_quantile_from_hist("not a histogram")


# --------------------------------------------------------------------------- #
# get_psf_containment_radii
# --------------------------------------------------------------------------- #


def test_get_psf_containment_radii_with_numeric_ids(
    monkeypatch, containment_hist, dec_edges
):
    """Branch: response file stores ``AnalysisBins/id`` (numeric)."""
    lower_edges, upper_edges = dec_edges
    analysis_bins = np.array([0, 1])

    hist_lookup = {
        _psf_key(bin_id, dec_bin, numeric_ids=True): containment_hist
        for bin_id in (0, 1)
        for dec_bin in range(len(lower_edges))
    }

    cm = _fake_upopen(
        analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids=True
    )
    monkeypatch.setattr(response.up, "open", lambda *a, **kw: cm)

    cont = response.get_psf_containment_radii(Path("dummy.root"))

    assert set(cont.dec_bin_containment_map) == {"0", "1"}
    for arr in cont.dec_bin_containment_map.values():
        assert arr.shape == (len(lower_edges),)
        np.testing.assert_allclose(arr, np.deg2rad(UNIFORM_QUANTILE_AT_068_DEG))

    np.testing.assert_array_equal(cont.lower_edges, lower_edges)
    np.testing.assert_array_equal(cont.upper_edges, upper_edges)


def test_get_psf_containment_radii_with_named_ids(
    monkeypatch, containment_hist, dec_edges
):
    """Branch: response file stores ``AnalysisBins/name`` (strings)."""
    lower_edges, upper_edges = dec_edges
    analysis_bins = np.array(["soft", "hard"])

    hist_lookup = {
        _psf_key(bin_id, dec_bin, numeric_ids=False): containment_hist
        for bin_id in ("soft", "hard")
        for dec_bin in range(len(lower_edges))
    }

    cm = _fake_upopen(
        analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids=False
    )
    monkeypatch.setattr(response.up, "open", lambda *a, **kw: cm)

    cont = response.get_psf_containment_radii(Path("dummy.root"))

    assert set(cont.dec_bin_containment_map) == {"soft", "hard"}
    for arr in cont.dec_bin_containment_map.values():
        assert arr.shape == (len(lower_edges),)


def test_get_psf_containment_radii_respects_level(
    monkeypatch, containment_hist, dec_edges
):
    """Custom ``containment_radii_level`` is forwarded to the quantile helper."""
    lower_edges, upper_edges = dec_edges
    analysis_bins = np.array([0])
    hist_lookup = {
        _psf_key(0, dec_bin, numeric_ids=True): containment_hist
        for dec_bin in range(len(lower_edges))
    }
    cm = _fake_upopen(
        analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids=True
    )
    monkeypatch.setattr(response.up, "open", lambda *a, **kw: cm)

    cont = response.get_psf_containment_radii(
        Path("dummy.root"), containment_radii_level=0.25
    )
    np.testing.assert_allclose(cont.dec_bin_containment_map["0"], np.deg2rad(0.5))


# --------------------------------------------------------------------------- #
# get_psf_containment_radii_single_dec_bin
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "source_dec, expected_dec_bin",
    [
        (-25.0, 0),
        (15.0, 1),  # inside [-30, 0, 30] -> bin 1
        (60.0, 2),
    ],
)
def test_get_psf_containment_radii_single_dec_bin_numeric(
    monkeypatch, containment_hist, dec_edges, source_dec, expected_dec_bin
):
    lower_edges, upper_edges = dec_edges
    analysis_bins = np.array([0, 1])

    hist_lookup = {
        _psf_key(bin_id, expected_dec_bin, numeric_ids=True): containment_hist
        for bin_id in (0, 1)
    }
    cm = _fake_upopen(
        analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids=True
    )
    monkeypatch.setattr(response.up, "open", lambda *a, **kw: cm)

    cont = response.get_psf_containment_radii_single_dec_bin(
        Path("dummy.root"), source_declination=source_dec
    )

    assert set(cont.dec_bin_containment_map) == {"0", "1"}
    for radius in cont.dec_bin_containment_map.values():
        assert float(radius) == pytest.approx(np.deg2rad(UNIFORM_QUANTILE_AT_068_DEG))

    np.testing.assert_array_equal(cont.lower_edges, lower_edges)
    np.testing.assert_array_equal(cont.upper_edges, upper_edges)


def test_get_psf_containment_radii_single_dec_bin_named(
    monkeypatch, containment_hist, dec_edges
):
    """Branch: named analysis bins."""
    lower_edges, upper_edges = dec_edges
    analysis_bins = np.array(["soft", "hard"])
    expected_dec_bin = 1  # dec = 15 deg

    hist_lookup = {
        _psf_key(bin_id, expected_dec_bin, numeric_ids=False): containment_hist
        for bin_id in ("soft", "hard")
    }
    cm = _fake_upopen(
        analysis_bins, lower_edges, upper_edges, hist_lookup, numeric_ids=False
    )
    monkeypatch.setattr(response.up, "open", lambda *a, **kw: cm)

    cont = response.get_psf_containment_radii_single_dec_bin(
        Path("dummy.root"), source_declination=15.0
    )

    assert set(cont.dec_bin_containment_map) == {"soft", "hard"}
