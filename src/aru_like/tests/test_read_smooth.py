"""Unit tests for ``aru_like.smoothing.smooth_map``.

Covers:

* output shape preservation
* declination-ROI masking (``hp.UNSEEN`` outside the ROI)
* top-hat kernel behaviour (delta input spreads only within the radius)
* input validation (non-positive scalar radius)
* declination-dependent radius arrays

Heavy dependencies are limited to ``healpy`` and ``numpy``; no filesystem
or external data is required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# Make the package importable when tests are run from ``src/aru_like/tests/``
# without the package being pip-installed.
#
# Layout assumption (src-layout):
#     <repo>/src/aru_like/tests/test_smooth_map.py
#     parents[0] = tests/
#     parents[1] = aru_like/
#     parents[2] = src/
#     parents[3] = <repo>/          <-- the directory to add to sys.path
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aru_like.smoothing import smooth_map  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# Standard declination ROI used throughout; kept in radians to match the API.
DEC_MIN = np.deg2rad(-20.0)
DEC_MAX = np.deg2rad(20.0)

# A convenient mid-latitude smoothing radius (10 degrees).
RADIUS_10DEG = np.deg2rad(10.0)

# Radius large enough to cover a source pixel and its immediate neighbours
# at typical test nsides.
RADIUS_15DEG = np.deg2rad(15.0)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
#
# NOTE: ``nside`` and ``in_fov`` are expected to be provided by a shared
# ``conftest.py`` in the test directory (or above it).  ``empty_skymap`` is
# defined locally because it is used by nearly every test here.


@pytest.fixture
def empty_skymap(nside):
    """A zero-filled skymap of the correct length for ``nside``."""
    return np.zeros(hp.nside2npix(nside), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Basic properties
# --------------------------------------------------------------------------- #


def test_output_shape_matches_input(nside, in_fov, empty_skymap):
    """Smoothing must preserve the HEALPix array length."""
    result = smooth_map(empty_skymap, RADIUS_10DEG, DEC_MIN, DEC_MAX)
    assert result.shape == empty_skymap.shape


def test_outside_dec_range_is_unseen(nside, in_fov, empty_skymap):
    """Pixels outside the declination ROI are flagged with ``hp.UNSEEN``;
    pixels inside the ROI are not."""
    result = smooth_map(empty_skymap, RADIUS_10DEG, DEC_MIN, DEC_MAX)
    assert np.all(result[~in_fov] == hp.UNSEEN)
    assert np.all(result[in_fov] != hp.UNSEEN)


# --------------------------------------------------------------------------- #
# Top-hat kernel behaviour
# --------------------------------------------------------------------------- #


def test_delta_spreads_to_neighbors_within_radius(nside, in_fov, empty_skymap):
    """A delta at the north pole stays at the source pixel and does not leak
    into the far hemisphere."""
    source_pix = hp.ang2pix(nside, 0.0, 0.0, lonlat=True)
    empty_skymap[source_pix] = 1.0

    result = smooth_map(empty_skymap, RADIUS_15DEG, DEC_MIN, DEC_MAX)

    assert result[source_pix] == pytest.approx(1.0)

    far_pix = hp.ang2pix(nside, 180.0, 0.0, lonlat=True)
    assert result[far_pix] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_radius", [0.0, -1e-6, -np.deg2rad(5.0)])
def test_nonpositive_scalar_radius_raises(nside, empty_skymap, bad_radius):
    """A scalar radius of zero or less is rejected."""
    with pytest.raises(RuntimeError):
        smooth_map(empty_skymap, bad_radius, DEC_MIN, DEC_MAX)


# --------------------------------------------------------------------------- #
# Declination-dependent radius arrays
# --------------------------------------------------------------------------- #


def test_dec_dependent_radius_array(nside, in_fov, empty_skymap):
    """When ``roi_radius`` is an array, every in-FOV pixel gets a positive
    value and out-of-FOV pixels remain ``hp.UNSEEN``."""
    empty_skymap[in_fov] = 1.0
    radii = np.full(hp.nside2npix(nside), RADIUS_10DEG)

    result = smooth_map(empty_skymap, radii, DEC_MIN, DEC_MAX)

    assert result.shape == empty_skymap.shape
    assert np.all(result[in_fov] > 0.0)
    assert np.all(result[~in_fov] == hp.UNSEEN)
