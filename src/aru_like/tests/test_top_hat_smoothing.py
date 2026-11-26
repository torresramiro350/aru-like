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

import healpy as hp
import numpy as np
import pytest

from aru_like.smoothing import erosion_h2d, smooth_h2d, smooth_map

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


# --------------------------------------------------------------------------- #
# smooth_h2d / erosion_h2d  (LHAASO 2-D grids, axis 0 = RA, axis 1 = Dec)
# --------------------------------------------------------------------------- #

H2D_SHAPE = (36, 10)


@pytest.fixture
def full_ra_mask():
    """Full RA ring; Dec columns 0 and 9 outside the FOV."""
    mask = np.ones(H2D_SHAPE, dtype=bool)
    mask[:, [0, -1]] = False
    return mask


def test_smooth_h2d_delta_spreads_into_disc_and_preserves_sum(full_ra_mask):
    skymap = np.zeros(H2D_SHAPE)
    skymap[18, 5] = 1.0

    smoothed = smooth_h2d(skymap, roi_radius=2.0, pix_size=1.0, mask=full_ra_mask)

    # The unnormalised top-hat of radius 2 px covers 13 pixels.
    assert np.nansum(smoothed) == pytest.approx(13.0)
    assert smoothed[18, 5] == 1.0
    assert smoothed[20, 5] == 1.0
    assert smoothed[21, 5] == 0.0


def test_smooth_h2d_wraps_ra_axis(full_ra_mask):
    skymap = np.zeros(H2D_SHAPE)
    skymap[0, 5] = 1.0

    smoothed = smooth_h2d(skymap, roi_radius=2.0, pix_size=1.0, mask=full_ra_mask)

    assert smoothed[-1, 5] == 1.0
    assert smoothed[-2, 5] == 1.0
    assert np.nansum(smoothed) == pytest.approx(13.0)


def test_smooth_h2d_outside_mask_is_nan_and_excluded_from_sums(full_ra_mask):
    skymap = np.ones(H2D_SHAPE)

    smoothed = smooth_h2d(skymap, roi_radius=1.0, pix_size=1.0, mask=full_ra_mask)

    assert np.all(np.isnan(smoothed[~full_ra_mask]))
    # Column 1 borders the masked column 0, so its 5-pixel disc loses one pixel.
    assert smoothed[10, 1] == pytest.approx(4.0)
    assert smoothed[10, 5] == pytest.approx(5.0)


def test_smooth_h2d_zero_pixel_radius_returns_copy(full_ra_mask):
    skymap = np.arange(np.prod(H2D_SHAPE), dtype=np.float64).reshape(H2D_SHAPE)

    smoothed = smooth_h2d(skymap, roi_radius=0.0, pix_size=1.0, mask=full_ra_mask)

    np.testing.assert_array_equal(smoothed, skymap)
    assert smoothed is not skymap


def test_erosion_h2d_erodes_dec_edges(full_ra_mask):
    eroded = erosion_h2d(full_ra_mask, roi_radius=2.0, pix_size=1.0)

    assert not eroded[:, 1:3].any()
    assert not eroded[:, -3:-1].any()
    assert eroded[:, 3:-3].all()


def test_erosion_h2d_wraps_ra_axis(full_ra_mask):
    """RA is periodic (``smooth_h2d`` wraps it), so a full RA ring has no RA edge."""
    eroded = erosion_h2d(full_ra_mask, roi_radius=2.0, pix_size=1.0)

    assert eroded[[0, 1, -2, -1], 5].all()


def test_erosion_h2d_erodes_across_ra_wrap():
    """A hole at RA index 0 must erode pixels at the far end of the RA axis."""
    mask = np.ones(H2D_SHAPE, dtype=bool)
    mask[0, :] = False

    eroded = erosion_h2d(mask, roi_radius=1.0, pix_size=1.0)

    assert not eroded[-1, 5]
    assert not eroded[1, 5]
    assert eroded[2, 5]
    assert eroded[-2, 5]


def test_erosion_h2d_zero_pixel_radius_returns_copy(full_ra_mask):
    eroded = erosion_h2d(full_ra_mask, roi_radius=0.0, pix_size=1.0)

    np.testing.assert_array_equal(eroded, full_ra_mask)
    assert eroded is not full_ra_mask
