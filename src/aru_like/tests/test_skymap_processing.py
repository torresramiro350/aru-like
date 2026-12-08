import healpy as hp
import numpy as np
import pytest

from aru_like.processing import (
    get_exp_counts_h2d,
    get_exp_counts_map,
    get_exp_counts_map_from_exposure,
    get_fov_filter,
)

# --------------------------------------------------------------------------- #
# get_fov_filter
# --------------------------------------------------------------------------- #


def test_get_fov_filter_shape_and_dtype(nside):
    mask = get_fov_filter(-20.0, 20.0, nside)
    assert mask.shape == (hp.nside2npix(nside),)
    assert mask.dtype == bool


@pytest.mark.parametrize(
    "dec, masked",
    [(0.0, False), (89.0, True), (-89.0, True)],
    ids=["equator", "north", "south"],
)
def test_get_fov_filter_masks_outside_dec_band(nside, dec, masked):
    mask = get_fov_filter(-20.0, 20.0, nside)
    pix = hp.ang2pix(nside, 0.0, dec, lonlat=True)
    assert bool(mask[pix]) is masked


# --------------------------------------------------------------------------- #
# get_exp_counts_map
# --------------------------------------------------------------------------- #


def test_get_exp_counts_map_basic_ratio():
    ltdata = np.array([10.0, 20.0, 30.0])
    ltbkg = np.array([5.0, 4.0, 3.0])
    stbkg = np.array([1.0, 2.0, 3.0])
    result = get_exp_counts_map(ltdata, ltbkg, stbkg)
    np.testing.assert_allclose(result, ltdata * stbkg / ltbkg)


def test_get_exp_counts_map_unseen_propagates_from_any_input():
    ltdata = np.array([10.0, hp.UNSEEN, 30.0])
    ltbkg = np.array([5.0, 4.0, hp.UNSEEN])
    stbkg = np.array([1.0, 2.0, 3.0])
    result = get_exp_counts_map(ltdata, ltbkg, stbkg)
    assert result[0] == pytest.approx(2.0)
    assert result[1] == hp.UNSEEN
    assert result[2] == hp.UNSEEN


def test_get_exp_counts_map_zero_ltbkg_masked():
    result = get_exp_counts_map(np.array([10.0]), np.array([0.0]), np.array([1.0]))
    assert result[0] == hp.UNSEEN


# --------------------------------------------------------------------------- #
# get_exp_counts_map_from_exposure
# --------------------------------------------------------------------------- #


def test_get_exp_counts_map_from_exposure_basic_product():
    result = get_exp_counts_map_from_exposure(
        np.array([10.0, 20.0]), np.array([0.5, 2.0])
    )
    np.testing.assert_allclose(result, [5.0, 40.0])


def test_get_exp_counts_map_from_exposure_unseen_propagates():
    ltdata = np.array([10.0, hp.UNSEEN])
    ratio = np.array([hp.UNSEEN, 2.0])
    result = get_exp_counts_map_from_exposure(ltdata, ratio)
    assert np.all(result == hp.UNSEEN)


# --------------------------------------------------------------------------- #
# get_exp_counts_h2d  (LHAASO 2-D grids, validity carried by a boolean mask)
# --------------------------------------------------------------------------- #


def test_get_exp_counts_h2d_basic_ratio():
    ltdata = np.array([[10.0, 20.0], [30.0, 40.0]])
    ltbkg = np.array([[5.0, 4.0], [3.0, 2.0]])
    stbkg = np.array([[1.0, 2.0], [3.0, 4.0]])
    mask = np.ones_like(ltdata, dtype=bool)

    result = get_exp_counts_h2d(ltdata, ltbkg, stbkg, mask)

    np.testing.assert_allclose(result, ltdata * stbkg / ltbkg)


def test_get_exp_counts_h2d_zero_outside_mask():
    ones = np.ones((2, 2))
    mask = np.array([[True, False], [False, True]])

    result = get_exp_counts_h2d(ones, ones, ones, mask)

    np.testing.assert_array_equal(result, [[1.0, 0.0], [0.0, 1.0]])


@pytest.mark.parametrize(
    "bad_ltbkg", [0.0, -1.0, np.nan], ids=["zero", "negative", "nan"]
)
def test_get_exp_counts_h2d_no_long_term_background_gives_zero(bad_ltbkg):
    """No long-term background means no exposure: expect 0, not ``ltdata``."""
    ltdata = np.array([[7.0, 7.0]])
    ltbkg = np.array([[bad_ltbkg, 1.0]])
    stbkg = np.array([[2.0, 2.0]])

    result = get_exp_counts_h2d(ltdata, ltbkg, stbkg, np.ones((1, 2), dtype=bool))

    np.testing.assert_array_equal(result, [[0.0, 14.0]])
    assert isinstance(result, np.ndarray) and not np.ma.isMaskedArray(result)
