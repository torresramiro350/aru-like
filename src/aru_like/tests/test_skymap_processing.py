import healpy as hp
import numpy as np
import pytest

from aru_like.processing import (
    get_exp_counts_map,
    get_exp_counts_map_from_exposure,
    get_fov_filter,
)


class TestGetFovFilter:
    def test_shape_and_dtype(self, nside):
        mask = get_fov_filter(-20.0, 20.0, nside)
        assert mask.shape == (hp.nside2npix(nside),)
        assert mask.dtype == bool

    def test_equatorial_pixel_in_fov(self, nside):
        mask = get_fov_filter(-20.0, 20.0, nside)
        pix = hp.ang2pix(nside, 0.0, 0.0, lonlat=True)
        assert not mask[pix]

    def test_polar_pixel_out_of_fov(self, nside):
        mask = get_fov_filter(-20.0, 20.0, nside)
        pix = hp.ang2pix(nside, 0.0, 89.0, lonlat=True)
        assert mask[pix]


class TestGetExpCountsMap:
    def test_basic_ratio(self):
        ltdata = np.array([10.0, 20.0, 30.0])
        ltbkg = np.array([5.0, 4.0, 3.0])
        stbkg = np.array([1.0, 2.0, 3.0])
        expected = ltdata * stbkg / ltbkg
        result = get_exp_counts_map(ltdata, ltbkg, stbkg)
        np.testing.assert_allclose(result, expected)

    def test_unseen_propagates_from_any_input(self):
        ltdata = np.array([10.0, hp.UNSEEN, 30.0])
        ltbkg = np.array([5.0, 4.0, hp.UNSEEN])
        stbkg = np.array([1.0, 2.0, 3.0])
        result = get_exp_counts_map(ltdata, ltbkg, stbkg)
        assert result[1] == hp.UNSEEN
        assert result[2] == hp.UNSEEN
        assert result[0] == pytest.approx(2.0)

    def test_zero_ltbkg_masked(self):
        ltdata = np.array([10.0])
        ltbkg = np.array([0.0])
        stbkg = np.array([1.0])
        result = get_exp_counts_map(ltdata, ltbkg, stbkg)
        assert result[0] == hp.UNSEEN


class TestGetExpCountsMapFromExposure:
    def test_basic_product(self):
        ltdata = np.array([10.0, 20.0])
        ratio = np.array([0.5, 2.0])
        result = get_exp_counts_map_from_exposure(ltdata, ratio)
        np.testing.assert_allclose(result, [5.0, 40.0])

    def test_unseen_propagates(self):
        ltdata = np.array([10.0, hp.UNSEEN])
        ratio = np.array([hp.UNSEEN, 2.0])
        result = get_exp_counts_map_from_exposure(ltdata, ratio)
        assert result[0] == hp.UNSEEN
        assert result[1] == hp.UNSEEN
