import healpy as hp
import numpy as np
import pytest

from aru_like.smoothing import smooth_map


class TestSmoothMap:
    def test_output_shape_matches_input(self, nside, in_fov):
        skymap = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        result = smooth_map(skymap, np.deg2rad(10.0), np.deg2rad(-20.0), np.deg2rad(20.0))
        assert result.shape == skymap.shape

    def test_outside_dec_range_is_unseen(self, nside, in_fov):
        skymap = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        result = smooth_map(skymap, np.deg2rad(10.0), np.deg2rad(-20.0), np.deg2rad(20.0))
        assert np.all(result[~in_fov] == hp.UNSEEN)
        assert np.all(result[in_fov] != hp.UNSEEN)

    def test_delta_spreads_to_neighbors_within_radius(self, nside, in_fov):
        skymap = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        source_pix = hp.ang2pix(nside, 0.0, 0.0, lonlat=True)
        skymap[source_pix] = 1.0

        result = smooth_map(skymap, np.deg2rad(15.0), np.deg2rad(-20.0), np.deg2rad(20.0))

        assert result[source_pix] == pytest.approx(1.0)

        far_pix = hp.ang2pix(nside, 180.0, 0.0, lonlat=True)
        assert result[far_pix] == pytest.approx(0.0)

    def test_nonpositive_scalar_radius_raises(self, nside):
        skymap = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        with pytest.raises(RuntimeError):
            smooth_map(skymap, 0.0, np.deg2rad(-20.0), np.deg2rad(20.0))

    def test_dec_dependent_radius_array(self, nside, in_fov):
        skymap = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        skymap[in_fov] = 1.0
        radii = np.full(hp.nside2npix(nside), np.deg2rad(10.0))

        result = smooth_map(skymap, radii, np.deg2rad(-20.0), np.deg2rad(20.0))

        assert result.shape == skymap.shape
        assert np.all(result[in_fov] > 0.0)
        assert np.all(result[~in_fov] == hp.UNSEEN)
