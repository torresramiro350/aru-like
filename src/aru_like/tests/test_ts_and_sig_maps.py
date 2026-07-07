import healpy as hp
import numpy as np
import pytest
from scipy.stats import chi2, norm, poisson

from aru_like.sigmaps import (
    get_loglike_map,
    get_significance_map,
    get_ts_map,
    get_ts_map_fava,
)


class TestGetLoglikeMap:
    def test_alt_at_mle_matches_poisson_pmf(self):
        exp = np.array([5.0, 10.0])
        obs = np.array([7.0, 10.0])
        null, alt = get_loglike_map(exp, obs)
        np.testing.assert_allclose(null, np.log(poisson.pmf(obs, exp)))
        np.testing.assert_allclose(alt, np.log(poisson.pmf(obs, obs)))

    def test_alt_ge_null_pointwise(self):
        # alt uses the MLE mean (obs itself), so it must maximize the likelihood.
        exp = np.array([1.0, 50.0, 3.0])
        obs = np.array([10.0, 12.0, 3.0])
        null, alt = get_loglike_map(exp, obs)
        assert np.all(alt >= null)

    def test_unseen_propagates_from_either_input(self):
        exp = np.array([hp.UNSEEN, 5.0])
        obs = np.array([3.0, hp.UNSEEN])
        null, alt = get_loglike_map(exp, obs)
        assert null[0] == hp.UNSEEN and alt[0] == hp.UNSEEN
        assert null[1] == hp.UNSEEN and alt[1] == hp.UNSEEN


class TestGetTsMap:
    def test_ts_zero_when_alt_equals_null(self):
        null_maps = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
        alt_maps = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
        ts = get_ts_map(null_maps, alt_maps, ["a", "b"], disable_progress=True)
        np.testing.assert_allclose(ts, 0.0)

    def test_sums_over_bins(self):
        null_maps = {"a": np.array([1.0]), "b": np.array([2.0])}
        alt_maps = {"a": np.array([3.0]), "b": np.array([5.0])}
        ts_a = get_ts_map(null_maps, alt_maps, ["a"], disable_progress=True)
        ts_ab = get_ts_map(null_maps, alt_maps, ["a", "b"], disable_progress=True)
        assert ts_a[0] == pytest.approx(-2 * (1.0 - 3.0))
        assert ts_ab[0] == pytest.approx(-2 * ((1.0 + 2.0) - (3.0 + 5.0)))

    def test_unseen_preserved_from_first_bin(self):
        null_maps = {"a": np.array([hp.UNSEEN, 2.0])}
        alt_maps = {"a": np.array([hp.UNSEEN, 5.0])}
        ts = get_ts_map(null_maps, alt_maps, ["a"], disable_progress=True)
        assert ts[0] == hp.UNSEEN
        assert ts[1] != hp.UNSEEN


class TestGetTsMapFava:
    def test_matches_formula(self):
        null = np.array([1.0, 2.0])
        alt = np.array([3.0, 5.0])
        ts = get_ts_map_fava(null, alt)
        np.testing.assert_allclose(ts, -2 * (null - alt))

    def test_unseen_preserved(self):
        null = np.array([hp.UNSEEN, 2.0])
        alt = np.array([1.0, 5.0])
        ts = get_ts_map_fava(null, alt)
        assert ts[0] == hp.UNSEEN


class TestGetSignificanceMap:
    def test_unseen_preserved(self):
        result = get_significance_map(np.array([hp.UNSEEN, 5.0]), ndof_eff=1)
        assert result[0] == hp.UNSEEN
        assert result[1] != hp.UNSEEN

    def test_monotonic_increasing_with_ts(self):
        # ndof=22 matches the production default. Near TS=0 and right at the
        # mid/high boundary for small ndof, the piecewise formula can dip
        # slightly (see test_regime_boundary_jumps_stay_bounded) -- this test
        # stays in the well-behaved region.
        ts = np.linspace(1.0, 5000.0, 500)
        sig = get_significance_map(ts, ndof_eff=22)
        assert np.all(np.diff(sig) > 0)

    def test_low_regime_matches_direct_formula(self):
        ts = np.array([50.0])
        ndof = 22
        expected = norm.isf(chi2.sf(ts, ndof))
        result = get_significance_map(ts, ndof_eff=ndof)
        np.testing.assert_allclose(result, expected)

    def test_high_regime_matches_linear_approximation(self):
        ts = np.array([5000.0])
        result = get_significance_map(ts, ndof_eff=22)
        np.testing.assert_allclose(result, 0.968 * np.sqrt(ts))

    def test_regime_boundary_jumps_stay_bounded(self):
        # The mid regime re-expresses the tail probability through a 1-dof chi2
        # (Z = sqrt(chi2.isf(p, 1))) while the low/high regimes don't apply that
        # same re-mapping, so the three pieces aren't perfectly continuous at
        # their boundaries. This bounds the existing gap rather than assuming
        # it is (or must stay) zero.
        ndof = 22
        low_threshold = 110.0
        high_threshold = 1200.0
        eps = 1e-3

        below_low, above_low = get_significance_map(
            np.array([low_threshold - eps, low_threshold + eps]), ndof_eff=ndof
        )
        assert abs(above_low - below_low) < 1.0

        below_high, above_high = get_significance_map(
            np.array([high_threshold - eps, high_threshold + eps]), ndof_eff=ndof
        )
        assert abs(above_high - below_high) < 1.0
