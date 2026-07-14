import collections

import healpy as hp
import numpy as np
import pytest

from aru_like.sigmaps.trials import (
    build_exp_counts_maptree,
    poisson_sample_data,
    run_aru_trials,
    ts_and_sig_from_data,
)


class TestPoissonSampleData:
    def test_sampled_values_are_nonneg_integers_in_fov(self, in_fov):
        exp = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
        exp[in_fov] = 5.0
        sampled = poisson_sample_data({"a": exp})
        vals = sampled["a"][in_fov]
        assert np.all(vals >= 0)
        assert np.all(vals == np.round(vals))

    def test_unseen_outside_fov(self, in_fov):
        exp = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
        exp[in_fov] = 5.0
        sampled = poisson_sample_data({"a": exp})
        assert np.all(sampled["a"][~in_fov] == hp.UNSEEN)

    def test_zero_expectation_samples_zero(self, in_fov):
        exp = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
        exp[in_fov] = 0.0
        sampled = poisson_sample_data({"a": exp})
        assert np.all(sampled["a"][in_fov] == 0.0)

    def test_negative_expectation_clipped_before_sampling(self, in_fov):
        exp = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
        exp[in_fov] = -1e-12
        sampled = poisson_sample_data({"a": exp})
        assert np.all(sampled["a"][in_fov] == 0.0)


class TestBuildExpCountsMaptree:
    def test_bin_id_list_and_low_bin_values(self, in_fov):
        low_bins = ["b0"]
        high_bins = ["b1", "b2"]

        def nested_map(value):
            data = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
            bkg = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
            data[in_fov] = value
            bkg[in_fov] = value
            return {"data": data, "bkg": bkg}

        long_term_maptree = collections.OrderedDict(
            {bid: nested_map(10.0) for bid in low_bins + high_bins}
        )
        long_term_maptree_smoothed = collections.OrderedDict(
            {bid: nested_map(5.0) for bid in low_bins + high_bins}
        )
        short_term_maptree_smoothed = collections.OrderedDict(
            {bid: nested_map(2.0) for bid in low_bins + high_bins}
        )

        exp_maptree, bin_id_list = build_exp_counts_maptree(
            short_term_maptree_smoothed,
            long_term_maptree_smoothed,
            long_term_maptree,
            low_bins,
            high_bins,
        )

        assert bin_id_list == low_bins + [high_bins[0]]
        expected_low = 10.0 * 2.0 / 5.0
        np.testing.assert_allclose(exp_maptree["b0"][in_fov], expected_low)

    def test_high_bins_summed_into_first(self, in_fov):
        low_bins = ["b0"]
        high_bins = ["b1", "b2"]

        def nested_map(value):
            data = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
            bkg = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
            data[in_fov] = value
            bkg[in_fov] = value
            return {"data": data, "bkg": bkg}

        long_term_maptree = collections.OrderedDict(
            {bid: nested_map(10.0) for bid in low_bins + high_bins}
        )
        long_term_maptree_smoothed = collections.OrderedDict(
            {bid: nested_map(5.0) for bid in low_bins + high_bins}
        )
        short_term_maptree_smoothed = collections.OrderedDict(
            {bid: nested_map(5.0) for bid in low_bins + high_bins}
        )

        exp_maptree, _ = build_exp_counts_maptree(
            short_term_maptree_smoothed,
            long_term_maptree_smoothed,
            long_term_maptree,
            low_bins,
            high_bins,
        )

        per_bin = 10.0 * 5.0 / 5.0
        np.testing.assert_allclose(
            exp_maptree[high_bins[0]][in_fov], per_bin * len(high_bins)
        )
        assert np.all(exp_maptree[high_bins[0]][~in_fov] == hp.UNSEEN)


class TestTsAndSigFromData:
    def test_unseen_pixels_stay_unseen(self, in_fov, maptree_factory):
        low_bins = ["b0"]
        high_bins = ["b1"]
        null = maptree_factory(low_bins + high_bins, lam=5.0, seed=1)
        alt = maptree_factory(low_bins + high_bins, lam=5.0, seed=1)

        ts_map, sig_map = ts_and_sig_from_data(
            null, alt, low_bins, high_bins, disable_progress=True
        )

        assert np.all(ts_map[~in_fov] == hp.UNSEEN)
        assert np.all(sig_map[~in_fov] == hp.UNSEEN)

    def test_ts_zero_when_null_equals_alt(self, in_fov, maptree_factory):
        low_bins = ["b0"]
        high_bins = ["b1"]
        null = maptree_factory(low_bins + high_bins, lam=5.0, seed=2)
        alt = maptree_factory(low_bins + high_bins, lam=5.0, seed=2)

        ts_map, _ = ts_and_sig_from_data(
            null, alt, low_bins, high_bins, disable_progress=True
        )

        np.testing.assert_allclose(ts_map[in_fov], 0.0, atol=1e-8)


class TestRunAruTrials:
    def test_raises_on_nontpositive_trials(self, maptree_factory):
        maptree = maptree_factory(["b0", "b1"])
        with pytest.raises(ValueError):
            run_aru_trials(
                maptree,
                ["b0"],
                ["b1"],
                n_trials=0,
                psf_radii_rad={"b0": np.deg2rad(5.0), "b1": np.deg2rad(5.0)},
                dec_min_deg=-20.0,
                dec_max_deg=20.0,
            )

    def test_background_only_smoke(self, maptree_factory):
        maptree = maptree_factory(["b0", "b1"], lam=5.0, seed=3)
        table = run_aru_trials(
            maptree,
            ["b0"],
            ["b1"],
            n_trials=2,
            psf_radii_rad={"b0": np.deg2rad(5.0), "b1": np.deg2rad(5.0)},
            dec_min_deg=-20.0,
            dec_max_deg=20.0,
            disable_progress=True,
        )
        assert len(table) == 2
        assert np.all(np.isfinite(table["max_sigma"]))

    def test_injection_mode_smoke(self, maptree_factory):
        null_maptree = maptree_factory(["b0", "b1"], lam=5.0, seed=4)
        injected_maptree = maptree_factory(["b0", "b1"], lam=8.0, seed=5)
        table = run_aru_trials(
            null_maptree,
            ["b0"],
            ["b1"],
            n_trials=2,
            psf_radii_rad={"b0": np.deg2rad(5.0), "b1": np.deg2rad(5.0)},
            dec_min_deg=-20.0,
            dec_max_deg=20.0,
            source_injected_exp_maptree=injected_maptree,
            disable_progress=True,
        )
        assert len(table) == 2
        assert np.all(np.isfinite(table["max_sigma"]))
