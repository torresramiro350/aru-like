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

LOW_BINS = ["b0"]
HIGH_BINS = ["b1", "b2"]
PSF_RADII = {"b0": np.deg2rad(5.0), "b1": np.deg2rad(5.0)}


@pytest.fixture
def exp_map(in_fov):
    """Factory for an expected-counts map: ``value`` in FOV, UNSEEN outside."""

    def _make(value):
        m = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
        m[in_fov] = value
        return m

    return _make


@pytest.fixture
def nested_maptree(exp_map):
    """Factory for a ``{bin_id: {"data", "bkg"}}`` maptree with constant values."""

    def _make(value, bin_ids=(*LOW_BINS, *HIGH_BINS)):
        return collections.OrderedDict(
            (bid, {"data": exp_map(value), "bkg": exp_map(value)}) for bid in bin_ids
        )

    return _make


# --------------------------------------------------------------------------- #
# poisson_sample_data
# --------------------------------------------------------------------------- #


def test_poisson_sample_data_values_are_nonneg_integers_in_fov(in_fov, exp_map):
    vals = poisson_sample_data({"a": exp_map(5.0)})["a"][in_fov]
    assert np.all(vals >= 0)
    assert np.all(vals == np.round(vals))


def test_poisson_sample_data_unseen_outside_fov(in_fov, exp_map):
    sampled = poisson_sample_data({"a": exp_map(5.0)})
    assert np.all(sampled["a"][~in_fov] == hp.UNSEEN)


@pytest.mark.parametrize("value", [0.0, -1e-12], ids=["zero", "negative-clipped"])
def test_poisson_sample_data_nonpositive_expectation_samples_zero(in_fov, exp_map, value):
    sampled = poisson_sample_data({"a": exp_map(value)})
    assert np.all(sampled["a"][in_fov] == 0.0)


# --------------------------------------------------------------------------- #
# build_exp_counts_maptree
# --------------------------------------------------------------------------- #


def test_build_exp_counts_maptree_bin_id_list_and_low_bin_values(in_fov, nested_maptree):
    exp_maptree, bin_id_list = build_exp_counts_maptree(
        nested_maptree(2.0),  # short-term smoothed
        nested_maptree(5.0),  # long-term smoothed
        nested_maptree(10.0),  # long-term
        LOW_BINS,
        HIGH_BINS,
    )

    assert bin_id_list == LOW_BINS + [HIGH_BINS[0]]
    np.testing.assert_allclose(exp_maptree["b0"][in_fov], 10.0 * 2.0 / 5.0)


def test_build_exp_counts_maptree_high_bins_summed_into_first(in_fov, nested_maptree):
    exp_maptree, _ = build_exp_counts_maptree(
        nested_maptree(5.0),
        nested_maptree(5.0),
        nested_maptree(10.0),
        LOW_BINS,
        HIGH_BINS,
    )

    per_bin = 10.0 * 5.0 / 5.0
    combined = exp_maptree[HIGH_BINS[0]]
    np.testing.assert_allclose(combined[in_fov], per_bin * len(HIGH_BINS))
    assert np.all(combined[~in_fov] == hp.UNSEEN)


# --------------------------------------------------------------------------- #
# ts_and_sig_from_data
# --------------------------------------------------------------------------- #


def test_ts_and_sig_from_data_unseen_pixels_stay_unseen(in_fov, maptree_factory):
    null = maptree_factory(["b0", "b1"], seed=1)
    alt = maptree_factory(["b0", "b1"], seed=1)

    ts_map, sig_map = ts_and_sig_from_data(
        null, alt, ["b0"], ["b1"], disable_progress=True
    )

    assert np.all(ts_map[~in_fov] == hp.UNSEEN)
    assert np.all(sig_map[~in_fov] == hp.UNSEEN)


def test_ts_and_sig_from_data_ts_zero_when_null_equals_alt(in_fov, maptree_factory):
    null = maptree_factory(["b0", "b1"], seed=2)
    alt = maptree_factory(["b0", "b1"], seed=2)

    ts_map, _ = ts_and_sig_from_data(null, alt, ["b0"], ["b1"], disable_progress=True)

    np.testing.assert_allclose(ts_map[in_fov], 0.0, atol=1e-8)


# --------------------------------------------------------------------------- #
# run_aru_trials
# --------------------------------------------------------------------------- #


def _run_trials(null_maptree, n_trials, **kwargs):
    return run_aru_trials(
        null_maptree,
        ["b0"],
        ["b1"],
        n_trials=n_trials,
        psf_radii_rad=PSF_RADII,
        dec_min_deg=-20.0,
        dec_max_deg=20.0,
        disable_progress=True,
        **kwargs,
    )


@pytest.mark.parametrize("n_trials", [0, -1])
def test_run_aru_trials_raises_on_nonpositive_trials(maptree_factory, n_trials):
    with pytest.raises(ValueError):
        _run_trials(maptree_factory(["b0", "b1"]), n_trials=n_trials)


def test_run_aru_trials_background_only_smoke(maptree_factory):
    table = _run_trials(maptree_factory(["b0", "b1"], seed=3), n_trials=2)
    assert len(table) == 2
    assert np.all(np.isfinite(table["max_sigma"]))


def test_run_aru_trials_injection_mode_smoke(maptree_factory):
    table = _run_trials(
        maptree_factory(["b0", "b1"], seed=4),
        n_trials=2,
        source_injected_exp_maptree=maptree_factory(["b0", "b1"], lam=8.0, seed=5),
    )
    assert len(table) == 2
    assert np.all(np.isfinite(table["max_sigma"]))


def test_run_aru_trials_reproducible_with_seed(maptree_factory):
    null = maptree_factory(["b0", "b1"], seed=3)
    first = _run_trials(null, n_trials=2, seed=7)
    second = _run_trials(null, n_trials=2, seed=7)
    np.testing.assert_array_equal(first["max_sigma"], second["max_sigma"])
