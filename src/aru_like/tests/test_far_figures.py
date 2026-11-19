import numpy as np
import pytest
from matplotlib.figure import Figure

from aru_like.sigmaps.far_figures import (
    plot_far_curve,
    plot_max_significance_distribution,
    plot_null_sig_distribution,
)


def test_plot_far_curve_returns_figure():
    thr = np.linspace(0.0, 5.0, 20)
    n_below = np.linspace(0, 100, 20)

    fig = plot_far_curve(thr, n_below, n_trials=100)
    assert isinstance(fig, Figure)


def test_plot_far_mismatched_shapes_raises():
    with pytest.raises(ValueError):
        plot_far_curve(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]), n_trials=10)


def test_plot_far_non_increasing_thresholds_raises():
    with pytest.raises(ValueError):
        plot_far_curve(np.array([2.0, 1.0, 3.0]), np.array([1.0, 2.0, 3.0]), n_trials=10)


@pytest.mark.parametrize("n_trials", [0, -1])
def test_plot_far_nonpositive_trials_raises(n_trials):
    with pytest.raises(ValueError):
        plot_far_curve(np.array([0.0, 1.0]), np.array([1.0, 2.0]), n_trials=n_trials)


def test_transits_per_trial_adds_secondary_axis():
    thr = np.linspace(0.0, 5.0, 10)
    n_below = np.linspace(0, 100, 10)

    fig = plot_far_curve(thr, n_below, n_trials=100, transits_per_trial=730.0)
    ax = fig.axes[0]
    assert len(ax.child_axes) >= 1


def test_plot_max_significance_distribution_returns_figure():
    rng = np.random.default_rng(0)
    max_sigmas = rng.normal(3.0, 1.0, size=500)
    fig = plot_max_significance_distribution(max_sigmas)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def test_plot_max_significance_distribution_all_nonfinite_raises():
    with pytest.raises(ValueError):
        plot_max_significance_distribution(np.array([np.nan, np.inf, -np.inf]))


def test_plot_max_significance_distribution_ylim_floor_tracks_trial_count():
    rng = np.random.default_rng(1)
    n = 5000
    max_sigmas = rng.normal(3.0, 1.0, size=n)
    fig = plot_max_significance_distribution(max_sigmas)
    bottom, _ = fig.axes[1].get_ylim()
    assert bottom <= 1.0 / n


def test_plot_null_significance_distribution_returns_figure():
    rng = np.random.default_rng(2)
    stacked = rng.normal(0.0, 1.0, size=1000)
    fig = plot_null_sig_distribution(stacked)
    assert isinstance(fig, Figure)


def test_plot_null_significance_distribution_all_nonfinite_raises():
    with pytest.raises(ValueError):
        plot_null_sig_distribution(np.array([np.nan, np.inf]))
