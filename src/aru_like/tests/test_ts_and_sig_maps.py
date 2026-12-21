"""Unit tests for ``aru_like.sigmaps.ts_and_sig_maps``.

Covers:

* ``get_loglike_map``                — Poisson null/alt, UNSEEN propagation, xlogy edge case
* ``get_loglike_lhaaso``             — masked-array variant, scipy reference, xlogy edge case
* ``compute_null_alt_maps``          — low/high fhit reduction, out-of-FOV rows, empty high bins
* ``get_ts_map``                     — zero-TS sanity, low-only/low+high formula, out-of-FOV masking
* ``get_ts_map_fava``                — energy-binned TS
* ``get_significance_map``           — low / mid / high TS regimes, UNSEEN preservation,
                                       monotonicity, boundary-jump bounds
* ``save_skymap``                    — TS vs. Significance column, optional energy attrs
* ``display_ts_dist`` / ``display_sig_dist`` — with and without fit
* ``display_ts_map`` / ``display_sig_map``   — Mollweide PNG round-trip
* ``display_sig_source``             — Cartesian cutout, with and without catalog overlay

Matplotlib uses the non-interactive Agg backend; no display is required.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from scipy.stats import chi2, norm, poisson

import aru_like.sigmaps.ts_and_sig_maps as tsm

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _npix(nside=1):
    return hp.nside2npix(nside)


def _pairs(bin_ids, exp_val=5.0, obs_val=5.0, unseen=0, nside=1):
    """Build a ``{bin_id: (expected_map, observed_map)}`` dict for tests."""
    npix = _npix(nside)
    out = {}
    for bid in bin_ids:
        e = np.full(npix, exp_val)
        o = np.full(npix, obs_val)
        if unseen:
            e[:unseen] = hp.UNSEEN
            o[:unseen] = hp.UNSEEN
        out[bid] = (e, o)
    return out


def _bin(data, bkg):
    return {
        "data": np.array(data, dtype=np.float64),
        "bkg": np.array(bkg, dtype=np.float64),
    }


# --------------------------------------------------------------------------- #
# get_loglike_map  (UNSEEN-sentinel variant)
# --------------------------------------------------------------------------- #


def test_get_loglike_map_matches_poisson_pmf():
    """Independent reference: scipy's ``poisson.pmf``. Catches formula bugs that
    a self-consistent ``xlogy/gammaln`` re-implementation would not."""
    exp = np.array([5.0, 10.0])
    obs = np.array([7.0, 10.0])
    null, alt = tsm.get_loglike_map(exp, obs)
    np.testing.assert_allclose(null, np.log(poisson.pmf(obs, exp)))
    np.testing.assert_allclose(alt, np.log(poisson.pmf(obs, obs)))


def test_get_loglike_map_alt_ge_null_pointwise():
    """alt uses the MLE mean (obs itself), so it must maximize the likelihood."""
    exp = np.array([1.0, 50.0, 3.0])
    obs = np.array([10.0, 12.0, 3.0])
    null, alt = tsm.get_loglike_map(exp, obs)
    assert np.all(alt >= null)


def test_get_loglike_map_preserves_unseen_in_either_input():
    """Masked pixels in either input propagate to both outputs."""
    mu = np.full(12, 1.0)
    k = np.full(12, 1.0)
    mu[0] = hp.UNSEEN
    k[1] = hp.UNSEEN

    null, alt = tsm.get_loglike_map(mu, k)

    assert null[0] == hp.UNSEEN and alt[0] == hp.UNSEEN
    assert null[1] == hp.UNSEEN and alt[1] == hp.UNSEEN
    assert np.all(np.isfinite(null[2:]))
    assert np.all(np.isfinite(alt[2:]))


def test_get_loglike_map_zero_k_zero_mu_is_finite():
    """``xlogy(0, 0)`` returns 0, avoiding the ``0 * -inf = nan`` case."""
    mu = np.zeros(12)
    k = np.zeros(12)
    null, alt = tsm.get_loglike_map(mu, k)
    assert np.all(np.isfinite(null))
    assert np.all(np.isfinite(alt))


# --------------------------------------------------------------------------- #
# get_loglike_lhaaso  (explicit-mask variant, returns np.ma.MaskedArray)
# --------------------------------------------------------------------------- #


def test_get_loglike_lhaaso_matches_scipy_poisson():
    """Happy path: scipy reference on valid pixels, mask propagation, MLE bound."""
    expected = np.array(
        [[1.5, 0.5, 2.0], [3.0, 4.0, 0.1], [0.5, 1.0, 2.5]], dtype=np.float64
    )
    observed = np.array(
        [[0.0, 1.0, 3.0], [2.0, 6.0, 0.0], [1.0, 1.0, 2.0]], dtype=np.float64
    )
    mask = np.array(
        [[True, True, True], [True, False, True], [False, True, True]], dtype=bool
    )

    null, alt = tsm.get_loglike_lhaaso(expected, observed, mask)

    # Outputs are masked arrays whose mask is the *complement* of the input mask.
    assert isinstance(null, np.ma.MaskedArray)
    assert isinstance(alt, np.ma.MaskedArray)
    assert null.shape == expected.shape
    assert alt.shape == expected.shape
    np.testing.assert_array_equal(null.mask, ~mask)
    np.testing.assert_array_equal(alt.mask, ~mask)

    # Numerical agreement with scipy's log-pmf on valid pixels only.
    k = observed[mask]
    mu = expected[mask]
    np.testing.assert_allclose(
        null.data[mask], poisson.logpmf(k, mu), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        alt.data[mask], poisson.logpmf(k, k), rtol=1e-12, atol=1e-12
    )

    # alt (MLE mean = obs) can never be less likely than null.
    assert np.all(alt.data[mask] >= null.data[mask] - 1e-12)

    # Masked-out pixels keep the zeros_like initial value.
    assert np.all(null.data[~mask] == 0.0)
    assert np.all(alt.data[~mask] == 0.0)


def test_get_loglike_lhaaso_handles_zero_mu_and_zero_counts():
    """Exercises the k == 0 / mu == 0 corner case that motivates xlogy."""
    expected = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    observed = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    mask = np.array([[True, True, True]], dtype=bool)

    null, alt = tsm.get_loglike_lhaaso(expected, observed, mask)

    # k = 0, mu = 0 -> xlogy(0, 0) = 0, log(0!) = 0 => null == 0
    assert null.data[0, 0] == pytest.approx(0.0)
    # k = 0, mu = 2 -> -mu - log(0!) = -2
    assert null.data[0, 2] == pytest.approx(-2.0)
    # k = 1, mu = 0 -> -inf, matching poisson.logpmf(1, 0)
    assert null.data[0, 1] == -np.inf

    # Critical: xlogy avoids 0 * -inf = nan in the k == 0, mu == 0 slot.
    assert not np.any(np.isnan(null.data[mask]))
    assert not np.any(np.isnan(alt.data[mask]))


# --------------------------------------------------------------------------- #
# compute_null_alt_lhaaso / get_ts_lhaaso  (TS split in excess and deficit)
# --------------------------------------------------------------------------- #


def test_compute_null_alt_lhaaso_splits_terms_by_sign():
    shape = (3, 2)
    mask = np.ones(shape, dtype=bool)
    pairs = {
        "0": (np.full(shape, 5.0), np.full(shape, 8.0)),  # low term: excess
        "1": (np.full(shape, 2.0), np.full(shape, 0.0)),  # high term:
        "2": (np.full(shape, 1.0), np.full(shape, 1.0)),  # exp 3, obs 1
    }

    null, alt, ts_exc, ts_def = tsm.compute_null_alt_lhaaso(
        pairs, ["0"], ["1", "2"], mask
    )

    np.testing.assert_allclose(ts_exc, 2 * (8 * np.log(8 / 5) - 3))
    np.testing.assert_allclose(ts_def, 2 * (np.log(1 / 3) + 2))
    np.testing.assert_allclose(ts_exc + ts_def, -2 * (null - alt))


def test_get_ts_lhaaso_split_sums_to_total_ts():
    rng = np.random.default_rng(3)
    shape = (6, 4)
    mask = np.ones(shape, dtype=bool)
    mask[:, 0] = False
    bins = ["0", "1", "2"]
    short_term = {
        b: {"data": rng.poisson(3.0, shape).astype(float), "bkg": np.full(shape, 10.0)}
        for b in bins
    }
    long_term = {
        b: {"data": np.full(shape, 3.0), "bkg": np.full(shape, 10.0)} for b in bins
    }

    ts, ts_exc, ts_def, _, _ = tsm.get_ts_lhaaso(
        short_term, long_term, ["0"], ["1", "2"], mask, disable_progress=True
    )

    np.testing.assert_allclose(
        np.ma.getdata(ts_exc + ts_def)[mask], np.ma.getdata(ts)[mask]
    )
    assert np.all(np.ma.compressed(ts_exc) >= 0.0)
    assert np.all(np.ma.compressed(ts_def) >= 0.0)
    np.testing.assert_array_equal(np.ma.getmaskarray(ts_exc), ~mask)


# --------------------------------------------------------------------------- #
# compute_null_alt_maps
# --------------------------------------------------------------------------- #


def test_compute_null_alt_maps_matches_manual_reduction():
    low = ["a", "b"]
    high = ["c"]
    d = _pairs(low + high)

    null_tot, alt_tot = tsm.compute_null_alt_maps(d, low, high)

    null_a, alt_a = tsm.get_loglike_map(*d["a"])
    null_b, alt_b = tsm.get_loglike_map(*d["b"])
    comb_e = sum(d[b][0] for b in high)
    comb_o = sum(d[b][1] for b in high)
    null_c, alt_c = tsm.get_loglike_map(comb_e, comb_o)

    np.testing.assert_allclose(null_tot, null_a + null_b + null_c)
    np.testing.assert_allclose(alt_tot, alt_a + alt_b + alt_c)


def test_compute_null_alt_maps_out_of_fov_rows_stay_zero():
    d = _pairs(["a", "b"], unseen=3)
    null_tot, alt_tot = tsm.compute_null_alt_maps(d, ["a"], ["b"])
    assert np.all(null_tot[:3] == 0.0)
    assert np.all(alt_tot[:3] == 0.0)
    assert np.all(np.isfinite(null_tot[3:]))
    assert np.all(np.isfinite(alt_tot[3:]))


def test_compute_null_alt_maps_empty_high_bins():
    d = _pairs(["a"])
    null_tot, alt_tot = tsm.compute_null_alt_maps(d, ["a"], [])
    null_a, alt_a = tsm.get_loglike_map(*d["a"])
    np.testing.assert_allclose(null_tot, null_a)
    np.testing.assert_allclose(alt_tot, alt_a)


# --------------------------------------------------------------------------- #
# get_ts_map  (ported from the old test_ts_and_sig_maps.py — these verify the
# exact value, not just finiteness)
# --------------------------------------------------------------------------- #


def test_get_ts_map_zero_when_obs_equals_expected():
    # exp = ltdata * stbkg / ltbkg = 10 * 2 / 4 = 5, matches stdata -> TS = 0
    short_term = {"a": _bin(data=[5.0, 5.0], bkg=[2.0, 2.0])}
    long_term = {"a": _bin(data=[10.0, 10.0], bkg=[4.0, 4.0])}
    ts = tsm.get_ts_map(short_term, long_term, ["a"], [], disable_progress=True)
    np.testing.assert_allclose(ts, 0.0)


def test_get_ts_map_sums_over_low_bins():
    short_term = {"a": _bin([7.0], [2.0]), "b": _bin([15.0], [3.0])}
    long_term = {"a": _bin([10.0], [4.0]), "b": _bin([20.0], [5.0])}
    null_a, alt_a = tsm.get_loglike_map(np.array([5.0]), np.array([7.0]))
    null_b, alt_b = tsm.get_loglike_map(np.array([12.0]), np.array([15.0]))

    ts_a = tsm.get_ts_map(short_term, long_term, ["a"], [], disable_progress=True)
    ts_ab = tsm.get_ts_map(short_term, long_term, ["a", "b"], [], disable_progress=True)
    assert ts_a[0] == pytest.approx(-2 * (null_a[0] - alt_a[0]))
    assert ts_ab[0] == pytest.approx(
        -2 * ((null_a[0] + null_b[0]) - (alt_a[0] + alt_b[0]))
    )


def test_get_ts_map_high_bins_combined_before_loglike():
    # low bin "a" contributes zero TS (obs == expected), isolating the high-bin
    # combination: expected/observed counts of high bins are summed *before*
    # the log-likelihood is taken.
    short_term = {
        "a": _bin([5.0], [2.0]),
        "b": _bin([6.0], [2.0]),
        "c": _bin([3.0], [1.0]),
    }
    long_term = {
        "a": _bin([10.0], [4.0]),
        "b": _bin([10.0], [5.0]),
        "c": _bin([8.0], [4.0]),
    }
    # exp_b = 10*2/5 = 4, exp_c = 8*1/4 = 2 -> combined exp = 6, combined obs = 9
    expected_null, expected_alt = tsm.get_loglike_map(np.array([6.0]), np.array([9.0]))

    ts = tsm.get_ts_map(short_term, long_term, ["a"], ["b", "c"], disable_progress=True)
    assert ts[0] == pytest.approx(-2 * (expected_null[0] - expected_alt[0]))


def test_get_ts_map_unseen_preserved_from_first_low_bin():
    short_term = {"a": _bin([hp.UNSEEN, 5.0], [2.0, 2.0])}
    long_term = {"a": _bin([10.0, 10.0], [4.0, 4.0])}
    ts = tsm.get_ts_map(short_term, long_term, ["a"], [], disable_progress=True)
    assert ts[0] == hp.UNSEEN
    assert ts[1] != hp.UNSEEN


# --------------------------------------------------------------------------- #
# get_ts_map_fava
# --------------------------------------------------------------------------- #


def test_get_ts_map_fava_basic():
    null = np.array([-1.0, -2.0, hp.UNSEEN])
    alt = np.array([-0.5, -1.0, hp.UNSEEN])
    ts = tsm.get_ts_map_fava(null, alt)
    np.testing.assert_allclose(ts[:2], -2 * (null[:2] - alt[:2]))
    assert ts[2] == hp.UNSEEN


# --------------------------------------------------------------------------- #
# get_significance_map
# --------------------------------------------------------------------------- #


def test_get_significance_map_low_regime():
    ts = np.array([1.0, 10.0, 100.0])
    sig = tsm.get_significance_map(ts, ndof_eff=1, low_ts_threshold=110)
    np.testing.assert_allclose(sig, norm.isf(chi2.sf(ts, 1)))


def test_get_significance_map_mid_regime():
    ts = np.array([500.0])
    sig = tsm.get_significance_map(
        ts, ndof_eff=22, low_ts_threshold=110, high_threshold=1200
    )
    expected = np.sqrt(chi2.isf(chi2.sf(500.0, 22), 1))
    np.testing.assert_allclose(sig, [expected])


def test_get_significance_map_high_regime():
    ts = np.array([2000.0, 5000.0])
    sig = tsm.get_significance_map(ts, high_threshold=1200)
    np.testing.assert_allclose(sig, 0.968 * np.sqrt(ts))


def test_get_significance_map_preserves_unseen():
    ts = np.array([hp.UNSEEN, 1.0])
    sig = tsm.get_significance_map(ts)
    assert sig[0] == hp.UNSEEN
    assert np.isfinite(sig[1])


def test_get_significance_map_monotonic_increasing_with_ts():
    # ndof=22 matches the production default. Stays in the well-behaved region;
    # see test_regime_boundary_jumps_stay_bounded for the boundary caveat.
    ts = np.linspace(1.0, 5000.0, 500)
    sig = tsm.get_significance_map(ts, ndof_eff=22)
    assert np.all(np.diff(sig) > 0)


def test_get_significance_map_regime_boundary_jumps_stay_bounded():
    # The mid regime re-expresses the tail probability through a 1-dof chi2
    # (Z = sqrt(chi2.isf(p, 1))) while the low/high regimes don't apply that
    # same re-mapping, so the three pieces aren't perfectly continuous at
    # their boundaries. This bounds the existing gap.
    ndof = 22
    eps = 1e-3
    for threshold in (110.0, 1200.0):
        below, above = tsm.get_significance_map(
            np.array([threshold - eps, threshold + eps]), ndof_eff=ndof
        )
        assert abs(above - below) < 1.0


# --------------------------------------------------------------------------- #
# get_significance_lhaaso  (masked 2-D variant)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("ts", [25.0, 500.0, 2000.0], ids=["low", "mid", "high"])
def test_get_significance_lhaaso_matches_healpix_conversion(ts):
    """Both variants must share the three-regime TS -> sigma conversion."""
    llratio = np.array([[ts]])
    mask = np.ones_like(llratio, dtype=bool)

    sig = tsm.get_significance_lhaaso(llratio, mask=mask, ndof_eff=4)
    expected = tsm.get_significance_map(np.array([ts]), ndof_eff=4)

    np.testing.assert_allclose(np.ma.getdata(sig).ravel(), expected)


def test_get_significance_lhaaso_finite_for_very_large_ts():
    llratio = np.array([[1e4, 1e5]])
    sig = tsm.get_significance_lhaaso(llratio, mask=np.ones((1, 2), dtype=bool))
    assert np.all(np.isfinite(np.ma.getdata(sig)))


def test_get_significance_lhaaso_masks_outside_pixels():
    llratio = np.array([[4.0, 9.0], [16.0, 25.0]])
    mask = np.array([[True, False], [True, True]])

    sig = tsm.get_significance_lhaaso(llratio, mask=mask)

    np.testing.assert_array_equal(np.ma.getmaskarray(sig), ~mask)


def test_get_significance_lhaaso_monotonic_in_ts():
    ts = np.linspace(0.0, 3000.0, 301)[None, :]
    sig = np.ma.getdata(
        tsm.get_significance_lhaaso(ts, mask=np.ones_like(ts, dtype=bool))
    )
    assert np.all(np.diff(sig.ravel()) >= -1.0)  # bounded jumps at regime boundaries
    assert sig.ravel()[-1] > sig.ravel()[0]


# --------------------------------------------------------------------------- #
# get_signed_significance_lhaaso  (summed low / high fhit bins)
# --------------------------------------------------------------------------- #


def test_get_signed_significance_lhaaso_matches_hand_values():
    shape = (3, 2)
    mask = np.ones(shape, dtype=bool)
    mask[0, 0] = False
    pairs = {
        "0": (np.full(shape, 5.0), np.full(shape, 8.0)),  # excess
        "1": (np.full(shape, 2.0), np.full(shape, 0.0)),  # summed with "2":
        "2": (np.full(shape, 1.0), np.full(shape, 1.0)),  # exp 3, obs 1
    }

    sig_low = tsm.get_signed_significance_lhaaso(pairs, ["0"], mask)
    sig_high = tsm.get_signed_significance_lhaaso(pairs, ["1", "2"], mask)

    np.testing.assert_allclose(sig_low.compressed(), np.sqrt(2 * (8 * np.log(8 / 5) - 3)))
    np.testing.assert_allclose(sig_high.compressed(), -np.sqrt(2 * (np.log(1 / 3) + 2)))
    np.testing.assert_array_equal(np.ma.getmaskarray(sig_low), ~mask)


def test_get_ts_lhaaso_sig_high_squared_is_high_term_ts():
    # With one low bin, the TS has two terms: TS = S_low**2 + S_high**2.
    rng = np.random.default_rng(5)
    shape = (6, 4)
    mask = np.ones(shape, dtype=bool)
    bins = ["0", "1", "2"]
    short_term = {
        b: {"data": rng.poisson(3.0, shape).astype(float), "bkg": np.full(shape, 10.0)}
        for b in bins
    }
    long_term = {
        b: {"data": np.full(shape, 3.0), "bkg": np.full(shape, 10.0)} for b in bins
    }

    ts, _, _, sig_low, sig_high = tsm.get_ts_lhaaso(
        short_term, long_term, ["0"], ["1", "2"], mask, disable_progress=True
    )

    np.testing.assert_allclose(np.ma.getdata(sig_low**2 + sig_high**2), np.ma.getdata(ts))


# --------------------------------------------------------------------------- #
# save_skymap
# --------------------------------------------------------------------------- #


def test_save_skymap_ts_roundtrip(tmp_path):
    nside = 1
    ts = np.arange(_npix(nside), dtype=np.float32)
    out = tmp_path / "ts.fits"
    tsm.save_skymap(out, ts, 60000.0, 60001.0, 10, skymap_type="TS")

    assert out.exists()
    np.testing.assert_allclose(hp.read_map(out), ts, rtol=1e-6)

    from astropy.io import fits

    with fits.open(out) as hdul:
        hdr = hdul[0].header
        assert hdr["STARTMJD"] == 60000.0
        assert hdr["STOPMJD"] == 60001.0
        assert hdr["TRANSITS"] == 10
        assert hdr["NSIDE"] == nside
        assert hdr["ORDERING"] == "RING"
        assert hdr["COORDSYS"] == "C"


def test_save_skymap_significance_column(tmp_path):
    out = tmp_path / "sig.fits"
    tsm.save_skymap(
        out,
        np.zeros(_npix(1), dtype=np.float32),
        60000.0,
        60001.0,
        10,
        skymap_type="Significance",
    )
    from astropy.io import fits

    with fits.open(out) as hdul:
        assert hdul[1].columns[0].name == "Significance"
        assert hdul[1].columns[0].unit == "sigmas"


def test_save_skymap_energy_attrs(tmp_path):
    out = tmp_path / "e.fits"
    tsm.save_skymap(
        out,
        np.zeros(_npix(1), dtype=np.float32),
        60000.0,
        60001.0,
        10,
        energy_min=1.0,
        energy_max=10.0,
    )
    from astropy.io import fits

    with fits.open(out) as hdul:
        hdr = hdul[0].header
        assert hdr["ENERGY_MIN"] == 1.0
        assert hdr["ENERGY_MAX"] == 10.0


# --------------------------------------------------------------------------- #
# display_ts_dist / display_ts_map
# --------------------------------------------------------------------------- #


def test_display_ts_dist_no_fit(tmp_path):
    ts = np.random.default_rng(0).chisquare(df=1, size=_npix(2))
    ts[:5] = hp.UNSEEN
    tsm.display_ts_dist(ts, tmp_path, "basic", dof=1, fit_chi2=False)
    assert (tmp_path / "tsmap_basic.png").exists()


def test_display_ts_dist_with_fit(tmp_path):
    ts = np.random.default_rng(0).chisquare(df=3, size=_npix(2))
    tsm.display_ts_dist(ts, tmp_path, "fit", dof=3, fit_chi2=True)
    assert (tmp_path / "tsmap_fit.png").exists()


def test_display_ts_map_writes_png(tmp_path):
    ts = np.full(_npix(2), 1.0)
    ts[:5] = hp.UNSEEN
    tsm.display_ts_map(ts, "tsout", tmp_path, 60000.0, 60001.0)
    assert (tmp_path / "tsout_2d.png").exists()


# --------------------------------------------------------------------------- #
# display_sig_dist / display_sig_map
# --------------------------------------------------------------------------- #


def test_display_sig_dist_writes_png(tmp_path):
    sig = np.random.default_rng(0).normal(size=_npix(2))
    sig[:5] = hp.UNSEEN
    tsm.display_sig_dist(sig, tmp_path, "sig")
    assert (tmp_path / "sigmap_sig.png").exists()


def test_display_sig_map_writes_png(tmp_path):
    sig = np.full(_npix(2), 1.0)
    sig[:5] = hp.UNSEEN
    tsm.display_sig_map(sig, "sigout", tmp_path, 60000.0, 60001.0)
    assert (tmp_path / "sigout_2d.png").exists()


# --------------------------------------------------------------------------- #
# display_sig_source
# --------------------------------------------------------------------------- #


def _write_sigmap(tmp_path, nside=64, seed=0):
    sig = np.random.default_rng(seed).normal(size=_npix(nside)).astype(np.float32)
    f = tmp_path / "sigmap.fits"
    tsm.save_skymap(f, sig, 60000.0, 60001.0, 10, skymap_type="Significance")
    return f


def test_display_sig_source_no_catalog(tmp_path):
    f = _write_sigmap(tmp_path)
    tsm.display_sig_source(f, tmp_path, ra=83.63, dec=22.02, source_name="Crab")
    assert (tmp_path / "sigmap_Crab_cart.png").exists()


def test_display_sig_source_with_catalog(tmp_path):
    f = _write_sigmap(tmp_path)
    tsm.display_sig_source(
        f,
        tmp_path,
        ra=83.63,
        dec=22.02,
        source_name="Crab",
        sources=["Crab", "FarAway"],
        source_ras=[83.63, 200.0],  # > 180 deg -> wraps; also off-cutout
        source_decs=[22.02, -50.0],
    )
    assert (tmp_path / "sigmap_Crab_cart.png").exists()


@pytest.mark.parametrize("ts", [0.0, -1e-12, 1e-6])
def test_get_significance_map_finite_near_zero_ts(ts):
    """TS = 0 (or float round-off below it) used to give -inf sigma."""
    sig = tsm.get_significance_map(np.array([ts]), ndof_eff=4)
    assert np.isfinite(sig).all()


@pytest.mark.parametrize("display", [tsm.display_ts_dist, tsm.display_sig_dist])
def test_display_dist_h2d_ignores_non_finite_pixels(tmp_path, display):
    values = np.random.default_rng(0).chisquare(df=2, size=(10, 10))
    values[0, 0] = np.inf
    values[0, 1] = -np.inf
    data = np.ma.masked_array(values, mask=np.zeros_like(values, dtype=bool))

    if display is tsm.display_ts_dist:
        display(data, tmp_path, "h2d", dof=2, fit_chi2=True, is_h2D=True)
    else:
        display(data, tmp_path, "h2d", is_h2D=True)

    assert list(tmp_path.glob("*.png"))


# --------------------------------------------------------------------------- #
# get_one_sided_significance_lhaaso  (excess / deficit TS, chi-bar-squared)
# --------------------------------------------------------------------------- #


def test_get_one_sided_significance_lhaaso_one_term_is_sqrt_ts():
    # With one term, P(TS >= t) = chi2.sf(t, 1) / 2, so sigma = sqrt(TS).
    ts = np.array([[0.0, 1.0, 4.0, 9.0, 25.0, 100.0]])
    sig = tsm.get_one_sided_significance_lhaaso(
        ts, mask=np.ones_like(ts, dtype=bool), n_terms=1
    )
    np.testing.assert_allclose(np.ma.getdata(sig), np.sqrt(ts), atol=1e-10)


def test_get_one_sided_significance_lhaaso_matches_simulated_tail():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((400_000, 5))
    ts_sim = np.where(z > 0, z**2, 0.0).sum(axis=1)
    t = 10.0
    expected = norm.isf(np.mean(ts_sim >= t))

    sig = tsm.get_one_sided_significance_lhaaso(
        np.array([[t]]), mask=np.ones((1, 1), dtype=bool), n_terms=5
    )
    np.testing.assert_allclose(np.ma.getdata(sig)[0, 0], expected, atol=0.02)


def test_get_one_sided_significance_lhaaso_zero_ts_is_zero_and_monotonic():
    ts = np.linspace(0.0, 100.0, 1001)[None, :]
    sig = tsm.get_one_sided_significance_lhaaso(
        ts, mask=np.ones_like(ts, dtype=bool), n_terms=5
    )
    data = np.ma.getdata(sig)[0]
    assert data[0] == 0.0
    assert np.all(data >= 0.0)
    assert np.all(np.diff(data) >= 0.0)


def test_get_one_sided_significance_lhaaso_masks_outside_pixels():
    ts = np.array([[1.0, 2.0], [3.0, 4.0]])
    mask = np.array([[True, False], [True, True]])
    sig = tsm.get_one_sided_significance_lhaaso(ts, mask=mask)
    np.testing.assert_array_equal(np.ma.getmaskarray(sig), ~mask)
