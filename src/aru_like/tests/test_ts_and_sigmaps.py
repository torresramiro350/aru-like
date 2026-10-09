"""Unit tests for ``aru_like.processing.ts_and_sig_maps``.

Covers:

* ``get_loglike_map``                — Poisson null/alt, UNSEEN propagation, xlogy edge case
* ``compute_null_alt_maps``          — low/high fhit reduction, out-of-FOV rows, empty high bins
* ``get_ts_map``                     — low-only and low+high bins, out-of-FOV masking
* ``get_ts_map_fava``                — energy-binned TS
* ``get_significance_map``           — low / mid / high TS regimes, UNSEEN preservation
* ``save_skymap``                    — TS vs. Significance column, optional energy attrs
* ``display_ts_dist`` / ``display_sig_dist`` — with and without fit
* ``display_ts_map`` / ``display_sig_map``   — Mollweide PNG round-trip
* ``display_sig_source``             — Cartesian cutout, with and without catalog overlay

Matplotlib uses the non-interactive Agg backend; no display is required.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # noqa: E402 -- must precede any pyplot import

import healpy as hp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import gammaln, xlogy  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

# --------------------------------------------------------------------------- #
# Make the package importable when tests run from ``src/aru_like/tests/``
# without the package being pip-installed (src-layout assumption).
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

tsm = importlib.import_module("aru_like.sigmaps.ts_and_sig_maps")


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


# --------------------------------------------------------------------------- #
# get_loglike_map
# --------------------------------------------------------------------------- #


def test_get_loglike_map_matches_poisson_formula():
    """Both null and alternative outputs match the analytic formula."""
    mu = np.full(12, 3.0)
    k = np.arange(12, dtype=np.float64)

    null, alt = tsm.get_loglike_map(mu, k)

    np.testing.assert_allclose(null, xlogy(k, mu) - mu - gammaln(k + 1))
    np.testing.assert_allclose(alt, xlogy(k, k) - k - gammaln(k + 1))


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
# compute_null_alt_maps
# --------------------------------------------------------------------------- #


def test_compute_null_alt_maps_matches_manual_reduction():
    """Total equals the sum of per-low-bin loglikes plus the combined-high-bin loglike."""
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
    """``valid`` is derived from the first low bin's observed map; masked pixels
    must remain 0.0 in the returned totals (the caller applies ``hp.UNSEEN``)."""
    low = ["a"]
    high = ["b"]
    d = _pairs(low + high, unseen=3)

    null_tot, alt_tot = tsm.compute_null_alt_maps(d, low, high)

    assert np.all(null_tot[:3] == 0.0)
    assert np.all(alt_tot[:3] == 0.0)
    assert np.all(np.isfinite(null_tot[3:]))
    assert np.all(np.isfinite(alt_tot[3:]))


def test_compute_null_alt_maps_empty_high_bins():
    """With no high bins, the combined term is exactly zero."""
    low = ["a"]
    d = _pairs(low)

    null_tot, alt_tot = tsm.compute_null_alt_maps(d, low, [])

    null_a, alt_a = tsm.get_loglike_map(*d["a"])
    np.testing.assert_allclose(null_tot, null_a)
    np.testing.assert_allclose(alt_tot, alt_a)


# --------------------------------------------------------------------------- #
# get_ts_map
# --------------------------------------------------------------------------- #


def test_get_ts_map_marks_out_of_fov_as_unseen(monkeypatch):
    """Pixels that are UNSEEN in the first low-bin observation map become UNSEEN
    in the TS map, and in-FOV pixels are finite."""
    npix = _npix(1)
    valid = np.zeros(npix, dtype=bool)
    valid[:6] = True

    def m(v):
        arr = np.full(npix, v)
        arr[~valid] = hp.UNSEEN
        return arr

    short_term = {"a": {"data": m(5.0), "bkg": m(1.0)}}
    long_term = {"a": {"data": m(5.0), "bkg": m(1.0)}}

    monkeypatch.setattr(tsm, "get_exp_counts_map", lambda ltdata, ltbkg, stbkg: m(5.0))

    ts = tsm.get_ts_map(
        short_term, long_term, low_bins=["a"], high_bins=[], disable_progress=True
    )

    assert np.all(ts[~valid] == hp.UNSEEN)
    assert np.all(np.isfinite(ts[valid]))


def test_get_ts_map_with_high_bins(monkeypatch):
    """Exercise the high-bin loop and its contribution to the total."""
    npix = _npix(1)
    full = lambda v: np.full(npix, v)  # noqa: E731

    short_term = {
        "a": {"data": full(5.0), "bkg": full(1.0)},
        "b": {"data": full(3.0), "bkg": full(1.0)},
    }
    long_term = {
        "a": {"data": full(5.0), "bkg": full(1.0)},
        "b": {"data": full(3.0), "bkg": full(1.0)},
    }
    monkeypatch.setattr(tsm, "get_exp_counts_map", lambda ltdata, ltbkg, stbkg: full(5.0))

    ts = tsm.get_ts_map(
        short_term, long_term, low_bins=["a"], high_bins=["b"], disable_progress=True
    )

    assert ts.shape == (npix,)
    assert np.all(np.isfinite(ts))


# --------------------------------------------------------------------------- #
# get_ts_map_fava
# --------------------------------------------------------------------------- #


def test_get_ts_map_fava_basic():
    """TS = -2 (null - alt); UNSEEN pixels are preserved."""
    null = np.array([-1.0, -2.0, hp.UNSEEN])
    alt = np.array([-0.5, -1.0, hp.UNSEEN])

    ts = tsm.get_ts_map_fava(null, alt)

    np.testing.assert_allclose(ts[:2], -2 * (null[:2] - alt[:2]))
    assert ts[2] == hp.UNSEEN


# --------------------------------------------------------------------------- #
# get_significance_map
# --------------------------------------------------------------------------- #


def test_get_significance_map_low_regime():
    ts = np.array([0.0, 1.0, 10.0, 100.0])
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


# --------------------------------------------------------------------------- #
# save_skymap
# --------------------------------------------------------------------------- #


def test_save_skymap_ts_roundtrip(tmp_path):
    """A TS map survives a write/read cycle, header metadata is present."""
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
    """Energy bounds are written only when both are provided."""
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
# display_ts_dist
# --------------------------------------------------------------------------- #


def test_display_ts_dist_no_fit(tmp_path):
    ts = np.random.default_rng(0).chisquare(df=1, size=_npix(2))
    ts[:5] = hp.UNSEEN

    tsm.display_ts_dist(ts, tmp_path, "basic", dof=1, fit_chi2=False)

    assert (tmp_path / "tsmap_basic.png").exists()


def test_display_ts_dist_with_fit(tmp_path):
    """``fit_chi2=True`` exercises the ``chi2.fit`` branch and the fitted overlay."""
    ts = np.random.default_rng(0).chisquare(df=3, size=_npix(2))

    tsm.display_ts_dist(ts, tmp_path, "fit", dof=3, fit_chi2=True)

    assert (tmp_path / "tsmap_fit.png").exists()


# --------------------------------------------------------------------------- #
# display_ts_map
# --------------------------------------------------------------------------- #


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
    """Create a small significance FITS map for the source-cutout tests."""
    sig = np.random.default_rng(seed).normal(size=_npix(nside)).astype(np.float32)
    f = tmp_path / "sigmap.fits"
    tsm.save_skymap(f, sig, 60000.0, 60001.0, 10, skymap_type="Significance")
    return f


def test_display_sig_source_no_catalog(tmp_path):
    f = _write_sigmap(tmp_path)

    tsm.display_sig_source(f, tmp_path, ra=83.63, dec=22.02, source_name="Crab")

    assert (tmp_path / "sigmap_Crab_cart.png").exists()


def test_display_sig_source_with_catalog(tmp_path):
    """Covers the catalog-overlay branch, including the ``ra > 180`` longitude wrap
    and the silent skip for sources outside the cutout."""
    f = _write_sigmap(tmp_path)

    tsm.display_sig_source(
        f,
        tmp_path,
        ra=83.63,
        dec=22.02,
        source_name="Crab",
        sources=["Crab", "FarAway"],
        source_ras=[83.63, 200.0],  # FarAway is > 180 deg -> wraps; also off-cutout
        source_decs=[22.02, -50.0],
    )

    assert (tmp_path / "sigmap_Crab_cart.png").exists()
