"""Unit tests for ``aru_like.sigmaps.trials_h2d``.

LHAASO maps are 2-D ``(n_ra, n_dec)`` arrays; validity is carried by boolean
masks (``True`` = inside the FOV / used) instead of ``hp.UNSEEN``.
"""

import collections
import dataclasses
import logging

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import aru_like.sigmaps.trials_h2d as th2d
from aru_like.typing import LHAASOMetadataContainer, LHAASOPSFContainer

N_RA, N_DEC = 12, 8


@pytest.fixture
def fov_mask():
    """Full RA ring, Dec columns 1..6 inside the FOV."""
    mask = np.zeros((N_RA, N_DEC), dtype=bool)
    mask[:, 1:7] = True
    return mask


# --------------------------------------------------------------------------- #
# get_dec_band_edges
# --------------------------------------------------------------------------- #


def test_get_dec_band_edges_default_margin():
    edges = th2d.get_dec_band_edges(-20.0, 80.0)
    np.testing.assert_allclose(edges, np.arange(-15.0, 75.0 + 1e-9, 5.0))


def test_get_dec_band_edges_uneven_range_appends_narrow_last_band(caplog):
    with caplog.at_level(logging.WARNING, logger=th2d.logger.name):
        edges = th2d.get_dec_band_edges(0.0, 12.0, band_width=5.0, edge_margin=0.0)

    np.testing.assert_allclose(edges, [0.0, 5.0, 10.0, 12.0])
    assert any("not a multiple" in rec.message for rec in caplog.records)


def test_get_dec_band_edges_exact_multiple_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger=th2d.logger.name):
        th2d.get_dec_band_edges(0.0, 10.0, band_width=5.0, edge_margin=0.0)
    assert not caplog.records


@pytest.mark.parametrize("band_width", [0.0, -1.0])
def test_get_dec_band_edges_nonpositive_width_raises(band_width):
    with pytest.raises(ValueError, match="band_width"):
        th2d.get_dec_band_edges(-20.0, 80.0, band_width=band_width)


def test_get_dec_band_edges_empty_range_after_erosion_raises():
    with pytest.raises(ValueError, match="Empty declination range"):
        th2d.get_dec_band_edges(0.0, 10.0, edge_margin=5.0)


# --------------------------------------------------------------------------- #
# get_dec_band_columns / read_dec_band_edges
# --------------------------------------------------------------------------- #


def test_get_dec_band_columns_half_open_except_last_band():
    dec_centers = np.array([0.0, 4.9, 5.0, 9.9, 10.0, 10.1])
    cols = th2d.get_dec_band_columns(dec_centers, np.array([0.0, 5.0, 10.0]))

    assert len(cols) == 2
    np.testing.assert_array_equal(cols[0], [True, True, False, False, False, False])
    # Last band includes its upper edge (10.0) but nothing above it.
    np.testing.assert_array_equal(cols[1], [False, False, True, True, True, False])


def test_read_dec_band_edges_recovers_table_meta():
    edges = np.array([-15.0, -10.0, -5.0])
    table = Table()
    table.meta["NDECBND"] = len(edges) - 1
    for i, edge in enumerate(edges):
        table.meta[f"DBEDG{i}"] = edge

    np.testing.assert_array_equal(th2d.read_dec_band_edges(table), edges)


# --------------------------------------------------------------------------- #
# max significance reductions
# --------------------------------------------------------------------------- #


def test_max_significance_h2d_ignores_masked_pixels():
    sig = np.ma.masked_array(
        [[1.0, 9.0], [2.0, 3.0]], mask=[[False, True], [False, False]]
    )
    assert th2d._max_significance_h2d(sig) == 3.0


def test_max_significance_h2d_all_masked_returns_empty_value():
    sig = np.ma.masked_array(np.ones((2, 2)), mask=True)
    assert th2d._max_significance_h2d(sig) == 0.0
    assert np.isnan(th2d._max_significance_h2d(sig, empty_value=np.nan))


def test_max_significance_per_dec_band_h2d_empty_band_is_nan():
    data = np.array([[1.0, 5.0, 2.0], [4.0, 0.5, 3.0]])
    mask = np.zeros_like(data, dtype=bool)
    mask[:, 2] = True  # third Dec column fully masked
    sig = np.ma.masked_array(data, mask=mask)
    cols = [np.array([True, False, False]), np.array([False, True, False])]
    cols.append(np.array([False, False, True]))

    result = th2d._max_significance_per_dec_band_h2d(sig, cols)

    np.testing.assert_array_equal(result[:2], [4.0, 5.0])
    assert np.isnan(result[2])


# --------------------------------------------------------------------------- #
# Expected counts and analysis mask
# --------------------------------------------------------------------------- #


def test_build_analysis_mask_h2d_uses_largest_radius(fov_mask):
    result = th2d.build_analysis_mask_h2d(fov_mask, {"0": 1.0, "1": 2.0}, pix_size=1.0)
    expected = th2d.erosion_h2d(fov_mask, 2.0, 1.0)
    np.testing.assert_array_equal(result, expected)


def test_build_exp_counts_h2d_sums_high_bins(fov_mask):
    def maptree(value):
        return collections.OrderedDict(
            (
                bid,
                {
                    "data": np.full((N_RA, N_DEC), value),
                    "bkg": np.full((N_RA, N_DEC), value),
                },
            )
            for bid in ("0", "1", "2")
        )

    exp_maptree, bin_ids = th2d.build_exp_counts_h2d(
        maptree(2.0), maptree(4.0), maptree(10.0), ["0"], ["1", "2"], fov_mask
    )

    assert bin_ids == ["0", "1"]
    np.testing.assert_allclose(exp_maptree["0"][fov_mask], 10.0 * 2.0 / 4.0)
    np.testing.assert_allclose(exp_maptree["1"][fov_mask], 2 * 10.0 * 2.0 / 4.0)
    np.testing.assert_array_equal(exp_maptree["1"][~fov_mask], 0.0)


# --------------------------------------------------------------------------- #
# poisson_sample_h2d
# --------------------------------------------------------------------------- #


def test_poisson_sample_h2d_nonneg_integers_inside_and_zero_outside(fov_mask):
    exp = {"0": np.full((N_RA, N_DEC), 5.0)}
    sampled = th2d.poisson_sample_h2d(exp, fov_mask, rng=np.random.default_rng(0))["0"]

    assert np.all(sampled[fov_mask] >= 0)
    assert np.all(sampled[fov_mask] == np.round(sampled[fov_mask]))
    assert np.all(sampled[~fov_mask] == 0.0)


def test_poisson_sample_h2d_negative_expectation_clipped(fov_mask):
    exp = {"0": np.full((N_RA, N_DEC), -1e-12)}
    sampled = th2d.poisson_sample_h2d(exp, fov_mask, rng=np.random.default_rng(0))
    assert np.all(sampled["0"] == 0.0)


def test_poisson_sample_h2d_default_rng(fov_mask):
    sampled = th2d.poisson_sample_h2d({"0": np.full((N_RA, N_DEC), 5.0)}, fov_mask)
    assert np.all(sampled["0"][fov_mask] >= 0)


def test_poisson_sample_h2d_reproducible_with_seeded_rng(fov_mask):
    exp = {"0": np.full((N_RA, N_DEC), 5.0)}
    a = th2d.poisson_sample_h2d(exp, fov_mask, rng=np.random.default_rng(42))
    b = th2d.poisson_sample_h2d(exp, fov_mask, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a["0"], b["0"])


# --------------------------------------------------------------------------- #
# ts_and_sig_from_h2d
# --------------------------------------------------------------------------- #


def test_ts_and_sig_from_h2d_zero_ts_when_null_equals_alt(fov_mask):
    rng = np.random.default_rng(1)
    counts = {bid: rng.poisson(5.0, (N_RA, N_DEC)).astype(float) for bid in ("0", "1")}

    ts_map, sig_map = th2d.ts_and_sig_from_h2d(counts, counts, ["0"], ["1"], fov_mask)

    np.testing.assert_allclose(np.ma.getdata(ts_map)[fov_mask], 0.0, atol=1e-8)
    np.testing.assert_array_equal(np.ma.getmaskarray(sig_map), ~fov_mask)


def test_ts_and_sig_from_h2d_strong_excess_gives_finite_significance(fov_mask):
    exp = {bid: np.full((N_RA, N_DEC), 5.0) for bid in ("0", "1")}
    obs = {bid: np.full((N_RA, N_DEC), 500.0) for bid in ("0", "1")}

    _, sig_map = th2d.ts_and_sig_from_h2d(exp, obs, ["0"], ["1"], fov_mask)

    assert np.all(np.isfinite(np.ma.compressed(sig_map)))


# --------------------------------------------------------------------------- #
# smooth_maptree_h2d
# --------------------------------------------------------------------------- #


def test_smooth_maptree_h2d_uses_per_bin_radius(fov_mask):
    maptree = collections.OrderedDict((bid, np.ones((N_RA, N_DEC))) for bid in ("0", "1"))
    psf = LHAASOPSFContainer(collections.OrderedDict([("0", 0.0), ("1", 2.0)]))

    smoothed = th2d.smooth_maptree_h2d(maptree, psf, pix_size=2.0, fov_mask=fov_mask)

    assert list(smoothed) == ["0", "1"]
    assert all(m.dtype == np.float64 for m in smoothed.values())
    # radius 0 -> unchanged; radius 1 px -> 5-pixel disc sum away from edges
    np.testing.assert_array_equal(smoothed["0"], maptree["0"])
    assert smoothed["1"][5, 3] == pytest.approx(5.0)
    assert np.all(np.isnan(smoothed["1"][~fov_mask]))


# --------------------------------------------------------------------------- #
# Full-sky LHAASO-like grid for WCS, source finder and end-to-end trials
# --------------------------------------------------------------------------- #

PIX_DEG = 2.0
BINS = ("0", "1")


@pytest.fixture
def metadata():
    """2 deg grid over RA [0, 360] x Dec [-20, 80], all pixels inside the FOV."""
    ra_edges = np.arange(0.0, 360.0 + PIX_DEG, PIX_DEG)
    dec_edges = np.arange(-20.0, 80.0 + PIX_DEG, PIX_DEG)
    ra_centers = 0.5 * (ra_edges[:-1] + ra_edges[1:])
    dec_centers = 0.5 * (dec_edges[:-1] + dec_edges[1:])
    return LHAASOMetadataContainer(
        nbins_ra=ra_centers.size,
        nbins_dec=dec_centers.size,
        ra_centers=ra_centers,
        dec_centers=dec_centers,
        ntransits=1.0,
        startmjd=59000.0,
        stopmjd=59001.0,
        ra_width=PIX_DEG,
        dec_width=PIX_DEG,
        dec_fov_min=-20.0,
        dec_fov_max=80.0,
        ra_range=[0.0, 360.0],
        dec_range=[-20.0, 80.0],
        analysis_bins=list(BINS),
        mask=np.ones((ra_centers.size, dec_centers.size), dtype=bool),
    )


@pytest.fixture
def psf_radii():
    return LHAASOPSFContainer(collections.OrderedDict((b, PIX_DEG) for b in BINS))


@pytest.fixture
def exp_maptree(metadata):
    shape = (metadata.nbins_ra, metadata.nbins_dec)
    return collections.OrderedDict((b, np.full(shape, 20.0)) for b in BINS)


@pytest.fixture
def injected_maptree(exp_maptree):
    """Bright 3x3 pixel excess at RA ~ 182 deg, Dec ~ 33 deg (columns 25..27)."""
    injected = collections.OrderedDict((b, m.copy()) for b, m in exp_maptree.items())
    for m in injected.values():
        m[90:93, 25:28] += 400.0
    return injected


def _bright_block_sig_map(metadata, value=8.0):
    """Significance map that is 0 except for a 4x3 block at Dec columns 25..27."""
    sig = np.zeros((metadata.nbins_ra, metadata.nbins_dec))
    sig[90:94, 25:28] = value
    return np.ma.masked_array(sig, mask=~metadata.mask)


# --------------------------------------------------------------------------- #
# make_h2d_wcs
# --------------------------------------------------------------------------- #


def test_make_h2d_wcs_maps_pixels_to_bin_centers(metadata):
    wcs = th2d.make_h2d_wcs(metadata)
    # Image orientation is (n_dec, n_ra): x indexes RA, y indexes Dec.
    ra, _ = wcs.wcs_pix2world(
        np.arange(metadata.nbins_ra), np.zeros(metadata.nbins_ra), 0
    )
    _, dec = wcs.wcs_pix2world(
        np.zeros(metadata.nbins_dec), np.arange(metadata.nbins_dec), 0
    )

    np.testing.assert_allclose(ra, metadata.ra_centers)
    np.testing.assert_allclose(dec, metadata.dec_centers)


# --------------------------------------------------------------------------- #
# search_sources_h2d
# --------------------------------------------------------------------------- #


def test_search_sources_h2d_bookkeeping(monkeypatch):
    """Band assignment, peaks and threshold counts from a stubbed catalog."""
    catalog = Table(
        {
            # band 0, band 0, upper edge -> last band, outside all bands
            "sky_centroid.dec": [-12.0, -12.0, 75.0, 80.0],
            "max_value": [3.2, 4.6, 5.1, 6.5],
        }
    )
    calls = []

    def _fake_search(image, wcs, src_pix_radius, threshold):
        calls.append((image.shape, src_pix_radius, threshold))
        return catalog if src_pix_radius == 1 else None

    monkeypatch.setattr(th2d, "blind_search_on_h2d", _fake_search)
    sig_map = np.ma.masked_array(np.zeros((6, 4)), mask=False)
    band_edges = np.array([-15.0, -10.0, 75.0])

    n_det, n_det_dec, peak, peak_dec, n_det_thr, n_det_thr_dec = th2d.search_sources_h2d(
        sig_map, wcs=None, band_edges=band_edges, src_pix_radii=[1, 2]
    )

    # The finder sees the transposed (n_dec, n_ra) image at the seed threshold.
    assert calls == [((4, 6), 1, th2d.SEARCH_THRESHOLD_SIGMA), ((4, 6), 2, 3.0)]

    np.testing.assert_array_equal(n_det, [4, 0])
    np.testing.assert_array_equal(peak, [6.5, np.nan])
    np.testing.assert_array_equal(n_det_dec, [[2, 1], [0, 0]])
    np.testing.assert_array_equal(peak_dec, [[4.6, 5.1], [np.nan, np.nan]])

    # FINDER_COUNT_THRESHOLDS = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    assert th2d.FINDER_COUNT_THRESHOLDS == (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    np.testing.assert_array_equal(n_det_thr[0], [4, 3, 3, 3, 2, 1, 1])
    np.testing.assert_array_equal(n_det_thr[1], 0)
    np.testing.assert_array_equal(n_det_thr_dec[0, :, 0], [2, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(n_det_thr_dec[0, :, 1], [1, 1, 1, 1, 1, 0, 0])


def test_search_sources_h2d_finds_bright_block_in_its_dec_band(metadata):
    """End-to-end with photutils: the WCS puts the detection in the right band."""
    band_edges = th2d.get_dec_band_edges(metadata.dec_fov_min, metadata.dec_fov_max)
    wcs = th2d.make_h2d_wcs(metadata)

    n_det, n_det_dec, peak, peak_dec, *_ = th2d.search_sources_h2d(
        _bright_block_sig_map(metadata), wcs, band_edges, src_pix_radii=[1]
    )

    # Columns 25..27 have centres 31, 33, 35 deg -> centroid 33 deg -> band [30, 35).
    band = int(np.searchsorted(band_edges, 33.0, side="right") - 1)
    assert n_det[0] == 1
    assert peak[0] == pytest.approx(8.0)
    assert n_det_dec[0, band] == 1
    assert n_det_dec[0].sum() == 1
    assert peak_dec[0, band] == pytest.approx(8.0)


def test_search_sources_h2d_no_detection_leaves_nan_peaks(metadata):
    band_edges = th2d.get_dec_band_edges(metadata.dec_fov_min, metadata.dec_fov_max)
    sig_map = np.ma.masked_array(np.zeros((metadata.nbins_ra, metadata.nbins_dec)))

    n_det, n_det_dec, peak, peak_dec, n_det_thr, _ = th2d.search_sources_h2d(
        sig_map, th2d.make_h2d_wcs(metadata), band_edges, src_pix_radii=[1]
    )

    assert n_det[0] == 0
    assert n_det_dec.sum() == 0
    assert n_det_thr.sum() == 0
    assert np.isnan(peak[0])
    assert np.all(np.isnan(peak_dec))


# --------------------------------------------------------------------------- #
# read_source_radii / read_finder_thresholds
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("reader", [th2d.read_source_radii, th2d.read_finder_thresholds])
def test_finder_meta_readers_raise_without_finder_results(reader):
    with pytest.raises(KeyError):
        reader(Table())


# --------------------------------------------------------------------------- #
# _save_trial_maps_h2d
# --------------------------------------------------------------------------- #


def test_save_trial_maps_h2d_writes_ts_and_sig_files(tmp_path, metadata):
    sig_map = _bright_block_sig_map(metadata)

    th2d._save_trial_maps_h2d(tmp_path, 3, "bkg_only", sig_map**2, sig_map, metadata)

    for prefix, hist_type in (("tsmap", "TS"), ("sigmap", "significance")):
        path = tmp_path / f"{prefix}_h2d_trial_3_bkg_only.fits.gz"
        assert path.exists()
        header = fits.getheader(path)
        assert header["HISTTYPE"] == hist_type
        assert header["NBINSRA"] == metadata.nbins_ra
        assert header["NBINSDEC"] == metadata.nbins_dec
        assert header["STARTMJD"] == metadata.startmjd


# --------------------------------------------------------------------------- #
# run_aru_trials_h2d
# --------------------------------------------------------------------------- #


def _run(exp_maptree, psf_radii, metadata, n_trials=2, **kwargs):
    kwargs.setdefault("seed", 0)
    return th2d.run_aru_trials_h2d(
        exp_maptree,
        ["0"],
        ["1"],
        n_trials=n_trials,
        psf_radii=psf_radii,
        metadata=metadata,
        disable_progress=True,
        **kwargs,
    )


@pytest.mark.parametrize("n_trials", [0, -1])
def test_run_aru_trials_h2d_nonpositive_trials_raises(
    exp_maptree, psf_radii, metadata, n_trials
):
    with pytest.raises(ValueError, match="n_trials"):
        _run(exp_maptree, psf_radii, metadata, n_trials=n_trials)


@pytest.mark.parametrize("tree", ["original", "injected"])
def test_run_aru_trials_h2d_missing_bin_raises(exp_maptree, psf_radii, metadata, tree):
    incomplete = collections.OrderedDict([("0", exp_maptree["0"])])
    if tree == "original":
        args, kwargs = incomplete, {}
    else:
        args, kwargs = exp_maptree, {"source_injected_exp_maptree": incomplete}

    with pytest.raises(KeyError, match="missing bins"):
        _run(args, psf_radii, metadata, **kwargs)


def test_run_aru_trials_h2d_empty_analysis_mask_raises(exp_maptree, psf_radii, metadata):
    no_fov = dataclasses.replace(metadata, mask=np.zeros_like(metadata.mask))
    with pytest.raises(ValueError, match="Analysis mask is empty"):
        _run(exp_maptree, psf_radii, no_fov)


def test_run_aru_trials_h2d_background_only_table(exp_maptree, psf_radii, metadata):
    table = _run(exp_maptree, psf_radii, metadata, n_trials=3)

    n_bands = len(th2d.get_dec_band_edges(-20.0, 80.0)) - 1
    expected = ["trial_id", "max_sigma", "max_sigma_dec"]
    for name in th2d.TRIAL_MAP_NAMES:
        expected += [f"max_{name.lower()}", f"max_{name.lower()}_dec"]
    assert table.colnames == expected
    np.testing.assert_array_equal(table["trial_id"], [0, 1, 2])
    assert table["max_sigma_dec"].shape == (3, n_bands)
    assert np.all(np.isfinite(table["max_sigma"]))
    # The all-sky max is at least every per-band max.
    assert np.all(table["max_sigma"] >= np.nanmax(table["max_sigma_dec"], axis=1))

    meta = table.meta
    assert meta["MODE"] == "bkg_only"
    assert meta["NTRIALS"] == 3
    assert meta["NDOF"] == 2  # len(low_fhit_bins) + 1
    assert (meta["NBINSRA"], meta["NBINSDEC"]) == (metadata.nbins_ra, metadata.nbins_dec)
    np.testing.assert_allclose(
        th2d.read_dec_band_edges(table), np.arange(-15.0, 76.0, 5.0)
    )


def test_split_ts_and_sig_from_h2d_parts_sum_to_ts(fov_mask):
    rng = np.random.default_rng(2)
    exp = {bid: np.full((N_RA, N_DEC), 5.0) for bid in ("0", "1", "2")}
    obs = {bid: rng.poisson(5.0, (N_RA, N_DEC)).astype(float) for bid in exp}

    maps = th2d.split_ts_and_sig_from_h2d(exp, obs, ["0"], ["1", "2"], fov_mask)
    ts_map, sig_map = th2d.ts_and_sig_from_h2d(exp, obs, ["0"], ["1", "2"], fov_mask)

    assert set(maps) == set(th2d.TRIAL_MAP_NAMES)
    np.testing.assert_allclose(
        np.ma.getdata(maps["TS_EXCESS"] + maps["TS_DEFICIT"])[fov_mask],
        np.ma.getdata(ts_map)[fov_mask],
    )
    np.testing.assert_allclose(
        np.ma.getdata(maps["SIG"])[fov_mask], np.ma.getdata(sig_map)[fov_mask]
    )
    assert np.all(np.ma.compressed(maps["SIG_EXCESS"]) >= 0.0)


def test_run_aru_trials_h2d_search_map_selects_max_sigma(
    exp_maptree, psf_radii, metadata
):
    default = _run(exp_maptree, psf_radii, metadata, n_trials=2)
    excess = _run(exp_maptree, psf_radii, metadata, n_trials=2, search_map="SIG_EXCESS")

    np.testing.assert_array_equal(default["max_sigma"], default["max_sig"])
    np.testing.assert_array_equal(excess["max_sigma"], excess["max_sig_excess"])
    # same seed: same Poisson samples, so the stored maxima agree
    np.testing.assert_array_equal(default["max_ts_excess"], excess["max_ts_excess"])
    assert excess.meta["SRCHMAP"] == "SIG_EXCESS"


def test_run_aru_trials_h2d_unknown_search_map_raises(exp_maptree, psf_radii, metadata):
    with pytest.raises(ValueError, match="search_map"):
        _run(exp_maptree, psf_radii, metadata, search_map="TS")


def test_run_aru_trials_h2d_reproducible_with_seed(exp_maptree, psf_radii, metadata):
    a = _run(exp_maptree, psf_radii, metadata, seed=7)
    b = _run(exp_maptree, psf_radii, metadata, seed=7)
    np.testing.assert_array_equal(a["max_sigma"], b["max_sigma"])
    np.testing.assert_array_equal(a["max_sigma_dec"], b["max_sigma_dec"])


def test_run_aru_trials_h2d_explicit_ndof_is_stored(exp_maptree, psf_radii, metadata):
    table = _run(exp_maptree, psf_radii, metadata, n_trials=1, ndof_eff=5)
    assert table.meta["NDOF"] == 5


def test_run_aru_trials_h2d_injection_mode_finds_injected_excess(
    exp_maptree, injected_maptree, psf_radii, metadata
):
    bkg = _run(exp_maptree, psf_radii, metadata)
    inj = _run(
        exp_maptree, psf_radii, metadata, source_injected_exp_maptree=injected_maptree
    )

    assert inj.meta["MODE"] == "steady_flare"
    assert np.all(np.isfinite(inj["max_sigma"]))
    assert np.all(inj["max_sigma"] > 10.0)
    assert np.all(inj["max_sigma"] > bkg["max_sigma"])

    # The excess (Dec ~ 33 deg) dominates its own declination band.
    edges = th2d.read_dec_band_edges(inj)
    band = int(np.searchsorted(edges, 33.0, side="right") - 1)
    np.testing.assert_allclose(inj["max_sigma_dec"][:, band], inj["max_sigma"])


def test_run_aru_trials_h2d_with_source_finder(
    exp_maptree, injected_maptree, psf_radii, metadata
):
    table = _run(
        exp_maptree,
        psf_radii,
        metadata,
        source_injected_exp_maptree=injected_maptree,
        src_pix_radii=[2, 1, 2],  # duplicates removed, sorted
    )

    n_bands = table.meta["NDECBND"]
    n_thr = len(th2d.FINDER_COUNT_THRESHOLDS)
    np.testing.assert_array_equal(th2d.read_source_radii(table), [1, 2])
    np.testing.assert_array_equal(
        th2d.read_finder_thresholds(table), th2d.FINDER_COUNT_THRESHOLDS
    )
    assert table.meta["SRCTHR"] == th2d.SEARCH_THRESHOLD_SIGMA
    assert table["n_det"].shape == (2, 2)
    assert table["n_det_dec"].shape == (2, 2, n_bands)
    assert table["det_max_sigma"].shape == (2, 2)
    assert table["det_max_sigma_dec"].shape == (2, 2, n_bands)
    assert table["n_det_thr"].shape == (2, 2, n_thr)
    assert table["n_det_thr_dec"].shape == (2, 2, n_thr, n_bands)

    # The injected excess is always found, and is the brightest segment.
    assert np.all(table["n_det"] >= 1)
    np.testing.assert_allclose(table["det_max_sigma"][:, 0], table["max_sigma"])


def test_run_aru_trials_h2d_without_source_finder_has_no_finder_columns(
    exp_maptree, psf_radii, metadata
):
    table = _run(exp_maptree, psf_radii, metadata, n_trials=1, src_pix_radii=[])
    assert "n_det" not in table.colnames
    assert "NSRCRAD" not in table.meta


def test_run_aru_trials_h2d_writes_trial_maps(tmp_path, exp_maptree, psf_radii, metadata):
    _run(exp_maptree, psf_radii, metadata, outdir_trial_maps=tmp_path)

    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == [
        "sigmap_h2d_trial_0_bkg_only.fits.gz",
        "sigmap_h2d_trial_1_bkg_only.fits.gz",
        "tsmap_h2d_trial_0_bkg_only.fits.gz",
        "tsmap_h2d_trial_1_bkg_only.fits.gz",
    ]


def test_run_aru_trials_h2d_searches_several_maps(
    exp_maptree, injected_maptree, psf_radii, metadata
):
    names = ["SIG_EXCESS", "SIG_DEFICIT", "SIG"]
    kwargs = dict(source_injected_exp_maptree=injected_maptree, src_pix_radii=[0, 1])
    table = _run(exp_maptree, psf_radii, metadata, search_map=names, **kwargs)

    assert th2d.read_search_maps(table) == names
    assert table.meta["SRCHMAP"] == "SIG_EXCESS"
    np.testing.assert_array_equal(table["max_sigma"], table["max_sig_excess"])
    # Each map gives the same results as a run that searches it alone.
    for name in names:
        alone = _run(exp_maptree, psf_radii, metadata, search_map=name, **kwargs)
        for base in (
            "n_det",
            "n_det_dec",
            "det_max_sigma",
            "det_max_sigma_dec",
            "n_det_thr",
            "n_det_thr_dec",
        ):
            column = th2d.finder_column(base, name, names)
            np.testing.assert_array_equal(table[column], alone[base])


def test_finder_column_names():
    names = ["SIG", "SIG_DEFICIT"]
    assert th2d.finder_column("n_det", "SIG", names) == "n_det"
    assert th2d.finder_column("n_det", "SIG_DEFICIT", names) == "n_det_sig_deficit"
    with pytest.raises(ValueError, match="not searched"):
        th2d.finder_column("n_det", "SIG_EXCESS", names)
