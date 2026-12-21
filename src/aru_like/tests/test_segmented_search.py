"""Unit tests for ``aru_like.sigmaps.segmented_search``.

Covers:

* ``_make_patch_wcs_header``: header keys/values, negative CDELT1, units
* ``blind_search_on_array``: no-source path, single-source detection,
  ``src_pix_radius=0`` edge, reprojection failure, catalog-construction
  failure, aggregation failure
* ``blind_search``: file read + delegation to the array version

To keep the tests fast, the ``nside=8`` search grid (768 patches) is collapsed
to a single patch by monkeypatching ``hp.nside2npix``.  ``reproject`` determines
the input nside via ``hp.npix2nside``, so the real projection runs unchanged.
"""

from __future__ import annotations

import logging

import astropy.units as u
import healpy as hp
import numpy as np
import pytest

import aru_like.sigmaps.segmented_search as bsm

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

# nside used for the synthetic skymap.  128 is fine: ~0.46 deg pixels, and
# the projection of a 100x100 patch takes well under a second.
NSIDE_MAP = 128


@pytest.fixture
def single_patch_coords(monkeypatch):
    """Collapse the search grid to one patch and return its (ra, dec) in deg.

    Only ``nside=8`` is intercepted; all other nsides pass through to the real
    healpy function, so synthetic maps of any size can still be constructed.
    """
    # Compute the coords *before* patching, just to be safe.
    ra, dec = hp.pix2ang(8, 0, lonlat=True)

    _orig_nside2npix = hp.nside2npix

    def _fake_nside2npix(nside):
        if nside == 8:
            return 1
        return _orig_nside2npix(nside)

    monkeypatch.setattr(bsm.hp, "nside2npix", _fake_nside2npix)
    return float(ra), float(dec)


def _gaussian_peak_skymap(nside, ra0, dec0, amp=20.0, sigma_deg=1.0):
    """Deterministic skymap with a Gaussian bump at (ra0, dec0)."""
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    theta0 = np.deg2rad(90.0 - dec0)
    phi0 = np.deg2rad(ra0)
    cos_d = np.cos(theta) * np.cos(theta0) + np.sin(theta) * np.sin(theta0) * np.cos(
        phi - phi0
    )
    d_deg = np.rad2deg(np.arccos(np.clip(cos_d, -1.0, 1.0)))
    return amp * np.exp(-0.5 * (d_deg / sigma_deg) ** 2)


# --------------------------------------------------------------------------- #
# _make_patch_wcs_header
# --------------------------------------------------------------------------- #


def test_make_patch_wcs_header_writes_expected_keys():
    hdr = bsm._make_patch_wcs_header(
        ra=10.0, dec=-20.0, naxis1=100, naxis2=120, resolution=3 * u.arcmin
    )

    assert hdr["NAXIS"] == 2
    assert hdr["NAXIS1"] == 100
    assert hdr["NAXIS2"] == 120
    assert hdr["CTYPE1"] == "RA---CAR"
    assert hdr["CTYPE2"] == "DEC--CAR"
    assert hdr["CUNIT1"] == "deg"
    assert hdr["CUNIT2"] == "deg"
    assert hdr["COORDSYS"] == "icrs"
    assert hdr["CRVAL1"] == 10.0
    assert hdr["CRVAL2"] == -20.0
    assert hdr["CRPIX1"] == pytest.approx(50.5)
    assert hdr["CRPIX2"] == pytest.approx(60.5)

    # Resolution -> degrees; RA axis gets the sign flip.
    assert hdr["CDELT1"] == pytest.approx(-3.0 / 60.0)
    assert hdr["CDELT2"] == pytest.approx(3.0 / 60.0)


def test_make_patch_wcs_header_accepts_deg_resolution():
    """``resolution`` in any angle unit is normalised to degrees."""
    hdr = bsm._make_patch_wcs_header(
        ra=0.0, dec=0.0, naxis1=10, naxis2=10, resolution=0.5 * u.deg
    )
    assert hdr["CDELT1"] == pytest.approx(-0.5)
    assert hdr["CDELT2"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# blind_search_on_array — no detection
# --------------------------------------------------------------------------- #


def test_blind_search_on_array_returns_none_when_no_sources(single_patch_coords, caplog):
    """A zero-filled map never crosses the threshold -> returns ``None`` and
    logs the 'No sources detected' message."""
    skymap = np.zeros(hp.nside2npix(NSIDE_MAP))

    with caplog.at_level(logging.INFO, logger=bsm.logger.name):
        result = bsm.blind_search_on_array(
            skymap,
            src_pix_radius=3,
            threshold=5.0,
            test_radius=10 * u.deg,
            resolution=3 * u.arcmin,
        )

    assert result is None
    assert any("No sources detected" in rec.message for rec in caplog.records)


# --------------------------------------------------------------------------- #
# blind_search_on_array — detection
# --------------------------------------------------------------------------- #


def test_blind_search_on_array_detects_gaussian_peak(single_patch_coords):
    """A bright Gaussian at the patch centre produces a catalog with the
    aggregated column set required by downstream consumers."""
    ra0, dec0 = single_patch_coords
    skymap = _gaussian_peak_skymap(NSIDE_MAP, ra0, dec0, amp=20.0, sigma_deg=1.0)

    result = bsm.blind_search_on_array(
        skymap,
        src_pix_radius=3,
        threshold=5.0,
        test_radius=10 * u.deg,
        resolution=3 * u.arcmin,
    )

    assert result is not None
    assert len(result) >= 1
    # Columns produced by the aggregation step.
    for col in ("sky_centroid.ra", "sky_centroid.dec", "area", "fwhm"):
        assert col in result.colnames
    # The detected source should be within ~5 deg of the injected peak.
    assert abs(result["sky_centroid.dec"][0] - dec0) < 5.0


def test_blind_search_on_array_zero_pix_radius(single_patch_coords):
    """``src_pix_radius=0`` skips the min-area computation and uses 1 pixel."""
    ra0, dec0 = single_patch_coords
    skymap = _gaussian_peak_skymap(NSIDE_MAP, ra0, dec0, amp=20.0, sigma_deg=1.0)

    result = bsm.blind_search_on_array(
        skymap,
        src_pix_radius=0,
        threshold=5.0,
        test_radius=10 * u.deg,
        resolution=3 * u.arcmin,
    )

    assert result is not None
    assert len(result) >= 1


# --------------------------------------------------------------------------- #
# blind_search_on_array — error branches
# --------------------------------------------------------------------------- #


def test_blind_search_on_array_handles_reprojection_failure(
    single_patch_coords, monkeypatch, caplog
):
    """When ``reproject_from_healpix`` raises, the patch is skipped with a warning."""

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated reprojection failure")

    monkeypatch.setattr("reproject.reproject_from_healpix", _boom)

    skymap = _gaussian_peak_skymap(NSIDE_MAP, *single_patch_coords)

    with caplog.at_level(logging.WARNING, logger=bsm.logger.name):
        result = bsm.blind_search_on_array(
            skymap,
            src_pix_radius=3,
            threshold=5.0,
            test_radius=10 * u.deg,
            resolution=3 * u.arcmin,
        )

    assert result is None
    assert any("Reprojection failed" in rec.message for rec in caplog.records)


def test_blind_search_on_array_handles_catalog_construction_failure(
    single_patch_coords, monkeypatch, caplog
):
    """A raise from ``SourceCatalog`` is caught, logged, and skipped."""

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated catalog failure")

    monkeypatch.setattr(bsm, "SourceCatalog", _boom)

    ra0, dec0 = single_patch_coords
    skymap = _gaussian_peak_skymap(NSIDE_MAP, ra0, dec0)

    with caplog.at_level(logging.WARNING, logger=bsm.logger.name):
        result = bsm.blind_search_on_array(
            skymap,
            src_pix_radius=3,
            threshold=5.0,
            test_radius=10 * u.deg,
            resolution=3 * u.arcmin,
        )

    assert result is None
    assert any("Catalog construction failed" in rec.message for rec in caplog.records)


def test_blind_search_on_array_handles_aggregation_failure(
    single_patch_coords, monkeypatch, caplog
):
    """If the deduplication block raises, the outer handler logs an error and
    returns ``None``."""

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated vstack failure")

    monkeypatch.setattr(bsm, "vstack", _boom)

    ra0, dec0 = single_patch_coords
    skymap = _gaussian_peak_skymap(NSIDE_MAP, ra0, dec0)

    with caplog.at_level(logging.ERROR, logger=bsm.logger.name):
        result = bsm.blind_search_on_array(
            skymap,
            src_pix_radius=3,
            threshold=5.0,
            test_radius=10 * u.deg,
            resolution=3 * u.arcmin,
        )

    assert result is None
    assert any(
        "aggregation/deduplication failed" in rec.message for rec in caplog.records
    )


# --------------------------------------------------------------------------- #
# blind_search (file wrapper)
# --------------------------------------------------------------------------- #


def test_blind_search_reads_map_and_delegates(tmp_path, monkeypatch):
    """``blind_search`` reads a HEALPix FITS map and forwards kwargs unchanged."""
    # Write a tiny but valid map so ``hp.read_map`` succeeds.
    f = tmp_path / "sig.fits"
    hp.write_map(f, np.zeros(hp.nside2npix(16)), overwrite=True)

    captured = {}

    def _fake_on_array(skymap, *, src_pix_radius, threshold, test_radius, resolution):
        captured.update(
            skymap=skymap,
            src_pix_radius=src_pix_radius,
            threshold=threshold,
            test_radius=test_radius,
            resolution=resolution,
        )
        return "sentinel"

    monkeypatch.setattr(bsm, "blind_search_on_array", _fake_on_array)

    result = bsm.blind_search(
        f, src_pix_radius=5, threshold=3.0, test_radius=8 * u.deg, resolution=2 * u.arcmin
    )

    assert result == "sentinel"
    assert captured["skymap"].shape == (hp.nside2npix(16),)
    assert captured["src_pix_radius"] == 5
    assert captured["threshold"] == 3.0
    assert captured["test_radius"] == 8 * u.deg
    assert captured["resolution"] == 2 * u.arcmin


def test_blind_search_end_to_end(tmp_path, single_patch_coords):
    """Full-chain test: file -> array -> detection -> Table."""
    ra0, dec0 = single_patch_coords
    skymap = _gaussian_peak_skymap(NSIDE_MAP, ra0, dec0, amp=20.0, sigma_deg=1.0)
    f = tmp_path / "sig.fits"
    hp.write_map(f, skymap, overwrite=True, dtype=np.float32)

    result = bsm.blind_search(
        f,
        src_pix_radius=3,
        threshold=5.0,
        test_radius=10 * u.deg,
        resolution=3 * u.arcmin,
    )

    assert result is not None
    assert len(result) >= 1
    assert "sky_centroid.ra" in result.colnames


def test_blind_search_on_array_covers_gaps_between_tile_centres():
    """A source at a corner of an nside=8 tile (the point farthest from every
    tile centre) is found; with too-small patches it fell between them."""
    corner = hp.boundaries(8, 300, step=1).T[0]
    ra0, dec0 = hp.vec2ang(corner, lonlat=True)
    skymap = _gaussian_peak_skymap(
        64, float(ra0[0]), float(dec0[0]), amp=20.0, sigma_deg=1.0
    )

    result = bsm.blind_search_on_array(
        skymap,
        src_pix_radius=1,
        threshold=5.0,
        test_radius=10 * u.deg,
        resolution=30 * u.arcmin,
    )

    assert result is not None
    sep = hp.rotator.angdist(
        [result["sky_centroid.ra"][0], result["sky_centroid.dec"][0]],
        [float(ra0[0]), float(dec0[0])],
        lonlat=True,
    )
    assert np.rad2deg(sep) < 1.0


def test_blind_search_h2d_reads_requested_extname(tmp_path):
    from aru_like.sigmaps.ts_and_sig_maps import save_th2d

    n_ra, n_dec = 120, 60  # 0.1 deg pixels, RA 0-12, Dec -2-4
    primary = np.zeros((n_ra, n_dec))
    primary[20:26, 25:31] = 8.0  # centred at RA 2.3 deg
    extra = np.zeros((n_ra, n_dec))
    extra[80:86, 25:31] = 8.0  # centred at RA 8.3 deg
    path = tmp_path / "sigmap.fits.gz"
    save_th2d(
        path,
        primary,
        ra_min=0.0,
        ra_max=12.0,
        ra_step=0.1,
        dec_min=-2.0,
        dec_max=4.0,
        dec_step=0.1,
        start_mjd=0.0,
        stop_mjd=1.0,
        transits=1.0,
        extra_maps={"SIG_EXCESS": extra},
    )

    t_primary = bsm.blind_search(path, src_pix_radius=1, threshold=5.0, is_h2d=True)
    t_extra = bsm.blind_search(
        path, src_pix_radius=1, threshold=5.0, is_h2d=True, extname="SIG_EXCESS"
    )

    assert len(t_primary) == 1 and len(t_extra) == 1
    np.testing.assert_allclose(t_primary["sky_centroid.ra"], 2.3, atol=0.2)
    np.testing.assert_allclose(t_extra["sky_centroid.ra"], 8.3, atol=0.2)
