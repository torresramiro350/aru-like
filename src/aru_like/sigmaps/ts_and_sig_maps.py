from pathlib import Path

import healpy as hp
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import chi2, norm

from aru_like.processing.skymap_processing import get_exp_counts_map

from ..color_palette import gamma_color_map
from ..logging import get_logger
from ..typing import ndarrf64

logger = get_logger(__name__)


def get_loglike_map(
    expected_obs_map: ndarrf64, short_term_map: ndarrf64
) -> tuple[ndarrf64, ...]:
    """Compute the per-pixel Poisson log-likelihood under the null and alternative
    hypotheses.

    * **Null hypothesis**: the short-term counts are drawn from a Poisson distribution
      whose mean equals the expected counts (constant, steady emission).
    * **Alternative hypothesis**: the most favourable Poisson mean equals the observed
      counts themselves (i.e. the maximum-likelihood estimator), which absorbs any
      potential flaring excess.

    Pixels that are masked (``hp.UNSEEN``) in either input map are set to ``hp.UNSEEN``
    in both output arrays.

    :param expected_obs_map: expected counts per pixel from the background model
    :param short_term_map: observed counts per pixel in the short-term sky map
    :return: ``(null_loglike, alt_loglike)`` — per-pixel log-likelihood arrays under
        the null and alternative hypotheses, respectively
    """

    mask = (expected_obs_map == hp.UNSEEN) | (short_term_map == hp.UNSEEN)

    null_hypothesis = np.full_like(short_term_map, fill_value=hp.UNSEEN)
    alternative_hypothesis = np.full_like(null_hypothesis, fill_value=hp.UNSEEN)

    k = short_term_map[~mask]
    mu = expected_obs_map[~mask]
    log_fact_k = gammaln(k + 1.0)

    # xlogy(k, mu) returns 0 when k == 0, even if mu == 0, matching the
    # k*log(mu) -> 0 limit and avoiding the 0 * -inf = nan case pmf-then-log hits.
    null_hypothesis[~mask] = xlogy(k, mu) - mu - log_fact_k
    alternative_hypothesis[~mask] = xlogy(k, k) - k - log_fact_k

    return null_hypothesis, alternative_hypothesis


def compute_null_alt_maps(
    obs_and_exp_bin_maps: dict[str, tuple[ndarrf64, ndarrf64]],
    low_fhit_bins: list[str],
    high_fhit_bins: list[str],
) -> tuple[ndarrf64, ndarrf64]:
    """Sum per-bin log-likelihoods into total null/alternative maps.

    Shared reduction behind both :func:`get_ts_map` and
    ``ts_and_sig_from_data``: low-fhit bins are summed individually; high-fhit
    bins are summed into one combined ``(exp, obs)`` pair before its
    log-likelihood is added in. Callers differ only in how the per-bin
    ``(exp, obs)`` pairs are produced.

    :param obs_and_exp_bin_maps: per-bin ``(expected_counts_map, observed_map)``
        pairs, keyed by bin id. Must contain an entry for every id in
        *low_fhit_bins* and *high_fhit_bins*.
    :param low_fhit_bins: bin ids processed individually.
    :param high_fhit_bins: bin ids combined into a single ``(exp, obs)`` pair
        before their log-likelihood is computed.
    :return: ``(null_loglike_tot, alt_loglike_tot)`` summed log-likelihood
        maps, in-FOV pixels only (out-of-FOV pixels are left at ``0.0``; the
        caller applies its own ``hp.UNSEEN`` mask).
    """
    valid = obs_and_exp_bin_maps[low_fhit_bins[0]][1] != hp.UNSEEN
    null_tot = np.zeros_like(obs_and_exp_bin_maps[low_fhit_bins[0]][1], dtype=float)
    alt_tot = np.zeros_like(null_tot)
    for bin_id in low_fhit_bins:
        exp_map, obs_map = obs_and_exp_bin_maps[bin_id]
        null, alt = get_loglike_map(exp_map, obs_map)
        null_tot[valid] += null[valid]
        alt_tot[valid] += alt[valid]

    combined_exp = np.zeros_like(null_tot)
    combined_obs = np.zeros_like(null_tot)
    for bin_id in high_fhit_bins:
        exp_map, obs_map = obs_and_exp_bin_maps[bin_id]
        combined_obs[valid] += obs_map[valid]
        combined_exp[valid] += exp_map[valid]
    high_null, high_alt = get_loglike_map(combined_exp, combined_obs)

    null_tot[valid] += high_null[valid]
    alt_tot[valid] += high_alt[valid]

    return null_tot, alt_tot


def get_ts_map(
    short_term_maptree: dict[str, dict[str, ndarrf64]],
    long_term_maptree: dict[str, dict[str, ndarrf64]],
    low_bins: list[str],
    high_bins: list[str],
    disable_progress: bool = False,
) -> ndarrf64:
    """Compute the per-pixel test statistic (TS) map as a log-likelihood ratio over all
    analysis bins.

    The TS is defined as:

    .. math::

        \\mathrm{TS} = 2\\,(\\ln\\mathcal{L}_\\mathrm{alt} - \\ln\\mathcal{L}_\\mathrm{null})

    where the log-likelihoods are summed over every analysis bin.  A positive TS indicates
    that the data favour the alternative (flaring) hypothesis over the null (steady
    emission) hypothesis.  Out-of-FOV pixels (``hp.UNSEEN``) are preserved.

    Per-bin expected-counts maps are derived from *short_term_maptree* and
    *long_term_maptree* via :func:`~aru_like.processing.get_exp_counts_map`,
    then reduced to the TS map by :func:`compute_null_alt_maps`: low-fhit
    bins are each processed individually, high-fhit bins (low statistics) are
    summed into a single combined map before their log-likelihood is
    computed, then added to the running total alongside the low-fhit bins.

    :param short_term_maptree: per-bin short-term ``{"data": .., "bkg": ..}`` maps keyed by
        bin id
    :param long_term_maptree: per-bin long-term ``{"data": .., "bkg": ..}`` maps keyed by
        bin id
    :param low_bins: ordered list of low-fhit bin ids, processed individually
    :param high_bins: ordered list of high-fhit bin ids, combined into one map before use
    :param disable_progress: disable the tqdm progress bars
    :return: TS map with ``hp.UNSEEN`` for out-of-FOV pixels
    """
    from tqdm import tqdm

    valid = short_term_maptree[low_bins[0]]["data"] != hp.UNSEEN

    obs_exp_maptree = {}
    for bin_id in tqdm(
        low_bins,
        total=len(low_bins),
        desc="Estimating log-likelihood maps (low bins)",
        disable=disable_progress,
    ):
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        obs_exp_maptree[bin_id] = (exp_counts_map, short_term_maptree[bin_id]["data"])

    for bin_id in tqdm(
        high_bins,
        total=len(high_bins),
        desc="Computing log-likelihood maps (high)",
        disable=disable_progress,
    ):
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Since each skymap has been shown to be completely
        # independent, it is possible to combine them with a simple summation.
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],
            ltbkg=long_term_maptree[bin_id]["bkg"],
            stbkg=short_term_maptree[bin_id]["bkg"],
        )
        obs_exp_maptree[bin_id] = (exp_counts_map, short_term_maptree[bin_id]["data"])

    null_hyp_map_tot, alt_hyp_map_tot = compute_null_alt_maps(
        obs_exp_maptree, low_bins, high_bins
    )
    llratio = np.zeros_like(null_hyp_map_tot)
    llratio[valid] = -2 * (null_hyp_map_tot[valid] - alt_hyp_map_tot[valid])
    llratio[~valid] = hp.UNSEEN

    return llratio


def get_ts_map_fava(null_hyp_map: ndarrf64, alt_hyp_map: ndarrf64) -> ndarrf64:
    """Compute the per-pixel test statistic (TS) map for energy-binned gamma-ray maps.

    Unlike :func:`get_ts_map`, which sums log-likelihoods across fhit analysis bins,
    this function operates on maps built from gamma-ray events selected within a single
    energy range.  There is no fhit-bin dimension: the input maps already represent the
    full log-likelihood contribution for that energy selection, so no further summation
    is needed.

    The TS is defined as:

    .. math::

        \\mathrm{TS} = 2\\,(\\ln\\mathcal{L}_\\mathrm{alt} - \\ln\\mathcal{L}_\\mathrm{null})

    Out-of-FOV pixels (``hp.UNSEEN``) in ``null_hyp_map`` are preserved.

    :param null_hyp_map: null-hypothesis log-likelihood map for the energy-selected events
    :param alt_hyp_map: alternative-hypothesis log-likelihood map for the energy-selected events
    :return: TS map with ``hp.UNSEEN`` for out-of-FOV pixels
    """
    valid = null_hyp_map != hp.UNSEEN
    llratio = -2 * (null_hyp_map - alt_hyp_map)
    llratio[~valid] = hp.UNSEEN
    return llratio


def get_significance_map(
    llratio: ndarrf64,
    ndof_eff: int = 22,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> ndarrf64:
    """Convert a TS map to a significance map in Gaussian standard deviations.

    The conversion is split into three TS regimes to avoid numerical infinities that
    arise when mapping extreme chi-squared quantiles through the normal inverse CDF:

    * **Low** (TS ≤ ``low_ts_threshold``): exact conversion via
      ``norm.isf(chi2.sf(TS, ndof_eff))``.
    * **Mid** (``low_ts_threshold`` < TS ≤ ``high_threshold``): re-maps through a
      1-DOF chi-squared to avoid overflow while preserving the p-value ordering.
    * **High** (TS > ``high_threshold``): linear approximation
      ``0.968 * sqrt(TS)``, valid in the tail where the chi-squared becomes
      approximately Gaussian.

    Out-of-FOV pixels (``hp.UNSEEN``) in ``llratio`` are preserved.

    :param llratio: TS map (log-likelihood ratio) for the full sky
    :param ndof_eff: effective degrees of freedom of the chi-squared distribution.
        Ideally equals the number of analysis bins, but bins with very low statistics
        contribute less than a full degree of freedom.
    :param low_ts_threshold: upper bound of the low-TS regime
    :param high_threshold: lower bound of the high-TS regime (linear approximation)
    :return: significance map in Gaussian sigmas, with ``hp.UNSEEN`` for masked pixels
    """
    significance: ndarrf64 = np.full_like(llratio, fill_value=hp.UNSEEN)

    # NOTE:  some pixels tend to yield infinite significance and therefore require a
    # special care. We break the computation of the significance into three realms
    valid = ~(llratio == hp.UNSEEN)
    low_ts_regime = valid & (llratio <= low_ts_threshold)
    mid_ts_regime = valid & (llratio > low_ts_threshold) & (llratio <= high_threshold)
    high_ts_regime = valid & (llratio > high_threshold)

    # let's get an array to fill the values

    # the low regime is more straightforward as the previous approach,
    # we just take the original approach
    # significance[low_ts_regime] = norm.ppf(
    #     chi2.cdf(llratio[low_ts_regime], ndof_eff), loc=0, scale=1
    # )
    significance[low_ts_regime] = norm.isf(chi2.sf(llratio[low_ts_regime], ndof_eff))

    # dealing with the mid-range ts values
    significance[mid_ts_regime] = np.sqrt(
        chi2.isf(chi2.sf(llratio[mid_ts_regime], ndof_eff), 1)
    )

    # for very high ts values, we simply take the sqrt of the llratio
    significance[high_ts_regime] = 0.968 * np.sqrt(llratio[high_ts_regime])

    return significance


def save_skymap(
    path_to_file: Path,
    ts_map: ndarrf64,
    start_mjd: float,
    stop_mjd: float,
    transits: float,
    energy_min: float | None = None,
    energy_max: float | None = None,
    overwrite: bool = True,
    skymap_type: str = "TS",
) -> None:
    """Write a processed skymap to a FITS file using HEALPix RING ordering.

    The map is saved via ``healpy`` and the primary HDU header is extended with
    observation metadata (``STARTMJD``, ``STOPMJD``, ``transits``, ``NSIDE``,
    ``ORDERING``, ``COORDSYS``, ``DATE``).

    :param path_to_file: destination path for the output FITS file
    :param ts_map: skymap array to store; may contain TS or significance values
    :param start_mjd: start of the observation window [MJD]
    :param stop_mjd: end of the observation window [MJD]
    :param transits: number of source transits within the observation window
    :param overwrite: overwrite an existing file at ``path_to_file`` if ``True``
    :param skymap_type: label for the stored column — ``"TS"`` writes a TS map,
        any other value writes a significance map (column unit: ``sigmas``)
    """
    from datetime import datetime

    from astropy.io import fits

    hp.fitsfunc.write_map(
        path_to_file,
        [ts_map],
        column_names=["TS" if skymap_type == "TS" else "Significance"],
        column_units=["--" if skymap_type == "TS" else "sigmas"],
        partial=False,
        overwrite=overwrite,
        fits_IDL=True,
        nest=False,
        coord="C",
        dtype=np.float32,
    )

    with fits.open(path_to_file, mode="update") as hdul:
        primary_hdu = hdul[0]
        header = primary_hdu.header

        header["SIMPLE"] = (True, "FITS (Flexible Image Transport System)")
        header["BITPIX"] = (-32, "32-bit floating point")
        header["NAXIS"] = (1, "Number of axes")
        header["NAXIS1"] = (ts_map.shape[0], "Number of axes")
        header["STARTMJD"] = (start_mjd, "Starting observation time [MJD]")
        header["STOPMJD"] = (stop_mjd, "Stopping observation time [MJD]")
        header["TRANSITS"] = (transits, "Number of transits")
        header["NSIDE"] = (hp.npix2nside(ts_map.size), "Healpix nside")
        header["ORDERING"] = ("RING", "Healpix ordering scheme (RING or NEST)")
        header["COORDSYS"] = (
            "C",
            "Coordinate system (C for equatorial, G for galactic)",
        )
        if energy_min is not None and energy_max is not None:
            header["ENERGY_MIN"] = energy_min
            header["ENERGY_MAX"] = energy_max
        header["DATE"] = (datetime.now().strftime("%Y-%m-%d"), "File creation date")

    logger.info(f"Saved {path_to_file}")


def display_ts_dist(
    ts_map: ndarrf64, outdir: Path, outname: str, dof: int = 1, fit_chi2: bool = False
) -> None:
    """Plot the TS distribution for all in-FOV pixels and save to a PNG file.

    Overlays the expected chi-squared PDF with ``dof`` degrees of freedom and,
    optionally, a fitted chi-squared whose effective DOF are estimated from the data.
    The figure is saved to ``outdir/tsmap_{outname}.png``.

    :param ts_map: TS skymap; ``hp.UNSEEN`` and non-finite pixels are excluded
    :param outdir: directory where the figure will be saved
    :param outname: filename stem used to construct the output path
    :param dof: nominal degrees of freedom for the expected chi-squared overlay;
        ideally equals the number of analysis bins, but low-statistics bins
        contribute less than a full degree of freedom
    :param fit_chi2: if ``True``, fit an effective DOF to the data and add the
        fitted chi-squared curve to the plot
    """
    logger.info(f"Degrees of freedom {dof}")

    finite_ts = ts_map[(ts_map != hp.UNSEEN) & np.isfinite(ts_map)]
    ts_max = finite_ts.max()

    vals, vbins = np.histogram(finite_ts, bins="auto", density=True, range=(0, ts_max))
    ts_curve = np.linspace(0.0, ts_max, 500)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.stairs(
        vals,
        vbins,
        fill=True,
        color="#56B4E9",
        alpha=0.6,
        linewidth=0,
        label="TS distribution",
    )
    ax.stairs(vals, vbins, fill=False, color="#0072B2", linewidth=1.2)

    ax.plot(
        ts_curve,
        chi2.pdf(ts_curve, df=dof),
        color="#D55E00",
        linewidth=2.0,
        linestyle="--",
        label=r"$\chi^2_{\nu=" + f"{dof}" + r"}$ (expected)",
    )

    if fit_chi2:
        logger.info("Fitting the degrees of freedom")

        dof_eff, loc, scale = chi2.fit(finite_ts, floc=0, fscale=1)
        logger.info(
            f"Chi square with DOF: {dof_eff:.3f} with loc: {loc:.3f} and scale: {scale:.3f}"
        )
        ax.plot(
            ts_curve,
            chi2.pdf(ts_curve, df=dof_eff, loc=loc, scale=scale),
            color="#009E73",
            linewidth=2.0,
            linestyle="-",
            label=r"$\chi^2_{\nu_\mathrm{eff}=" + f"{dof_eff:.1f}" + r"}$ (fitted)",
        )

    ax.set_xlabel("TS", fontsize=14)
    ax.set_ylabel("Probability density", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=12, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / f"tsmap_{outname}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_ts_map(
    ts_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    rot: float | list[float] | None = None,
    coord: str | list[str] = ["C", "G"],
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render the TS skymap in Mollweide projection and save to a PNG file.

    ``hp.UNSEEN`` pixels are masked before plotting.  The figure is saved to
    ``outdir/{outname}_2d.png``.

    :param ts_map: full-sky TS map; out-of-FOV pixels must be set to ``hp.UNSEEN``
    :param outname: filename stem used to construct the output path
    :param outdir: directory where the figure will be saved
    :param start_time: approximate start of the observation window [MJD], shown in title
    :param stop_time: approximate end of the observation window [MJD], shown in title
    :param rot: rotation applied to the map before projection; passed directly to
        ``healpy.mollview`` (longitude, latitude, psi in degrees)
    :param coord: coordinate system chain for the map, e.g. ``["C", "G"]`` transforms
        from equatorial to galactic before plotting
    :param vmin: lower bound of the colorbar; defaults to the data minimum
    :param vmax: upper bound of the colorbar; defaults to the data maximum
    """
    ts_map_masked = hp.ma(ts_map)
    ts_map_masked.mask = ts_map == hp.UNSEEN

    fig = plt.figure(figsize=(14, 7))
    hp.mollview(
        ts_map_masked,
        fig=fig,
        rot=rot,
        coord=coord,
        unit="TS",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="magma",
        min=vmin,
        max=vmax,
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_dist(sig_map: ndarrf64, outdir: Path, outname: str) -> None:
    """Plot the significance distribution for all in-FOV pixels and save to a PNG file.

    Overlays the standard normal PDF ``N(0,1)`` as the expected background-only
    distribution, and annotates the histogram with the fitted mean and standard deviation
    from a Gaussian fit to the data.  The figure is saved to
    ``outdir/sigmap_{outname}.png`` with a log-scaled y-axis.

    :param sig_map: significance skymap in Gaussian sigmas; ``hp.UNSEEN`` and
        non-finite pixels are excluded
    :param outdir: directory where the figure will be saved
    :param outname: filename stem used to construct the output path
    """
    finite_sig = sig_map[(sig_map != hp.UNSEEN) & np.isfinite(sig_map)]
    sig_min, sig_max = finite_sig.min(), finite_sig.max()

    vals, vbins = np.histogram(
        finite_sig, bins="auto", density=True, range=(sig_min, sig_max)
    )
    mu, sigma = norm.fit(finite_sig)
    sig_curve = np.linspace(sig_min, sig_max, 500)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.stairs(
        vals,
        vbins,
        fill=True,
        color="#56B4E9",
        alpha=0.5,
        linewidth=0,
        label=r"$\mathcal{N}(\mu)$=" + f"{mu:.2f} " + r"$\sigma$=" + f"{sigma:.2f}",
    )
    ax.stairs(vals, vbins, fill=False, color="#0072B2", linewidth=1.2)

    ax.plot(
        sig_curve,
        norm.pdf(sig_curve),
        color="#D55E00",
        linewidth=2.0,
        linestyle="--",
        label=r"$\mathcal{N}(0,\,1)$ (expected)",
    )

    ax.set_xlabel(r"Significance $(\sigma)$", fontsize=14)
    ax.set_ylabel("Probability density", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")
    ax.legend(fontsize=12, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / f"sigmap_{outname}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_map(
    sig_map: ndarrf64,
    outname: str,
    outdir: Path,
    start_time: float,
    stop_time: float,
    rot: float | list[float] | None = None,
    coord: str | list[str] = ["C", "G"],
    vmin: float = 0,
    vmax: float = 5.0,
) -> None:
    """Render the significance skymap in Mollweide projection and save to a PNG file.

    ``hp.UNSEEN`` pixels are masked before plotting.  The figure is saved to
    ``outdir/{outname}_2d.png``.

    :param sig_map: full-sky significance map in Gaussian sigmas; out-of-FOV pixels
        must be set to ``hp.UNSEEN``
    :param outname: filename stem used to construct the output path
    :param outdir: directory where the figure will be saved
    :param start_time: approximate start of the observation window [MJD], shown in title
    :param stop_time: approximate end of the observation window [MJD], shown in title
    :param rot: rotation applied to the map before projection; passed directly to
        ``healpy.mollview`` (longitude, latitude, psi in degrees)
    :param coord: coordinate system chain for the map, e.g. ``["C", "G"]`` transforms
        from equatorial to galactic before plotting
    :param vmin: lower bound of the colorbar [sigma] (default: 0)
    :param vmax: upper bound of the colorbar [sigma] (default: 5)
    """
    sig_map_masked = hp.ma(sig_map)
    sig_map_masked.mask = sig_map == hp.UNSEEN
    fig = plt.figure(figsize=(14, 7))

    hp.mollview(
        sig_map_masked,
        fig=fig,
        rot=rot,
        coord=coord,
        unit=r"$\sigma$",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="RdBu_r",
        min=vmin,
        max=vmax,
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def display_sig_source(
    sig_map_file: Path,
    outdir: Path,
    ra: float = 83.63,
    dec: float = 22.02,
    source_name: str = "Crab",
    **catalog_args: list[str] | list[float],
) -> None:
    """Render a 10°×10° Cartesian cutout of the significance map centred on a source.

    Reads the significance map and the ``STARTMJD`` metadata from ``sig_map_file``,
    reprojects the region using ``healpy.cartview`` (NSIDE 1024, equatorial coordinates),
    and renders the result with a custom gamma colour map.  The figure is saved to
    ``outdir/{sig_map_file.stem}_{source_name}_cart.png``.

    Optional catalog sources within the cutout are overlaid as markers with labels.
    Their significance is logged at INFO level.

    :param sig_map_file: path to the FITS file containing the all-sky significance map
    :param outdir: directory where the figure will be saved
    :param ra: right ascension of the target source, J2000 [degrees]
    :param dec: declination of the target source, J2000 [degrees]
    :param source_name: display name of the target source (used in the figure title and
        output filename)
    :param catalog_args: optional keyword arguments for overlaying additional sources.
        Expected keys: ``sources`` (list of source name strings), ``source_ras`` (list
        of RA values in degrees), ``source_decs`` (list of Dec values in degrees).
        Sources outside the cutout window are silently skipped.
    """
    from astropy.io import fits

    with fits.open(sig_map_file) as hdul:
        header = hdul[0].header  # pyright: ignore
        start_mjd: float = header["STARTMJD"]

    # NOTE: the healpy convention requires the range of longitudes to be between
    # [-180., 180.]. That is, for any right ascencion value above 180, subtract 360
    # to ensure the same convention.
    lon = (ra - 360.0) if ra > 180.0 else ra
    sigmap = hp.read_map(sig_map_file, field=0)

    lonra: list[float] = [lon - 5.0, lon + 5.0]
    latra: list[float] = [dec - 5.0, dec + 5.0]

    pix_at_source = hp.ang2pix(1024, lon, dec, lonlat=True)

    sigmap_arr = hp.cartview(
        sigmap,
        coord="C",
        unit="sigma",
        xsize=180,
        ysize=180,
        lonra=lonra,
        latra=latra,
        nest=False,
        return_projected_map=True,
    )

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)

    roi_sig = ax.imshow(
        sigmap_arr,
        cmap=gamma_color_map(),
        extent=(lonra[1], lonra[0], latra[0], latra[1]),
        vmin=0.0,
        vmax=5.0,
        interpolation="bilinear",
        aspect="equal",
    )

    # NOTE: add source labels only if the catalog file is provided
    if catalog_args:
        ra_pos: list[float] = catalog_args["source_ras"]  # pyright: ignore
        dec_pos: list[float] = catalog_args["source_decs"]  # pyright: ignore
        src_names: list[str] = catalog_args["sources"]  # pyright: ignore

        for src_name, src_ra, src_dec in zip(src_names, ra_pos, dec_pos):
            lon = (src_ra - 360.0) if src_ra > 180.0 else src_ra

            # only plot the sources that are within the vicinity of the source
            if (lon < lonra[1] and lon > lonra[0]) and (
                src_dec > latra[0] and src_dec < latra[1]
            ):
                ax.scatter(
                    lon,
                    src_dec,
                    marker="P",
                    edgecolor="white",
                    facecolor="black",
                    s=120,
                )
                ax.text(
                    lon + 0.25,
                    src_dec + 0.25,
                    src_name,
                    color="white",
                    rotation=30,
                    fontdict={"size": 14, "weight": "bold"},
                    path_effects=[pe.withStroke(linewidth=3, foreground="black")],
                )

                # retrieve the significance at the current sky position
                pix_at_source = hp.ang2pix(1024, lon, dec, lonlat=True)
                logger.info(
                    f"Significance at source: {sigmap[pix_at_source]} for MJD: {start_mjd:.2f}"
                )

    # adjust some parameters for better readibility
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.set_xlabel(r"$\alpha$", fontsize=16)
    ax.set_ylabel(r"$\delta$", fontsize=16)
    ax.set_title(f"{source_name} [T: {start_mjd:.2f} MJD]", fontsize=18)

    # Control the appearance of the colorbar
    cbar = plt.colorbar(roi_sig, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(r"$\sigma$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    outmap_name = sig_map_file.stem.split(".fits")
    logger.info("Saving %s", outdir / f"{outmap_name[0]}_{source_name}_cart.png")
    fig.savefig(outdir / f"{outmap_name[0]}_{source_name}_cart.png", dpi=300)

    # close some figures to prevent high memory usage
    plt.close(fig)
