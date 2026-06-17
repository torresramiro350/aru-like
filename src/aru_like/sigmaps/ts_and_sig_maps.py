from pathlib import Path

import healpy as hp
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm, poisson

from ..color_palette import gamma_color_map
from ..logging import get_logger, setup_logging
from ..typing import ndarrf64

setup_logging()
logger = get_logger(__name__)


def get_loglike_map(
    expected_obs_map: ndarrf64, short_term_map: ndarrf64
) -> tuple[ndarrf64, ...]:
    """Compute the log likelihood map of the alternative and null hypothesis. The
    definition of the null and alternative hypothesis are as follows:
    * `null hypothesis` computes the likelihood of obtaining the short term
    map counts with respect to the expected observed counts (constant emission).
    * `alternative hypothesis` estimates the likelihood that the observed counts
    are from constant emission (as in the null hypothesis) plus any possible flaring
    activity.

    :param expected_obs_map: expected counts observation map
    :param short_term_map: short term sky amp
    :return: log likelihood map of the null and alternative hypothesis
    """

    mask = (expected_obs_map == hp.UNSEEN) | (short_term_map == hp.UNSEEN)

    null_hypothesis = np.full_like(short_term_map, fill_value=hp.UNSEEN)
    alternative_hypothesis = np.full_like(null_hypothesis, fill_value=hp.UNSEEN)

    null_hypothesis[~mask] = np.log(
        poisson.pmf(short_term_map[~mask], expected_obs_map[~mask])
    )
    alternative_hypothesis[~mask] = np.log(
        poisson.pmf(short_term_map[~mask], short_term_map[~mask])
    )

    return null_hypothesis, alternative_hypothesis


def get_ts_map(
    null_hyp_maps: dict[str, ndarrf64],
    alt_hyp_maps: dict[str, ndarrf64],
    analysis_bins: list[str],
) -> ndarrf64:
    """Compute the log-likelihood ratio test otherwise known as test statistic map (ts).
    We use the TS as a way to distinguish between two hypotheses and determine whether the
    observed counts come from constant emission or from constant emission plus any flaring
    activity.

    The total null log-likelihood is obtained by adding the contribution from the skymaps
    corresponding to each analysis bin. The same operations is done for the alternative
    log-likelihood. After having the total null log-likelihood and the total alternative
    log-likelihood, the ts map is computed by the expression 2 * (null_log-likelihood -
    alternative log-likelihood).

    :param null_hyp_maps: null hypothesis log-likelihood maps corresponding to each
    analysis bin
    :param alt_hyp_map: alternative hypothesis log-likelihood maps corresponding to each
    analysis bin
    :param analysis_bins: list of analysis bins, i.e., bin ids
    :return: ts map with the same shape as the original map showing any plaussible flaring
    activity.
    """
    from tqdm import tqdm

    bin_id = list(null_hyp_maps.keys())[0]
    valid = null_hyp_maps[bin_id] != hp.UNSEEN

    null_hyp_tot = np.zeros_like(null_hyp_maps[bin_id])
    alt_hyp_tot = np.zeros_like(null_hyp_maps[bin_id])

    for binid in tqdm(analysis_bins, total=len(analysis_bins), desc="Evaluating TS"):
        null_hyp_tot[valid] += null_hyp_maps[binid][valid]
        alt_hyp_tot[valid] += alt_hyp_maps[binid][valid]

    llratio: ndarrf64 = -2 * (null_hyp_tot - alt_hyp_tot)
    llratio[~valid] = hp.UNSEEN

    return llratio


def ts_map_fava(null_hyp_map: ndarrf64, alt_hyp_map: ndarrf64) -> ndarrf64:
    """
    Compute the log-likelihood ratio test otherwise known as test statistic map (ts).
    We use the TS as a way to distinguish between two hypotheses and determine whether the
    observed counts come from constant emission or from constant emission plus any flaring
    activity.

    The ts map is computed by the expression 2 * (null_log-likelihood - alternative log-likelihood).

    :param null_hyp_maps: null hypothesis log-likelihood map
    :param alt_hyp_map: alternative hypothesis log-likelihood map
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
    """Compute the significance map from the log-likelihood ratio map. Depending on the
    TS value, the significance is computed differently. This is the result of very large
    TS values which can yield an infinite value for the significance (which is unreal).

    :param llratio: log-likelihood ratio or ts map for the whole sky
    :param mask: boolean array specifying which pixels are within the field of view
    within the experiment
    :param ndof_eff: effective number of degrees of freedom. Ideally this should equal
    the number of analysis bins, but some bins have very low statistics that they are not
    able to contribute significantly to the TS.
    :param low_ts_threshold: threshold for the low TS regime
    :param high_threshold: threshold for the high TS regime
    :return: significance map for the fov of the experiment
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
    overwrite: bool = True,
    skymap_type: str = "TS",
) -> None:
    """Save an aru processed skymap to a file for easy retrieval later.

    :param path_to_file: Location of where to store the map.
    :param ts_map: Skymap to store [TS or significance]
    :param fov_filter: Sky filter to account the experiment's FOV.
    :param start_mjd: Starting observation time [MJD].
    :param stop_mjd: Stopping observation time [MJD].
    :param transits: Number of transits in the observation time.
    :param overwrite: If enabled overwrites an already existing file.
    :param skymap_type: Specify the map type (TS or significance), default TS.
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
        header["transits"] = (transits, "Number of transits")
        header["NSIDE"] = (hp.npix2nside(ts_map.size), "Healpix nside")
        header["ORDERING"] = ("RING", "Healpix ordering scheme (RING or NEST)")
        header["COORDSYS"] = (
            "C",
            "Coordinate system (C for equatorial, G for galactic)",
        )
        header["DATE"] = (datetime.now().strftime("%Y-%m-%d"), "File creation date")

    logger.info(f"Saved {path_to_file}")


def display_ts_dist(
    ts_map: ndarrf64, outdir: Path, outname: str, dof: int = 1, fit_chi2: bool = False
) -> None:
    """Plot the TS distribution for all sky and save the figure with a desired path

    :param ts_map: TS skymap for the sky within the fov of the experiment
    :param outdir: Location where to store the figure
    :param outname: Name of the figure to save in `outdir`
    :param dof: Number of degrees of freedom. In theory, this should be equivalent to
    the number of analysis bins used to compute the TS map. Note: this isn't always true,
    because when statistics become low, the skymap doesn't contribute a full degree of
    freedom.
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
    """Generate a skymap using the mollview projection for TS statistic

    :param ts_map: Input skymap with TS values. Out-of-FOV pixels must be set to hp.UNSEEN.
    :param outdir: Path where to store the figure
    :param start_time: Approximate first observation time for the map [MJD]
    :param stop_time: Approximate final observation time for the map [MJD]
    :param ra: Right ascencion of the center of the map [degree]
    :param dec: Declination of the center of the map [degree]
    :param vmin: Minimum value for the colorbar (default: data min)
    :param vmax: Maximum value for the colorbar (default: data max)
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
    """Plot the significance distribution for all sky and save the figure.

    :param sig_map: significance skymap within the fov of the experiment
    :param outdir: Location where to store the figure
    :param outname: Name of the figure to save in `outdir`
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
    """Generate a skymap using the mollview projection for significance

    :param sig_map: Input skymap with significance values. Out-of-FOV pixels must be set to hp.UNSEEN.
    :param outdir: Path where to store the figure
    :param start_time: Approximate first observation time for the map [MJD]
    :param stop_time: Approximate final observation time for the map [MJD]
    :param ra: Right ascencion of the center of the map [degree]
    :param dec: Declination of the center of the map [degree]
    :param vmin: Minimum value for the colorbar (default: -5 sigma)
    :param vmax: Maximum value for the colorbar (default: +5 sigma)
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
    """Generate significance map for a given region around a source of interest and
    save the figure.

    :param sig_map_file: all sky significance map
    :param outdir: location of where to store the figure
    :param fov_filter: filter to ignore pixels that are outside the fov of the experiment
    :param ra: RA coordinate of source (J2000)
    :param dec: Dec coordinate of source (J2000)
    :param source_name: Name of the source
    :param catalog_args: RA and Dec of the source labels for the given region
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
