import collections
from pathlib import Path

import healpy as hp
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm, poisson

from ..color_palette import gamma_color_map
from ..logging import get_logger
from ..typing import MaskedSkyMap, SkyMapContainer, ndarrbool, ndarrf64

logger = get_logger(__name__)


def get_loglike_map(
    expected_obs_map: MaskedSkyMap, short_term_map: ndarrf64, fov_mask: ndarrbool
) -> tuple[MaskedSkyMap, ...]:
    """Compute the log likelihood map of the alternative and null hypothesis. The
    definition of the null and alternative hypothesis are as follows:
    * `null hypothesis` computes the likelihood of obtaining the short term
    map counts with respect to the expected observed counts (constant emission).
    * `alternative hypothesis` estimates the likelihood that the observed counts
    are from constant emission (as in the null hypothesis) plus any possible flaring
    activity.

    :param expected_obs_map: expected counts observation map
    :param short_term_map: short term sky amp
    :param fov_mask: boolean array specifying which pixels are valid, i.e., within the
    field of view of the experiment
    :return: log likelihood map of the null and alternative hypothesis
    """

    short_term_map_masked: MaskedSkyMap = hp.ma(short_term_map)
    short_term_map_masked.mask = fov_mask

    null_hypothesis = np.log(poisson.pmf(short_term_map_masked, expected_obs_map))  # pyright: ignore
    alternative_hypothesis = np.log(
        poisson.pmf(short_term_map_masked, short_term_map_masked)
    )  # pyright: ignore

    null_hypothesis: MaskedSkyMap = hp.ma(null_hypothesis)
    null_hypothesis.mask = fov_mask

    alternative_hypothesis: MaskedSkyMap = hp.ma(alternative_hypothesis)
    alternative_hypothesis.mask = fov_mask

    return null_hypothesis, alternative_hypothesis


def get_ts_map(
    null_hyp_maps: SkyMapContainer,
    alt_hyp_maps: SkyMapContainer,
    analysis_bins: list[str],
    fov_mask: ndarrbool,
) -> MaskedSkyMap:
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
    :param fov_mask: boolean array specifying which pixels are within the fov of the
    experiment
    :return: ts map with the same shape as the original map showing any plaussible flaring
    activity.
    """
    from tqdm import tqdm

    bin_id = list(null_hyp_maps.keys())[0]  # pyright: ignore[reportUnknownArgumentType]

    # todo: perform operations over all analysis bins
    null_hyp_tot = np.zeros_like(null_hyp_maps[bin_id].data, dtype=float)
    alt_hyp_tot = np.zeros_like(null_hyp_maps[bin_id].data, dtype=float)

    for binid in tqdm(analysis_bins, total=len(analysis_bins), desc="Evaluating TS"):
        null_hyp_tot += null_hyp_maps[binid]
        alt_hyp_tot += alt_hyp_maps[binid]

    alt_hyp_tot = hp.ma(alt_hyp_tot)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    null_hyp_tot = hp.ma(null_hyp_tot)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    alt_hyp_tot.mask = fov_mask
    null_hyp_tot.mask = fov_mask

    llratio: MaskedSkyMap = -2 * (null_hyp_tot - alt_hyp_tot)  # pyright: ignore[reportUnknownVariableType]
    llratio = hp.ma(llratio)  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]
    llratio.mask = fov_mask

    return llratio  # pyright: ignore[reportUnknownVariableType]


def get_significance_map(
    llratio: MaskedSkyMap,
    mask: ndarrbool,
    ndof_eff: int = 22,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> MaskedSkyMap:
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

    # NOTE:  some pixels tend to yield infinite significance and therefore require a
    # special care. We break the computation of the significance into three realms

    # low_ts_pixels = np.where(llratio.filled() <= low_ts_threshold)[0]

    low_ts_regime: ndarrbool = llratio.filled() <= low_ts_threshold
    mid_ts_regime: ndarrbool = (llratio.filled() > low_ts_threshold) & (
        llratio.filled() <= high_threshold
    )
    high_ts_regime: ndarrbool = llratio.filled() > high_threshold

    # let's get an array to fill the values
    significance: ndarrf64 = np.zeros_like(llratio)

    # the low regime is more straightforward as the previous approach,
    # we just take the original approach

    significance[low_ts_regime] = norm.ppf(
        chi2.cdf(llratio.filled()[low_ts_regime], ndof_eff), loc=0, scale=1
    )

    # dealing with the mid-range ts values
    significance[mid_ts_regime] = np.sqrt(
        chi2.isf(chi2.sf(llratio.filled()[mid_ts_regime], ndof_eff), 1)
    )

    # for very high ts values, we simply take the sqrt of the llratio
    significance[high_ts_regime] = 0.968 * np.sqrt(llratio.filled()[high_ts_regime])

    significance_masked: MaskedSkyMap = hp.ma(significance)
    significance.mask = mask

    return significance_masked


def save_processed_map(
    processed_map: MaskedSkyMap,
    map_label: str,
    maptree_metadata: collections.OrderedDict[str, float],
    output_file_path: Path,
    overwrite: bool = False,
) -> None:
    """Save the processed TS or significance map for easy access later on

    :param processed_map: processed map in the format of a numpy arra
    :param map_label: label for which map to use
    :param maptree_metadata: metadata for the map (ts or significance) with details of the
    observation period
    :param output_file_path: path to the output file
    :param overwrite: if True, the file will be overwritten if it already exists
    """

    from datetime import datetime

    from astropy.io import fits

    now = datetime.now()

    # TODO: check for the correct alignment of keys and values (not dire for anything aside
    # startmjd, stopmjd, and transits, but necesserary)
    FITS_COMMENT: str = "FITS (Flexible Image Transport System) format is defined in 'Astronomy and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H"

    primary_keys: list[str] = [
        "COMMENT",
        "COMMENT",
        "DATE",
        "STARTMJD",
        "STOPMJD",
        "TOTDUR",
        "MAPTYPE",
        "EPOCH",
        "MAPFILETYPE",
    ]

    primary_values: list[str | float] = [
        FITS_COMMENT,
        FITS_COMMENT,
        f"{now}",
        maptree_metadata["startmjd"],
        maptree_metadata["stopmjd"],
        maptree_metadata["ntransits"],
        1.0,
        "duration",
        "unknown",
    ]

    primary_comments: list[str] = [
        "file does conform to FITS standard",
        "number of bits per data pixel",
        "file creation date (YYYY-MM-DDTHH:MM:SS UT)",
        "MJD of first event",
        "MJD of last event",
        "Total integration time [hours]",
        "e.g. Skymap, Moonmap",
        "e.g. J2000, current, J2016, B1950, etc.",
        "e.g. standard, duration, integration",
    ]

    hp.fitsfunc.write_map(
        output_file_path,
        [processed_map.data],
        column_names=[map_label],
        column_units=["--"],
        partial=False,
        nest=False,
        fits_IDL=True,
        overwrite=overwrite,
        coord="C",
        dtype=np.float64,
    )

    with fits.open(output_file_path, mode="update") as ihdu:
        hdr = ihdu[0].header  # type: ignore

        for i, key in enumerate(primary_keys):
            val = primary_values[i]
            comment = primary_comments[i]

            if key == "TOTDUR":
                val = maptree_metadata["ntransits"] * 24.0

            hdr[key] = (val, comment)


def display_ts_dist(
    ts_map: MaskedSkyMap,
    outdir: Path,
    outname: str,
    dof: int = 1,
    fit_chi2: bool = False,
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
    import matplotlib.pyplot as plt
    from scipy.stats import chi2

    logger.info(f"Degrees of freedom {dof}")

    good_vals = (~np.isnan(ts_map.compressed())) & (~np.isinf(ts_map.compressed()))
    max_idx = np.nanargmax(ts_map.compressed()[good_vals])
    vals, vbins = np.histogram(
        ts_map.compressed(),
        bins="auto",
        density=True,
        range=(0, ts_map.compressed()[max_idx]),
    )

    # ts_hist_vals = np.arange(0.0, ts_map.compressed(), 0.5)
    ts_hist_vals = np.arange(0.0, ts_map.compressed()[max_idx], 0.5)
    chi2_vals = chi2.pdf(ts_hist_vals, df=dof, loc=0, scale=1)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(
        ts_hist_vals,
        chi2_vals,
        label=r"$\chi_{exp}^{2}$=" + f"{dof:.2f}",
        linestyle="--",
    )

    if fit_chi2:
        logger.info("Fitting the degrees of freedom")

        dof_eff, loc, scale = chi2.fit(
            ts_map.compressed()[
                (~np.isnan(ts_map.compressed())) & (~np.isinf(ts_map.compressed()))
            ],
            floc=0,
            fscale=1,
        )
        logger.info(
            f"Chi square with DOF: {dof_eff:.3f} with loc: {loc:.3f} and scale: {scale:.3f}"
        )

        ax.plot(
            ts_hist_vals,
            chi2.pdf(ts_hist_vals, df=dof_eff, loc=loc, scale=scale),
            label=r"$\chi_{eff}^{2}$=" + f"{dof_eff:.2f}",
            linestyle="-",
        )

    ax.stairs(vals, vbins, fill=True, color="grey", label="TS distribution", alpha=0.5)
    ax.set_ylim(top=1.0, bottom=0.0)
    ax.set_xlabel("TS")
    ax.legend(loc="best")

    fig.savefig(outdir / f"tsmap_{outname}.png", dpi=300)


def display_ts_map(
    ts_map: MaskedSkyMap,
    outname: str,
    outdir: Path,
    fov_filter: ndarrbool,
    start_time: float,
    stop_time: float,
    ra: float = 83.63,
    dec: float = 22.02,
) -> None:
    """Generate a skymap using the mollview projection for TS statistic

    :param ts_map_file: Input skymap with TS values
    :param outdir: Path where to store the figure
    :param fov_filter: Filter that ignores all pixels that are outside of the experiment's
    fiedl of view
    :param start_time: Approximate first observation time for the map [MJD]
    :param stop_time: Approximate final observation time for the map [MJD]
    :param ra: Right ascencion of the center of the map [degree]
    :param dec: Declination of the center of the map [degree]
    """
    import matplotlib.pyplot as plt

    ts_map_masked = hp.ma(ts_map)
    ts_map_masked.mask = fov_filter

    fig = plt.figure(figsize=(14, 12))
    hp.mollzoom(
        ts_map_masked,
        fig=fig,
        rot=[ra, dec, 0],
        coord="C",
        unit="TS",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="magma",
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300)


def display_sig_dist(sig_map: MaskedSkyMap, outdir: Path, outname: str) -> None:
    """Plot the TS distribution for all sky and save the figure with a desired path

    :param ts_map: TS skymap for the sky within the fov of the experiment
    :param outdir: Location where to store the figure
    :param outname: Name of the figure to save in `outdir`
    """
    import matplotlib.pyplot as plt

    # TODO: handle the nans (this is mostly due to low statistics from high bins)
    max_idx = np.nanargmax(sig_map.compressed()[~np.isinf(sig_map.compressed())])
    min_idx = np.nanargmin(sig_map.compressed()[~np.isinf(sig_map.compressed())])

    vals, vbins = np.histogram(
        sig_map.compressed()[
            (~np.isnan(sig_map.compressed())) & (~np.isinf(sig_map.compressed()))
        ],
        bins="auto",
        range=(sig_map.compressed()[min_idx], sig_map.compressed()[max_idx]),
    )

    fig = plt.figure()
    # Custom color parameters
    hist_color = "#2a9d8f"  # A pleasant teal color
    edge_color = "#1d466a"  # Dark blue for edges
    ax = fig.add_subplot(111)
    ax.stairs(
        vals, vbins, fill=True, color=hist_color, label="Significance distribution"
    )
    ax.set_xlabel(r"$\sigma$")
    ax.set_yscale("log")
    ax.legend(loc="best")

    fig.savefig(outdir / f"sigmap_{outname}.png", dpi=300)


def display_sig_map(
    sig_map: MaskedSkyMap,
    outname: str,
    outdir: Path,
    fov_filter: ndarrbool,
    start_time: float,
    stop_time: float,
    ra: float = 83.63,
    dec: float = 22.02,
) -> None:
    """Generate a skymap using the mollview projection for significance

    :param sig_map_file: Input skymap with significance values
    :param outdir: Path where to store the figure
    :param fov_filter: Filter that ignores all pixels that are outside of the experiment's
    fiedl of view
    :param start_time: Approximate first observation time for the map [MJD]
    :param stop_time: Approximate final observation time for the map [MJD]
    :param ra: Right ascencion of the center of the map [degree]
    :param dec: Declination of the center of the map [degree]
    """
    import matplotlib.pyplot as plt

    sig_map_masked = hp.ma(sig_map)
    sig_map_masked.mask = fov_filter
    fig = plt.figure(figsize=(14, 12))

    hp.mollzoom(
        sig_map_masked,
        fig=fig,
        rot=[ra, dec, 0],
        coord="C",
        unit=r"$\sigma$",
        title=f"{start_time:.2f} to {stop_time:.2f} [MJD]",
        cmap="magma",
    )

    logger.info("Saving %s", outdir / f"{outname}_2d.png")
    fig.savefig(outdir / f"{outname}_2d.png", dpi=300)


def display_sig_source(
    sig_map_file: Path,
    outdir: Path,
    fov_filter: ndarrbool,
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
    sigmap: MaskedSkyMap = hp.ma(sigmap)
    sigmap.mask = fov_filter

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
