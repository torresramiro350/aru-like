import collections
from pathlib import Path

import healpy as hp
import numpy as np
import typer
from tqdm import tqdm
from typing_extensions import Annotated

from aru_like.logging import logger
from aru_like.maptrees import read_smoothed_map
from aru_like.processing import get_exp_counts_map, get_fov_filter
from aru_like.sigmaps import (
    get_loglike_map,
    get_significance_map,
    get_ts_map,
    save_skymap,
)
from aru_like.typing import MaskedSkyMap, SkyMapContainer, ndarrbool

# logger = get_logger(__name__)

app = typer.Typer(help="Generate the TS and significance sky maps")


def display_power_spectrum(input_map: MaskedSkyMap, outdir: Path) -> None:
    import healpy as hp
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 6))
    LMAX = 1024
    cl = hp.anafast(input_map.filled(), lmax=LMAX)
    ell = np.arange(len(cl))

    ax = fig.add_subplot(111)

    ax.plot(ell, ell * (ell + 1) * cl)  # pyright: ignore
    ax.set_xlabel(r"$\ell$", fontsize=18)
    ax.set_ylabel(r"$\ell(\ell+1)C_{\ell}$", fontsize=18)
    ax.set_ylim(0, 5)
    ax.grid()

    fig.savefig(outdir / "angularpowerspectrum.png", dpi=300)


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
    ax = fig.add_subplot(111)
    ax.stairs(vals, vbins, fill=True, color="grey", label="Significance distribution")
    ax.set_xlabel(r"$\sigma$")
    ax.set_yscale("log")
    ax.legend(loc="best")

    fig.savefig(outdir / f"sigmap_{outname}.png", dpi=300)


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


def _my_parser(analysis_bins: str) -> list[str]:
    return analysis_bins.split()


@app.command()
def main(
    input_smoothed_map_short_term: Annotated[
        Path, typer.Argument(help="Path to short term smoothed map")
    ],
    input_smoothed_map_long_term: Annotated[
        Path, typer.Argument(help="Path to long term smoothed map")
    ],
    low_bins: Annotated[str, typer.Option(..., help="Low fHit bins")],
    high_bins: Annotated[str, typer.Option(..., help="High fHit bins")],
    nside: Annotated[int, typer.Option(help="HEALPix nside")] = 1024,
    declination_range_min: Annotated[
        float,
        typer.Option("--min-dec", help="Minimum declination from experiment's FOV"),
    ] = -20.0,
    declination_range_max: Annotated[
        float,
        typer.Option("--max-dec", help="Maximum declination from experiment's FOV"),
    ] = 80.0,
    ra_coord: Annotated[
        float,
        typer.Option("--ra", help="Right ascencion of the center of the map [degree]"),
    ] = 83.63,
    dec_coord: Annotated[
        float,
        typer.Option("--dec", help="Declination of the center of the map [degree]"),
    ] = 22.02,
    generate_figures: Annotated[
        bool, typer.Option("--figs", is_flag=True, help="Generate 2D maps")
    ] = False,
    outdir: Annotated[Path, typer.Option(help="Path to output directory")] = Path.cwd(),
):
    """
    Example showing how to compute a ts map using the definition of the ARU methodology for
    transient catalog
    """

    low_fhit_bins = low_bins.split()
    high_fhit_bins = high_bins.split()

    logger.info(f"Low fHit bins: {low_fhit_bins}")
    logger.info(f"High fHit bins: {high_fhit_bins}")

    outdir.mkdir(parents=True, exist_ok=True)

    experiment_fov_filter = get_fov_filter(
        declination_range_min, declination_range_max, nside=nside
    )

    logger.info("Reading the short term maptree data")
    short_term_metadata, short_term_maptree = read_smoothed_map(
        input_smoothed_map_short_term
    )
    logger.info("Reading the long term maptree data")
    _, long_term_maptree = read_smoothed_map(input_smoothed_map_long_term)

    null_hypothesis_maptree: SkyMapContainer = collections.OrderedDict()
    alt_hypothesis_maptree: SkyMapContainer = collections.OrderedDict()

    # NOTE: the boundaries of bin combination is bound to change depending on the
    # level of statistics
    # high_fhit_bins: list[str] = list(short_term_maptree.keys())[-4:]
    # low_fhit_bins: list[str] = list(short_term_maptree.keys())[:-4]
    for bin_id in tqdm(
        low_fhit_bins, total=len(low_fhit_bins), desc="Computing log-likelihood maps"
    ):
        # for bin_id in low_fhit_bins:
        exp_counts_map = get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],  # pyright: ignore
            ltbkg=long_term_maptree[bin_id]["bkg"],  # pyright: ignore
            stbkg=short_term_maptree[bin_id]["bkg"],  # pyright: ignore
            fov_mask=experiment_fov_filter,
        )

        null_hypothesis_maptree[bin_id], alt_hypothesis_maptree[bin_id] = (
            get_loglike_map(
                exp_counts_map,
                short_term_maptree[bin_id]["data"],  # pyright: ignore
                experiment_fov_filter,
            )
        )

    combined_high_fhit_exp_long_term = np.zeros_like(
        short_term_maptree[high_fhit_bins[0]]["data"]
    )
    combined_high_fhit_short_term = np.zeros_like(
        short_term_maptree[high_fhit_bins[0]]["data"]
    )

    logger.info("High fHit bins require special care")
    for bin_id in tqdm(
        high_fhit_bins, total=len(high_fhit_bins), desc="Processing high fHit bins"
    ):
        # for bin_id in high_fhit_bins:
        # NOTE: High fHit bins tend to contribute less than a degree of freedom because
        # of low statistics. Since each skymaps have been shown to be compeltely
        # independent, it is possible to combine them with a simple summation.
        combined_high_fhit_exp_long_term += get_exp_counts_map(
            ltdata=long_term_maptree[bin_id]["data"],  # pyright: ignore
            ltbkg=long_term_maptree[bin_id]["bkg"],  # pyright: ignore
            stbkg=short_term_maptree[bin_id]["bkg"],  # pyright: ignore
            fov_mask=experiment_fov_filter,
        )
        combined_high_fhit_short_term += short_term_maptree[bin_id]["data"]

    # combined_high_fhit_short_term = hp.ma(combined_high_fhit_short_term)
    # combined_high_fhit_exp_long_term = hp.ma(combined_high_fhit_exp_long_term)
    # combined_high_fhit_exp_long_term.mask = experiment_fov_filter
    # combined_high_fhit_short_term.mask = experiment_fov_filter

    (
        null_hypothesis_maptree[high_fhit_bins[0]],
        alt_hypothesis_maptree[high_fhit_bins[0]],
    ) = get_loglike_map(
        combined_high_fhit_exp_long_term,
        combined_high_fhit_short_term,
        experiment_fov_filter,
    )

    bin_id_list = list(null_hypothesis_maptree.keys())
    tsmap_name = input_smoothed_map_short_term.stem.replace("_smoothed", "")

    logger.info("All bins - combined the highest fHit bins")
    logger.info(f"Number of bins: {len(bin_id_list)}")

    logger.info("Computing the TS map for all bins")
    ts_map_all = get_ts_map(
        null_hypothesis_maptree,
        alt_hypothesis_maptree,
        bin_id_list,
        experiment_fov_filter,
    )

    save_skymap(
        outdir / f"ts_skymap_{tsmap_name}_all_bins.fits.gz",
        ts_map_all,
        fov_filter=experiment_fov_filter,
        skymap_type="TS",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        overwrite=True,
    )

    logger.info("Evaluating the significance map")
    sigmap_all = get_significance_map(
        ts_map_all, experiment_fov_filter, ndof_eff=len(bin_id_list)
    )

    save_skymap(
        outdir / f"sigmap_skymap_{tsmap_name}_all_bins.fits.gz",
        sigmap_all,
        fov_filter=experiment_fov_filter,
        skymap_type="TS",
        transits=short_term_metadata["ntransits"],
        start_mjd=short_term_metadata["startmjd"],
        stop_mjd=short_term_metadata["stopmjd"],
        overwrite=True,
    )

    if generate_figures:
        logger.info("Generating distributions")
        display_ts_dist(
            ts_map_all, outdir, tsmap_name, dof=len(bin_id_list), fit_chi2=True
        )

        display_sig_dist(sigmap_all, outdir, tsmap_name)

        logger.info("Plotting the TS map")
        display_ts_map(
            ts_map=ts_map_all,
            outname=f"ts_skymap_{tsmap_name}_all_bins",
            outdir=outdir,
            fov_filter=experiment_fov_filter,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
            ra=ra_coord,
            dec=dec_coord,
        )
        logger.info("Plotting the significance map")
        display_sig_map(
            sig_map=sigmap_all,
            outname=f"sigmap_skymap_{tsmap_name}_all_bins",
            outdir=outdir,
            fov_filter=experiment_fov_filter,
            start_time=short_term_metadata["startmjd"],
            stop_time=short_term_metadata["stopmjd"],
            ra=ra_coord,
            dec=dec_coord,
        )

    logger.info("Done")


# if __name__ == "__main__":
#     typer.run(main)
