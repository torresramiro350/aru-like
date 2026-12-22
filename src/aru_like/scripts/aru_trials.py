"""arutrials — ARU trial runner for background studies and sensitivity
estimates.

Accepts one or two pre-computed expected-counts maps and runs Monte Carlo
trials to characterise the TS / significance distribution.

Two map conventions are supported, one per sub-command:

* ``fhit-maps``: HEALPix maptrees (ROOT or HDF5), processed with
  :func:`~aru_like.sigmaps.run_aru_trials`.
* ``lhaaso-maps``: LHAASO 2-D (RA x Dec) histograms in ROOT format,
  processed with :func:`~aru_like.sigmaps.run_aru_trials_h2d`.  Besides
  the all-sky maximum, the per-trial maximum significance is recorded in
  constant-width declination bands.

Bin ids are strings in both conventions (bin 0 is ``"0"``).

Workflow
--------
1. Load the null hypothesis expected-counts map (required).
2. Optionally load a second expected-counts map that encodes a signal
   injection on top of the background.
3. Smooth the null hypothesis map once; it is held fixed for all trials.
4. Per trial:
   a. **Background-only mode** (no injection map): Poisson-fluctuate the
      unsmoothed null map and smooth the result -> alternative hypothesis.
   b. **Injection mode** (injection map provided): Poisson-fluctuate the
      unsmoothed injection map and smooth the result -> alternative.
5. Compute the ARU TS and significance maps from the fixed null and the
   per-trial alternative.
6. Record the per-trial maximum significance (and, for ``lhaaso-maps``,
   the maximum per declination band).
7. Optionally write the per-trial TS and significance maps to disk
   (enabled with ``--save-maps``).

Examples
--------
.. code-block:: bash

    arutrials fhit-maps null.root --response resp.root \\
        --dec-min -26 --dec-max 64 --low-bins 1 2 3 --high-bins 4 5

    arutrials lhaaso-maps null.root [injected.root] --response resp.root \\
        --low-bins 0 1 2 3 --high-bins 4 5 6 --dec-band-width 5
"""

import argparse
import collections
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from aru_like import get_num_threads, set_num_threads
from aru_like.logging import get_logger
from aru_like.maptrees import (
    load_lhaasomap_data,
    load_lhaasomap_metadata,
    load_maphd5_data,
    load_maphd5_metadata,
    load_maptree_data,
    load_maptree_metadata,
)
from aru_like.response import (
    get_all_dec_bins,
    get_psf_containment_radii,
    get_psf_containment_radii_single_dec_bin,
)
from aru_like.sigmaps import (
    plot_max_significance_distribution,
    read_dec_band_edges,
    run_aru_trials,
    run_aru_trials_h2d,
)
from aru_like.sigmaps.far_figures import plot_far_curve
from aru_like.smoothing.iomaps import _is_lhaaso
from aru_like.sigmaps.trials_h2d import (
    BKG_EROSION_DEG,
    SEARCH_MAP_NAMES,
    SEARCH_THRESHOLD_SIGMA,
    read_source_radii,
    finder_column,
    read_search_maps,
)
from aru_like.typing.types_catalog import (
    ExpCountsMaptreeContainer,
    LHAASOMetadataContainer,
    LHAASOPSFContainer,
    MaptreeMetadataContainer,
    ndarrf64,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _load_maptree(
    path: Path, bin_ids: list[str]
) -> tuple[MaptreeMetadataContainer, ExpCountsMaptreeContainer]:
    """Load selected bins of a HEALPix maptree (ROOT or HDF5).

    Only the ``data`` component is kept: the input is an expected-counts
    maptree, so ``data`` already holds the expected counts.

    :param path: maptree file (``.root``, ``.hd5`` or ``.hdf5``).
    :param bin_ids: analysis bins to load.
    :return: ``(metadata, {bin_id: skymap})``.
    """
    container: ExpCountsMaptreeContainer = collections.OrderedDict()
    is_root = path.name.lower().endswith(".root")
    if is_root:
        metadata = load_maptree_metadata(path)
    else:
        metadata = load_maphd5_metadata(path)
    for bin_id in bin_ids:
        if is_root:
            data_map, _ = load_maptree_data(path, bin_id)
        else:
            data_map, _ = load_maphd5_data(path, bin_id)
        container[bin_id] = data_map
    return metadata, container


def _load_h2d_maptree(
    path: Path, bin_ids: list[str]
) -> tuple[LHAASOMetadataContainer, ExpCountsMaptreeContainer]:
    """Load selected bins of a LHAASO 2-D expected-counts map (ROOT).

    The ``hon_<bin>`` histograms are read as expected counts; the
    ``hbkg_<bin>`` histograms are ignored.

    :param path: LHAASO ROOT file with ``hon_*`` / ``hbkg_*`` histograms.
    :param bin_ids: analysis bins to load, e.g. ``["0", "1"]``.
    :return: ``(metadata, {bin_id: (n_ra, n_dec) float64 array})``.
    :raises ValueError: if *path* is not in the LHAASO layout.
    :raises KeyError: if a requested bin is not present in the file.
    """
    if not _is_lhaaso(path):
        raise ValueError(f"{path} is not a LHAASO map (no 'hon_*' keys)")

    metadata = load_lhaasomap_metadata(path)
    available = set(metadata.analysis_bins)
    missing = [b for b in bin_ids if b not in available]
    if missing:
        raise KeyError(
            f"Bins {missing} not in {path.name}; "
            f"available: {list(metadata.analysis_bins)}"
        )

    container: ExpCountsMaptreeContainer = collections.OrderedDict()
    for bin_id in bin_ids:
        data_map, _ = load_lhaasomap_data(path, bin_id)
        container[bin_id] = np.asarray(data_map, dtype=np.float64)
    return metadata, container


def _get_psf_radii_healpix(
    response_file: Path, bin_ids: list[str], nside: int, source_declination: float | None
) -> dict[str, float] | dict[str, ndarrf64]:
    """Per-bin PSF radii [rad] for the HEALPix (fhit) convention.

    With *source_declination* a single radius per bin is used; otherwise a
    per-pixel radius map is built from the response declination bins.
    Numeric bin ids are looked up both raw and zero-padded (``"9"`` and
    ``"09"``).

    :param response_file: detector response file (ROOT).
    :param bin_ids: analysis bins.
    :param nside: HEALPix NSIDE of the maps (per-pixel mode only).
    :param source_declination: declination [deg] for single-band mode, or
        ``None`` for all-sky mode.
    :return: ``{bin_id: radius}`` (float) or ``{bin_id: per-pixel array}``.
    :raises ValueError: if a bin is missing from the response file.
    """
    if source_declination is not None:
        logger.info(
            "Computing per-bin PSF radii from response file "
            f"(mid-dec={source_declination:.1f} deg)"
        )
        response = get_psf_containment_radii_single_dec_bin(
            response_file, source_declination=source_declination
        )
    else:
        logger.info("Computing per-pixel PSF radii (all-sky mode)")
        response = get_psf_containment_radii(response_file)
        all_dec_bins = get_all_dec_bins(nside, response.lower_edges)

    radii_map = response.dec_bin_containment_map
    psf_radii_rad = collections.OrderedDict()
    for bin_id in bin_ids:
        key = bin_id if bin_id in radii_map else bin_id.zfill(2)
        if key not in radii_map:
            raise ValueError(
                f"PSF radius not found in response file for bin '{bin_id}'."
                f" Available keys: {list(radii_map.keys())[:10]}"
            )
        if source_declination is not None:
            psf_radii_rad[bin_id] = float(radii_map[key])
        else:
            psf_radii_rad[bin_id] = radii_map[key][all_dec_bins]
    return psf_radii_rad


def _get_psf_container_h2d(response_file: Path, bin_ids: list[str]) -> LHAASOPSFContainer:
    """Compute the LHAASO PSF container and check it covers *bin_ids*.

    Same source as :func:`~aru_like.smoothing.iomaps.save_smoothed_map_lhaaso`:
    :func:`~aru_like.response.get_psf_containment_radii` on the response
    file.  The container is returned unchanged; the check only makes a
    wrong response file or bin list fail before the trials start.

    :param response_file: LHAASO response file (ROOT, ``wcdaevents`` tree).
    :param bin_ids: analysis bins, e.g. ``["0", "1"]``.
    :return: container with ``dec_bin_containment_map = {bin_id: deg}``.
    :raises ValueError: if the response is not in LHAASO format or a bin
        is missing from it.
    """
    psf_radii = get_psf_containment_radii(response_file)
    if not isinstance(psf_radii, LHAASOPSFContainer):
        raise ValueError(f"{response_file} is not a LHAASO response (no 'wcdaevents')")

    radii_map = psf_radii.dec_bin_containment_map
    missing = [b for b in bin_ids if b not in radii_map]
    if missing:
        raise ValueError(
            f"PSF radius not found for bins {missing}. "
            f"Available keys: {list(radii_map.keys())}"
        )
    logger.info(
        "PSF radii [deg]: " + ", ".join(f"{b}={float(radii_map[b]):.3f}" for b in bin_ids)
    )
    return psf_radii


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _log_max_sigma_summary(label: str, values: ndarrf64) -> None:
    """Log mean, median and 99th percentile of the finite values.

    :param label: prefix of the log line.
    :param values: per-trial maximum significances; non-finite entries
        (e.g. ``inf`` from saturated TS, ``NaN`` from empty bands) are
        excluded and counted.
    """
    vals = np.asarray(values, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    n_bad = vals.size - finite.size
    if finite.size == 0:
        logger.warning(f"{label}: no finite values")
        return
    logger.info(
        f"{label}: mean={finite.mean():.3f}, "
        f"median={np.median(finite):.3f}, "
        f"p99={np.percentile(finite, 99):.3f} "
        f"(n={finite.size}, non-finite={n_bad})"
    )


def _write_and_plot_trials(
    per_trial: Table,
    args: argparse.Namespace,
    transits_per_trial: float,
    injected: bool,
    tag: str = "",
) -> None:
    """Save the trials table, the max-sigma distribution and the FAR curve.

    Output names (``tag`` is ``""`` for fhit, ``"_h2d"`` for LHAASO):

    * ``aru{tag}_{bkg_only|src_inject}_ntrials_{N}.fits``
    * ``aru{tag}_trials_distribution.png``
    * ``far_curve{tag}_ntrials_{N}.png`` (with ``--far``)

    :param per_trial: table returned by the trial runner.
    :param args: parsed CLI options.
    :param transits_per_trial: transits per trial, for the FAR axis.
    :param injected: ``True`` in injection mode.
    :param tag: suffix that distinguishes the map convention.
    """
    mode = "src_inject" if injected else "bkg_only"
    out_path = args.outdir / f"aru{tag}_{mode}_ntrials_{args.n_trials}.fits"
    per_trial.write(out_path, format="fits", overwrite=True)
    logger.info(f"Saved {out_path}")

    max_sigmas = np.asarray(per_trial["max_sigma"], dtype=np.float64)
    _log_max_sigma_summary("max_sigma (all sky)", max_sigmas)

    fig = plot_max_significance_distribution(
        max_sigmas, cl=args.confidence_level, threshold_lines=(5, 6)
    )
    fig.savefig(args.outdir / f"aru{tag}_trials_distribution.png", dpi=300)
    plt.close(fig)

    if args.far:
        thresholds = np.linspace(args.thresholds[0], args.thresholds[1], 200)
        sorted_max_sigma = np.sort(max_sigmas)
        below_threshold = np.searchsorted(sorted_max_sigma, thresholds, side="right")
        far_fig = plot_far_curve(
            thresholds=thresholds,
            n_below_threshold=below_threshold,
            n_trials=len(sorted_max_sigma),
            transits_per_trial=transits_per_trial,
        )
        far_out = args.outdir / f"far_curve{tag}_ntrials_{len(sorted_max_sigma)}.png"
        far_fig.savefig(far_out, dpi=300, bbox_inches="tight")
        plt.close(far_fig)
        logger.info(f"Saved {far_out}")


def _plot_dec_band_distributions(
    per_trial: Table, args: argparse.Namespace, tag: str = "_h2d"
) -> None:
    """Plot the max-sigma distribution per band and its trend with Dec.

    For each band one figure
    ``aru{tag}_trials_distribution_dec_{lo}_{hi}.png`` is written with
    :func:`plot_max_significance_distribution`.  A summary figure
    ``aru{tag}_max_sigma_vs_dec.png`` shows the median and the 68 % / 95 %
    central intervals of the per-band maximum versus band centre.

    :param per_trial: table from :func:`run_aru_trials_h2d`, with the
        ``max_sigma_dec`` column and ``DBEDG*`` meta keys.
    :param args: parsed CLI options (``outdir``, ``confidence_level``).
    :param tag: suffix used in the output file names.
    """
    edges = read_dec_band_edges(per_trial)
    max_dec = np.asarray(per_trial["max_sigma_dec"], dtype=np.float64)

    centres, p02, p16, p50, p84, p97 = [], [], [], [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        label = f"[{lo:+.1f}, {hi:+.1f}] deg"
        vals = max_dec[:, i]
        _log_max_sigma_summary(f"max_sigma Dec {label}", vals)

        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            logger.warning(f"No finite max_sigma in band {label}; skipped")
            continue

        fig = plot_max_significance_distribution(
            finite, cl=args.confidence_level, threshold_lines=(5, 6)
        )
        fig.suptitle(f"Dec band {label}")
        out = (
            args.outdir / f"aru{tag}_trials_distribution_dec_{lo:+05.1f}_{hi:+05.1f}.png"
        )
        fig.savefig(out, dpi=300)
        plt.close(fig)

        centres.append(0.5 * (lo + hi))
        q = np.percentile(finite, [2.5, 16.0, 50.0, 84.0, 97.5])
        for lst, val in zip((p02, p16, p50, p84, p97), q):
            lst.append(val)

    if not centres:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(
        centres, p02, p97, color="#56B4E9", alpha=0.3, step="mid", label="95% interval"
    )
    ax.fill_between(
        centres, p16, p84, color="#0072B2", alpha=0.4, step="mid", label="68% interval"
    )
    ax.step(centres, p50, where="mid", color="black", label="Median")
    ax.set_xlabel(r"Declination band centre [deg]")
    ax.set_ylabel(r"Max. $\sigma_{\rm ARU}$ per trial")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = args.outdir / f"aru{tag}_max_sigma_vs_dec.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    logger.info(f"Saved {out}")


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------


def _run_fhit(args: argparse.Namespace) -> None:
    """Run the HEALPix (fhit) trials and write their products.

    :param args: parsed options of the ``fhit-maps`` sub-command.
    """
    all_bins = list(args.low_bins) + list(args.high_bins)

    logger.info("Reading null hypothesis map")
    metadata, original_exp_maptree = _load_maptree(args.expected_counts_map, all_bins)

    src_inj_exp_maptree = None
    if args.expected_counts_map_injected is not None:
        logger.info("Reading alternative hypothesis map")
        _, src_inj_exp_maptree = _load_maptree(
            args.expected_counts_map_injected, all_bins
        )

    psf_radii_rad = _get_psf_radii_healpix(
        args.response, all_bins, metadata.nside, args.source_declination
    )

    header_meta = {
        "STARTMJD": float(metadata.startmjd),
        "STOPMJD": float(metadata.stopmjd),
        "NTRANSITS": float(metadata.ntransits),
        "NSIDE": int(metadata.nside),
    }

    logger.info(f"Running {args.n_trials} ARU trials (HEALPix)")
    per_trial = run_aru_trials(
        original_exp_maptree=original_exp_maptree,
        low_fhit_bins=args.low_bins,
        high_fhit_bins=args.high_bins,
        n_trials=args.n_trials,
        psf_radii_rad=psf_radii_rad,
        dec_min_deg=args.dec_min,
        dec_max_deg=args.dec_max,
        header_meta=header_meta,
        source_injected_exp_maptree=src_inj_exp_maptree,
        disable_progress=True,
        outdir_trial_maps=args.outdir if args.save_maps else None,
        seed=args.seed,
    )

    _write_and_plot_trials(
        per_trial,
        args,
        transits_per_trial=header_meta["NTRANSITS"],
        injected=src_inj_exp_maptree is not None,
    )


def _run_lhaaso(args: argparse.Namespace) -> None:
    """Run the LHAASO 2-D histogram trials and write their products.

    Besides the all-sky outputs of :func:`_write_and_plot_trials`, the
    per-declination-band distributions are written by
    :func:`_plot_dec_band_distributions`.

    :param args: parsed options of the ``lhaaso-maps`` sub-command.
    :raises ValueError: if the null and injection maps have different
        binning.
    """
    all_bins = list(args.low_bins) + list(args.high_bins)

    logger.info("Reading null hypothesis map (LHAASO 2-D)")
    metadata, null_tree = _load_h2d_maptree(args.expected_counts_map, all_bins)
    logger.info(
        f"Map: {metadata.nbins_ra} x {metadata.nbins_dec} bins, "
        f"FOV Dec [{metadata.dec_fov_min}, {metadata.dec_fov_max}] deg"
    )

    inj_tree = None
    if args.expected_counts_map_injected is not None:
        logger.info("Reading alternative hypothesis map (LHAASO 2-D)")
        inj_meta, inj_tree = _load_h2d_maptree(
            args.expected_counts_map_injected, all_bins
        )
        if (inj_meta.nbins_ra, inj_meta.nbins_dec) != (
            metadata.nbins_ra,
            metadata.nbins_dec,
        ):
            raise ValueError("Null and injection maps have different binning")

    logger.info(f"Computing PSF radii from {args.response.name}")
    psf_radii = _get_psf_container_h2d(args.response, all_bins)

    logger.info(f"Running {args.n_trials} ARU trials (2-D)")
    per_trial = run_aru_trials_h2d(
        original_exp_maptree=null_tree,
        low_fhit_bins=args.low_bins,
        high_fhit_bins=args.high_bins,
        n_trials=args.n_trials,
        psf_radii=psf_radii,
        metadata=metadata,
        ndof_eff=args.ndof_eff,
        source_injected_exp_maptree=inj_tree,
        dec_band_width=args.dec_band_width,
        dec_edge_margin=args.dec_edge_margin,
        src_pix_radii=args.src_pix_radii,
        seed=args.seed,
        disable_progress=False,
        outdir_trial_maps=args.outdir if args.save_maps else None,
        search_map=args.search_map,
    )

    if args.src_pix_radii:
        search_maps = read_search_maps(per_trial)
        for name in search_maps:
            n_det = per_trial[finder_column("n_det", name, search_maps)]
            det = per_trial[finder_column("det_max_sigma", name, search_maps)]
            det = np.asarray(det, dtype=np.float64)
            det = np.where(np.isnan(det), -np.inf, det)  # NaN = no segment
            for j, radius in enumerate(read_source_radii(per_trial)):
                frac = ", ".join(
                    f"P(peak>={t:g})={np.mean(det[:, j] >= t):.3e}" for t in (4.0, 5.0)
                )
                logger.info(
                    f"Source finder {name} r={radius} pix: mean segments per map="
                    f"{n_det[:, j].mean():.1f}, {frac}"
                )

    _write_and_plot_trials(
        per_trial,
        args,
        transits_per_trial=float(metadata.ntransits),
        injected=inj_tree is not None,
        tag="_h2d",
    )
    _plot_dec_band_distributions(per_trial, args, tag="_h2d")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build the ``arutrials`` parser with ``fhit-maps``/``lhaaso-maps``.

    Options shared by both conventions live in a parent parser, so they
    are given after the sub-command, e.g.
    ``arutrials lhaaso-maps null.root --response resp.root ...``.

    :return: configured top-level parser.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "expected_counts_map",
        type=Path,
        help="Expected short-term counts; null hypothesis.",
    )
    common.add_argument(
        "expected_counts_map_injected",
        type=Path,
        nargs="?",
        default=None,
        help="Expected short-term counts with source injection. If "
        "omitted, the null map is Poisson-fluctuated each trial "
        "(background-only mode).",
    )
    common.add_argument(
        "--response",
        type=Path,
        required=True,
        help="Detector response file (ROOT) for the per-bin PSF radii.",
    )
    common.add_argument("--n-trials", type=int, default=500)
    common.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed of the random generator (reproducible trials).",
    )
    common.add_argument(
        "--nworkers",
        type=int,
        default=1,
        help="Number of OpenMP threads for HEALPix smoothing.",
    )
    common.add_argument(
        "--outdir",
        type=Path,
        default=Path.cwd(),
        help="Output directory for tables, figures and trial maps.",
    )
    common.add_argument(
        "--save-maps",
        dest="save_maps",
        action="store_true",
        default=False,
        help="Write per-trial TS and significance maps "
        "(2 x n_trials gzip-compressed FITS files).",
    )
    common.add_argument(
        "--cl",
        type=float,
        default=0.90,
        dest="confidence_level",
        help="Confidence level of the survival-function band, in (0, 1).",
    )
    common.add_argument(
        "--far",
        action="store_true",
        default=False,
        help="Also compute and plot the FAR-vs-threshold curve.",
    )
    common.add_argument(
        "--threshold-boundaries",
        dest="thresholds",
        type=float,
        nargs=2,
        default=[2, 6],
        help="Significance range for the FAR curve (with --far).",
    )
    common.add_argument(
        "--low-bins",
        dest="low_bins",
        type=str,
        nargs="+",
        required=True,
        help="Bins treated individually in the likelihood (e.g. 0 1 2).",
    )
    common.add_argument(
        "--high-bins",
        dest="high_bins",
        type=str,
        nargs="+",
        required=True,
        help="Bins summed into one map before the likelihood (e.g. 5 6).",
    )

    parser = argparse.ArgumentParser(
        description="ARU sensitivity study: Poisson draw -> smooth -> TS + significance."
    )
    subparsers = parser.add_subparsers(
        dest="subcommand", metavar="SUBCOMMAND", required=True
    )

    # HEALPix / fhit convention
    fhit_parser = subparsers.add_parser(
        "fhit-maps",
        help="HEALPix maptrees (fhit convention).",
        parents=[common],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    fhit_parser.add_argument(
        "--dec-min", type=float, required=True, help="FOV lower declination [deg]."
    )
    fhit_parser.add_argument(
        "--dec-max", type=float, required=True, help="FOV upper declination [deg]."
    )
    fhit_parser.add_argument(
        "--dec",
        dest="source_declination",
        type=float,
        default=None,
        help="Use a single PSF radius per bin, evaluated at this "
        "declination [deg], instead of a per-pixel radius map.",
    )
    fhit_parser.set_defaults(handler=_run_fhit)

    # LHAASO 2-D histogram convention
    lhaaso_parser = subparsers.add_parser(
        "lhaaso-maps",
        help="LHAASO 2-D (RA x Dec) histograms.",
        parents=[common],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    lhaaso_parser.add_argument(
        "--ndof",
        dest="ndof_eff",
        type=int,
        default=None,
        help="Effective DOF for the significance; default "
        "len(low_bins) + 1. Kept fixed across trials.",
    )
    lhaaso_parser.add_argument(
        "--dec-band-width",
        dest="dec_band_width",
        type=float,
        default=5.0,
        help="Width of the declination bands for max_sigma [deg].",
    )
    lhaaso_parser.add_argument(
        "--dec-edge-margin",
        dest="dec_edge_margin",
        type=float,
        default=BKG_EROSION_DEG,
        help="Margin removed at each FOV edge before building the "
        "declination bands [deg].",
    )
    lhaaso_parser.add_argument(
        "--src-radii",
        dest="src_pix_radii",
        type=int,
        nargs="+",
        default=None,
        help="Run the 2-D source finder (seed threshold "
        f"{SEARCH_THRESHOLD_SIGMA:g} sigma) on every trial map, once per "
        "source radius [pixels]; disabled if omitted.",
    )
    lhaaso_parser.add_argument(
        "--search-map",
        dest="search_map",
        choices=SEARCH_MAP_NAMES,
        nargs="+",
        default=["SIG"],
        help="Significance map(s) searched by the source finder in every trial: "
        "SIG (ARU), SIG_EXCESS and/or SIG_DEFICIT. The first one is also stored "
        "as max_sigma. The maxima of all TS and significance maps are stored in "
        "every case.",
    )
    lhaaso_parser.set_defaults(handler=_run_lhaaso)

    return parser


def main() -> None:
    """CLI entry point (``arutrials``): dispatch to the chosen convention."""
    parser = _build_parser()
    args = parser.parse_args()

    if not 0.0 < args.confidence_level < 1.0:
        parser.error("--cl must be in (0, 1)")

    args.outdir.mkdir(parents=True, exist_ok=True)

    set_num_threads(args.nworkers)
    logger.info(f"Will run smoothing with {get_num_threads()} workers")

    args.handler(args)
    logger.info("Done")
