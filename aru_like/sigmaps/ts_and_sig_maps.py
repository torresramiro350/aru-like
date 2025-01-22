import collections
from pathlib import Path

import healpy as hp
import numpy as np
from numpy.ma import MaskedArray
from scipy.stats import chi2, norm, poisson

from ..logging import get_logger
from ..typing import SkyMapContainer, ndarrbool, ndarrf64

# from types_catalog import SkyMapContainer, ndarrbool, ndarrf64
# logging.config.fileConfig("logging.conf")
# logger = logging.getLogger("ARUCatalog")

logger = get_logger(__name__)


def get_loglike_map(
    expected_obs_map: MaskedArray, short_term_map: ndarrf64, fov_mask: ndarrbool
) -> tuple[MaskedArray, ...]:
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

    short_term_map_masked: MaskedArray = hp.ma(short_term_map)
    short_term_map_masked.mask = fov_mask

    null_hypothesis = np.log(poisson.pmf(short_term_map_masked, expected_obs_map))  # pyright: ignore
    alternative_hypothesis = np.log(
        poisson.pmf(short_term_map_masked, short_term_map_masked)
    )  # pyright: ignore

    null_hypothesis: MaskedArray = hp.ma(null_hypothesis)
    null_hypothesis.mask = fov_mask

    alternative_hypothesis: MaskedArray = hp.ma(alternative_hypothesis)
    alternative_hypothesis.mask = fov_mask

    return null_hypothesis, alternative_hypothesis


def get_ts_map(
    null_hyp_maps: SkyMapContainer,
    alt_hyp_maps: SkyMapContainer,
    analysis_bins: list[str],
    fov_mask: ndarrbool,
) -> MaskedArray:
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

    bin_id = list(null_hyp_maps.keys())[0]

    # todo: perform operations over all analysis bins
    null_hyp_tot = np.zeros_like(null_hyp_maps[bin_id].data, dtype=float)
    alt_hyp_tot = np.zeros_like(null_hyp_maps[bin_id].data, dtype=float)

    for binid in tqdm(analysis_bins, total=len(analysis_bins), desc="Evaluating TS"):
        null_hyp_tot += null_hyp_maps[binid]
        alt_hyp_tot += alt_hyp_maps[binid]

    alt_hyp_tot = hp.ma(alt_hyp_tot)
    null_hyp_tot = hp.ma(null_hyp_tot)

    alt_hyp_tot.mask = fov_mask
    null_hyp_tot.mask = fov_mask

    llratio: MaskedArray = -2 * (null_hyp_tot - alt_hyp_tot)
    llratio = hp.ma(llratio)
    llratio.mask = fov_mask

    return llratio


def get_significance_map(
    llratio: MaskedArray,
    mask: ndarrbool,
    ndof_eff: int = 22,
    low_ts_threshold: float = 110,
    high_threshold: float = 1200,
) -> MaskedArray:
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

    low_ts_regime = llratio.filled() <= low_ts_threshold
    mid_ts_regime = (llratio.filled() > low_ts_threshold) & (
        llratio.filled() <= high_threshold
    )
    high_ts_regime = llratio.filled() > high_threshold

    # let's get an array to fill the values
    significance = np.zeros_like(llratio)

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

    significance = hp.ma(significance)
    significance.mask = mask

    return significance


def save_processed_map(
    processed_map: MaskedArray,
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
