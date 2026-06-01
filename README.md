

<!-- toc -->

- [ARU-Like](#aru-like)
  * [Intro](#intro)
  * [Goal](#goal)
  * [Methodology](#methodology)
  * [Environment](#environment)
    + [Build and install the project](#build-and-install-the-project)
    + [Run the code](#run-the-code)
    + [Examples](#examples)
    + [Generate a smoothed map](#generate-a-smoothed-map)
    + [Compute the skymap](#compute-the-skymap)

<!-- tocstop -->

# ARU-Like

## Intro

Looking for flaring activity in the TeV sky. This primarily focus on data from
wide-field-of-view experiments. This work is based on the Fermi All-sky Variability
Analaysis (FAVA). For more information on the analysis technique and/or results,
please refer to the [1FAV](https://iopscience.iop.org/article/10.1088/0004-637X/771/1/57)
and [2FAV](https://iopscience.iop.org/article/10.3847/1538-4357/aa8092) catalog papers.

## Goal

This aims to be a tool for the monitoring of the TeV gamma-ray sky with wide field-of-view
experiments (more documentation to be added later).

> [!CAUTION]
> This code is its alpha release and under heavy development.

## Methodology

Below is a simple breakdown of the overall project approach:

- Smoothing of long term and short term maps: signal maps are smoothed over
  with a top-hat corresponding to the 68% containment of the PSF, whereas the
  background is smoothed with a top-hat of 5 degrees in radius.
- The expected counts maps are obtained by using the ratio of short-term background
  and long-term counts to scale the signal maps.
- The TS maps are computed assuming the null hypothesis where the observed
  counts are from the steady stated emission. The alternative hypothesis
  assumes the observed counts are from the steady emission plus any
  flaring and transient activity.

## Environment

> [!NOTE]
> Eventually this will released, but for now clone the repo and run

Package can be installed with [pixi](https://pixi.prefix.dev/latest/) package manager
to handle all dependencies and ensure reproducible work environments

### Build and install the project

```bash
git clone -b dev git@github.com:LHAASO-SJTU/aru-like.git
cd aru-like
pixi install
pixi run build
pixi run install
```

### Run the code

When the environment is setup, you can run the `aru-like` tools within a **pixi** shell

```bash
pixi shell
```

### Examples

Examples are under development. So far, there is a cli showing how to perform the
top-hat smoothing.

> [!NOTE]
> The cli apps below are accessible from anywhere

```bash
smoothedmap --help # smooth maps
arumap --help # estimate TS/significance maps
arublind --help # perform blind search and return source candidates
```

### Generate a smoothed map

```python

import collections
import multiprocessing as mp
from pathlib import Path

import numpy as np
import typer
from tqdm import tqdm
from typing_extensions import Annotated

from aru_like.logging import logger
from aru_like.maptrees import load_maptree_data, save_smoothed_map
from aru_like.processing import get_fov_filter
from aru_like.response import get_psf_containment_radii
from aru_like.smoothing import bkg_top_hat, smooth_map
from aru_like.typing import SkyMapList, UnmaskedMaptreeContainer

experiment_fov_filter = get_fov_filter(
    declination_range_min, declination_range_max, nside=nside
)

logger.info("Reading maptree and response files")
maptree_metadata, maptree_data = load_maptree_data(maptree_infile)

# TODO: Generate an example that operates over different declination bands (this is
# not applicable for LHAASO, but it is the case for the HAWC experiment)
# Need to perform the declination matching with the psf containment for the HAWC PSF

# NOTE: for LHAASO the PSF is fit to the Crab, and this is used for all declination bins
# within the LHAASO FOV. In the case of HAWC, this is not the case, and the whole
# declination bin range must be computed

# a bit of prepartion to smooth the map
declination_containment = get_psf_containment_radii(
    Path(response_infile), source_declination=source_declination
)
# NOTE: the smoothing for background maps is 5 degrees and it is the same for all bins
# so we only need one instance of it

# bkg_containment = np.deg2rad(np.full(pixel_map.size, 5))
bkg_containment = bkg_top_hat(5, nside)

# store the smoothed map data

data_smoothed_maps: SkyMapList = {}
bkg_smoothed_maps: SkyMapList = {}
for bin_id in tqdm(
    list(maptree_data.keys()),
    total=len(list(maptree_data.keys())),
    desc="Smoothing data map",
):
    data_smoothed_maps[bin_id] = smooth_map(
        maptree_data[bin_id]["data"],
        psf_containment_radii=np.deg2rad(declination_containment[bin_id]),
        experiment_fov_filter=experiment_fov_filter,
        nworkers=nworkers if nworkers is not None else mp.cpu_count(),
    )

for bin_id in tqdm(
    list(maptree_data.keys()),
    total=len(list(maptree_data.keys())),
    desc="Smoothing bkg map",
):
    bkg_smoothed_maps[bin_id] = smooth_map(
        maptree_data[bin_id]["bkg"],
        psf_containment_radii=bkg_containment,
        experiment_fov_filter=experiment_fov_filter,
        nworkers=nworkers if nworkers is not None else mp.cpu_count(),
    )

smoothed_data: UnmaskedMaptreeContainer = collections.OrderedDict(
    {
        bin_id: {
            "data": data_smoothed_maps[bin_id],
            "bkg": bkg_smoothed_maps[bin_id],
        }
        for bin_id in maptree_data.keys()
    }
)

logger.info("Saving smoothed")
save_smoothed_map(
    list(smoothed_data.keys()),
    Path(maptree_infile).stem,
    maptree_metadata,
    smoothed_data,
    experiment_fov_filter=experiment_fov_filter,
    outdir=outdir,
)
```

### Compute the skymap

```python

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

low_fhit_bins = ...
high_fhit_bins = ...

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
    skymap_type="significance",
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
```
