

<!-- toc -->

- [ARU-Like](#aru-like)
  * [Intro](#intro)
  * [Goal](#goal)
  * [Methodology](#methodology)
  * [Environment](#environment)
    + [Examples](#examples)
    + [Generate a smoothed map](#generate-a-smoothed-map)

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

> [!CAUTION]
> This code is its alpha release and under heavy development.

Package can be installed via `pip`. Built using [uv](https://docs.astral.sh/uv/).

> [!NOTE]
> Eventually this will released, but for now clone the repo and run

<!-- ```bash -->
<!-- uv pip install git+https://github.com/LHAASO-SJTU/aru-like.git -->
<!-- ``` -->

```bash
git clone git@github.com:LHAASO-SJTU/aru-like.git
cd aru-like
uv pip install .
```

### Examples

Examples are under development. So far, there is a cli showing how to perform the
top-hat smoothing.

> [!NOTE]
> The cli apps below are accessible from anywhere

```bash
smoothedmap --help
arumap --help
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
# pixel_map = np.arange(hp.nside2npix(nside))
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
