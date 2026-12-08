
# ARU-Like

<!--toc:start-->
- [ARU-Like](#aru-like)
  - [Intro](#intro)
  - [Goal](#goal)
  - [ARU in action](#aru-in-action)
  - [Methodology](#methodology)
  - [Environment](#environment)
    - [Build and install the project](#build-and-install-the-project)
    - [Lint, format, type check](#lint-format-type-check)
    - [Run the code](#run-the-code)
<!--toc:end-->

## Intro

Looking for flaring activity in the TeV sky. Focus is wide-field-of-view
experiments: HAWC, LHAASO. Method follows Fermi All-sky Variability
Analysis (FAVA). See the [1FAV](https://iopscience.iop.org/article/10.1088/0004-637X/771/1/57)
and [2FAV](https://iopscience.iop.org/article/10.3847/1538-4357/aa8092) catalog papers.

[![codecov](https://codecov.io/gh/torresramiro350/aru-like/graph/badge.svg?token=OEQHWAIOPI)](https://codecov.io/gh/torresramiro350/aru-like)
[![CI](https://github.com/torresramiro350/aru-like/actions/workflows/ci.yml/badge.svg)](https://github.com/torresramiro350/aru-like/actions/workflows/ci.yml)

## Goal

Monitor the TeV gamma-ray sky. Target wide-field-of-view experiments.
More documentation to come later.

## ARU in action

ARU was used to select periods of high-emission for flaring episodes of Markarian 421 in HAWC data.
For more details see: [arxiv:2605.23107](https://arxiv.org/abs/2605.23107).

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
> aru-like is not yet published on PyPI or conda-forge. Install it from source
> as described below.

Package can be installed with [pixi](https://pixi.prefix.dev/latest/) package manager
to handle all dependencies and ensure reproducible work environments

### Build and install the project

```bash
git clone https://github.com/torresramiro350/aru-like.git
cd aru-like
pixi install
pixi run build
pixi run install
```

Other useful pixi tasks:

```bash
pixi run dev     # build + install in one step
pixi run test    # run the test suite
pixi run clean   # remove build artifacts
```

### Lint, format, type check

```bash
pixi run -e dev ruff check src/    # lint
pixi run -e dev ruff format src/   # format
pixi run -e dev ty check src/      # type check
```

### Run the code

When the environment is setup, you can run the `aru-like` tools within a **pixi** shell

```bash
pixi shell
```

The CLI apps below are then accessible from anywhere:

```bash
smoothedmap --help  # top-hat smooth maptrees
arumap --help       # compute TS and significance sky maps
arublind --help     # blind source search on significance maps
arutrials --help    # Monte Carlo trial generator
```

## Citation

If you use aru-like in your work, please cite the paper below
(also available as [CITATION.cff](CITATION.cff)):

```bibtex
@article{HernándezCadena:2025jB,
  author = "Hernández Cadena, Sergio  and  Torres Escobedo, Ramiro  and  Zhou, Hao",
  title = "{A preliminary All-sky search of Flaring and transient in the TeV gamma-ray sky observed by HAWC}",
  doi = "10.22323/1.501.0674",
  journal = "PoS",
  year = 2025,
  volume = "ICRC2025",
  pages = "674"
}
```

## License

aru-like is released under the [BSD 3-Clause License](LICENSE).

The compiled extension (`src/top_hat_smooth.cpp`) links against
[HEALPix C++](https://healpix.sourceforge.io/), which is licensed under
GPL-2.0-or-later. Binary distributions that include this extension
(wheels, conda packages, installed builds) are therefore subject to the
terms of the GPL.
