

<!-- toc -->

- [ARU-Like](#aru-like)
  * [Intro](#intro)
  * [Goal](#goal)
  * [Methodology](#methodology)
  * [Environment](#environment)
    + [Examples](#examples)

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
