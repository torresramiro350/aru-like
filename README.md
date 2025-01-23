<!-- toc -->

- [ARU-Like](#aru-like)
  - [Intro](#intro)
  - [Methodology](#methodology)
  - [Environment](#environment)
    - [Examples](#examples)

<!-- tocstop -->

# ARU-Like

## Intro

Looking for flaring activity in the TeV sky. This primarily focus on data from
wide-field-of-view experiments

## Methodology

Below is a simple breakdown of the overall project approach:

- Smoothing of long term and short term maps: signal maps are smoothed over
  with a top-hat corresponding to the 68% containment of the PSF, whereas the
  background is smoothed with a top-hat of 5 degrees in radius.
- The expected counts maps are obtained by using the ratio of short-term background
  and long-term counts to scale the signal maps.
- The TS maps are computed following the definitions described in the ts_maps.py module

## Environment

> [!CAUTION]
> This code is its alpha release and under heavy development.

Package can be installed via `pip`. Built using [uv](https://docs.astral.sh/uv/).

> [!NOTE]
> Eventually this will released, but for now clone the repo and run

```bash
uv pip install .
```

<!-- ```bash -->
<!-- uv pip install git+https://github.com/LHAASO-SJTU/aru-like.git -->
<!-- ``` -->

#### Examples

Examples are under development. So far, there is a cli showing how to perform the
top-hat smoothing.

> [!NOTE]
> The cli apps below are accessible from anywhere

```bash
smoothedmap --help
arumap --help
```
