import matplotlib

matplotlib.use("Agg")

import collections

import healpy as hp
import numpy as np
import pytest

from aru_like.processing import get_fov_filter

NSIDE = 8


@pytest.fixture
def nside() -> int:
    return NSIDE


@pytest.fixture
def fov_mask(nside):
    """True = outside FOV, per healpy masking convention."""
    return get_fov_filter(min_dec_range=-20.0, max_dec_range=20.0, nside=nside)


@pytest.fixture
def in_fov(fov_mask):
    return ~fov_mask


@pytest.fixture
def maptree_factory(in_fov):
    """Factory for a synthetic {bin_id: counts_map} maptree, UNSEEN outside FOV."""

    def _factory(bin_ids, lam=5.0, seed=0):
        rng = np.random.default_rng(seed)
        maptree = collections.OrderedDict()
        for bin_id in bin_ids:
            m = np.full(in_fov.size, hp.UNSEEN, dtype=np.float64)
            m[in_fov] = rng.poisson(lam, size=int(in_fov.sum()))
            maptree[bin_id] = m
        return maptree

    return _factory
