"""Type aliases and metadata containers shared across the maptree pipeline.

This module defines the array type aliases used by the smoothing and map
loading code, plus two frozen dataclasses that carry PSF containment
information and maptree metadata between steps.
"""

import collections
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

type ndarrf64 = NDArray[np.float64]
type ndarri64 = NDArray[np.int64]
type ndarrbool = NDArray[np.bool_]
type ExpCountsMaptreeContainer = collections.OrderedDict[str, ndarrf64]
type MaptreeContainer = collections.OrderedDict[str, dict[str, ndarrf64]]


@dataclass(frozen=True)
class PsfContainmentContainer:
    """PSF 68 percent containment radii indexed by declination bin.

    Instances are produced by the PSF containment helpers and consumed by
    :func:`save_smoothed_map` when it builds a per-pixel radius map.

    :ivar upper_edges: upper declination boundary of each band, in radians.
        One entry per band.
    :vartype upper_edges: numpy.ndarray
    :ivar lower_edges: lower declination boundary of each band, in radians.
        One entry per band, aligned with ``upper_edges``.
    :vartype lower_edges: numpy.ndarray
    :ivar dec_bin_containment_map: containment radii keyed by analysis bin.
        Each value is an array with one entry per declination band, ordered
        to match ``lower_edges`` and ``upper_edges``.
    :vartype dec_bin_containment_map: collections.OrderedDict
    """

    upper_edges: ndarrf64
    lower_edges: ndarrf64
    dec_bin_containment_map: collections.OrderedDict


@dataclass(frozen=True)
class MaptreeMetadataContainer:
    """Metadata describing a processed maptree.

    Instances travel with the map arrays through the smoothing, writing, and
    reading steps, and are serialized as attributes on the ``maptree`` group
    of the output HDF5 file.

    :ivar nside: HEALPix resolution parameter of the map.
    :vartype nside: int
    :ivar ntransits: number of transits that contributed to the map.
    :vartype ntransits: float
    :ivar startmjd: start of the observation window, in MJD.
    :vartype startmjd: float
    :ivar stopmjd: end of the observation window, in MJD.
    :vartype stopmjd: float
    :ivar analysis_bins: ordered list of analysis bin identifiers present in
        the maptree.
    :vartype analysis_bins: list[str]
    """

    nside: int  # HEALPix nside
    ntransits: float
    startmjd: float
    stopmjd: float
    analysis_bins: list[str]
