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
    """Holds data from the PSF with the 68% containment radii per declination
    bin

    :param upper_edges: Lower boundaries for declination bands.
    :param lower_edges: Upper boundaries for declination bands.
    :param dec_bin_containment_map: Map of containment radii per bin,
                                    per declination band.
    """

    upper_edges: ndarrf64
    lower_edges: ndarrf64
    dec_bin_containment_map: collections.OrderedDict


@dataclass(frozen=True)
class MaptreeMetadataContainer:
    """Store the metadata of processed map

    :param nside: HEALPix nside of map
    :param ntransits: Number of transits per map
    :param startmjd: Starting observation time [MJD]
    :param stopmjd: Stopping observation time [MJD]
    :param analysis_bins: Analysis bins
    """

    nside: int  # HEALPix nside
    ntransits: float
    startmjd: float
    stopmjd: float
    analysis_bins: list[str]
