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
class LHAASOPSFContainer:
    """Holds data from the PSF with the 68% containment radii per declination
    bin

    :param dec_bin_containment_map: Map of containment radii per bin,
                                    per declination band.
    """

    dec_bin_containment_map: collections.OrderedDict


@dataclass(frozen=True)
class LHAASOMetadataContainer:
    """Store the metadata of processed map

    :param nbins_ra: number of RA bins
    :param nbins_dec: number of dec bins
    :param ntransits: Number of transits per map
    :param startmjd: Starting observation time [MJD]
    :param stopmjd: Stopping observation time [MJD]
    :param ra_bsize: Size of the bins in RA
    :param dec_bsize: Size of the bins in DEC
    :param ra_range: Right Ascension range used in the map
    :param dec_range: Declination range used in the map
    :param analysis_bins: Analysis bins
    """

    nbins_ra: int
    nbins_dec: int
    ra_centers: list[float]
    dec_centers: list[float]
    ntransits: float
    startmjd: float
    stopmjd: float
    ra_width: float
    dec_width: float
    dec_fov_min: float
    dec_fov_max: float
    ra_range: list[float]
    dec_range: list[float]
    analysis_bins: list[str]
    mask: ndarrbool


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
