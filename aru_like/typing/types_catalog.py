import collections

import numpy as np
from numpy.ma import MaskedArray
from numpy.typing import NDArray

type MaskedSkyMap = MaskedArray[np.float64, np.bool_]
type ndarrf64 = NDArray[np.float64]
type ndarri64 = NDArray[np.int64]
type ndarrbool = NDArray[np.bool_]
type SkyMapList = dict[str, ndarrf64 | ndarri64]
type UnmaskedMaptreeContainer = collections.OrderedDict[str, SkyMapList]
type SkyMapContainer = collections.OrderedDict[str, MaskedSkyMap]
type MaptreeContainer = collections.OrderedDict[str, SkyMapContainer]
type MaptreeMetadataContainer = collections.OrderedDict[str, float]
type PsfContainmentContainer = collections.OrderedDict[tuple[int, str] | str, float]
