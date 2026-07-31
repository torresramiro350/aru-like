import collections

import numpy as np
from numpy.typing import NDArray

type ndarrf64 = NDArray[np.float64]
type ndarri64 = NDArray[np.int64]
type ndarrbool = NDArray[np.bool_]
type ExpCountsMaptreeContainer = collections.OrderedDict[str, ndarrf64]
type MaptreeContainer = collections.OrderedDict[str, dict[str, ndarrf64]]
type MaptreeMetadataContainer = collections.OrderedDict[str, float | list[str]]
type PsfContainmentContainer = collections.OrderedDict[str, float | ndarrf64]
