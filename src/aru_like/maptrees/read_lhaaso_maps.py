from pathlib import Path

import healpy as hp
import uproot as up

from astropy.wcs import WCS
from reproject import reproject_to_healpix

from ..typing import MaptreeMetadataContainer, ndarrf64

def load_lhaasomap_metadata(dailymap_path:Path) -> MaptreeMetadataContainer:
    import re
    from astropy import units as u

    with up.open(dailymap_path, handler=up.MemmapSource) as f:
        sday = u.sday.to(u.s)
        # This part is to get the bins
        analysis_bins: list[int] = sorted(
            int(m.group(1))
            for k in f.keys()
            if (m := re.match(r"hon_(\d+)(?:;\d+)?$", k))
        )

        # The nside is hardcoded, 
        # because we will reproject from a TH2D to skymaps
        outmaptree_metadata = MaptreeMetadataContainer(
            nside=1024,
            ntransits=f["map_header"]["Ltime"].array(library="np")[0]/sday,
            startmjd=f["map_header"]["MJD0"].array(library="np")[0],
            stopmjd=f["map_header"]["MJD1"].array(library="np")[0],
            analysis_bins=analysis_bins
        )

    return outmaptree_metadata

def load_lhaasomap_data(dailymap_path: Path, bin_id: str) -> ndarrf64:
    """Read the observed and background count skymaps for a single fhit bin from a
    ROOT maptree file.

    Applies the same bin-name normalisation as :func:`load_maptree_metadata`: tries
    the zero-padded key (e.g. ``nHit01``) first, and falls back to the raw ``bin_id``
    string when zero-padding is not used in the file.

    :param dailymap_path: path to the short-term maptree in ROOT format
    :param bin_id: fhit analysis bin identifier (e.g. ``"1"`` or ``"GP"``); must
        match an entry in the ``hon_*`` array of the file
    :return: ``(data_map)`` — observed counts skymap
        as flat HEALPix arrays of length ``hp.nside2npix(nside)``
    """
    n_ra, n_dec = 3600, 1800
    wcs_2d = WCS(naxis=2)
    wcs_2d.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    wcs_2d.wcs.cunit = ["deg", "deg"]

    # Reference pixel = geometric center of the array, in FITS (1-based) coords
    wcs_2d.wcs.crpix = [n_ra / 2 + 0.5, n_dec / 2 + 0.5]
    wcs_2d.wcs.crval = [180.0, 0.0]
    wcs_2d.wcs.cdelt = [+0.1, +0.1]

    with up.open(dailymap_path, handler=up.MemmapSource) as f:

        data_histo = f[f"hon_{bin_id}"].to_numpy()[0]
        acceptance = f[f"hoff_{bin_id}"].to_numpy()[0]
        livetime   = f["map_header"]["Ltime"].array(library="np")[0]
        exposure   = acceptance*livetime

        data_map,_ = reproject_to_healpix(
            (data_histo.T, wcs_2d),
            'icrs',
            nside=1024,
            order='bilinear',
            nested=False,
        )

        exposure_map,_ = reproject_to_healpix(
            (exposure.T, wcs_2d),
            'icrs',
            nside=1024,
            order='bilinear',
            nested=False,
        )

    return data_map,exposure_map
