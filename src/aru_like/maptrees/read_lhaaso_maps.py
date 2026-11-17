from pathlib import Path

import numpy as np
import uproot as up
from astropy.wcs import WCS

from ..typing import LHAASOMetadataContainer, ndarrf64

def load_lhaasomap_metadata(dailymap_path:Path) -> LHAASOMetadataContainer:
    import re

    from astropy import units as u

    with up.open(dailymap_path, handler=up.MemmapSource) as f:
        sday = u.sday.to(u.s)
        # This part is to get the bins
        analysis_bins: list[str] = sorted(
            (
                m.group(1)
                for k in f.keys()
                if (m := re.match(r"hon_(\d+)(?:;\d+)?$", k))
            ),
            key=int,
        )
        
        header = f.get("map_header") or f.get("Map_header")
        data = f["hon_0"]
        dec_min_deg = -20.
        dec_max_deg = 80.
        dec_centers = data.axes[1].centers()
        ra_centers = data.axes[0].centers()
        band = (dec_centers >= dec_min_deg) & (dec_centers <= dec_max_deg)
        mask = np.zeros((ra_centers.size,dec_centers.size), dtype=bool)
        mask[:, band] = True

        outmaptree_metadata = LHAASOMetadataContainer(
            nbins_ra=data.axes[0].centers().size,
            nbins_dec=data.axes[1].centers().size,
            ra_centers=ra_centers,
            dec_centers=dec_centers,
            dec_fov_min=-20.,
            dec_fov_max=80.,
            ntransits=header["Ltime"].array(library="np")[0]/sday,
            startmjd=header["MJD0"].array(library="np")[0],
            stopmjd=header["MJD1"].array(library="np")[0],
            ra_width=data.axes[0].width,
            dec_width=data.axes[1].width,
            ra_range=[data.axes[0].low,data.axes[0].high],
            dec_range=[data.axes[1].low,data.axes[1].high],
            analysis_bins=analysis_bins,
            mask=mask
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
    with up.open(dailymap_path, handler=up.MemmapSource) as f:
        data_map = f[f"hon_{bin_id}"].values()
        bkg_map  = f[f"hbkg_{bin_id}"].values()

    return data_map, bkg_map
