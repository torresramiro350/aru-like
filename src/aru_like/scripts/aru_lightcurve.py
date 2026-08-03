import argparse
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.io import fits

from aru_like.light_curve import generate_light_curve


def main() -> None:
    parser = argparse.ArgumentParser(
        "Generate a TS/significance curve",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--skymaps-path", nargs="*", help="Path to TS/significance maps")
    parser.add_argument(
        "--outdir", type=Path, help="Output directory where to save figures"
    )
    parser.add_argument("--ra", type=float, help="RA (J2000) coordinate")
    parser.add_argument("--dec", type=float, help="Dec (J2000) coordinate")

    args = parser.parse_args()

    if args.outdir is not None:
        outpath = args.outdir
    else:
        outpath = Path.cwd()

    sigmaps_vals = []
    mjd_vals = []
    theta = np.deg2rad(90 - args.dec)
    phi = np.deg2rad(args.ra)
    pix_id = hp.ang2pix(args.nside, theta, phi, nest=False)
    for skymap_path in args.skymaps_path:
        skymap = hp.read_map(skymap_path)
        sigmaps_vals.append(skymap[pix_id])

        with fits.open(skymap_path) as iohdu:
            obs_time = iohdu[0].header["STOPMJD"]
            mjd_vals.append(obs_time)

    fig = generate_light_curve(np.array(sigmaps_vals), np.array(mjd_vals))

    fig.savefig(outpath / "sig_curve.png", dpi=300)


if __name__ == "__main__":
    main()
