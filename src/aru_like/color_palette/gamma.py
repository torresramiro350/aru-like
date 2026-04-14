import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap


def lhaaso_color_scheme(ncolors: int = 256) -> LinearSegmentedColormap:
    colors = ["#010118", "#0001A4", "#FF3201", "#FEFF44", "#FFFEEF"]

    # Create a LinearSegmentedColormap
    return mcolors.LinearSegmentedColormap.from_list("custom_cmap", colors, N=ncolors)


def gamma_color_map(ncolors: int = 256) -> LinearSegmentedColormap:
    """Blue/purple/red/yellow color map used by Fermi, H.E.S.S., VERITAS, etc.

    :param ncolors: number of colors in the palette
    :return: new gamma color map
    """
    cdict: dict[str, list[tuple[float, ...]]] = {
        "red": [
            (0.00, 0, 0),
            (0.23, 0, 0),
            (0.47, 0.3, 0.3),
            (0.70, 1, 1),
            (0.94, 1, 1),
            (1.00, 1, 1),
        ],
        "green": [
            (0.00, 0, 0),
            (0.23, 0, 0),
            (0.47, 0.1, 0.1),
            (0.70, 0, 0),
            (0.94, 1, 1),
            (1.00, 1, 1),
        ],
        "blue": [
            (0.00, 0.25, 0.25),
            (0.23, 0.55, 0.55),
            (0.47, 0.85, 0.85),
            (0.70, 0, 0),
            (0.94, 0, 0),
            (1.00, 0.875, 0.875),
        ],
    }

    newcm = mpl.colors.LinearSegmentedColormap("gammaColorMap", cdict, ncolors)  # pyright: ignore

    return newcm
