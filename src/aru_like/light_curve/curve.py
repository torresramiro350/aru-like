import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..typing import ndarrf64


def generate_light_curve(
    significance_series: ndarrf64, time_series: ndarrf64, threshold: float = 5
) -> Figure:
    """
    Generate a time series curve for observation periods

    :param significance_series: Significance series sorted by time
    :param time_series: Observation times [MJD]
    :param threshold: Threshold for flare reporting
    :return: matplotlib figure with light curve per sky direction
    """
    fig, ax = plt.subplots()
    above_threshold = significance_series > threshold
    ax.scatter(
        significance_series[above_threshold],
        time_series[above_threshold],
        color="red",
        format="X",
        label=f"Flares >{threshold}" + r"$\sigma$",
    )

    ax.scatter(
        significance_series[~above_threshold],
        time_series[~above_threshold],
        color="gray",
        format="o",
    )

    ax.set_ylabel(r"$\sigma$")
    ax.set_xlabel("Time [MJD]")
    return fig
