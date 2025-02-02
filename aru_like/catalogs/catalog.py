from pathlib import Path

import yaml


def retrieve_sources(catalog_file: Path) -> tuple[list[str], list[float], list[float]]:
    """Load and organizes the information from a file with list of target sources

    :param catalog_file: yaml file
    :return: tuple of source names, and the sky positions

    Note: the current supported structure is the one below. A list which contains a
    dictinary with source name, and sky positions per entry.
    >>> source = catalog_data["targets"][0]
    >>> sourcename = source["name"]
    >>> source_ra = source["ra"]
    >>> source_dec = source["dec"]
    """

    source_names: list[str] = []
    source_ras: list[float] = []
    source_decs: list[float] = []

    with open(catalog_file, "r", encoding="utf-8") as iocat:
        catalog_data = yaml.safe_load(iocat)
        source_info = catalog_data["targets"]
        for source in source_info:
            source_names.append(source["name"])
            source_ras.append(source["ra"])
            source_decs.append(source["dec"])

    return source_names, source_ras, source_decs
