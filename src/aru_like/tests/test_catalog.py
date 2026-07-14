import pytest
import yaml

from aru_like.catalogs.catalog import retrieve_sources


@pytest.fixture
def catalog_file(tmp_path):
    data = {
        "targets": [
            {"name": "Crab", "ra": 83.63, "dec": 22.01},
            {"name": "Mrk421", "ra": 166.11, "dec": 38.21},
        ]
    }
    path = tmp_path / "catalog.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return path


class TestRetrieveSources:
    def test_parses_names_and_positions(self, catalog_file):
        names, ras, decs = retrieve_sources(catalog_file)
        assert names == ["Crab", "Mrk421"]
        assert ras == [83.63, 166.11]
        assert decs == [22.01, 38.21]

    def test_empty_targets_list(self, tmp_path):
        path = tmp_path / "empty.yaml"
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump({"targets": []}, f)
        names, ras, decs = retrieve_sources(path)
        assert names == []
        assert ras == []
        assert decs == []
