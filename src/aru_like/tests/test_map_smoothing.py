"""CLI smoke tests for ``smoothedmap`` (``aru_like.scripts.map_smoothing``).

The ``save_smoothed_map*`` writers are tested in ``test_iomaps.py``; here they are
replaced by recorders to check the argument wiring of each sub-command.
"""

import sys

import pytest

import aru_like.scripts.map_smoothing as map_smoothing


@pytest.mark.parametrize(
    ("argv", "writer"),
    [
        (["fhit-maps", "day.root", "resp.root"], "save_smoothed_map"),
        (
            ["energy-maps", "day.fits.gz", "--psf-radius", "0.5"],
            "save_smoothed_map_energy",
        ),
        (["lhaaso-maps", "day.root", "resp.root"], "save_smoothed_map_lhaaso"),
    ],
)
def test_subcommand_calls_writer_with_outfile(tmp_path, monkeypatch, argv, writer):
    calls = []
    monkeypatch.setattr(
        map_smoothing, writer, lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(
        sys, "argv", ["smoothedmap", *argv, "--outdir", str(tmp_path / "out")]
    )

    map_smoothing.main()

    assert len(calls) == 1
    args, kwargs = calls[0]
    outfile = kwargs.get("outfile_path", args[2] if len(args) > 2 else None)
    assert outfile == tmp_path / "out" / "day_smoothed.hd5"
    assert outfile.parent.is_dir()
