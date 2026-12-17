"""Regression checks for the saddle replay and the paired input contract."""

from pathlib import Path
import runpy

import pytest


def test_support_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    folder = Path(__file__).resolve().parents[1] / "examples/reactions"
    monkeypatch.syspath_prepend(str(folder))
    mod = runpy.run_path(str(folder / "h3_support.py"))
    for k, better, hits in [(6, 4, 0), (8, 14, 0), (9, 22, 5)]:
        rows = mod["records"](f"h3-saddle-k{k}.csv" if k < 9 else "h3-saddle-probes.csv")
        first, second = mod["replay"](k, rows[::-1])
        assert (first["improved"], first["hits"]) == (better, hits)
        assert first["barrier"] == "TS-R" and second["barrier"] == "TS-P"
        assert first["joint_misses_at_12"] == first["residual_misses_at_12"] == 12 - hits
        with pytest.raises(ValueError, match="Incomplete"):
            mod["replay"](k, rows[:-1])
        with pytest.raises(ValueError, match="duplicate"):
            mod["replay"](k, rows + [rows[0]])
        with pytest.raises(ValueError, match="nonnegative"):
            mod["lowering"](dict(rows[0], in_gain_Eh="nan"))
