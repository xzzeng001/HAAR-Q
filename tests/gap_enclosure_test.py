from pathlib import Path
import runpy

import pytest


def test_ground_energy_difference_enclosure_uses_the_orbital_map(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples/reactions"
    interval = runpy.run_path(str(examples / "gap_enclosure.py"))["interval"]
    lo, hi = interval(examples / "H3-r.FCIDUMP", examples / "H3-p.FCIDUMP", [2, 1, 0])
    assert abs(lo) + abs(hi) < 1e-10
    lo, hi = interval(examples / "H3-r.FCIDUMP", examples / "H3-s.FCIDUMP")
    assert lo < 0.032794689485 < hi
    with pytest.raises(ValueError, match="exactly once"):
        interval(examples / "H3-r.FCIDUMP", examples / "H3-s.FCIDUMP", [0, 0, 2])

    # A fully spin-polarized one-electron sector has no beta contribution and no pairs.
    header = "&FCI NORB=2,NELEC=1,MS2=1,\n &END\n"
    left, right = tmp_path / "a", tmp_path / "b"
    left.write_text(header + "0 0 0 0 0\n")
    right.write_text(header + "-1 1 1 0 0\n4 2 2 0 0\n2 0 0 0 0\n")
    assert interval(left, right) == pytest.approx((1.0, 6.0))
