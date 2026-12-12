"""Check the archived C4H4 model's root identities, occupations, and probe endpoint accounting."""

import csv
from pathlib import Path
import runpy

import pytest


def test_cbd_serialized_integrals_and_measurements() -> None:
    folder = Path(__file__).resolve().parents[1] / "examples/reactions"
    reference = runpy.run_path(str(folder / "cbd_prepare.py"))["reference"]
    with (folder / "results" / "cbd-probes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert {(int(r["seed"]), r["endpoint"]) for r in rows} == {(s, g) for s in range(2500, 2504) for g in ("R", "Q")}
    for label in ("R", "Q"):
        h, ref = reference(folder / f"CBD-{label}.FCIDUMP")
        assert h.shape == (36, 36)
        singlet = ref["levels"]["singlet"]
        triplet = ref["levels"]["triplet"]
        assert singlet["spin_square"] == pytest.approx(0, abs=1e-8)
        assert triplet["spin_square"] == pytest.approx(2)
        assert triplet["energy_Eh"] > singlet["energy_Eh"]
        occupations = singlet["occupations"]
        assert sum(occupations) == pytest.approx(4)
        if label == "Q":
            assert occupations[1:3] == pytest.approx([1, 1], abs=1e-7)
        for row in (r for r in rows if r["endpoint"] == label):
            assert float(row["fci_Eh"]) == pytest.approx(singlet["energy_Eh"], abs=1e-9, rel=0)
            assert [int(row[k]) for k in ("n_support", "probe_matvecs", "control_matvecs")] == [16, 3, 2]
