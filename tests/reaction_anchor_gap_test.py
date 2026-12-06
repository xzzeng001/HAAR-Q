from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from haar_q.algorithms.reaction_anchor_gap import evaluate_anchor


def test_scalar_shift_resolves_a_positive_gap(tmp_path: Path) -> None:
    a, b = tmp_path / "A.FCIDUMP", tmp_path / "B.FCIDUMP"
    for path, offset in ((a, 0), (b, 0.2)):
        path.write_text(f"&FCI NORB=2,NELEC=2,MS2=0 /\n -1.0 1 1 0 0\n 1.0 2 2 0 0\n {offset} 0 0 0 0\n")
    result = evaluate_anchor(a, [b], rank=1, orbital_convention="identity")["targets"][0]
    assert result["target_actions"] == 1
    assert 0 < result["gap"]["lower_Eh"] <= 0.2 <= result["gap"]["upper_Eh"]
    assert result["gap"]["width_Eh"] < 1e-8


def test_molecular_anchor_target_gap_and_limits(tmp_path: Path) -> None:
    folder = Path(__file__).resolve().parents[1] / "examples/reactions"
    a, b = folder / "H3-r.FCIDUMP", folder / "H3-ts.FCIDUMP"
    report = evaluate_anchor(a, [b, a], rank=4, orbital_convention="fixed-site Lowdin")
    assert report["anchor"]["full_sector_dimension"] == report["anchor"]["hamiltonian_actions"] == 9
    assert len(report["targets"]) == 2
    ref = -1.571107300491 + 1.603865688945
    for item, truth in zip(report["targets"], (ref, 0), strict=True):
        assert item["target_actions"] == 4
        assert item["gap"]["lower_Eh"] <= truth <= item["gap"]["upper_Eh"]
        assert 0 <= item["gap"]["width_Eh"] <= item["one_action_gap"]["width_Eh"] + 1e-12
    assert report["targets"][1]["gap"]["width_Eh"] < 1e-8
    json.dumps(report, allow_nan=False)
    saved = tmp_path / "r.pth"
    torch.save(
        {
            "format": "haar-q-reaction-snapshot-v1",
            "orbital_convention": "fixed-site Lowdin",
            "sector": {"norb": 3, "nelec": 3, "ms2": 1},
            "seed": 2,
            "cycle": 3,
            "endpoints": {
                "R": {
                    "sha256": sha256(a.read_bytes()).hexdigest(),
                    "basis": torch.tensor([[7]], dtype=torch.uint8),
                    "amplitudes": torch.tensor([1j]),
                }
            },
        },
        saved,
    )
    enriched = evaluate_anchor(
        a, [b], rank=4, orbital_convention="fixed-site Lowdin", trial_snapshot=saved, trial_label="R"
    )
    item = enriched["targets"][0]
    assert item["target_actions"] == 5
    assert item["neural_gap"]["lower_Eh"] <= ref <= item["neural_gap"]["upper_Eh"]
    assert item["neural_gap"]["width_Eh"] <= item["gap"]["width_Eh"]
    with pytest.raises(ValueError, match="limit"):
        evaluate_anchor(a, [b], rank=2, orbital_convention="fixed", max_dimension=8)
    bad = tmp_path / "different.FCIDUMP"
    bad.write_text("&FCI NORB=3,NELEC=2,MS2=0 /\n")
    with pytest.raises(ValueError, match="sector"):
        evaluate_anchor(a, [bad], rank=2, orbital_convention="fixed")
    with pytest.raises(ValueError, match="rank"):
        evaluate_anchor(a, [b], rank=9, orbital_convention="fixed")
