"""Numerical and molecular checks for the bounded classical energy-difference control."""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("pyscf")

from haar_q.algorithms.reaction_cipsi import CipsiSettings, _select, run_study


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "reactions"


def test_deterministic_energy_selection_and_pt2_stop() -> None:
    # The weaker coupling on row 1 has larger energy benefit than the one on row 2.
    h = np.array([[0.0, 0.5, 1.0], [0.5, 1.0, 0.1], [1.0, 0.1, 8.0]])

    def run(settings: CipsiSettings) -> dict:
        return _select(h.diagonal(), lambda v: h @ v, 4.0, settings)

    first = run(CipsiSettings(3, batch_size=1, pt2_target=0.38))
    assert first["stop_reason"] == "pt2_target" and first["pt2_target_met"]
    assert first["ritz_Eh"] == 4.0
    assert first["pt2_Eh"] == pytest.approx(-0.375)
    full = run(CipsiSettings(3, batch_size=1))
    assert full["history"][0]["added_addresses"] == [1]
    assert full["ritz_Eh"] == pytest.approx(np.linalg.eigvalsh(h)[0] + 4)
    assert full["pt2_Eh"] == 0 and full["stop_reason"] == "full_space"
    assert np.all(np.diff([x["ritz_Eh"] for x in full["history"]]) <= 1e-13)
    capped = run(CipsiSettings(1, pt2_target=1e-6))
    assert capped["stop_reason"] == "support_cap" and not capped["pt2_target_met"]
    with pytest.raises(ValueError, match="max_matvecs"):
        run(CipsiSettings(3, max_matvecs=1))


def test_intruder_denominators_are_promoted_and_never_report_false_convergence() -> None:
    h = np.array([[0.0, 0.2, 0.7], [0.2, 0.0, 0.0], [0.7, 0.0, 1.0]])
    cap = _select(h.diagonal(), lambda v: h @ v, 0.0, CipsiSettings(1, pt2_target=10.0))
    assert cap["history"][0]["intruders"] == 1
    assert cap["pt2_Eh"] is cap["corrected_Eh"] is None
    assert cap["pt2_target_met"] is False
    more = _select(h.diagonal(), lambda v: h @ v, 0.0, CipsiSettings(3, batch_size=1, pt2_target=10.0))
    assert more["history"][0]["added_addresses"] == [1]
    assert more["stop_reason"] == "pt2_target" and more["pt2_Eh"] < 0


@pytest.mark.parametrize(
    ("name", "cap", "contrast", "expected"),
    [
        ("h3-saddle", 9, "forward_barrier", 0.032758388454),
        ("hcn-hnc", 100, "isomerization", 0.030120339738),
    ],
)
def test_real_fcidump_offsets_and_full_sector_controls(name: str, cap: int, contrast: str, expected: float) -> None:
    result = run_study(EXAMPLES / (name + ".yaml"), CipsiSettings(cap, batch_size=50))
    delta = result["contrasts"][contrast]
    assert delta["ritz_Eh"] == pytest.approx(expected, abs=2e-10)
    assert delta["corrected_Eh"] == delta["ritz_Eh"] and delta["pt2_Eh"] == 0
    for endpoint in result["endpoints"].values():
        assert endpoint["stop_reason"] == "full_space" and endpoint["matvecs"] > 0
        assert len(endpoint["sha256"]) == 64
        assert endpoint["selected_addresses"] == list(range(cap))


def test_sector_budget_and_invalid_targets() -> None:
    for options in [{"max_dimension": 10}, {"max_memory_mib": 1}]:
        with pytest.raises(ValueError, match="limits"):
            run_study(EXAMPLES / "hcn-hnc-valence.yaml", CipsiSettings(2, **options))
    with pytest.raises(ValueError, match="PT2"):
        CipsiSettings(2, pt2_target=float("nan"))


def test_snapshot_integrals_sector_and_hash_are_verified_after_relocation(tmp_path: Path) -> None:
    settings = CipsiSettings(1)
    result = run_study(EXAMPLES / "h3-saddle.yaml", settings)
    endpoints = {
        name: {"fcidump": "Z:\\old_location\\" + Path(data["fcidump"]).name, "sha256": data["sha256"]}
        for name, data in result["endpoints"].items()
    }
    snapshot = {
        "format": "haar-q-reaction-snapshot-v1",
        "sector": result["sector"],
        "contrasts": result["contrast_weights"],
        "endpoints": endpoints,
    }
    path = tmp_path / "state.pth"
    torch.save(snapshot, path)
    assert run_study(path, settings, EXAMPLES)["contrasts"] == result["contrasts"]
    torch.save({**snapshot, "sector": {**snapshot["sector"], "ms2": 0}}, path)
    with pytest.raises(ValueError, match="snapshot sector"):
        run_study(path, settings, EXAMPLES)
    next(iter(endpoints.values()))["sha256"] = "0" * 64
    torch.save(snapshot, path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_study(path, settings, EXAMPLES)
    for invalid in [{"format": "unrelated"}, []]:
        torch.save(invalid, path)
        with pytest.raises(ValueError, match="snapshot format"):
            run_study(path, settings, EXAMPLES)
