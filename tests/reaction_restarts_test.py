from pathlib import Path
from typing import Any

import pytest
import torch

from haar_q.algorithms.reaction_restarts import select_restarts, spin_residual


def states() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    basis = torch.tensor([[9], [6]], dtype=torch.uint8)
    triplet = torch.tensor([1j, 1j], dtype=torch.complex128) / 2**0.5
    return basis, triplet.conj() * torch.tensor([1, -1]), triplet


def test_spin_flips_include_missing_rows_and_complex_interference() -> None:
    basis, singlet, triplet = states()
    assert spin_residual(basis, singlet, 2, 2, 0, 0.0) == pytest.approx((0, 0), abs=1e-12)
    assert spin_residual(basis, triplet, 2, 2, 0, 1.0) == pytest.approx((2, 0), abs=1e-12)
    assert spin_residual(basis[:1], torch.ones(1), 2, 2, 0, 0.0) == pytest.approx((1, 2**0.5))
    with pytest.raises(ValueError, match="max_updates"):
        spin_residual(basis, triplet, 2, 2, 0, 1.0, max_updates=1)


def test_restarts_select_lowest_spin_eligible_endpoint_and_report_failure(tmp_path: Path) -> None:
    basis, singlet, triplet = states()
    paths = []
    for seed, (r, p) in enumerate([(-1.0, 5.0), (1.0, -3.0)]):
        snap: dict[str, Any] = {
            "format": "haar-q-reaction-snapshot-v1",
            "sector": {"norb": 2, "nelec": 2, "ms2": 0},
            "contrasts": {"forward": {"r": -1.0, "p": 1.0}},
            "orbital_convention": "fixed",
            "cycle": 1,
            "seed": seed,
            "endpoints": {},
        }
        for name, energy in (("r", r), ("p", p)):
            snap["endpoints"][name] = {"sha256": name, "basis": basis, "amplitudes": singlet, "energy_Eh": energy}
        path = tmp_path / f"{seed}.pth"
        torch.save(snap, path)
        paths.append(path)
    result = select_restarts(paths, 0.0, 1e-6, 100)
    assert result["differences_Eh"] == {"forward": -2.0}
    assert [result["selected"][name]["seed"] for name in ("r", "p")] == [0, 1]
    result = select_restarts(paths, 1.0, 1e-6, 100)
    assert result["missing_endpoints"] == ["p", "r"] and not result["differences_Eh"]
    snap["endpoints"]["r"]["sha256"] = "different"
    torch.save(snap, paths[-1])
    with pytest.raises(ValueError, match="identical"):
        select_restarts(paths, 0.0, 1e-6, 100)
