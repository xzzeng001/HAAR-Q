"""Offline controls for fermionic signs, complex amplitudes, errors and spin multiplets."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from haar_q.algorithms import reaction_diagnostics as scoring
from haar_q.models.fcidump import Model, ModelConfig


def _endpoint(path: Path, basis: torch.Tensor, psi: torch.Tensor) -> dict:
    energy = torch.vdot(psi, Model(ModelConfig(path)).apply_within(basis, psi, basis)).real / torch.vdot(psi, psi).real
    return {
        "basis": basis,
        "amplitudes": psi,
        "fcidump": f"Z:/old/location/{path.name}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "energy_Eh": energy.item(),
    }


def test_error_partition_and_phase_with_native_h3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = Path(__file__).resolve().parents[1] / "examples/reactions"
    torch.manual_seed(102)
    basis = torch.tensor(
        [[a] for a in range(64) if (a & 21).bit_count() == 2 and (a & 42).bit_count() == 1], dtype=torch.uint8
    )
    psi = torch.randn(9, dtype=torch.complex128)
    data = {}
    for name, k in (("p", 6), ("r", 9)):
        data[name] = _endpoint(folder / f"H3-{name}.FCIDUMP", basis[:k], psi[:k])
    archive = tmp_path / "states.pth"
    torch.save(
        {
            "format": "haar-q-reaction-snapshot-v1",
            "version": "test",
            "seed": 102,
            "cycle": 1,
            "sector": {"norb": 3, "nelec": 3, "ms2": 1},
            "contrasts": {"exchange": {"p": 1, "r": -1}},
            "endpoints": data,
        },
        archive,
    )
    report = scoring.score_snapshot(archive, integral_root=folder)
    for name, result in report["endpoints"].items():
        assert abs(result["snapshot_energy_discrepancy_Eh"]) < 1e-11
        assert result["fci_Eh"] == pytest.approx(-1.603865688945, abs=1e-10)
        assert result["fit_error_Eh"] >= -1e-11 and result["selection_error_Eh"] >= -1e-11
        assert 0 <= result["ground_manifold_weight"] <= 1
        if name == "r":
            assert result["selection_error_Eh"] == 0
        else:
            assert result["selection_error_Eh"] > 1e-8
    net = report["contrasts"]["exchange"]
    assert net["network_Eh"] - net["fci_Eh"] == pytest.approx(net["fit_error_Eh"] + net["selection_error_Eh"])
    monkeypatch.setattr(scoring, "_DENSE_LIMIT", 0)
    iterative = scoring.score_snapshot(archive, integral_root=folder)
    for name in data:
        for key in ("ritz_Eh", "fci_Eh", "ground_manifold_weight"):
            assert iterative["endpoints"][name][key] == pytest.approx(report["endpoints"][name][key], abs=1e-9)
    with pytest.raises(ValueError, match="exceeds limits"):
        scoring.score_snapshot(archive, integral_root=folder, max_dimension=8)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        scoring.score_snapshot(archive, {"p": folder / "H3-s.FCIDUMP"}, folder)


@pytest.mark.parametrize(("sign", "expected"), [(-1.0, 0.0), (1.0, 2.0)])
def test_spin_and_degenerate_ground_manifold(sign: float, expected: float, tmp_path: Path) -> None:
    path = tmp_path / "flat.FCIDUMP"
    path.write_text("&FCI NORB=2,NELEC=2,MS2=0 /\n 0.75 0 0 0 0\n")
    basis = torch.tensor([[9], [6]], dtype=torch.uint8)
    data = {
        "basis": basis,
        "amplitudes": torch.tensor([1j, sign * 1j], dtype=torch.complex128),
        "energy_Eh": 0.75,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    result = scoring.score_endpoint(data, path, (2, 2, 0), 10, 64)
    assert result["spin_square"] == pytest.approx(expected)
    assert result["network_Eh"] == pytest.approx(0.75)
    assert result["ground_manifold_size"] == 4
    assert result["ground_manifold_weight"] == pytest.approx(1.0)
    assert result["full_residual_Eh"] == 0
    data["energy_Eh"] = 1.25
    with pytest.raises(ValueError, match="disagrees"):
        scoring.score_endpoint(data, path, (2, 2, 0), 10, 64)
    data["basis"] = torch.tensor([[9], [9]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="Duplicate"):
        scoring.score_endpoint(data, path, (2, 2, 0), 10, 64)


def test_matrix_free_block_resolves_exact_degeneracy() -> None:
    diagonal = np.r_[np.full(4, -1.0), np.linspace(0.0, 1.0, 56)]
    energies, vectors = scoring._lowest(lambda x: x * diagonal, 60, 6)
    np.testing.assert_allclose(energies[:4], -1.0, atol=1e-9)
    np.testing.assert_allclose(vectors[:4, :4] @ vectors[:4, :4].T, np.eye(4), atol=1e-8)


@pytest.mark.parametrize("recovers", [True, False])
def test_block_continuation_retains_residual_threshold(monkeypatch: pytest.MonkeyPatch, recovers: bool) -> None:
    diagonal = np.arange(12, dtype=float)
    real_roots = np.eye(12, 2)
    poor_roots = np.roll(real_roots, 1, axis=0)
    initial = []

    def solver(operator: object, vectors: np.ndarray, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        initial.append(vectors.copy())
        return diagonal[:2], real_roots if len(initial) == 2 and recovers else poor_roots

    monkeypatch.setattr(scoring, "lobpcg", solver)
    if recovers:
        _, roots = scoring._lowest(lambda v: diagonal * v, 12, 2)
        np.testing.assert_array_equal(roots, real_roots)
    else:
        with pytest.raises(ValueError, match="after block continuation"):
            scoring._lowest(lambda v: diagonal * v, 12, 2)
    assert len(initial) == 2
    np.testing.assert_array_equal(initial[1], poor_roots)
