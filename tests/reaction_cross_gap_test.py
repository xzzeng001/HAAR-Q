from hashlib import sha256
from pathlib import Path

import pytest
import torch

from haar_q.algorithms.reaction_cross_gap import evaluate_snapshots


def test_sparse_snapshot_scalar_shift_and_integral_identity(tmp_path: Path) -> None:
    paths = []
    for i in (1, 2):
        endpoints = {}
        for name, core, bits in (("A", 0.2, [3, 9]), ("B", 0.325, [9, 12])):
            path = tmp_path / (name + ".FCIDUMP")
            path.write_text(f"&FCI NORB=2,NELEC=2,MS2=0 /\n {core} 0 0 0 0\n")
            endpoints[name] = {
                "fcidump": f"/relocated/{path.name}",
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "basis": torch.tensor(bits, dtype=torch.uint8)[:, None],
                "amplitudes": torch.tensor([1j, complex(i)]),
                "energy_Eh": core,
            }
        snapshot = {
            "format": "haar-q-reaction-snapshot-v1",
            "orbital_convention": "fixed spatial labels",
            "sector": {"norb": 2, "nelec": 2, "ms2": 0},
            "settings": {"support_cap": 2},
            "seed": i,
            "cycle": 3,
            "endpoints": endpoints,
        }
        dest = tmp_path / f"seed{i}.pth"
        paths.append(dest)
        torch.save(snapshot, dest)
    report = evaluate_snapshots(
        paths, "A", "B", integral_root=tmp_path, bounds=(0.125, 0.125), bounds_source="Exact scalar shift"
    )
    assert report["fit"]["gap"] == pytest.approx(0.125)
    assert report["variational_gap_Eh"] == pytest.approx(0.125)
    assert report["ritz_gap_Eh"] == pytest.approx(0.125)
    assert report["ritz_cross"]["gap"] == pytest.approx(0.125)
    assert report["bounds_source"] == "Exact scalar shift"
    assert report["union_size"] == 3 and report["hamiltonian_actions"] == 4
    with pytest.raises(ValueError, match="seed"):
        evaluate_snapshots([paths[0], paths[0]], "A", "B", integral_root=tmp_path)
    with pytest.raises(ValueError, match="label"):
        evaluate_snapshots(paths, "A", "C", integral_root=tmp_path)
    with pytest.raises(ValueError, match="source"):
        evaluate_snapshots(paths, "A", "B", integral_root=tmp_path, bounds=(0.1, 0.5))
    (tmp_path / "B.FCIDUMP").write_text("&FCI NORB=2,NELEC=2,MS2=0 /\n 0.5 0 0 0 0\n")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate_snapshots(paths, "A", "B", integral_root=tmp_path)
