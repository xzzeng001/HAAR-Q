"""Compare full-sector H4 wavefunctions at fixed optimization budgets."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import ao2mo, fci, gto, lib, scf  # type: ignore[import-untyped]
from pyscf.fci import cistring, direct_spin1, spin_op  # type: ignore[import-untyped]
import torch

from haar_q.networks.mlp import WaveFunctionElectronUpDown
from haar_q.networks.spin_backflow import SpinBackflow
from haar_q.utility.bitspack import pack_int
from haar_q.utility.spin_order import spin_order_sign


def problem(spacing: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build independent PySCF Hamiltonian and total-spin operators in packed-row order."""
    mol = gto.M(atom=[("H", (0, 0, i * spacing)) for i in range(4)], basis="sto-3g", unit="Angstrom", verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError("The orbital calculation failed to converge.")
    orbitals = hf.mo_coeff.copy()
    phase = np.sign(orbitals[np.abs(orbitals).argmax(axis=0), np.arange(4)])
    orbitals *= phase
    h1 = orbitals.T @ hf.get_hcore() @ orbitals
    g = ao2mo.kernel(mol, orbitals)
    counts = (2, 2)
    solver = fci.direct_spin0.FCI()
    e0, c0 = solver.kernel(h1, g, 4, counts, ecore=mol.energy_nuc())
    if not solver.converged or np.linalg.norm(spin_op.contract_ss(c0, 4, counts)) > 1e-9:
        raise RuntimeError("The FCI reference failed its singlet check.")
    one = direct_spin1.absorb_h1e(h1, g, 4, counts, 0.5)
    eye = np.eye(36)
    h = np.column_stack([direct_spin1.contract_2e(one, v, 4, counts).ravel() for v in eye])
    h += mol.energy_nuc() * eye
    ss = np.column_stack([spin_op.contract_ss(v.reshape(6, 6), 4, counts).ravel() for v in eye])
    if abs(np.linalg.eigvalsh(h)[0] - e0) > 1e-9:
        raise RuntimeError("Full-sector energy disagrees with independently converged singlet FCI.")
    strings = np.asarray(cistring.make_strings(range(4), 2), dtype=np.uint8)
    occ = ((strings[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    alpha, beta = np.repeat(occ, 6, axis=0), np.tile(occ, (6, 1))
    signs = spin_order_sign(alpha, beta)
    interleaved = np.stack((alpha, beta), axis=2).reshape(36, 8)
    bits = torch.from_numpy(interleaved)
    signs2 = np.outer(signs, signs)
    return (
        pack_int(bits, 1),
        bits,
        torch.tensor(h * signs2).to(torch.complex128),
        torch.tensor(ss * signs2).to(torch.complex128),
        float(e0),
    )


def collinear(model: SpinBackflow, bits: torch.Tensor) -> torch.Tensor:
    """Use precisely the same orbital network and remove its spin projector."""
    spatial = bits.reshape(-1, 4, 2).sum(-1).to(model.base)
    phi = model.base + model.orbitals(spatial - 1).reshape(-1, 4, 4) / 2
    row = torch.arange(8).expand_as(bits)[bits.bool()].reshape(-1, 4)
    orbitals = phi.gather(1, (row // 2).unsqueeze(-1).expand(-1, -1, 4))
    # The reference uses two alpha columns followed by two beta columns.
    same_spin = (row % 2).unsqueeze(-1) == torch.tensor([0, 0, 1, 1])
    return torch.linalg.det(orbitals * same_spin).to(torch.complex128)


def train(spacing: float) -> list[dict[str, Any]]:
    configs, bits, h, ss, ground = problem(spacing)
    rows = []
    for seed in (2333, 2334, 2335):
        for method in ("mlp", "collinear_backflow", "spin_backflow"):
            torch.manual_seed(seed)
            model: torch.nn.Module
            if method == "mlp":
                model = WaveFunctionElectronUpDown(
                    double_sites=8,
                    physical_dim=2,
                    is_complex=True,
                    spin_up=2,
                    spin_down=2,
                    hidden_size=(16,),
                    ordering=1,
                )
            else:
                model = SpinBackflow(4, 2, 2, hidden=16)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            for step in range(121):
                if method == "collinear_backflow":
                    assert isinstance(model, SpinBackflow)
                    amplitudes = collinear(model, bits)
                else:
                    amplitudes = model(configs)
                v = amplitudes / torch.linalg.vector_norm(amplitudes)
                e = torch.vdot(v, h @ v).real
                if not torch.isfinite(e):
                    raise RuntimeError(f"Nonfinite energy at {spacing}, {method}, seed {seed}, step {step}.")
                if step == 120:
                    break
                optimizer.zero_grad()
                e.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
            with torch.no_grad():
                s2 = ss @ v
                residual = torch.linalg.vector_norm(s2).item()
                if e.item() < ground - 1e-9 or (method == "spin_backflow" and residual > 1e-9):
                    raise RuntimeError("Trial failed its variational or spin check.")
                rows.append(
                    dict(
                        spacing_A=spacing,
                        method=method,
                        seed=seed,
                        determinant_count=36,
                        steps=120,
                        lr=0.01,
                        width=16,
                        parameters=sum(p.numel() for p in model.parameters()),
                        energy_Eh=e.item(),
                        singlet_FCI_Eh=ground,
                        error_mEh=1000 * (e.item() - ground),
                        spin_square=torch.vdot(v, s2).real.item(),
                        singlet_residual=residual,
                    )
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file.")
    args = parser.parse_args()
    lib.num_threads(1)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = train(1.0) + train(2.0)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
