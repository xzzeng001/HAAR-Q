"""Reproduce local ground-energy intervals on two moving-orbital molecular curves."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import ao2mo, fci, gto, lib  # type: ignore[import-untyped]
from pyscf.fci import direct_spin1  # type: ignore[import-untyped]
from prepare import hydrogen_integrals

from haar_q.algorithms.anchored_gap import BlockBounds, anchored_gap, restricted_difference_bounds, transported_block


class Geometry:
    """Restricted real integrals in a fixed identification of Löwdin AO labels."""

    def __init__(self, system: str, stretch: float) -> None:
        if system == "H3":
            atoms, spin = f"H 0 0 -4; H 0 0 0; H 0 0 {0.74 + stretch}", 1
        elif system == "LiH":
            atoms, spin = f"Li 0 0 0; H 0 0 {1.60 + stretch}", 0
        elif system == "BeH2":
            distance = 1.34 + stretch
            atoms, spin = f"H 0 0 {-distance}; Be 0 0 0; H 0 0 {distance}", 0
        else:
            raise ValueError(f"Unknown curve {system}.")
        mol = gto.M(atom=atoms, basis="sto-3g", spin=spin, unit="Angstrom", verbose=0)
        self.h, eri = hydrogen_integrals(mol)
        self.n = len(self.h)
        self.g = ao2mo.restore(1, eri, self.n)
        self.core = mol.energy_nuc()
        self.counts = mol.nelec
        self.dim = math.prod(math.comb(self.n, k) for k in self.counts)
        self.h2 = direct_spin1.absorb_h1e(self.h, eri, self.n, self.counts, 0.5)

    def apply(self, x: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(x):
            return self.apply(x.real) + 1j * self.apply(x.imag)
        y = direct_spin1.contract_2e(self.h2, np.ascontiguousarray(x), self.n, self.counts)
        return np.asarray(y).ravel() + self.core * x

    def reference(self) -> float:
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-13
        # Full PySCF p-space diagonalization is an offline scoring expense
        # here and resolves closely spaced roots in the larger BeH2 example.
        solver.pspace_size = self.dim
        e, c = solver.kernel(self.h, self.g, self.n, self.counts, ecore=self.core)
        if not solver.converged or np.linalg.norm(self.apply(c.ravel()) - e * c.ravel()) > 1e-8:
            raise RuntimeError(f"Independent scoring root failed its residual check in dimension {self.dim}.")
        return float(e)


def ritz_pair(a: np.ndarray, ha: np.ndarray, b: np.ndarray, hb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest Ritz vector in a two-column span and its full-space action."""
    along = np.vdot(a, b)
    q, hq = b - along * a, hb - along * ha
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return a, ha
    v, hv = np.column_stack((a, q / norm)), np.column_stack((ha, hq / norm))
    small = v.conj().T @ hv
    c = np.linalg.eigh((small + small.T.conj()) * 0.5)[1][:, 0]
    return v @ c, hv @ c


def study(system: str, states: Path) -> list[dict[str, Any]]:
    anchor = Geometry(system, 0.0)
    # One paid full anchor diagonalization also supplies its reduced resolvent.
    matrix = np.column_stack([anchor.apply(v) for v in np.eye(anchor.dim)])
    eigen, roots = np.linalg.eigh(matrix)
    a, e0 = roots[:, 0], eigen[0]
    step = 1e-4
    slope = (Geometry(system, step).apply(a) - Geometry(system, -step).apply(a)) / (2 * step)
    response = roots[:, 1:] @ ((roots[:, 1:].T @ slope) / (e0 - eigen[1:]))
    neural = {}
    if system == "H3":
        pack = json.loads(states.read_text())
        for seed in range(2333, 2353):
            parts = np.array(pack["states"][str(seed)]["R"])
            neural[seed] = parts[:, 0] + 1j * parts[:, 1]
    rows = []
    for d in (0.005, 0.02, 0.08, 0.20, 0.50, 1.00):
        target = Geometry(system, d)
        bounds = restricted_difference_bounds(
            target.core - anchor.core, target.h - anchor.h, target.g - anchor.g, anchor.counts
        )
        # Explicit padding for the numerical experiment. This is not interval arithmetic.
        pad = 1e-10
        bounds = (bounds[0] - pad, bounds[1] + pad)
        ha = target.apply(a)
        krylov = ha - np.vdot(a, ha) * a
        # Five target actions for either the conventional Krylov control or
        # four transferred anchor roots plus the anchor-response direction.
        basis, actions = [a], [ha]
        for _ in range(4):
            qmat = np.column_stack(basis)
            q = actions[-1] - qmat @ (qmat.T @ actions[-1])
            q -= qmat @ (qmat.T @ q)
            if np.linalg.norm(q) < 1e-12:
                break
            basis.append(q / np.linalg.norm(q))
            actions.append(target.apply(basis[-1]))
        qmat, hmat = np.column_stack(basis), np.column_stack(actions)
        coeff = np.linalg.eigh(qmat.T @ hmat)[1][:, 0]
        hu = np.column_stack([ha] + [target.apply(v) for v in roots[:, 1:4].T])
        blocks = {
            k: transported_block(roots[:, :k], hu[:, :k], complement_lower=eigen[k] - pad + bounds[0]) for k in (2, 4)
        }
        norm_block = transported_block(roots[:, :4], hu, complement_lower=eigen[4] - pad + bounds[0], coupling="norm")
        tangent, h_tangent = ritz_pair(a, ha, response, target.apply(response))
        proposals = [
            ("anchor", 0, a, ha, 1, 0),
            ("target_krylov", 0, *ritz_pair(a, ha, krylov, target.apply(krylov)), 2, 0),
            ("target_krylov5", 0, qmat @ coeff, hmat @ coeff, len(actions), 0),
            ("anchor_response", 0, tangent, h_tangent, 2, 0),
        ]
        for k, block in blocks.items():
            qmat, hmat = roots[:, :k], hu[:, :k]
            coeff = np.linalg.eigh(qmat.T @ hmat)[1][:, 0]
            proposals.append((f"block{k}_ritz", 0, qmat @ coeff, hmat @ coeff, k, k))
            proposals.append((f"block{k}_response", 0, tangent, h_tangent, k + 1, k))
        for seed, vec in neural.items():
            v, hv = ritz_pair(a, ha, vec, target.apply(vec))
            proposals.extend([("anchor_neural", seed, v, hv, 2, 0), ("block4_neural", seed, v, hv, 5, 4)])
        proposals.append(("norm4_response", 0, tangent, h_tangent, 5, 4))
        local = []
        for method, seed, trial, h_trial, calls, rank in proposals:
            active: BlockBounds | None = norm_block if method == "norm4_response" else blocks.get(rank)
            gap = anchored_gap(
                trial,
                h_trial,
                anchor_ground=(e0 - pad, e0 + pad),
                anchor_excited_lower=eigen[1] - pad,
                operator_interval=bounds,
                block=active,
            )
            local.append(
                dict(
                    system=system,
                    dimension=anchor.dim,
                    displacement_A=d,
                    method=method,
                    seed=seed,
                    target_actions=calls,
                    anchor_e0_Eh=e0,
                    anchor_e1_Eh=eigen[1],
                    operator_lower_Eh=bounds[0],
                    operator_upper_Eh=bounds[1],
                    trial_gap_Eh=gap.energy - e0,
                    variance_Eh2=gap.variance,
                    temple_used=gap.temple_used,
                    excited_floor_Eh=gap.excited_floor,
                    lower_Eh=gap.lower,
                    upper_Eh=gap.upper,
                    width_kcal_mol=gap.width * 627.509474,
                )
            )
        # Target roots enter only after every estimate and interval at this geometry is frozen.
        truth = target.reference() - e0
        for row in local:
            row["reference_gap_Eh"] = truth
            row["absolute_error_kcal_mol"] = abs(row["trial_gap_Eh"] - truth) * 627.509474
            if not row["lower_Eh"] - 1e-11 <= truth <= row["upper_Eh"] + 1e-11:
                raise RuntimeError(f"Reference outside reported interval: {row}")
        rows.extend(local)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--states", type=Path, default=Path(__file__).resolve().parent / "results" / "transport_h3_states.json"
    )
    args = p.parse_args()
    lib.num_threads(1)
    rows = [row for system in ("H3", "LiH", "BeH2") for row in study(system, args.states)]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
