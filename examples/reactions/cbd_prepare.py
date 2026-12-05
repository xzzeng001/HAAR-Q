"""Generate local-pi CAS(4e,4o) cyclobutadiene Hamiltonians and spin-resolved references."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import ao2mo, fci, gto, lib, mcscf, scf  # type: ignore[import-untyped]
from pyscf.tools import fcidump  # type: ignore[import-untyped]


# Monino et al., J. Phys. Chem. A 126 (2022), Table 1: singlet CASPT2(12,12) geometries.
# Values are rounded C=C, C-C, C-H distances (angstrom) and the H-C=C angle (degrees).
GEOMETRY = {"R": (1.354, 1.566, 1.077, 134.99), "Q": (1.449, 1.449, 1.076, 135.00)}


def model(label: str, output: Path) -> tuple[Any, np.ndarray]:
    dx, dy, ch, angle = GEOMETRY[label]
    phi = math.radians(180 - angle)
    sites = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    atoms = [("C", (x * dx / 2, y * dy / 2, 0.0)) for x, y in sites]
    atoms += [("H", (x * (dx / 2 + ch * math.cos(phi)), y * (dy / 2 + ch * math.sin(phi)), 0.0)) for x, y in sites]
    mol = gto.M(atom=atoms, basis="sto-3g", unit="Angstrom", spin=2, symmetry="D2h", verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError("Core-orbital ROHF failed.")
    pz = mol.search_ao_label(r"C 2pz")
    if len(pz) != 4:
        raise ValueError(f"Expected four local carbon 2pz AOs: {pz}")
    overlap = mf.get_ovlp()
    vals, vecs = np.linalg.eigh(overlap[np.ix_(pz, pz)])
    pi = np.zeros((mol.nao, 4))
    pi[pz] = (vecs / np.sqrt(vals)) @ vecs.T
    orbital_weights = np.sum(np.abs(pi.T @ overlap @ mf.mo_coeff) ** 2, axis=0)
    odd = orbital_weights > 0.5
    if sum(odd) != 4 or np.max(abs(orbital_weights - odd.astype(float))) > 1e-8:
        raise ValueError("Reflection through the molecular plane must isolate four pure pi orbitals.")
    core = (~odd) & (mf.mo_occ == 2)
    if sum(core) != 12 or list(sorted(mf.mo_occ[odd])) != [0, 1, 1, 2]:
        raise ValueError("The frozen sector must contain 12 doubly occupied sigma orbitals.")
    mo = np.column_stack((mf.mo_coeff[:, core], pi, mf.mo_coeff[:, ~(core | odd)]))
    np.testing.assert_allclose(mo.T @ overlap @ mo, np.eye(mol.nao), atol=1e-10)
    cas = mcscf.CASCI(mf, 4, (2, 2))
    h1, scalar = cas.get_h1eff(mo)
    h2 = ao2mo.kernel(mol, pi)
    fcidump.from_integrals(str(output), h1, h2, 4, 4, nuc=scalar, ms=0, tol=1e-14, float_format=" %.16e")
    return mol, pi


def reference(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    data = fcidump.read(str(path), verbose=False)
    addr, h = fci.direct_spin1.pspace(data["H1"], data["H2"], 4, (2, 2), np=36)
    if sorted(addr) != list(range(36)):
        raise ValueError("Missing fixed-spin-projection sector addresses.")
    permutation = np.argsort(addr)
    h = h[np.ix_(permutation, permutation)]
    e, ci = np.linalg.eigh(h)
    spins = [float(fci.spin_op.spin_square0(vec.reshape(6, 6), 4, (2, 2))[0]) for vec in ci.T]
    levels = {}
    for label, s2 in (("singlet", 0.0), ("triplet", 2.0)):
        i = next(i for i, s in enumerate(spins) if abs(s - s2) < 1e-7)
        rdm = fci.direct_spin1.make_rdm1(ci[:, i].reshape(6, 6), 4, (2, 2))
        levels[label] = {
            "energy_Eh": float(e[i] + data["ECORE"]),
            "spin_square": spins[i],
            "occupations": np.linalg.eigvalsh(rdm)[::-1].tolist(),
        }
    if abs(spins[0]) > 1e-7:
        raise ValueError("Lowest Ms=0 state must be singlet for this control.")
    return h, {"scalar_Eh": float(data["ECORE"]), "levels": levels}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Fresh output folder.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    lib.num_threads(1)
    refs = {}
    centers = []
    for label in GEOMETRY:
        path = args.output / f"CBD-{label}.FCIDUMP"
        centers.append(model(label, path))
        _, refs[label] = reference(path)
    (r, c), (q, d) = centers
    transport = c.T @ gto.intor_cross("int1e_ovlp", r, q) @ d
    if min(np.diag(transport)) < 0.8:
        raise ValueError("Moving carbon pi orbitals lost site or phase correspondence.")
    print(
        json.dumps(
            {"states": refs, "cross_overlap_singular_values": np.linalg.svd(transport, compute_uv=False).tolist()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
