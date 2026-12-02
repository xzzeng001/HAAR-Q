"""Locate and classify the collinear H3 saddle on the full STO-3G FCI doublet surface."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import fci, gto, lib  # type: ignore[import-untyped]
from scipy.linalg import null_space  # type: ignore[import-untyped]
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]

from prepare import hydrogen_integrals, save


def molecule(coords: np.ndarray) -> gto.Mole:
    return gto.M(atom=[("H", xyz) for xyz in coords.reshape(3, 3)], spin=1, basis="sto-3g", unit="Bohr", verbose=0)


def energy(coords: np.ndarray) -> float:
    mol = molecule(coords)
    h1, eri = hydrogen_integrals(mol)
    e, _ = fci.direct_spin1.kernel(h1, eri, 3, (2, 1), ecore=mol.energy_nuc())
    return float(e)


def symmetric(distance: float) -> np.ndarray:
    return np.array([[0, 0, -distance], [0, 0, 0], [0, 0, distance]])


def classify(coords: np.ndarray, step: float) -> np.ndarray:
    delta = step * np.eye(9)
    q = coords.reshape(-1)
    center = energy(q)
    grad = np.empty(9)
    hess = np.empty((9, 9))
    for i, di in enumerate(delta):
        plus, minus = energy(q + di), energy(q - di)
        grad[i] = (plus - minus) / (2 * step)
        hess[i, i] = (plus + minus - 2 * center) / step**2
        for j, dj in enumerate(delta[:i]):
            value = energy(q + di + dj) - energy(q + di - dj) - energy(q - di + dj) + energy(q - di - dj)
            hess[i, j] = hess[j, i] = value / (4 * step**2)
    # All nuclei have equal mass. Two rotations and three translations span the rigid subspace.
    axes = np.eye(3)
    rigid = np.array([np.tile(axis, 3) for axis in axes] + [np.cross(coords, axis).ravel() for axis in axes])
    vib = null_space(rigid)
    curvatures, vectors = np.linalg.eigh(vib.T @ hess @ vib)
    # Exchange shortens one bond while lengthening the other.
    exchange_mode = np.zeros((3, 3))
    exchange_mode[:, 2] = [1, -2, 1]
    overlap = abs((vib @ vectors[:, 0]) @ exchange_mode.ravel()) / np.linalg.norm(exchange_mode)
    print(f"h={step:g} bohr, max |gradient|={max(abs(grad)):.3e} Eh/bohr")
    print(f"Vibrational curvatures (Eh/bohr^2) {curvatures}, exchange overlap {overlap:.8f}")
    if (
        vib.shape != (9, 4)
        or np.count_nonzero(curvatures < -1e-5) != 1
        or min(curvatures[1:]) < 1e-5
        or abs(curvatures[1] - curvatures[2]) > 5e-6
        or max(abs(grad)) > 1e-5
        or overlap < 0.99
    ):
        raise RuntimeError("First-order exchange saddle check failed.")
    return curvatures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lib.num_threads(1)
    fit = minimize_scalar(lambda r: energy(symmetric(r)), method="bounded", bounds=(1.2, 2.5), options={"xatol": 1e-11})
    if not fit.success:
        raise RuntimeError("Symmetric-stretch optimization failed.")
    coords = symmetric(fit.x)
    print(f"Adjacent H-H distance {fit.x:.10f} bohr = {fit.x * lib.param.BOHR:.10f} angstrom")
    coarse = classify(coords, 0.004)
    fine = classify(coords, 0.002)
    np.testing.assert_allclose(coarse, fine, atol=5e-5, rtol=0)
    displacement = np.zeros_like(coords)
    displacement[:, 2] = 0.05 * np.array([1, -2, 1]) / np.sqrt(6)
    downhill = [energy(coords + sign * displacement) - energy(coords) for sign in (-1, 1)]
    print(f"Exchange-mode displacements ±0.05 bohr: {downhill[0]:+.12f}, {downhill[1]:+.12f} Eh")
    if max(downhill) >= 0:
        raise RuntimeError("Exchange-mode displacements must lower both branches.")
    mol = molecule(coords)
    h1, eri = hydrogen_integrals(mol)
    save(args.output / "H3-ts.FCIDUMP", h1, eri, 3, 1, mol.energy_nuc())


if __name__ == "__main__":
    main()
