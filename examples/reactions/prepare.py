"""Regenerate the fixed-orbital reaction Hamiltonians and independent PySCF FCI controls."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, lib, mcscf, scf, symm  # type: ignore[import-untyped]
from pyscf.tools import fcidump  # type: ignore[import-untyped]


def save(out: Path, h1: np.ndarray, eri: np.ndarray, nelec: int, ms2: int, scalar: float) -> float:
    norb = len(h1)
    fcidump.from_integrals(str(out), h1, eri, norb, nelec, nuc=scalar, ms=ms2, tol=1e-14, float_format=" %.16e")
    # Independently read precisely the serialized Hamiltonian used by HAAR-Q.
    data = fcidump.read(str(out), verbose=False)
    spin_sector = ((nelec + ms2) // 2, (nelec - ms2) // 2)
    solver = fci.direct_spin1.FCI()
    energy, ci = solver.kernel(data["H1"], data["H2"], norb, spin_sector, ecore=data["ECORE"])
    if not solver.converged:
        raise RuntimeError("FCI did not converge.")
    print(
        f"{out.name}: scalar={scalar:.12f} FCI={energy:.12f} Eh <S²>={solver.spin_square(ci, norb, spin_sector)[0]:.6f}"
    )
    return float(energy)


def hydrogen_integrals(mol: gto.Mole) -> tuple[np.ndarray, np.ndarray]:
    """Transform a three-site Hamiltonian to its moving, site-labelled Löwdin basis."""
    eig, vec = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    coeff = (vec * eig**-0.5) @ vec.T
    return coeff.T @ scf.hf.get_hcore(mol) @ coeff, ao2mo.kernel(mol, coeff)


def exchange(output: Path) -> None:
    """Use moving symmetric-orthogonalized hydrogen 1s functions in fixed atom order."""
    energies = []
    for name, left, right in [("r", 4.0, 0.74), ("s", 0.93, 0.93), ("p", 0.74, 4.0)]:
        mol = gto.M(atom=f"H 0 0 {-left}; H 0 0 0; H 0 0 {right}", basis="sto-3g", spin=1, unit="Angstrom", verbose=0)
        h1, eri = hydrogen_integrals(mol)
        energies.append(save(output / f"H3-{name}.FCIDUMP", h1, eri, 3, 1, mol.energy_nuc()))
    print(f"H3 S-R={energies[1] - energies[0]:.12f} P-R={energies[2] - energies[0]:.12f} Eh")


def isomerization(output: Path, *, full_valence: bool = False) -> None:
    """Match valence orbitals while preserving the occupied and virtual subspaces."""
    energies = []
    ref_mol = None
    ref_coeff = None
    for name, cn, ch in [("HCN", 1.153, -1.065), ("HNC", 1.169, 1.169 + 0.994)]:
        mol = gto.M(
            atom=f"C 0 0 0; N 0 0 {cn}; H 0 0 {ch}", basis="sto-3g", symmetry="Coov", spin=0, unit="Angstrom", verbose=0
        )
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError(f"RHF failed for {name}.")
        labels = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)
        # The two deepest sigma orbitals are the C and N cores.
        sigma = np.flatnonzero(np.array(labels) == "A1")
        active = np.setdiff1d(np.arange(mol.nao_nr()), sigma[:2]) if full_valence else sigma[2:]
        ncas, nelec = (9, 10) if full_valence else (5, 6)
        nocc = nelec // 2
        if list(mf.mo_occ[active]) != [2] * nocc + [0] * (ncas - nocc):
            raise ValueError("The selected valence active-space occupations changed.")
        cas = mcscf.CASCI(mf, ncas, nelec)
        mo = np.asarray(cas.sort_mo(active.tolist(), base=0))
        c = mo[:, cas.ncore : cas.ncore + cas.ncas]
        if ref_coeff is None:
            # Fix the arbitrary phase of each reference orbital at its largest AO coefficient.
            c *= np.sign(c[np.argmax(np.abs(c), axis=0), np.arange(c.shape[1])])
            ref_mol, ref_coeff = mol, c.copy()
        else:
            cross = gto.intor_cross("int1e_ovlp", ref_mol, mol)
            for block in (slice(0, nocc), slice(nocc, ncas)):
                overlap = ref_coeff[:, block].T @ cross @ c[:, block]
                u, s, vt = np.linalg.svd(overlap)
                if min(s) < 1e-8:
                    raise ValueError("Orbital transport is rank deficient.")
                c[:, block] = c[:, block] @ (vt.T @ u.T)
                print(f"{name} active cross-overlap singular values: {s}")
        h1, scalar = cas.get_h1eff(mo)
        suffix = "-valence" if full_valence else ""
        energies.append(save(output / f"{name}{suffix}.FCIDUMP", h1, cas.get_h2eff(mo), nelec, 0, scalar))
    print(f"HNC-HCN={energies[1] - energies[0]:.12f} Eh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--valence-only", action="store_true", help="Generate just the (10e,9o) HCN/HNC models.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lib.num_threads(1)
    if args.valence_only:
        isomerization(args.output, full_valence=True)
    else:
        exchange(args.output)
        isomerization(args.output)


if __name__ == "__main__":
    main()
