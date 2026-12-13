"""Build the neutral PSII first-shell benchmark with PySCF, using an ionic ROHF guess."""

from pathlib import Path
import numpy as np
from pyscf import gto, scf, lib, lo, ao2mo

HERE = Path(__file__).resolve().parent


def ionic_guess(mol):
    """Orthogonalize occupied fragment orbitals. Mn1 and Mn4 start as Mn(III)."""
    groups = [([i], 7 - s, s) for i, s in enumerate([4, 3, 3, 4])]
    groups += [([4], 2, 0)] + [([i], -2, 0) for i in range(5, 10)]
    groups += [(list(range(i, i + 4)), -1, 0) for i in range(10, 34, 4)]
    groups += [(list(range(34, 43)), 0, 0)] + [([43 + i, 47 + 2 * i, 48 + 2 * i], 0, 0) for i in range(4)]
    ao = mol.aoslice_by_atom()
    cols, occ = [], []
    for atoms, charge, spin in groups:
        geom = [(mol.atom_symbol(i), mol.atom_coord(i)) for i in atoms]
        part = gto.M(atom=geom, unit="Bohr", basis=mol.basis, charge=charge, spin=spin, verbose=0)
        hf = scf.ROHF(part) if spin else scf.RHF(part)
        hf.kernel()
        if not hf.converged:
            raise RuntimeError(f"Fragment did not converge: {atoms}")
        rows = np.concatenate([np.arange(*ao[i, 2:]) for i in atoms])
        active = hf.mo_occ > 0
        block = np.zeros((mol.nao, active.sum()))
        block[rows] = hf.mo_coeff[:, active]
        cols.append(block)
        occ.extend(hf.mo_occ[active])
    c = np.column_stack(cols)
    c = c @ lo.orth.lowdin(c.T @ mol.intor_symmetric("int1e_ovlp") @ c)
    return scf.rohf.make_rdm1(c, np.array(occ))


def reference(basis, output, threads=8):
    lib.num_threads(1)
    mol = gto.M(atom=str(HERE / "S1.xyz"), basis=basis, spin=14, charge=0, verbose=2, max_memory=9700)
    dm = ionic_guess(mol)
    lib.num_threads(threads)
    hf = scf.ROHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    hf.chkfile = None
    hf.diis_space = 12
    hf.conv_tol = 1e-8
    hf.max_cycle = 60

    # Rank on the shifted effective ROHF operator during the ionic start.
    # The default open-shell sort uses unshifted alpha eigenvalues.
    def occupations(mo_energy, mo_coeff):
        occ = np.zeros_like(np.asarray(mo_energy))
        ix = np.argsort(mo_energy)
        occ[ix[:180]] = 2
        occ[ix[180:194]] = 1
        return occ

    hf.get_occ = occupations
    hf.level_shift = 3.0
    overlap = hf.get_ovlp()

    def progress(env):
        c = env["mo_coeff"][:, env["mo_occ"] == 1]
        spins = [(c * (overlap @ c))[i:j].sum() for _, _, i, j in mol.aoslice_by_atom()[:4]]
        print(env["cycle"], env["e_tot"], env["norm_gorb"], np.round(spins, 3), flush=True)
        hf.level_shift = {3: 1.5, 7: 0.7, 12: 0.3, 18: 0.1, 25: 0.0}.get(env["cycle"], hf.level_shift)

    hf.callback = progress
    print("Starting ROHF:", mol.nao, mol.nelec, flush=True)
    hf.kernel(dm0=dm)
    # Restart with a fresh DIIS history and the usual ROHF occupation rule.
    dm = hf.make_rdm1(hf.mo_coeff, hf.mo_occ)
    lib.num_threads(threads)
    final = scf.ROHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    final.with_df = hf.with_df
    final.chkfile = None
    final.conv_tol = 1e-8
    final.diis_space = 16
    final.max_cycle = 45
    final.kernel(dm0=dm)
    hf = final
    if not hf.converged:
        raise RuntimeError("ROHF did not converge.")
    np.savez(output, coeff=hf.mo_coeff, occ=hf.mo_occ, energy=hf.e_tot, converged=hf.converged)
    return hf


BASIS = {"Mn": "def2-svp", "Ca": "def2-svp", "O": "6-31g", "N": "6-31g", "C": "6-31g", "H": "6-31g"}


def select_orbitals(mol, coeff, occ):
    """Select nested spaces without mixing doubly occupied, open and virtual orbitals."""
    s = mol.intor_symmetric("int1e_ovlp")
    aux = mol.copy()
    aux.basis = "minao"
    aux.build(False, False)
    saa = aux.intor_symmetric("int1e_ovlp")
    sab = gto.intor_cross("int1e_ovlp", aux, mol)
    labels = aux.ao_labels(fmt=False)

    def target(sites, shell):
        idx = [i for i, (site, _, label, _) in enumerate(labels) if site + 1 in sites and label == shell]
        return np.eye(aux.nao)[:, idx]

    def projection(t):
        return lo.orth.lowdin(t.T @ saa @ t) @ t.T @ sab

    def select(space, t, count):
        proj = projection(t) @ space
        _, weights, vt = np.linalg.svd(proj, full_matrices=True)
        print(f"{count} orbitals, squared overlaps: {weights[:count] ** 2}", flush=True)
        if len(weights) < count or weights[count - 1] < 0.1:
            raise ValueError("Insufficient atomic valence character in the requested space.")
        # For full-rank targets align the MOs to the projected AOs by polar decomposition.
        chosen = space @ vt[:count].T
        if len(t.T) == count:
            chosen = space @ proj.T @ lo.orth.lowdin(proj @ proj.T)
        return chosen, space @ vt[count:].T

    if tuple((occ == n).sum() for n in (2, 1)) != (180, 14):
        raise ValueError("Expected 180 doubly occupied and 14 singly occupied orbitals.")
    bridge, other = select(coeff[:, occ == 2], target(range(6, 11), "2p"), 15)
    # Direct Mn-O donors excluding O1-O5, plus the imidazole lone-pair direction.
    oxygen = target([13, 17, 20, 21, 24, 25, 29, 32, 33, 44, 45], "2p")
    axis = mol.atom_coord(0) - mol.atom_coord(37)
    lone = target([38], "2p") @ (axis / np.linalg.norm(axis))
    ligand, core = select(other, np.column_stack([oxygen, lone]), 34)
    d = target(range(1, 5), "3d")
    vacant, other = select(coeff[:, occ == 0], d, 6)
    radial, _ = select(other, target(range(1, 5), "4s"), 4)
    loc = lo.Boys(mol, coeff[:, occ == 1])
    loc.conv_tol = 1e-10
    singles = loc.kernel()
    pop = ((projection(d) @ singles) ** 2).reshape(4, 5, 14).sum(1)
    order = pop.argmax(0).argsort(kind="stable")
    print("Singly occupied Mn 3d weights by site:", pop[:, order], flush=True)
    print("Singly occupied sites:", pop.argmax(0)[order] + 1, flush=True)
    if pop.max(0).min() < 0.4 or np.bincount(pop.argmax(0), minlength=4).tolist() != [4, 3, 3, 4]:
        raise ValueError("The Mn open-shell pattern differs from the supplied reference occupations.")
    active = np.column_stack([bridge, singles[:, order], vacant, ligand, radial])
    active *= np.sign(active[np.abs(active).argmax(0), np.arange(active.shape[1])])
    full = np.column_stack([core, active])
    np.testing.assert_allclose(full.T @ s @ full, np.eye(full.shape[1]), atol=1e-8)
    return core, active


def downfold(h, eri, scalar, frozen, keep):
    """Freeze the supplied spatial orbitals as closed shells, in chemists' notation."""
    ix = np.ix_
    shift = 2 * h.diagonal()[frozen].sum()
    ffff = eri[ix(frozen, frozen, frozen, frozen)]
    shift += 2 * np.einsum("iijj", ffff) - np.einsum("ijji", ffff)
    mixed = eri[ix(keep, keep, frozen, frozen)]
    h1 = h[ix(keep, keep)] + 2 * np.einsum("pqii->pq", mixed)
    h1 -= np.einsum("piiq->pq", eri[ix(keep, frozen, frozen, keep)])
    return h1, eri[ix(keep, keep, keep, keep)], scalar + shift


def write_dump(path, h, eri, scalar, nelec):
    """Write a gzip compressed eightfold FCIDUMP. The stored sector has M_S = 0."""
    import gzip
    import io

    n = len(h)
    p, q = np.tril_indices(n)
    with (
        path.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=6) as zipped,
        io.TextIOWrapper(zipped, encoding="ascii", newline="\n") as f,
    ):
        f.write(f" &FCI NORB={n},NELEC={nelec},MS2=0,\n ORBSYM=" + "1," * n + "\n ISYM=1,\n &END\n")
        for k, (i, j) in enumerate(zip(p, q, strict=True)):
            vals = eri[i, j, p[: k + 1], q[: k + 1]]
            f.writelines(
                f"{vals[x]:.13g} {i + 1} {j + 1} {p[x] + 1} {q[x] + 1}\n" for x in np.flatnonzero(abs(vals) > 1e-12)
            )
        for i, j in zip(p, q, strict=True):
            f.write(f"{h[i, j]:.16g} {i + 1} {j + 1} 0 0\n")
        f.write(f"{scalar:.17g} 0 0 0 0\n")


def export(hf, out):
    mol = hf.mol
    core, active = select_orbitals(mol, hf.mo_coeff, hf.mo_occ)
    dm = 2 * core @ core.T
    j, k = hf.get_jk(mol, dm)
    v = j - k * 0.5
    h = hf.get_hcore()
    ecore = mol.energy_nuc() + np.einsum("ij,ji", dm, h + 0.5 * v)
    h1 = active.T @ (h + v) @ active
    eri = ao2mo.restore(1, hf.with_df.ao2mo(active), 73)
    for n, ne, doubles in [(35, 44, 15), (73, 112, 49)]:
        if n == 35:
            hn, gn, e = downfold(h1, eri, ecore, np.arange(35, 69), np.arange(35))
        else:
            hn, gn, e = h1, eri, ecore
        # Every space must reconstruct the same ferromagnetic reference.
        beta = np.r_[0:15, 35 : 35 + doubles - 15]
        alpha = np.r_[beta, 15:29]
        one = hn.diagonal()[alpha].sum() + hn.diagonal()[beta].sum()
        two = 0.0
        for a in [alpha, beta]:
            for b in [alpha, beta]:
                two += 0.5 * gn[a[:, None], a[:, None], b, b].sum()
            two -= 0.5 * gn[a[:, None], a, a, a[:, None]].sum()
        value = e + one + two
        print(n, ne, "core", e, "reference", value, "difference", value - hf.e_tot, flush=True)
        np.testing.assert_allclose(value, hf.e_tot, atol=1e-7, rtol=0)
        write_dump(out / f"S1-{n}.FCIDUMP.gz", hn, gn, e, ne)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for integrals and reference orbitals.")
    parser.add_argument("--threads", type=int, default=7, help="CPU threads for molecular orbital optimization.")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    export(reference(BASIS, args.output / "reference.npz", args.threads), args.output)
