# Photosystem II · Mn₄CaO₅ oxygen-evolving complex

Start with a singlet-projected HAAR-VMC calculation. Both restricted spatial
FCIDUMPs are included. The larger input adds ligand and radial degrees of
freedom while preserving the core active orbitals. These are **model
calculations for a nominal S₁ electron count**, at fixed nuclei.

```powershell
python -m haar_q -i examples/psii/input.yaml
python -m haar_q -i examples/psii/extended.yaml
```

For a separate HAAR-SCI check, switch both the solver and the network.
The CI calculation starts with two opposite local spin patterns plus neural
samples. It fixes Mₛ = 0. Its Ritz energy need not refer to a singlet.

```powershell
python -m haar_q -i examples/psii/input.yaml method=haar ansatz=mlp
python -m haar_q -i examples/psii/extended.yaml method=haar ansatz=mlp
```

## Geometry and electron count

The [55-atom coordinates](S1.xyz) use the 1.95 Å XFEL structure
[PDB 4UB6](https://www.rcsb.org/structure/4UB6), OEX A418, from
[Suga et al.](https://doi.org/10.1038/nature13991).
The source PDB file is available under [CC0](https://www.rcsb.org/pages/policies).
The heavy atoms come from that structure. No relaxation or protein electrostatic
embedding was applied. XYZ atom numbers below start at 1.

| XYZ atoms | Model group | PDB origin |
|---|---|---|
| 1–10 | Mn1–Mn4, Ca, O1–O5 | OEX A418 |
| 11–34 | Six formates in C,O,O,H order | A170, A189, A333, A342, A344 carboxyl terminus, C354 |
| 35–43 | Neutral imidazole, ND1 protonated | A332, N38 ligates Mn1 |
| 44–47, 48–55 | Four aqua ligands, then their hydrogens | HOH A607, A608 at Mn4 and A568, A569 at Ca |

Each formate C–H points toward the deleted protein carbon, with length
1.10 Å. Imidazole hydrogens point along the outward ring bisectors
(C–H 1.08 Å, N–H 1.01 Å). The constructed aqua ligands have 0.96 Å O–H
bonds and a 104.5° angle. Each bisector points away from its metal.
Rotations about that axis maximize the shortest H contact on a 1° grid,
placing waters in the listed order. The hydrogen coordinates describe
one model choice. Five unprotonated oxides, four neutral waters and
Mn(III,IV,IV,III) are assumed. The six anionic formates balance the
remaining +6 charge. See [Chrysina et al.](https://doi.org/10.1021/jacs.3c06046)
for competing S-state and protonation models. This geometry does not
determine protonation, oxidation or spin by itself.

## Nested active spaces

The projection procedure follows the [atomic valence active space idea](https://arxiv.org/abs/1701.07862)
with fixed target ranks in separate occupied, open-shell and virtual spaces.
The starting orbitals are high-spin restricted open-shell orbitals for 374
electrons with 194 α and 180 β electrons. A localized orbital guess for
the singlet then reverses the Mn2 and Mn4 open-shell spins.

| Input | Active electrons / spatial orbitals | Frozen pairs | α / β | Fixed-projection determinants |
|---|---:|---:|---:|---:|
| [Core](input.yaml) | 44 / 35 | 165 | 22 / 22 | 2.18 × 10¹⁸ |
| [Extended](extended.yaml) | 112 / 73 | 131 | 56 / 56 | 3.12 × 10³² |

1. Orbitals 1–15 are doubly occupied projections of O1–O5 2p. Orbitals
   16–29 are the 14 Boys-localized singly occupied orbitals grouped by Mn
   site (4, 3, 3, 4). Orbitals 30–35 are the six virtual combinations with
   largest joint projection on Mn 3d. This follows the valence content
   studied by [Kurashige, Chan and Yanai](https://doi.org/10.1038/nchem.1677)
   and [Kylin 1.3](https://doi.org/10.1063/1674-0068/cjcp2506083).
   Different geometries, orbitals and integrals preclude comparison of
   absolute energies to their DMRG data.
2. Orbitals 36–69 add 34 occupied functions. Project 2p on the nine
   directly Mn-bound formate O atoms (13, 17, 20, 21, 24, 25, 29, 32,
   33), two water O atoms (44, 45), and one p direction on imidazole
   N38 toward Mn1 into the remaining doubly occupied space. The 2.4 Å
   Mn–O cutoff selects those 11 oxygen sites. Orbitals 70–73 project
   Mn 4s onto the remaining virtual space. These are **new modeling
   choices**. The projections mix atomic functions. Their labels indicate
   targets, with no claim of pure atomic character.
3. The core file freezes orbitals 36–69 as doubly occupied and discards
   70–73 as empty. Both files include the nuclear and inactive electronic
   constant exactly once. Each contains `MS2=0`. The larger active space
   permits additional charge transfer. Only configurations actually
   selected by the solver can contribute to the computed energy.

## Reproduction

Use the shipped files for exact integral identity. To regenerate the
model with PySCF in a fresh directory, run

```powershell
python examples/psii/prepare.py outputs/psii-rebuilt --threads 7
```

The generator uses nonrelativistic def2-SVP for Mn and Ca, 6-31G for
the other atoms, and def2-universal-jkfit density fitting for both the
reference and transformed integrals. MINAO projections, their singular
values and site assignments are printed. Changing the HF solution, basis,
orbital phases or order can change the reference occupations and results.
Verify those assignments before reusing the YAML with new integrals.

On CPU the supplied examples stream the spin-expanded terms in blocks
for Hamiltonian selection, then cache the matrix in the selected space.
The initial 14 open shells require 3,432 spin assignments at fixed
projection. A support cap below that can exclude the entire initial pattern.
Increasing the number of determinants, spatial patterns, cycles and
independent starts is necessary for an energy convergence study.

## Measured one-cycle checks

The [eleven runs](results.csv) used HAAR-Q 0.14.0 on one CPU thread in
float64. The VMC runs used four unique proposals, up to 7,800 determinants
after spin completion, and five Adam steps with learning rate 0.001.
For each run the table gives the **post-update** expectation value of the
selected singlet wavefunction, in hartree, using the solver's integral
screening. OSZICAR reports the energy evaluated in the last optimizer step,
before its final parameter update.

| Active space and unique proposals | Seed 2333 | Seed 2334 | Seed 2335 | Spatial patterns | Runs with changed occupations outside the core |
|---|---:|---:|---:|---:|---:|
| 44/35, default | −7307.05745907 | −7307.05739748 | −7307.05774430 | 5, 3, 3 | N/A |
| 112/73, default | −7307.05753985 | −7307.05755449 | −7307.05737002 | 3, 3, 3 | 1/3 |
| 112/73, extra donor proposal (extended.yaml) | −7307.05746522 | −7307.05751430 | −7307.05720181 | 3, 3, 3 | 3/3 |

The extra proposal replaces one random draw. It moves one β electron from
orbital 50 to 25. Of the 34 × 14 single substitutions from added donor
pairs into open Mn orbitals, this has the largest absolute matrix element
to the **unprojected** starting determinant (0.00078407824 Eh). This
ranking uses screened integrals and depends on the orbital order.
It changes neither the variational objective nor the initial network.
To repeat the control runs set `proposal_occupation: ""` in a copy of
extended.yaml next to the original. Override the random seed on the command
line with `common.random_seed=2334` or `common.random_seed=2335`.

With that proposal, 3,432 out of 7,788 determinants in each run changed an
added occupation, with a combined squared amplitude between 0.000466% and
0.0125%. All three energies rose relative to the corresponding default
run. The spatial samples change between runs, so the two selected spaces
need not contain each other. Spin residuals were below 9 × 10⁻¹⁵, while
the VMC residuals within the selected spaces were 0.0044–0.039 Eh. These
checks do not establish convergence, a ground-state energy or an energy
difference between chemical states.

The two HAAR-SCI checks (seed 2333, four Krylov iterations, 54 determinants)
gave lowest Ritz values of −7307.05872822 and −7307.06121441 Eh, respectively.
Their ⟨S²⟩ values were 7.00065 and 7.01711. Only Mₛ = 0 was imposed.
The singlet and mixed-spin energies cannot be ranked as estimates of the same root.

## Verification

Run the following with the checkpoint path printed by the corresponding
calculation. Use 35 for the core example and 73 for the extended one.

```powershell
python examples/psii/check.py 73 --rank-transfer
python examples/psii/check.py 73 path/to/data.pth
```

The script evaluates the saved VMC amplitudes or the signed lowest Ritz
vector. It counts distinct spatial occupations, normalizes the wavefunction
and recomputes ⟨S²⟩, the norm of S²ψ, and the norm of (PHP − E)ψ, where P
selects the saved rows. The latter omits all residual components outside P.
`extended_weight` is a fraction. `unscreened_Eh` uses the same state and
the stored spatial integrals without additional term screening. The shift
from solver screening is about +1.30 × 10⁻⁶ Eh in the extended space.

Both dumps reconstruct the same high-spin ROHF determinant energy
(−7307.0627916245 Eh) before screening. Freezing the added occupied pairs
and dropping the added virtuals recovers the core integrals to within
2 × 10⁻¹² Eh. PySCF 2.15.0 converged to one high-spin solution. A separate
unfinished orbital optimization reached a lower energy. The reference is
a consistency check and its global optimality is unknown. The singlet trials
above remain higher than this high-spin determinant.

| File | SHA-256 of compressed file |
|---|---|
| [S1-35.FCIDUMP.gz](S1-35.FCIDUMP.gz) | `55be25c941c283acd437dcb6502c34ee83a6c3da783321c413fd0ff0aecb885b` |
| [S1-73.FCIDUMP.gz](S1-73.FCIDUMP.gz) | `82a7a465d8dab1422ddc4386dbc17d841ceeed5cc4c8f524457fea32fd0d6d841` |
