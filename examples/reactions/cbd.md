# Cyclobutadiene automerization as a held-out reaction model

This pilot checks whether the variational probes remain informative as two
frontier π orbitals acquire near-unit occupancy. The two planar geometries
use the **rounded singlet CASPT2(12,12)/aug-cc-pVTZ** bond lengths and H–C=C
angles in Table 1 of Monino *et al.* Symmetry reconstructs the coordinates
from those parameters. The ring short bonds run along x, and each hydrogen
lies outside the carbon rectangle. The published theoretical best estimate
for the automerization barrier is 8.93 kcal/mol. The active-space reference
below measures the solver error for a smaller Hamiltonian.
[Monino et al., J. Phys. Chem. A 126, 4664 (2022)](https://doi.org/10.1021/acs.jpca.2c02480)

| Geometry | Horizontal C–C (Å) | Vertical C–C (Å) | C–H (Å) | H–C=C (°) |
| --- | ---: | ---: | ---: | ---: |
| R, rectangle | 1.354 | 1.566 | 1.077 | 134.99 |
| Q, square | 1.449 | 1.449 | 1.076 | 135.00 |

## Hamiltonians and exact references

At both geometries a triplet ROHF/STO-3G calculation supplies the 12
doubly occupied σ orbitals that are frozen. The active basis consists of
the four symmetrically orthogonalized carbon 2p<sub>z</sub> functions in cyclic
site order, with a common positive z axis. The generator checks reflection
parity, σ occupations and orbital orthonormality. Intergeometry π-space
overlap singular values range from 0.9940 to 0.9947. The FCIDUMP scalar
includes the core and the nuclear repulsion. The four active electrons are
solved in the 36-determinant sector with two α and two β electrons. All
reference energies below include the scalar. The occupations are eigenvalues
of the spin-summed one-particle density matrix of the lowest singlet.

| Geometry | Singlet energy (Eh) | Triplet energy (Eh) | Singlet natural occupations |
| --- | ---: | ---: | --- |
| R | −151.8477796311 | −151.7713159716 | 1.8896, 1.7394, 0.2565, 0.1145 |
| Q | −151.8422311935 | −151.8135252529 | 1.8744, 1.0000, 1.0000, 0.1256 |

The lowest fixed-projection root has ⟨S²⟩ ≈ 0 at each geometry. The lowest
triplets have ⟨S²⟩ ≈ 2. The model singlet Q−R difference is +0.00554844 Eh
(+3.48 kcal/mol). This fixed-orbital, minimal-basis result and the literature
estimate answer different accuracy questions.

## Held-out probe test

Seeds 2500–2503 each used arm C (shared basis, independent initialization),
three cycles of 200 Adam updates and 60 reference warm-up updates.
Each endpoint retained exactly 16 of 36 determinants in each cycle. The
final-cycle states underwent the same three probes as the development cases.
One control scrambled the signs of the other geometry's state; another used
the same geometry at the next seed, cycling from 2503 back to 2500. Each
endpoint used three extra Hamiltonian actions for the physical directions
and two for the controls.

Seven of the eight largest lowerings came from the external residual. At
seed 2502 the transported square state yielded the largest lowering at
the rectangle (33.957 mEh); the same-geometry restart control yielded
34.012 mEh and the scrambled peer 1.353 mEh. Six endpoints had an actual
same-support fitting error above 1 kcal/mol. The internal direction
certified five of these six, and adding the transported endpoint produced
the same count. These eight observations share one Hamiltonian pair.

| Per-endpoint evaluation | Q−R MAE across four seeds (kcal/mol) | Within 1 kcal/mol |
| --- | ---: | ---: |
| Original neural states | 60.57 | 0/4 |
| Internal residual | 57.92 | 0/4 |
| External residual | 64.16 | 0/4 |
| Other geometry | 55.30 | 0/4 |
| Scrambled other geometry | 60.37 | 0/4 |
| Same-geometry restart | 55.26 | 0/4 |
| Largest of the three physical lowerings at each endpoint | 59.90 | 0/4 |

Each probe column evaluates the two-dimensional trial-state energies; the
neural parameters and support come from the same saved fits. The Q−R error
can increase when both endpoint energies decrease. The similar MAE for the
peer and same-geometry restart gives no evidence of transfer specificity
for this pilot. [Endpoint data](results/cbd-probes.csv)

## Reproduction

Run in the HAAR-Q environment from the repository root. Use fresh output paths.

```powershell
python examples/reactions/cbd_prepare.py --output outputs/cbd-integrals
foreach ($seed in 2500..2503) {
    python -m haar_q -i examples/reactions/cbd.yaml "common.random_seed=$seed" "hydra.run.dir=outputs/cbd-pilot/seed$seed"
}
python examples/reactions/probe_study.py --case cbd --runs outputs/cbd-pilot --output outputs/cbd-probes.csv
python examples/reactions/probe_summary.py examples/reactions/results/cbd-probes.csv
```

The distributed inputs use the archived integrals so the fingerprint matches
the published reference. Regenerating them checks geometry, active orbitals,
spin and energies. SCF and integral formatting can vary slightly between
numerical libraries. The final command reproduces the table directly from
the public eight-row dataset.
