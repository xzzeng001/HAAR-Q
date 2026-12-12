# H₃ exchange under a matched Hamiltonian budget

This full-support experiment asks whether a ground-state reaction energy is
more reliable after three independent short fits or a single long fit.
It reuses the atom-ordered, orthogonalized STO-3G H₃ Hamiltonians and the
nine-determinant fixed-spin-projection sector. R and P exchange the role of
the terminal atom. S is the intermediate geometry in `h3-exchange.yaml`.
Its contrasts with the endpoints are path energies at fixed geometries.

## Frozen design

Seeds 2450–2473 give eight disjoint consecutive triples. The long fit uses
the first seed in each triple. Arms C and D use identical seed blocks and
the union of all nine determinants. C initializes endpoints independently.
D copies the warmed reference parameters before endpoint fitting. Each
network has the same 24-unit hidden layer and uses Adam at learning rate
0.015. Settings and thresholds were chosen before evaluating these seeds.

| Per block and arm | Reference warm-up updates | Endpoint cycles and updates | Measurement Hψ calls per endpoint | Total Hψ calls at R / S / P |
| --- | ---: | --- | ---: | ---: |
| One long fit | 150 | 9 × 150 | 9 | 1,509 / 1,359 / 1,359 |
| Three short fits | 3 × 50 | 3 × (3 × 150) | 9 | 1,509 / 1,359 / 1,359 |

Each Hψ call acts on the same nine determinants. The script checks the
observed counts and support sizes in every trajectory. The long fit has one
warm-up, one optimizer initialization per endpoint and one process launch.
The three shorter fits have three of each. Thus parameter initialization,
optimizer memory and the length of uninterrupted training are parts of the
intervention. In D, the copied reference receives either 150 or 50 warm-up
updates per launch. The rank of a selected endpoint can differ between R,
S and P.

Science outcomes are evaluated on the final cycle of each fit. For three
starts, the energy-only policy selects the lowest variational energy at each
endpoint. The screened policy first requires the doublet spin residual
$\|(S^2-3/4)\psi\|\leq 0.1$ and then selects by energy. Both policies
are also applied to the single long fit as controls. A missing eligible
endpoint counts as a failure. No FCI observable enters these choices.
Independent scoring subsequently requires ground-manifold weight ≥0.90 on
all three selected endpoints **and** absolute error ≤1 kcal/mol for each of
S−R, S−P and P−R. The three contrasts give one joint outcome per block.

## Reproduction

```powershell
python examples/reactions/restart_cost.py --output outputs/h3-equal-cost --workers 2
```

The script records the design, full CLI invocations, training histories,
wavefunction snapshots and a CSV with the policy outcomes. The CSV includes
per-endpoint state identities, energies, independent FCI overlap checks,
spin residuals and errors. `training_s` and `wall_s` sum durations across
the fits that a policy needs. Some launches ran concurrently. `selection_s`
includes loading snapshots and computing spin residuals; the energy-only
control also computes these with a permissive cutoff. Offline exact scoring
is excluded from these timing columns. Use the exact Hψ budget for the
comparison; timing here is host- and cache-dependent.

## Held-out seed results

In each cell the first number counts eligible blocks, the second counts
joint passes. The denominator is eight blocks per arm throughout. All scored
policies incurred the matched training work in the budget table.

| Initialization | One long | Long + spin screen | Three starts, energy only | Three starts + spin screen |
| --- | ---: | ---: | ---: | ---: |
| C, independent | 8 / 1 | 5 / 1 | 8 / 6 | 8 / 6 |
| D, transferred | 8 / 1 | 5 / 1 | 8 / 0 | 2 / 0 |

In C the three-start policy gained five passing blocks and lost none
relative to the paired long fit (two-sided exact paired sign test,
p = 0.0625). Mean absolute S−R / S−P errors fell from 61.405 / 73.495
to 3.106 / 3.115 kcal/mol. Adding the spin screen gave identical
three-start accuracy. In D the energy-only three-start forward MAE fell
from 44.507 to 2.515 kcal/mol, while reverse MAE increased from 115.301
to 291.052 kcal/mol. Even the two spin-eligible D triples had product
ground weights of only 0.7943 and 0.7942. The transfer and no-transfer
results come from the same H₃ model and eight seed blocks each.

The [64 policy outcomes](results/restart_cost.csv) include all rejections.
Three initial CLI starts in C's first triple encountered host file-access
or memory-allocation errors. The complete four-fit block was rerun with
identical seeds and controls. Timing columns in the released data use this
successful rerun; initial infrastructure attempts are additional overhead.
