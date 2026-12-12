# Full-valence HCN → HNC at three determinant budgets

These fixed-geometry calculations use one matched RHF/STO-3G CAS(10e,9o) Hamiltonian pair (15,876 fixed-spin-projection determinants per endpoint). PySCF FCI gives HNC minus HCN equal to +0.051263865139 Eh. Each budget uses the same ten paired seeds, 2333–2342. Arms A/B select determinants independently, and C/D share the determinant union. B/D copy the warmed reference weights. The input draws up to the cap in seeds and requests up to twice the cap in proposals at each geometry. Every cell uses three fitting cycles with 200 optimizer steps per endpoint per cycle, plus 60 reference warm-up steps. All 720 endpoint/cycle supports attained their assigned cap. The 128-determinant rows reuse the v0.10.0 experiment.

The published [contrasts](results/scale-contrasts.csv) record individual energies in Eh and same-run work counters; the [diagnostics](results/scale-diagnostics.csv) contain two independently scored final states for each of the 120 cells. The [plan](results/scale-plan.json) identifies the integral fingerprints. A single temperature-independent electronic energy difference is being compared across these models.

## Energy accuracy, cost and failure modes

Each hit is a seed with an absolute contrast error at most 1 kcal/mol. A ground-state hit additionally requires weight of at least 0.90 in the FCI ground manifold at both endpoints; its column reports the joint count. All energies in the table below are kcal/mol. For each seed let `d_fit` be the signed HNC-minus-HCN contrast in neural fitting error on the actual support, and `d_sel` its counterpart for selected-space truncation. Their sum is the signed total error. The columns average the absolute values separately over ten seeds. Opposite signs can reduce total MAE. Training time is the median synchronized training wall time in seconds and includes snapshot writes. Runs shared CPU resources, so elapsed times are descriptive.

| Cap | Arm | MAE | Energy hits /10 | Joint hits /10 | Mean abs(d_fit) | Mean abs(d_sel) | Training s |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | A | 58.98 | 0 | 0 | 50.70 | 13.06 | 9.7 |
| 128 | B | 53.45 | 1 | 1 | 46.25 | 10.12 | 9.6 |
| 128 | C | 20.01 | 0 | 0 | 13.46 | 8.11 | 9.8 |
| 128 | D | 25.05 | 0 | 0 | 19.11 | 9.52 | 9.6 |
| 512 | A | 11.00 | 1 | 1 | 13.40 | 8.55 | 35.4 |
| 512 | B | 7.98 | 1 | 1 | 5.29 | 7.33 | 34.1 |
| 512 | C | 11.26 | 0 | 0 | 11.50 | 4.83 | 35.1 |
| 512 | D | 10.39 | 2 | 2 | 7.73 | 6.28 | 34.2 |
| 2048 | A | 17.22 | 1 | 1 | 19.73 | 8.02 | 122.4 |
| 2048 | B | 4.36 | 1 | 1 | 5.91 | 6.62 | 119.8 |
| 2048 | C | 12.71 | 2 | 2 | 14.30 | 3.96 | 119.1 |
| 2048 | D | 3.36 | 2 | 2 | 3.87 | 5.24 | 119.2 |

Each cell used 1,200 endpoint fit closures, 60 reference warm-up closures and 1,266 projected matvec calls, including final energy evaluations. A larger cap changes the proposals as well as the size of the fitted space. Independently trained states at different caps need not form nested subspaces. Equal cap and call counts across arms leave differences in per-call selection, ranking and projection work; the timing column describes these runs.

## Paired factorial effects on absolute reaction-energy error

Each mean is in kcal/mol. Parentheses give the 95% percentile interval from 10,000 complete-seed bootstrap resamples. Negative values for union or transfer indicate lower absolute error. The interaction is D−C−B+A. The intervals describe initialization and sampling variability for this Hamiltonian pair.

| Cap | Transfer | Union | Interaction |
| ---: | ---: | ---: | ---: |
| 128 | -0.24 (-31.07, +33.33) | -33.69 (-79.58, +5.60) | +10.58 (-54.35, +76.41) |
| 512 | -1.95 (-6.67, +2.93) | +1.34 (-1.97, +4.45) | +2.15 (-4.54, +10.27) |
| 2048 | -11.10 (-17.86, -4.59) | -2.76 (-6.43, +1.10) | +3.51 (-2.93, +10.22) |

The following exploratory analysis reuses the same ten seeds across all budgets. The cap contrast describes how a factorial effect changes between 128 and 2,048 under the joint change in cap, seed draws and proposal budget. For each run define the cancellation amount as |d_fit|+|d_sel|−|d_fit+d_sel|. Applying each arm contrast gives an exact decomposition of its MAE effect into changes in absolute fitting, absolute selection and minus cancellation. A large last term means cancellation changed across arms. This identity describes the measured states; causal mediation would require intervening on their supports or coefficients.

| Cap | Factor | Total effect | Absolute fitting | Absolute selection | Minus cancellation |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | transfer | -0.24 | +0.60 | -0.77 | -0.08 |
| 512 | transfer | -1.95 | -5.94 | +0.11 | +3.88 |
| 2048 | transfer | -11.10 | -12.13 | -0.06 | +1.08 |
| 128 | union | -33.69 | -32.19 | -2.77 | +1.27 |
| 512 | union | +1.34 | +0.27 | -2.38 | +3.44 |
| 2048 | union | -2.76 | -3.73 | -2.72 | +3.69 |

Change in the transfer MAE effect from 128 to 2,048 determinants: -10.86 kcal/mol (paired-seed 95% interval -47.31 to +21.86).

Change in the union MAE effect from 128 to 2,048 determinants: +30.93 kcal/mol (paired-seed 95% interval -6.72 to +75.30).

## Deterministic selected-CI control

The classical calculation selected each endpoint independently with batch size 16 using the same HCN-valence and HNC-valence FCIDUMPs. At 128 determinants the 1 mEh PT2 target was still unmet at both endpoints. For the 512- and 2,048-determinant runs the PT2 stop was disabled. All runs stopped at the stated cap. The 128-row control reuses the previously published output. The classical matvec acts on the full determinant sector. Its cost differs from one projected training matvec. PT2 estimates the external correlation contribution.

| Cap | Ritz difference (Eh) | Corrected difference (Eh) | Signed Ritz error (kcal/mol) | Signed corrected error (kcal/mol) | Matvecs HCN + HNC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.0503456066 | 0.0515237356 | -0.57622 | +0.16307 | 275 + 295 |
| 512 | 0.0513147517 | 0.0512410551 | +0.03193 | -0.01431 | 1453 + 1543 |
| 2048 | 0.0512676158 | 0.0512641585 | +0.00235 | +0.00018 | 7295 + 7855 |

## Reproduce from the repository root

```powershell
python examples/reactions/paired_study.py --case hcn-hnc-valence --profile study --caps 128 512 2048 --output runs/hcn-scale
python examples/reactions/paired_effects.py examples/reactions/results/scale-contrasts.csv --plan examples/reactions/results/scale-plan.json
python examples/reactions/scale_effects.py
python -m haar_q.algorithms.reaction_diagnostics runs/hcn-scale/hcn-hnc-valence-2333-n2048-D/REACTION_SNAPSHOTS/cycle_000003.pth --output hcn-2333-d2048.json
python -m haar_q.algorithms.reaction_cipsi -i examples/reactions/hcn-hnc-valence.yaml --support-cap 2048 --batch-size 16 --max-matvecs 30000 --output cipsi2048.json
```

Training used the v0.10.0 model and defaults with CPU float64 and one computational thread per process. Offline scoring verifies the original FCIDUMP, recomputes each saved energy and accepts low roots only with residual ≤1e−8 Eh. A new bounded block-solver restart allows stalled roots another iteration block under that same criterion.
