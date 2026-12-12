# Frozen-state H₃ bond perturbation

The two asymptotes of `H + H₂` become identical under reflection. Elongating the product H–H bond makes their electronic energy difference nonzero while preserving a geometrically specified site correspondence. The first experiment measures error under these bond perturbations. A second experiment uses fresh seeds and adds the stationary saddle.

Run from the repository root in the HAAR-Q environment with PySCF installed.

```powershell
python examples/reactions/transport_h3.py --output h3-replay.json
```

`results/transport_h3_states.json` contains the normalized complex coefficients of 20 frozen HAAR-VMC pairs, keyed by seed and accompanied by SHA-256 hashes of their original snapshots. The exporter verifies each energy against its training manifest. To regenerate the archive from training, use a fresh study directory.

```powershell
python examples/reactions/paired_study.py --case h3-exchange --profile study --arms C --output h3-original
python examples/reactions/transport_h3_states.py h3-original --output h3-states.json
python examples/reactions/transport_h3.py --states h3-states.json --output h3-replay.json
```

## Design

Arm C used a shared nine-determinant support, independent endpoint fits, and seeds 2333–2352. Each geometry reuses cycle 3 and the same four disjoint consecutive blocks of five seeds. Keep `R` at bond spacings (4.0, 0.74) Å. Set `P` to (0.74 + displacement, 4.0) Å. No amplitudes are retrained at the new bond lengths. Both ends use the moving site-labelled Löwdin STO-3G orbitals and the fixed (2α, 1β) sector. Reverse the three sites on the product and apply the induced creation-operator parity in each spin string. The replay checks the entire reflected matrix against the reactant matrix at zero displacement.

Each block contributes one gap. The single-pair comparator averages the admissible diagonal pairs. The cross-replica estimator fits all 25 equations to the same five runs per endpoint. Both use the predeclared squared-overlap threshold of 0.0001. The overlap mass ranges from 0.619 to 1.000 across blocks. At each displacement 19 of 20 diagonal pairs and all four cross-replica blocks pass. No estimates are clipped. Full raw results, including the identity control and every block, appear in `results/transport_h3_results.json`.

## Error against FCI

The reference column is the signed P−R model energy difference. Other columns report the mean absolute error across four blocks in kcal/mol. The geometries share the same frozen states.

| H–H extension (Å) | FCI gap | Mean endpoint subtraction | Reactant-only ⟨ΔH⟩ | Product-only ⟨ΔH⟩ | Single-pair mean | All cross pairs | Integral interval midpoint |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.105 | 32.172 | 0.697 | 0.615 | 0.948 | 0.081 | 8.336 |
| 0.05 | 1.435 | 30.713 | 3.310 | 2.963 | 4.657 | 0.477 | 40.218 |
| 0.10 | 4.757 | 29.034 | 6.209 | 5.663 | 9.139 | 1.137 | 77.032 |

At zero displacement the integral-only and all ΔH estimators reproduce zero to roundoff. At 0.10 Å the all-pairs result exceeds 1 kcal/mol absolute error in three of four blocks. The reported FCI value includes nuclear repulsion. The tiny benchmark builds the complete nine-dimensional Hamiltonian and diagonalizes it for scoring. Its timing does not characterize large active spaces.

### Stronger restart controls added after the first comparison

Both selecting the lowest-energy restart at each geometry and finding a Ritz ground state in each five-vector span use the same frozen vectors. The latter involves two small projected eigenproblems per block. Each selected/optimized pair can be evaluated with endpoint subtraction or the one-pair cross formula.

| H–H extension (Å) | Lowest restart subtraction | ⟨ΔH⟩ in best reactant restart | Ritz subtraction | Cross formula on same Ritz states |
|---:|---:|---:|---:|---:|
| 0.01 | 0.0185 | 0.0042 | 0.0064 | 0.0037 |
| 0.05 | 0.1191 | 0.1052 | 0.0963 | 0.0940 |
| 0.10 | 0.4339 | 0.4204 | 0.3780 | 0.3762 |

The lowest-energy restart outperforms the unpurified all-pairs fit at every nonzero extension. The cross formula on Ritz states yields a small additional reduction relative to subtracting their Ritz energies.

## Fresh-seed test at the saddle

Before examining new results we fixed seeds 4201–4220, four disjoint five-seed groups, the 0.0001 overlap threshold and the same training protocol. The primary comparison requires all four block estimates to be available and the all-pairs barrier MAE to beat both the minimum restart and Ritz subtraction. The secondary comparison applies the single-pair formula to the same Ritz states. The test also repeats the original bond perturbations on the new seeds.

```powershell
python examples/reactions/transport_h3.py --holdout --output h3-holdout.json
```

To regenerate this archive, append `--seeds (4201..4220)` to the PowerShell training command above and point `--output` at a fresh directory. Invoke `transport_h3_states.py` on that directory with `--holdout`. The repository supplies both the states and the resulting scores.

The primary target S−R uses the equal-bond path point (0.93 Å, 0.93 Å). TS−R uses the archived first-order saddle at (0.9367957272 Å, 0.9367957272 Å). For TS, carry the newly trained S amplitudes into the nearby saddle Hamiltonian without refitting. Both comparisons preserve the native site order. Each numerical column after FCI is MAE in kcal/mol across the four held-out groups.

| Target | FCI gap | Mean endpoint subtraction | All cross pairs | Lowest restart subtraction | Ritz subtraction | Cross formula on Ritz states |
|---|---:|---:|---:|---:|---:|---:|
| S−R path height | 20.5790 | 22.9364 | 23.2730 | 0.000999 | 0.000367 | 0.164719 |
| TS−R stationary barrier | 20.5562 | 22.8229 | 23.0559 | 0.003004 | 0.001107 | 0.184314 |

All four blocks were accepted at both geometries. Their overlap masses span 0.244–0.558. Both barrier comparisons fail the planned accuracy criterion. The gap can be badly biased even with substantial overlap, and the cross formula loses accuracy even after Ritz purification. These are model electronic barriers for nine determinants in STO-3G.

For held-out product bond displacements of 0.01, 0.05 and 0.10 Å, the unpurified cross fit gives MAEs of 0.064, 0.394 and 0.977 kcal/mol. Lowest restart subtraction gives 0.018, 0.119 and 0.433. Cross evaluation on the two Ritz states gives 0.00373, 0.09326 and 0.37348, compared with 0.00502, 0.09462 and 0.37495 for Ritz subtraction. This reproduces the small advantage near the known reflection on independent seeds of the same model. The stationary-barrier result limits its scope.
