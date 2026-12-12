# Do probe predictions transfer to actual neural training?

This small test uses new random seeds on the same HCN/HNC Hamiltonians. Its
observable is the electronic HNC−HCN isomerization energy, including frozen-core
and nuclear offsets. The molecule, basis and matched-orbital convention are fixed.

## Frozen protocol

Use seeds 2460–2463 in arm C. Run a single outer cycle with 32 unique seed
determinants per endpoint, at most 64 proposals and a common fitted cap of 32.
The reference receives 30 warm-up steps. Both endpoints receive 80 Adam updates
with a learning rate of 0.008. Save the network checkpoints and states before
the diagnostic. For each geometry independently, fork the same checkpoint into
three interventions and make 40 fresh Adam updates at the same learning rate:

| Action | Support and starting network |
| --- | --- |
| Refit | Keep the 32 determinants and current endpoint's parameters. |
| Expand | Replace the four smallest-magnitude coefficients' determinants with four external rows ranked by absolute coupling to the checkpoint state. Keep the endpoint parameters. |
| Challenge root | Keep the same 32 determinants and start from the trained parameters at the other geometry. |

Every fork resets Adam moments. The fit minimizes the Rayleigh quotient using the
actual HAAR-Q complex MLP on the packed labels and the independently assembled
32-dimensional Hamiltonian. Both the checkpoint amplitudes' energy and the
reloaded network's energy on the original support must reproduce the parent
calculation to within 1e−8 Eh.

The intervention is selected per endpoint by the largest two-dimensional probe
gain before the branches are trained. An inconclusive signal defaults to refit.
Score the joint selection and each of the three fixed strategies against the
bundled active-space FCI energy after finishing all branches. The retrospective
best of nine joint choices gives an optimistic comparison. The free coefficients
in a two-dimensional variational probe need not be reachable by the actual network
in 40 updates, and its exterior direction may contain more than four determinants.

## Run and cost accounting

```powershell
python examples/reactions/probe_intervention.py runs/hcn-forks --output runs/hcn-forks.json
```

The JSON records parent energies, probe gains, action labels, every actual
branch's initial and final endpoint energies and all three fixed-strategy
reaction energies. Each fork performs 40 projected training matvecs and a
final measurement on 32 determinants. To construct each distinct small
Hamiltonian this reference implementation uses 32 full-sector real matvecs.
Refit and challenge-root share a matrix. The expansion arm uses a second
matrix and a ranking of the full external coupling from the checkpoint action.
The adaptive recommendation additionally pays for the baseline full-state
action and the usable probe directions. Directory I/O, selection, matrix
assembly and training times are host dependent. This is an equal-cap and
equal-update comparison, with unequal total computational cost.

## Four-seed intervention results

Signed errors below are in kcal/mol relative to the same-integral CAS(10e,9o)
FCI isomerization energy, 0.05126386514 Eh.

| Seed | Parent | Refit | Replace four rows | Copy peer weights | Probe policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2460 | +1.648 | +0.033 | +1.504 | +0.115 | +1.504 |
| 2461 | −174.567 | −175.862 | −171.028 | −175.052 | −171.028 |
| 2462 | −12.539 | −12.660 | −12.660 | −12.660 | −12.660 |
| 2463 | −12.687 | −12.722 | −18.891 | −12.721 | −18.891 |
| Mean absolute error | 50.36 | 50.32 | 51.02 | 50.14 | 51.02 |

The probe selected the four-row replacement at all eight endpoints. This
action gave the lowest final variational energy at all eight, although the
margin over the runner-up was below 0.0003 mEh at both seed-2462 endpoints.
At seed 2463 it lowered the HCN and HNC endpoint energies by 35.145 and
45.032 mEh from their parents. The difference between these lowerings
increased the absolute isomerization error by 6.20 kcal/mol. The probe accurately
identified accessible endpoint improvements in this sample, but those decisions
did not reduce mean absolute reaction-energy error. Four seeds from a single
Hamiltonian pair cannot establish a transferable policy.
[All endpoint outcomes and costs](results/probe_intervention_results.json)
