# Reaction energies with projected HAAR-VMC

Version 0.10 adds independent supports, optional fitted-space caps, state exports,
and offline spin and energy diagnostics. See the [research protocol](reaction-protocol.md)
for the four-arm design and scoring definitions. The v0.9.0 report below documents
the original union-support experiments.

Each geometry has its own Hamiltonian and wavefunction. HAAR-Q can warm up
one wavefunction, copy it to the other geometries, then optimize all of them
on a common set of determinant labels. The primary output is an electronic
energy contrast in hartree and kcal/mol. Full numerical results, including
failed optimizations, are in the [Chinese report](reaction-vmc-report.pdf)
and [per-seed controls](../examples/reactions/results/controls.csv).

## Run from PowerShell

From the repository root, in the Python environment used to run HAAR-Q:

```powershell
$run = 'outputs/h3-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
python -m haar_q -i examples/reactions/h3-exchange.yaml "hydra.run.dir=$run"
Get-Content "$run/REACTION.tsv"
$job = Get-Content "$run/REACTION.json" -Raw | ConvertFrom-Json
$job.cycles[-1] | Format-List
python -m haar_q -i examples/reactions/hcn-hnc.yaml
python -m haar_q -i examples/reactions/h3-saddle.yaml
```

The first example evaluates the forward and reverse rises to a symmetric
H–H–H geometry and the energy change on atom exchange. The second gives
the HCN → HNC isomerization energy. The third uses a first-order saddle
located on the model FCI surface and reports its forward and reverse heights
above the finite-separation endpoints. The preparation script checks the
Cartesian gradient, projects out translations and rotations, and tests the
negative mode against the hydrogen exchange coordinate at two step sizes.
Each YAML has a matching PySCF integral preparation and FCI reference in
the [example guide](../examples/reactions/README.md).
The run itself reads the supplied FCIDUMPs. The standard `input.yaml` also
accepts `method=reaction`; the dedicated examples supply the benchmark budgets.

## Define a new calculation

Copy a reaction example and replace its entire `reaction` section with the
endpoints for your study. For two geometries, use the following form.

```yaml
reaction:
  endpoints: {R: reactant.FCIDUMP, P: product.FCIDUMP}
  reference: R
  orbital_convention: "Describe the atom map, orbital labels, phases, active and frozen spaces, and scalar offsets."
  contrasts:
    reaction_energy: {P: 1, R: -1}
```

For a forward electronic barrier, include a third FCIDUMP for a separately
characterized transition state, then add `forward: {TS: 1, R: -1}` and
`reverse: {TS: 1, P: -1}`. With an arbitrary path image these values are
the energy rises to that image. A saddle-point search, vibrational analysis,
zero-point energy and thermal or solvent corrections are separate calculations.

Prepare each endpoint from the same atoms using a consistent basis family,
spin projection, charge, orbital ordering and scalar energy convention.
Represent dissociating fragments together as a single supersystem at each
geometry. Increase their separation to test the asymptotic energy. Each
FCIDUMP must include nuclear repulsion and all frozen-orbital contributions
once. Keep the same active orbital characters throughout the reaction.
An orbital permutation changes the meaning of a determinant label. Orbital
rotations and signs also affect the transferred wavefunction. Inspect
cross-geometry orbital overlaps and explicitly match the orbitals **before**
writing the integrals. Matching header counts alone cannot establish this.
The code checks NORB, NELEC and MS2 and records your orbital convention.
Different electron counts, spin-projection sectors or separately sized
fragment spaces require separate calculations. Paths in the input are
relative to the YAML file.

## How the difference is calculated

1. On the reference endpoint, sample a trial space, expand with its
   Hamiltonian and take `warmup_steps` energy-minimizing updates.
   With `transfer: true`, initialize the other endpoints from these weights.
   Each endpoint gets its own optimizer and can relax independently.
2. In each cycle take up to `sampling_control.seed_count` unique samples at
   every endpoint. Expand each proposal toward `target_basis_size` using its
   own Hamiltonian. Deduplicate the union of all proposals and any rows
   shortlisted in the previous cycle. The common space can exceed the
   per-endpoint target. A new cycle can drop rows from an earlier cycle.
3. With the space held fixed, minimize each normalized projected Rayleigh
   quotient for `training.optimizer_steps`. Opposite signs in the requested
   contrast enter the measurement only. Minimizing a signed energy difference
   itself could drive one endpoint up in energy.
4. Recompute every endpoint after its final update. Write its normalized
   coefficients as $v_g$, its projected Hamiltonian as $H_g$, and the current
   reference energy as $c$. The contribution from row $i$ is
   $d_{gi}=\mathrm{Re}\{v_{gi}^*[(H_g-cI)v_g]_i\}$. For coefficients
   $a_g$ summing to zero, the reported contrast is
   $\sum_i\sum_g a_g d_{gi}=\sum_g a_g E_g$.
   It stays defined for rows with zero amplitude. The summation is exact
   for the evaluated projected wavefunctions up to floating-point roundoff.
5. Optionally set `options.method.reaction.refinement_count=K`. From each
   normalized endpoint propose up to K new external rows by Hamiltonian
   connectivity, then merge the lists. Evaluate all paths from the current
   basis into each candidate, score each row by its largest absolute
   residual across endpoints, and carry up to K rows into the **next**
   common space. A single-cycle run can report these residuals but cannot
   benefit from the shortlisted rows.

To start from an existing compatible HAAR-Q VMC or endpoint network, set
`reaction.reference_checkpoint` to its file path. The reference loads the model
weights before warm-up. Every endpoint starts paired training with fresh
optimizer state. For example, append `options.method.reaction.save_networks=true`
to a run. Its `REACTION.json` maps each geometry to a checkpoint path relative
to that output directory. In a new YAML, specify the desired checkpoint
relative to the new YAML or by absolute path. Check the orbital correspondence
yourself when reusing weights. Older standalone VMC checkpoints can lack
orbital, sector and architecture metadata.

Use `options.method.reaction.transfer=false` for a matched independent-start
control. The reference still receives the configured warm-up. Use
`options.method.reaction.amplitude_batch_size` to chunk network evaluations.
All endpoint networks and Hamiltonians remain resident during a calculation.
The published examples use float64 on CPU and a small MLP. They provide
no timing or scaling measurement for a large Transformer or a GPU cluster.

## Read and check a result

`REACTION.tsv` gives one contrast per cycle in Eh and kcal/mol.
`REACTION.json` retains endpoint energies, projected residual norms,
external candidate counts, screened external residual norms, signed
contrasts, sector dimension and settings. A projected residual measures
$\|(H_{SS}-E)v\|_2$ on the current support. The screened external residual
measures $\|H_{TS}v\|_2$ over the external candidates actually tested.
Missing candidates can make the latter small. An excited eigenvector can
also have a small residual. Neither quantity bounds the error in the gap.

For a three-geometry calculation, check
$\Delta E_\mathrm{forward}-\Delta E_\mathrm{reverse}=\Delta E_\mathrm{reaction}$.
That identity checks bookkeeping. To assess accuracy, compare each endpoint
energy across seeds, enlarge the selected space and optimization budget,
and test the difference against an independent reference in the same orbital
space when available. The H₃ example has an additional exact symmetry check:
the mirrored endpoints have equal ground-state energies. In the HCN example
the default seed gives a gap within 0.5 kcal/mol of active-space FCI even
though the endpoint residuals remain sizeable. Shared supports address
inconsistent truncation; they do not guarantee common optimization errors,
a variational bound on a difference, or chemical accuracy.

## Scientific antecedents

- Filippi and Umrigar used correlated sampling in real-space QMC to compute
  forces and potential surfaces. HAAR-Q pairs discrete determinant supports
  and explicitly contracts the projected amplitudes. [Phys. Rev. B (2000)](https://doi.org/10.1103/PhysRevB.61.R16291)
- Scherbela and co-workers investigated sharing wavefunction parameters
  across geometries, including barrier calculations, and later examined
  pretrained neural wavefunctions across molecules. These precedents motivate
  the reference warm start. [Nature Computational Science (2022)](https://doi.org/10.1038/s43588-022-00228-x) · [Nature Communications (2024)](https://doi.org/10.1038/s41467-023-44216-9)
- Giner, Scemama and Caffarel used a common perturbative selection criterion
  along the F₂ curve. HAAR-Q instead evaluates projected and screened external
  residuals and can promote configurations needed at any endpoint. [J. Chem. Phys. (2015)](https://doi.org/10.1063/1.4905528)
