# HAAR-Q changelog

## 0.14.1

0.14.0 → 0.14.1 (PATCH). The H₃ saddle example now checks explicitly capped
supports against the requested determinant count and the same full-space FCI
reference. Add [six- and eight-determinant controls](examples/reactions/README.md#changing-the-fitted-space)
and a replay of the endpoint energies. The solver, defaults and saved states are unchanged.

## 0.14.0

Spin backflow accepts an optional second unique proposal without changing network initialization. The extended PSII input uses this option to probe ligand-to-metal transfer.

0.13.2 → 0.14.0 (MINOR). Adds a reusable sparse selected-space CPU product for restricted FCIDUMP calculations. It is disabled by default. The [photosystem II benchmark](examples/psii/README.md) supplies two active spaces for the Mn₄CaO₅ center, with inputs for singlet-projected VMC and selected CI. The nitrogenase examples remain available.

## 0.13.2

0.13.1 → 0.13.2 (PATCH). The standard input inherits repeated defaults from
the method files. Reaction calculations and analyses now share snapshot,
integral and contrast checks. The solver, CLI, saved format and effective
settings remain unchanged. Archived CSV and JSON files now live under
[`examples/reactions/results/`](examples/reactions/results). Update paths in
external analysis scripts that read these files directly. The [convergence
example](examples/reactions/README.md#checking-a-stable-barrier) compares
stopping rules on 24 H₃ runs and replays the HCN/HNC budget study.

## 0.13.1

0.13.0 → 0.13.1 (PATCH). Single-geometry VMC, guide sampling and reaction VMC now import their shared energy and proposal routines directly. Total-spin diagnostics live beside the determinant support code. The CLI, objective, input format and checkpoint format are preserved. The [user guide](docs/user-guide.md) collects the full calculation reference.

## 0.13.0

0.12.0 → 0.13.0 (MINOR). Molecular guided VMC and reaction VMC gain a
spatial backflow ansatz with explicit total-spin projection, electron/hole
evaluation and spin-complete determinant selection. Optional post-update
spin diagnostics, signed-overlap pretraining and localized paired trial
initialization support reproducible comparisons. The release includes a
three-seed H₄ ablation and a smoke calculation on the Pᴺ Hamiltonian.
[Theory and measurements](examples/spin_backflow/README.md)

## 0.12.0

0.11.0 → 0.12.0 (MINOR). Two compatible post-processing methods address
signed reaction energies. Frozen HAAR-VMC replicas supply cross-Hamiltonian
estimates and equal-action Ritz controls on their packed determinant union.
An independently characterized anchor supplies conditional bounds for ground
energy changes through a transported low-energy subspace, spin-resolved pair
integral bounds and a full residual. Examples record the direct estimates,
unresolved intervals and independent reference scores for each comparison.
[Theory, commands and numerical evidence](docs/reaction-gap-bounds.md)

## 0.11.0

0.10.0 → 0.11.0 (MINOR). New variational probes measure recoverable
endpoint energy in internal, external and transferred wavefunction
directions. Matched restart and phase controls quantify the additional
information supplied by the transferred state. Research examples include
HCN/HNC determinant budgets up to 2,048, actual neural checkpoint
interventions, H₃ restart comparisons and a cyclobutadiene π-space pilot.
The offline multi-root scorer retries a stalled block eigensolve once and
keeps its original residual acceptance tolerance.
[Results, prior art and limitations](docs/reaction-innovation.md)

## 0.10.0

0.9.0 → 0.10.0 (MINOR). Reaction VMC gains independent endpoint selection,
determinant budgets, per-cycle state snapshots and work measurements. Offline
analysis recovers truncation and fitting errors, spin and root weights. A
reference-free restart selector screens total spin before comparing variational
energies. A deterministic selected-CI control computes variational and
Epstein–Nesbet PT2 contrasts for tractable sectors. The H₃ and full-valence
HCN/HNC inputs include 40 final-cycle results per system, a four-arm study
runner and a paired statistical analysis for complete A–D blocks.
[Theory and reproducibility protocol](docs/reaction-protocol.md)

## 0.9.0

0.8.1 → 0.9.0 (MINOR). A new `method=reaction` computes electronic energy
differences with projected HAAR-VMC across matched molecular Hamiltonians.
The calculation supports reference-network transfer, shared determinant
selection and optional refinement using external residuals across endpoints.
VMC checkpoints now record network settings for reuse in reaction calculations.
Reaction inputs, independent FCI controls and a numerical report cover collinear
H + H₂ exchange, its model FCI saddle, and HCN → HNC isomerization.
[Method and outputs](docs/reaction-vmc.md)

## 0.8.1

0.8.0 → 0.8.1 (PATCH). This release adds molecular benchmarks and published
reference data to the existing SCI workflow.

- The English and Chinese guides compare the 108-orbital benzene example to
  the original challenge and a later CIPSI calculation, with correlation and
  total energies on a common Hartree–Fock reference.
- The Cr₂ examples now include the all-electron (48e,42o) Ahlrichs Hamiltonian
  alongside the small FCI controls.
- New molecular inputs cover [2Fe–2S], [4Fe–4S], two FeMoco model structures
  and Ru catalytic intermediate XVIII. The case studies document the integral
  sources, spin projections, independent checks and short-run results.

## 0.8.0

0.7.1 → 0.8.0 (MINOR). New optional operator-storage and partitioning modes
support larger molecular Hamiltonians. Ground- and excited-state SCI gain
explicit multi-reference initial conditions.

- FCIDUMP `cache_layout: mapped` writes the spin expansion in bounded blocks
  and maps the resulting columns. The existing sorted cache remains the default.
- Positive `common.hamiltonian_term_batch_size` distributes term ranges and
  streams oversized ranges. Selected-space products sum partial contributions.
  Selection merges the globally largest weighted paths before deduplicating their destinations.
- `options.method.haar.initial_references` adds signed molecular occupations
  to the network samples on the first fresh SCI cycle. The default SCI fit
  handles exact amplitude nodes. Single Krylov expansion accepts real path weights.
- Added a [108-orbital benzene input](examples/benzene108/input.yaml), an independent
  matrix-element check, and [two Cr₂ active-space examples](examples/cr2/README.md)
  with PySCF preparation. See the [English](docs/large-systems.md) and
  [Chinese](docs/large-systems.zh-CN.md) algorithm and validation notes.

## 0.7.1

0.7.0 → 0.7.1 (PATCH). This release corrects calculations within the
existing SCI and VMC methods and removes repeated work from their execution.

- The PySCF ground-state solver exports the signed lowest Ritz state in
  PySCF spin order and honors the standard `ecore` constant. PT2, chopping
  and standalone natural orbitals use the same signed state when available.
  Recompute these observables from saved Ritz states if earlier results
  were obtained from sampling magnitudes. A legacy pool is used when the
  checkpoint has no Ritz history. Magnitudes alone cannot recover lost phases.
- Periodic Lanczos refreshes now reorthogonalize the residual before using
  its norm as the next tridiagonal coupling. Earlier runs that replaced
  this direction with a random vector could report incorrect Ritz values.
  Independent directions still start a new block at a breakdown.
- Orbital rotations use the current basis integrals on subsequent cycles.
  Complex one-body densities and the ordering of saved occupations are
  corrected. Recompute affected rotated bases from their starting integrals.
- FCIDUMP and PySCF share restricted integral packing. Orbital jobs use the
  same FCIDUMP parser as the molecular model. PySCF skips dense expansion
  to spin-orbital integrals. Equal-weight ties at a selection cutoff can
  resolve differently when the order of packed terms changes.
- All six autoregressive MLP and Transformer unique samplers share the
  log-domain path selector. This fixes overflow for rare configurations and
  Transformer cache indexing for local dimensions above four. A fixed seed
  can give a different trajectory from an older version.
- Guide reuses the residual during sampler-only updates and handles a zero
  residual. Both SCI fitting modes share a chunked loss evaluation and use
  a forward pass to report final amplitudes.
- Restarted networks load weights at the requested precision and preserve
  the restored sampler RNG during reconstruction. The CLI stops before
  another cycle if the saved counter already reaches the absolute limit.
  Cycle limits and the checkpoint interval must be positive when set.

Measured CPU timings and reproduction instructions are in the
[performance notes](docs/performance.md#measured-workflows-in-071).

## 0.7.0

0.6.0 → 0.7.0 (MINOR). Projected VMC gains an optional bounded-memory
backward pass, alongside native Hamiltonian and FCIDUMP memory improvements.

- Set `options.method.vmc.amplitude_batch_size` to a positive determinant
  count to bound saved network activations. Energy normalization uses the
  entire selected basis, and gradients accumulate before each optimizer step.
  The default value 0 evaluates the whole batch in one pass.
- CPU and CUDA kernels compute fermionic signs with packed-bit parity and
  population-count operations.
- FCIDUMP caches use memory-mapped tensor storage to avoid eagerly allocating
  a complete CPU copy. Detailed measurements and their scope appear in
  [the performance notes](docs/performance.md).

## 0.6.0

0.5.0 → 0.6.0 (MINOR). HAAR-Q gains a single-process, single-node multi-GPU
backend for selected-space Hamiltonian products and neural wavefunction fitting.

- Set `common.device: cuda` and `common.gpu_devices: [0, 1]` to share work
  across the two visible GPUs. The first GPU owns sampling and optimizer state.
- On CUDA, multi-root SCI uses device-resident block iteration above 128
  determinants. The projected residual and orthogonality checks also apply here.
- Hamiltonian-guided expansion now ranks candidates from all participating
  GPUs before deduplication. Native CUDA kernels tile large term lists.
- Fixed incorrect connected-determinant enumeration for multi-byte
  configurations on CPU and replaced unsafe CUDA trie traversal with tiled
  reduction. Perturbative corrections computed with affected versions can
  change when external determinants or their accumulated amplitudes differ.
- On supported closed-shell geometries, the two-electron density transformation
  and analytical force contractions can use all selected GPUs.
- The FCIDUMP model packs restricted spatial integrals directly into native
  normal-ordered terms, reducing host memory during preparation. Imported
  integrals use the existing OpenFermion coefficient tolerance.
- Added a [nitrogenase P-cluster example](examples/pcluster/input.yaml) for a
  73-orbital, 114-electron FCIDUMP and single-/two-GPU numerical checks.

## 0.5.0

0.4.0 → 0.5.0 (MINOR). The input gains a multi-state SCI workflow and
analytical nuclear forces for an isolated root of a fixed determinant space.

- Select `method=excited` and `states.roots` to reuse HAAR selection and
  train on the combined state probabilities. Each cycle reports energy
  ranks, excitation gaps and projected residuals in `ROOTS`.
- Select `method=forces` with a matching closed-shell PySCF geometry,
  a canonical SCI checkpoint from this version, and a zero-based `forces.root`.
  `FORCES` gives Cartesian forces in hartree/bohr, including orbital response
  and nuclear repulsion. See the [supported cases and H₂ example](docs/user-guide.md#excited-states-and-analytical-nuclear-forces).
- The shared Lanczos routine stops at the basis dimension and can continue
  in the orthogonal complement after a true breakdown. This can change
  Ritz values in older SCI calculations that exhausted their Krylov space.

## 0.4.0

0.3.0 → 0.4.0 (MINOR). Molecular calculations gain a coordinate-based input.

- Select `system=geometry` to supply Cartesian coordinates directly in YAML
  or read a single-frame XYZ file. Specify the orbital basis, units, total
  charge and spin in the same input.
- PySCF computes RHF or ROHF molecular orbitals and the one- and two-electron
  integrals for the HAAR-Q Hamiltonian. Reported total energies include
  nuclear repulsion. The default reference is the converged SCF total energy.
- VMC, HAAR-SCI and orbital rotation can use the generated integrals. See the
  [coordinate input example](docs/user-guide.md#molecular-coordinates-with-pyscf).

## 0.3.0

0.2.0 → 0.3.0 (MINOR). The standard input gains independent selectors for
calculation method, Hamiltonian, network architecture and optimizer.

- Edit one selector in [input.yaml](input.yaml) or override it for one run,
  for example with `python -m haar_q -i input.yaml method=haar`.
- Keep shared sampling and training controls alongside per-module settings.
  The program loads the selected modules with their English-annotated defaults
  and checks their compatibility before constructing the calculation.
- Use `--show-input` to print the effective calculation and data paths.
  Existing YAML files with explicit component sections remain supported.
- In `method=guide optim=lbfgs`, both training closures now clear gradients
  at each evaluation. This corrects the accumulated gradients that could
  affect the sampling network, wavefunction and their reported energies.

## 0.2.0

0.1.0 → 0.2.0 (MINOR). The input interface adds compatible names for sampling
and optimization controls across the VMC and SCI workflows.

- Start a CPU H₂ calculation with the annotated [standard input](input.yaml).
  It includes model, network and action alternatives, their prerequisites,
  restart settings and optimizer controls.
- The [software overview](docs/user-guide.md#calculations-and-interfaces) lists the
  available workflows, compatible networks and Python interfaces.
- Pool pruning accepts both current HAAR-SCI checkpoints and legacy
  `imag` checkpoints.
- Optimizer options supplied as YAML lists, including Adam's `betas`, can
  be saved and restored through the weights-only checkpoint loader.

## 0.1.0

The previous checkout at `6d83bf5` followed the inherited `v0.0.58` tag.
This is the first release numbered independently for HAAR-Q. The increment
from the 0.0.58 baseline to 0.1.0 is MINOR because users can now select an
input file explicitly while existing Hydra invocations remain supported.

- Launch a calculation with `python -m haar_q -i input.yaml` or
  `haar-q -i input.yaml`.
- Follow VMC and HAAR-SCI runs in the terminal and inspect the energy history
  in `OSZICAR` and the detailed execution log in `OUTCAR`.
- Save numbered checkpoints and resume calculations on Windows-mounted drives
  where WSL cannot create symbolic links.
- Report the release version through the CLI, Python, package metadata and
  the calculation report. The [version policy](docs/versioning.md) describes
  how future deliveries are numbered and published.
