# Trial-state warm starts for HAAR-VMC: H₁₀ ring pilot

**Scope:** classical CPU pilot of the effect of signed trial initialization on
HAAR-VMC. The H₁₀ ring is the public QiankunNet-QSCI example, not the linear
H₁₀ in the ph-AFQMC paper that motivated the diagnostic. This does not run
AFQMC, QPU sampling, or a production extrapolated benchmark.

## Matched comparison

- Same restricted FCIDUMP, 10 electrons / 10 spatial orbitals, fixed
  (N_\alpha=N_\beta=5). PySCF FCI: `-5.4229584336108925 Eh` including the FCIDUMP constant.
- USCI-A and USCI-B: replay two published circuit files (84 and 136 logical
  CX gates). Keep at most the eight largest-magnitude amplitudes and retain
  signs. There are 8 and 14 nonzero outcomes before pruning, respectively.
  Retained probability mass is 100% and 93.19%, respectively. These are
  ideal logical amplitudes, not shot-derived signed coefficients.
- HCI-cap: classical baseline with the variational heat-bath criterion
  `max_i |H_ai c_i|`. Add exactly one determinant of highest score per
  iteration and rediagonalize, stopping at eight determinants. This is a
  rank-capped implementation of the variational selection rule underlying
  SHCI, not a Dice run, a semistochastic PT2 result, or a PT2-corrected
  trial. The comparison is at matched trial size and optimizer budget, not
  demonstrated equal end-to-end acquisition cost.
- Three warm-start arms use the same built-in 32-hidden-unit restricted HAAR
  MLP, signed HAAR pretraining loss and 64 Adam updates; pair the random
  network initialization and sampling seed. The cold diagnostic skips
  this pretraining, so it is *not* a matched-total-update baseline.
- VMC runs three cycles of 8 unique draws, native Hamiltonian expansion to
  64 configurations and 16 Adam updates/cycle. The harness calls the
  repository's normal `expand_seeds`, FCIDUMP Hamiltonian implementation,
  autoregressive generation and `_projected_energy_loss`; it does not patch
  the production CLI or change the projected Rayleigh quotient.
- Separately compute the exact full-space expectation (all 63,504 determinant
  amplitudes, including unsampled tails), full variance and FCI fidelity.
  Also compute projected network energy and Ritz energy on each sampled
  support. The latter is a diagnostic lower bound for that selected support,
  not an extra optimization available to the VMC arm.
- Cross-check every evaluated support energy against an independently
  contracted PySCF Hamiltonian with explicit determinant-order phases. The
  tolerance is 1e−9 Eh. Pairing improves precision but five random seeds are
  descriptive only; report median and observed min/max, not confidence
  intervals or significance.

## Pilot result

Five matched seeds per warm arm. Errors below are in mEh from the same FCI.
Square brackets show observed min/max, not confidence intervals.

| Signed seed | Trial error | Cycle-3 exact full-space error, median [range] | Cycle-3 projected error, median | Cycle-3 Ritz error, median |
|---|---:|---:|---:|---:|
| USCI-A | 375.134 | 137.962 [134.204, 146.954] | 130.955 | 65.197 |
| USCI-B | 586.275 | 127.896 [122.376, 149.762] | 121.176 | 65.509 |
| HCI-cap | 101.737 | 142.080 [125.294, 212.683] | 112.899 | 65.509 |

USCI-B began with the worst sparse-state energy but had the lowest median
full-space error after the fixed VMC budget. For the fair paired comparison,
its full-space error minus HCI-cap's had median −2.917 mEh and range
−84.787 to +16.019 mEh (B lower in 3/5 pairs). Conversely, HCI-cap had
the lowest median training-support error. The comparable Ritz floors do
not establish equal neural optimization. This pilot shows that rankings can
change with the metric and the seed; it does not show a stable USCI edge,
chemical accuracy, or a quantum advantage. The fixed spin populations
do not ensure an exact spin eigenstate.

## Reproduce

Run from the HAAR-Q repo root with its normal Python 3.12+ dependencies.
Tested with torch 2.9.1+cpu, PySCF 2.15.1, NumPy 2.3.5, and one thread.

```bash
git clone --filter=blob:none --no-checkout https://github.com/xzzeng001/QiankunNet-QSCI.git
git -C QiankunNet-QSCI sparse-checkout init --cone
git -C QiankunNet-QSCI sparse-checkout set all_data/H10/ring
git -C QiankunNet-QSCI checkout --detach d07c0bf05ed143997e6b5d62c999f798fad648b1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python examples/trial_seeds/reproduce.py --ring QiankunNet-QSCI/all_data/H10/ring --output results-local.json
python examples/trial_seeds/summarize.py results-local.json
```

The reproduction script checks the SHA-256 of all three public inputs.
No circuit compiler, Qiskit, device access, or private inputs are needed.
Native assembly may compile C++ extensions on first use. Timings exclude
shared FCI references and offline diagnostics, and circuit replay time is
not QPU execution time.

## Next decision

Do not pick a USCI circuit solely by the initial sparse-state energy or the
last projected energy. First re-run with an actual signed Dice SHCI pool
on the identical integrals, equal determinant count and training budget;
separately use same-label Ritz coefficients to distinguish label quality
from amplitude quality. Increasing warm-up or support size should be a
separate frozen-budget test. Stop the quantum-specific path if the best
classical seed reaches the same held-out target with less total acquisition
and optimization cost.
