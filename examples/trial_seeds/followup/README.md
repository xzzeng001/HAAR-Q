# Same-support Ritz and actual Dice/SHCI control

This is the same public H10 ring, FCIDUMP and HAAR-VMC harness as the parent
pilot. Two new interventions: replace only the signed amplitudes on each
eight-label USCI support by its own lowest Ritz vector; and run real Dice
SHCI to obtain an independently selected signed trial. No QPU data or
AFQMC. The training budgets (five paired random seeds, 64 warm-up updates,
three cycles of 16 VMC updates, eight proposals per cycle and basis cap 64)
are unchanged; end-to-end acquisition cost is not matched.

The pinned upstream Dice binary built from source
`f0f0850de73f2f02953ff6552315889d47255b6f` (GCC serial, Boost 1.83) used
fixed variational epsilon1 = 0.001 Eh and no PT2. PT2 is an energy correction,
not the signed variational seed. Dice exported all 2,134 selected amplitudes;
transform alpha/beta phases to interleaved HAAR ordering, recompute the
full exported Rayleigh energy (−5.419287271283 Eh, same as `shci.e` to
1e-12 Eh), and only then take and normalize the top eight. The larger
pool is not used in VMC. A fixed-support re-Ritz arm uses the same eight labels.
A pinned upstream diagnostic prints "Error here" on the nPTiter=0 exit
after writing the complete variational outputs; neither that message nor
a zero process code is used as a validation criterion. We check energy,
norm, population, binary length, sign phases and label uniqueness.

All errors below are mEh relative to the same FCI. Ranges are min/max,
not confidence intervals. Projected energies use each run's own support.

| Arm | Initial exact signed trial | Final full-space median [range] | Final projected median |
|---|---:|---:|---:|
| USCI_A | 375.134 | 137.962 [134.204, 146.954] | 130.955 |
| USCI_A_Ritz | 101.411 | 147.690 [132.390, 190.255] | 116.982 |
| USCI_B | 586.275 | 127.896 [122.376, 149.762] | 121.176 |
| USCI_B_Ritz | 113.467 | 127.216 [116.250, 143.694] | 112.609 |
| HCI_cap | 101.737 | 142.080 [125.294, 212.683] | 112.899 |
| Dice_raw | 101.727 | 136.400 [126.016, 159.815] | 114.667 |
| Dice_Ritz | 101.191 | 125.386 [121.162, 148.292] | 112.616 |

| Paired final error difference | Median [range] | First arm lower |
|---|---:|---:|
| USCI_A_Ritz − USCI_A | +1.019 [-10.303, +52.294] | 2/5 |
| USCI_B_Ritz − USCI_B | -4.195 [-32.952, +17.898] | 4/5 |
| USCI_B − Dice_raw | -3.640 [-31.919, +12.803] | 3/5 |
| USCI_B_Ritz − Dice_Ritz | -6.114 [-28.476, +22.533] | 3/5 |

A much better sparse-state energy does not guarantee a better VMC state.
No robust USCI advantage or chemical accuracy is established.

For the archived seed-37 replay, the support labels and norm are retained.
We decompose E−E_FCI into unnormalized within-support, outside-support
and cross-block terms on the same normalized full neural vector. The
cross term is not a tail probability; this diagnostic does not treat the
different arms' supports as a single shared basis.

| Original arm, seed 37 | Final support mass | Within/outside/cross (mEh) |
|---|---:|---|
| USCI_A | 0.981854 | +114.106 / +23.335 / +0.520 |
| USCI_B | 0.987897 | +118.907 / +8.880 / +0.109 |
| HCI_cap | 0.863740 | +86.961 / +129.107 / -3.385 |

## Reproduce

Follow the parent README to install HAAR-Q and retrieve pinned QiankunNet-QSCI
H10 assets. Run from the HAAR-Q root (Linux/bash), with the parent
dependency versions and one CPU thread:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RING="$PWD/QiankunNet-QSCI/all_data/H10/ring"
F="$PWD/examples/trial_seeds/followup"
python "$F/reproduce.py" --ring "$RING" --output results_ritz-local.json
python "$F/reproduce.py" --ring "$RING" --archived-trials examples/trial_seeds/results.json --seeds 37 --output replay_37-local.json
mkdir -p dice-h10
cp "$RING/circuit/FCIDUMP" dice-h10/
cp "$F/dice.dat" dice-h10/
(cd dice-h10 && /absolute/path/to/pinned/Dice dice.dat)
python "$F/reproduce.py" --ring "$RING" --dice dice-h10/dets.bin --output results_dice-local.json
```

The Dice source and its build guidance are public at
[upstream](https://github.com/sanshar/Dice/tree/f0f0850de73f2f02953ff6552315889d47255b6f).
The input recipe, signed top-eight amplitudes, independent energy checks,
raw warm-start metrics, and archived support diagnostics are included; the
Dice binary, third-party coordinates/input integrals, and compiled cache
are not redistributed here.
