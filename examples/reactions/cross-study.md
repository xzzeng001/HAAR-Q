# Cross-Hamiltonian replay on neural reaction states

The two targets are the HNC−HCN isomerization energy in CAS(10e,9o) and the square−rectangle cyclobutadiene energy in a four-site π CAS(4e,4o). Their model-space FCI differences are +32.17 and +3.48 kcal/mol. Each experiment reuses final-cycle HAAR-VMC snapshots. The study tests what changes when the *same* endpoint wavefunctions enter different energy-difference formulas.

## Frozen comparison

HCN/HNC uses every seed from 2333 through 2342 in arms A–D at both support caps, 512 and 2048. Arms A/B train on independent supports, C/D on their union. Arms B/D transfer parameters from the reference. Cyclobutadiene uses every archived seed from 2500 through 2503 in arm C at cap 16. Consecutive seeds form disjoint pairs within each setting. This yields 40 HCN/HNC blocks and two cyclobutadiene blocks. The same five HCN/HNC seed pairs recur across the eight settings, so the 40 blocks cannot serve as 40 independent statistical replicates.

All states use the last saved cycle. We fixed the partition, all five estimators, a mean squared overlap floor of 0.0001, equal weights, and unbounded fits before computing the cross estimates. The code checks integral fingerprints, reconstructs the interleaved-to-alpha-major fermionic phases, and reproduces every original endpoint energy within 1e−8 Eh. The HCN generator aligns occupied and virtual valence subspaces separately to the HCN frame by cross-AO overlap. The cyclobutadiene generator fixes local site order and p-orbital phases. The overlap below is taken in these identified model spaces. The independent FCI values enter only for scoring. [HCN/HNC input](hcn-hnc-valence.yaml) · [Cyclobutadiene orbital and geometry construction](cbd.md)

| Fixed estimator | HCN/HNC, cap 512 | HCN/HNC, cap 2048 | HCN/HNC, both | Cyclobutadiene, cap 16 |
| --- | ---: | ---: | ---: | ---: |
| Mean two same-seed variational energy differences | 8.52 | 7.45 | 7.99 | 60.57 |
| Mean two same-seed single-pair mixed estimates | 5.53 | 3.44 | 4.49 | 56.99 |
| All four pairs, overlap-weighted least squares | 5.61 | 3.59 | 4.60 | 58.86 |
| Lowest Ritz energy in each two-replica span, then subtract | 6.71 | 9.32 | 8.01 | 49.42 |
| Mixed contraction of those two lowest Ritz vectors | 4.80 | 2.41 | 3.61 | 49.30 |

Entries are mean absolute errors in kcal/mol using 627.509474 kcal/mol per Eh. Every estimator returned a value for every block. For the diagonal single-pair mean, both component fits must pass the overlap floor. For endpoint Ritz, the retained Gram eigenvalues exceed 1e−10 times the largest Gram eigenvalue. Changing the readout on the two Ritz vectors reduced the HCN/HNC absolute error in 24 of 40 blocks. Seven of the 40 mixed Ritz estimates fell within 1 kcal/mol, compared with five direct Ritz estimates and seven mean variational estimates. Pooling four cross equations improved only 18 of 40 comparisons with the single-pair mean. [HCN/HNC block results](results/cross-hcn.csv) · [Cyclobutadiene block results](results/cross-cbd.csv)

In HCN/HNC arm D at cap 2048, subtracting the two Ritz energies gave 1.79 kcal/mol MAE, which rose to 3.43 with the mixed readout. Cyclobutadiene is a stronger failure. Every estimator gave the wrong sign in both blocks. The squared overlaps of the two Ritz states were 0.823 and 0.922, even as the mixed gap errors reached 35.30 and 63.31 kcal/mol. An overlap test can detect ill conditioning while a pair of mutually consistent, inaccurate trial states can pass it. These data allow comparisons of readout and span construction within a fixed Hamiltonian pair. They do not establish predictive performance across chemical reactions.

## Cost and reproducibility

The mean endpoint contrast is available directly from saved energies. Starting from checkpoint vectors alone, the replay computes four full-sector Hamiltonian actions per block, one for each endpoint and seed. It uses the same actions for both Ritz solves and for every mixed readout through `K = A†(H_B B) − (H_A A)† B`. Additional work consists of vector dot products and two 2×2 solves. A full-sector action spans 15,876 determinants for HCN/HNC and 36 for cyclobutadiene. These comparisons count no speedup from avoiding neural training or from avoiding a full-sector action. Each CSV row counts the actions used to recreate its matrices.

The archived JSON contains the real and imaginary parts of six complex 2×2 matrices per block. The keys `l_gram,r_gram` are endpoint Gram matrices, `l_h,r_h` are the Gram-space Hamiltonians, and `s,k` contain cross overlaps and cross-Hamiltonian contrasts. Replay from these sufficient statistics uses no additional Hamiltonian actions. Run from the repository root with fresh output paths.

```powershell
python examples/reactions/cross_study.py --case hcn-hnc-valence --blocks examples/reactions/results/cross-hcn-blocks.json --output hcn-replay.csv
python examples/reactions/cross_study.py --case cbd --blocks examples/reactions/results/cross-cbd-blocks.json --output cbd-replay.csv
```

To regenerate all 84 neural runs and contract their checkpoint vectors, use the bundled FCIDUMPs and fresh data folders.

```powershell
python examples/reactions/paired_study.py --case hcn-hnc-valence --profile study --caps 512 2048 --output outputs/cross-hcn
foreach ($seed in 2500..2503) {
    python -m haar_q -i examples/reactions/cbd.yaml "common.random_seed=$seed" "hydra.run.dir=outputs/cross-cbd/seed$seed"
}
python examples/reactions/cross_study.py --case hcn-hnc-valence --runs outputs/cross-hcn --save-blocks hcn-matrices.json --output hcn-fresh.csv
python examples/reactions/cross_study.py --case cbd --runs outputs/cross-cbd --save-blocks cbd-matrices.json --output cbd-fresh.csv
```

Checkpoint contraction and matrix replay gave identical CSVs on WSL2 x86-64, Python 3.12.3, PySCF 2.15.0, PyTorch 2.9.1+cpu and NumPy 2.5.4 using a single BLAS/OpenMP thread. Fresh stochastic runs on other builds can differ. [HCN/HNC matrices](results/cross-hcn-blocks.json) · [Cyclobutadiene matrices](results/cross-cbd-blocks.json)
