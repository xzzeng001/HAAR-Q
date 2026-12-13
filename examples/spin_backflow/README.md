# Spin-adapted backflow in HAAR-Q

The [PSII Mn₄CaO₅ example](../psii/README.md) includes 35- and 73-orbital integrals, open-shell reference occupations and singlet-projected inputs.

## What the paper demonstrates

Li, Wu, Zhang, Fang and Li benchmarked the FeMo cofactor of nitrogenase (FeMoco), CAS(113e,76o), targeting a quartet. The [8Fe–7S] P-cluster is a distinct cofactor. Both comparisons below use electronic active-space energies with the scalar core offset **excluded**. [JCTC paper](https://doi.org/10.1021/acs.jctc.6c02055) · [Author manuscript, Figure 5](https://arxiv.org/html/2604.06841v2#S2.SS5) · [DMRG Tables S4–S5](https://arxiv.org/pdf/2506.13386#page=12)

| Model | Method and orbital basis | Energy (Eh) |
|---|---|---:|
| FeMoco | SA-NNBF, localized molecular orbitals (LMO) | −1119.1621 ± 0.00086 |
| FeMoco | Ordinary NNBF, LMO | −1119.1621 ± 0.00083 |
| FeMoco | Spin-adapted DMRG, D=10000, LMO | −1119.111498 |
| FeMoco | Spin-adapted DMRG, D=10000, entanglement-minimized orbitals (EMO) | −1119.145684 |
| Reduced Pᴺ cluster, CAS(114e,73o), singlet | Spin-adapted DMRG, D=8000, LMO / EMO | −1075.518856 / −1075.519439 |

A finite-bond-dimension matrix product state has limited Schmidt rank at each cut of its orbital chain. Changing the orbital basis alone lowers the FeMoco DMRG energy by about 34.2 mEh at the same D. A backflow network conditions its orbital matrix on the entire spatial occupation pattern. Many determinants can then acquire correlated coefficients with a common set of network weights. The measured second Rényi entropy was higher near the center of the chain for SA-NNBF than for the finite-D DMRG state. This observation supports a possible entanglement-based explanation. The paper gives no exact ground energy or equal-wall-time isolation of this mechanism. [Figures 1 and 5](https://arxiv.org/html/2604.06841v2)

The two neural energies agree at the reported precision. The unadapted model's total-spin expectation nevertheless deviates from the quartet value of 3.75 by about 11.3, with distortions in group spin correlations. Spin adaptation resolves that ambiguity. In the authors' construction, every assignment with the same spatial occupations shares the spatial orbitals. A fixed spin eigenfunction supplies the spin factors of an antisymmetrized determinant sum. For FeMoco the fixed-$M_S$ CP fit used 12 terms with a reported squared fitting loss of $2.7\times10^{-8}$. Particle–hole duality reduced the determinant from 113 particles to 39. These ingredients affect spin purity, determinant cost and training separately. [Method and diagnostics](https://arxiv.org/html/2604.06841v2) · [Journal supporting information, Table S1](https://doi.org/10.1021/acs.jctc.6c02055.s001)

The optimization also benefited from an auxiliary D=100 MPS for pretraining and walker initialization, 8,192 walkers, semi-stochastic local energies, and four stages totaling 15,000 optimization steps with MinSR and AdamW. The larger neural model had about 1.64 million trainable parameters. The final energy was evaluated with an additional 819,200 samples. Sampling uncertainty, ansatz error, finite-D error and computational time are different quantities. The published comparison cannot apportion the energy gain among these choices. [Journal supporting information](https://doi.org/10.1021/acs.jctc.6c02055.s001)

## Implementation and assumptions

* **Spatial backflow.** An MLP maps spatial occupations (0, 1 or 2) to a real orbital matrix. Separate collinear alpha and beta reference columns permit different spatial shapes. Arbitrary changes of spin assignment within a spatial pattern leave this matrix invariant.
* **Total-spin projection.** Evaluate the amplitude of the collinear determinant after applying the group projector $P^S_{MM}$. At fixed $M$, the azimuthal integrations reduce analytically. The remaining integral is a Gauss–Legendre sum of rotated determinants weighted by the Wigner $d^S_{MM}$ function. The quadrature is exact for the finite angular polynomial in exact arithmetic. Paired bra rows rotate with unit determinant. For a batch with up to $u$ singly occupied sites, $\lfloor(u+2S)/4\rfloor+1$ nodes suffice. This implementation uses established spin projection in place of fitting a CP spin tensor. The cofactor derivative remains defined at rank-deficient determinant nodes. [Projected Hartree–Fock theory](https://doi.org/10.1063/1.4705280)
* **Particle–hole evaluation.** `representation: auto` uses holes above half filling. The FCIDUMP, packed samples, Hamiltonian action and reported total energy retain the electron convention. For interleaved spin orbitals the Fock complement sign is constant over the fixed electron/spin-projection sector. Pᴺ has 32 holes and its singlet requires at most 9 quadrature nodes.
* **Selection and diagnostics.** Retain all fixed-$M_S$ spin assignments of each admitted spatial pattern. This makes the selected projector commute with $S^2$. With $u$ open sites and $a$ up spins among them, a block costs $\binom{u}{a}$ rows; an oversized block is skipped intact. Tight budgets can therefore exclude exactly the many-open-shell patterns important in transition metals. Seed proposals mix near-reference excitations and sector exploration. They select a subspace for its Rayleigh quotient. The calculation uses the exact Hamiltonian action inside that subspace; the authors used full-space VMC with MCMC and semi-stochastic local energies.
* **Signed trial initialization.** `method=pretrain ansatz=spin_backflow` uses normalized overlap with supplied signed amplitudes on their provided support. The input is a Torch pair (unique packed electron configurations, matching coefficients) with the same orbital order, phases and sector. A prior SCI or MPS calculation can supply those coefficients. A normalized overlap on the supplied rows measures agreement only there. The Pᴺ example uses a cheaper diagonal trial and does not train from a D=100 MPS.

`twice_spin` is the integer $2S$; `null` selects $|2M_S|$. `reference_occupation` is an optional string of 0/a/b/2 in integral orbital order. A target with $S>|M_S|$ requires at least $2S$ singly occupied orbitals in the reference. For post-update spin checks set `options.method.vmc.spin_diagnostic_twice_s` to the same integer. The checkpoint stores normalized selected amplitudes, $\langle S^2\rangle$ and $\|(S^2-S(S+1))\psi\|$. The cycle energy is the last evaluation *before* the optimizer's final update.

## Matched H₄ comparison

Four H atoms in a straight line, STO-3G, restricted HF orbitals, all 36 determinants in the $M_S=0$ sector, target singlet. Each model received 120 Adam steps at learning rate 0.01 for each seed 2333–2335. The two backflows start with the same 352 parameters; their readout differs only by the spin projection. The MLP has 689 parameters. PySCF provides an independent singlet FCI reference and $S^2$ action.

| Adjacent H–H distance | Original MLP | Collinear backflow | Spin-projected backflow |
|---|---:|---:|---:|
| 1.0 Å | 54.139 | 6.962 | 1.164 |
| 2.0 Å | 58.175 | 18.693 | 1.124 |

Entries are mean energy errors in mEh. Projection lowered the error in all six paired comparisons and its largest spin residual was below $10^{-14}$. Two of the six projected runs missed 1 kcal/mol. Costs per update differ because projection evaluates rotated determinants. This small full-sector control measures the effect of the ansatz at fixed optimizer steps. [Individual results](h4-results.csv) · [Reproduction script](benchmark.py)

## Run the examples

From the repository root with the HAAR-Q scientific Python environment active:

```powershell
python -m haar_q -i input.yaml ansatz=spin_backflow options.method.vmc.spin_diagnostic_twice_s=0
python examples/spin_backflow/benchmark.py --output h4-replay.csv
python -m haar_q -i examples/psii/input.yaml
python -m haar_q -i examples/psii/extended.yaml
```

The earlier nitrogenase control requires a separate integral file.

```powershell
python examples/spin_backflow/paired_reference.py "J:/paper/HAAR-SCI/data2/Pcluster/models/FCIDUMP"
python -m haar_q -i examples/pcluster/spin-backflow.yaml "files.fcidump=J:/paper/HAAR-SCI/data2/Pcluster/models/FCIDUMP"
```

When invoking Linux Python from PowerShell via WSL, use `/mnt/j/paper/HAAR-SCI/data2/Pcluster/models/FCIDUMP` for the integral path. The Pᴺ example targets the published LMO ordering with SHA-256 `b8f31dfc6429feceb9e7bc1d6ca62c1c0326eb0cd536978d8543bc8040fded94`. The scalar in that file is −16416.7064728 Eh, so the matching LMO D=8000 total energy is **−17492.2253288 Eh** to the precision of the published reference. A different orbital order requires a regenerated reference string. [Pᴺ integrals](https://github.com/zhendongli2008/Active-space-model-for-PClusters/blob/master/FCIDUMP_pN.zip) · [DMRG reference](https://arxiv.org/pdf/2506.13386#page=12)

### Pᴺ measurements on the published integral file

The unmodified file contains 41,528,584 packed Hamiltonian terms. In the native LMO order, starting from the first 57 doubly occupied orbitals gives a determinant energy of −17403.674085912 Eh. Twenty energy-lowering exchanges of occupied and empty orbital pairs reduce the diagonal energy to −17489.635629912 Eh. An independent PySCF density-matrix calculation reproduces the latter value. This is a local minimum of the fixed-orbital closed-shell diagonal search; it contains no explicit local Fe moments. The reference string in the example records the result of this search.

| Initial occupation | Requested seeds / cap / Adam steps | Rows retained | Last reported VMC total (Eh) | Post-update singlet residual |
|---|---|---:|---:|---:|
| First 57 orbitals paired | 4 / 8 / 2 | 7 | −17403.6653203392 | 4.91 × 10⁻¹⁸ |
| After pair exchanges | 4 / 8 / 2 | 7 | −17489.6270632583 | 9.81 × 10⁻¹⁸ |
| After pair exchanges | 8 / 32 / 5 | 31 | −17489.6697609558 | 7.85 × 10⁻¹⁷ |

These are one-cycle CPU runs with seed 2333, float64, singlet projection, width 16, 32 holes and the same FCIDUMP. At 7 rows the neural result even lies above the inexpensive paired determinant. At 31 rows it improves the paired determinant by 0.03413 Eh and remains **2.55557 Eh above the LMO D=8000 reference**. The latter run changes both support budget and training steps. Sixteen of twenty proposed spatial patterns fit. To reproduce it append `sampling_control.seed_count=8 sampling_control.target_basis_size=32 training.optimizer_steps=5` to the Pᴺ command. To reproduce the first row set the reference to the first 57 pairs followed by 16 empty orbitals.

For a signed trial dataset, the two-stage workflow below fits trial coefficients and then optimizes the VMC energy. Use a fresh output directory for each stage.

```powershell
python -m haar_q -i input.yaml method=pretrain ansatz=spin_backflow files.dataset=trial.pth hydra.run.dir=outputs/spin-trial
python -m haar_q -i input.yaml ansatz=spin_backflow common.parent_path=outputs/spin-trial/data.pth hydra.run.dir=outputs/spin-fit
```

## 中文解读

FeMoco 的结果说明神经 backflow 能用一组共享参数描述非局域关联，而显式投影可以在能量几乎相同时辨认并排除错误的自旋态。论文的 FeMoco 能量优于所列的有限键维 DMRG；把这项结果推广到 Pᴺ，需要用后者自己的积分、核与冻结轨道常数、自旋多重度和参考能量重新验证。

本项目在实际 Pᴺ 积分上检验了空穴表示、自旋投影和小组态空间的能量优化。对大体系，单重态诊断通过只说明所选波函数的自旋正确。评价基态精度还需要增加组态预算、检查被跳过的高开壳层占据模式、比较不同磁耦合初态，并监测相对文献能量的差距。
