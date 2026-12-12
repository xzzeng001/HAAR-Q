# When can an energy change be resolved from another geometry?

Two experiments ask different questions. The first changes the energy estimator for the *same* HAAR-VMC states and measures the error against full configuration interaction (FCI). The second supplies additional spectral information at one reference geometry and asks how accurately a change in the ground energy can be bounded without diagonalizing the target Hamiltonian. All energies below include the scalar/core term. Comparisons concern the specified active-space Hamiltonians.

## Direct estimates from neural replicas

Identify two fixed-particle and fixed-spin-projection determinant spaces by a stated orbital map. Let normalized trial columns be $a_i,b_j$, $D=H_B-H_A$, $S_{ij}=a_i^\dagger b_j$ and $K_{ij}=a_i^\dagger D b_j$. For exact endpoint eigenvectors with the same target energy at each respective endpoint, $K=\Delta E S$. The single-pair quotient is the **integral Hellmann–Feynman formula**. Its behavior for approximate wavefunctions, including comparisons to ordinary energy subtraction, was already studied in 1967. [Epstein, Hurley, Wyatt and Parr](https://doi.org/10.1063/1.1712080)

For nonnegative replica weights with unit sum at each endpoint, minimize $\sum_{ij} w_i w_j |K_{ij}-xS_{ij}|^2$ over real $x$. The solution is $\operatorname{Re}\sum w_iw_j S_{ij}^*K_{ij}/m$, where $m=\sum w_iw_j |S_{ij}|^2$. We also report a variational gap in the two independently optimized replica spans, and apply the one-pair formula to exactly those two Ritz vectors. The overlap guard rejects $m<10^{-4}$ by default. At fixed trial states, Hermitian operator perturbations of norm $\epsilon$ change the raw fit by at most $\epsilon\sum w_iw_j |S_{ij}|/m$. A large overlap or small fit residual says little about the populations of incorrect roots. The mixed readout can have a first-order wavefunction error even when variational endpoint energies have only second-order errors. [Early quantitative assessment](https://doi.org/10.1063/1.1670221)

The postprocessor uses the union of packed determinant rows. Since $K=A^\dagger(H_B B)-(H_A A)^\dagger B$, each geometry requires one Hamiltonian action per replica on that union. These products also give the Ritz controls. Original snapshot energies alone suffice for ordinary subtraction and minimum-restart selection, which are cheaper controls. Orbital order, phase and fermionic signs must be consistent. The generic CLI uses the matched labels declared in the snapshots; the H₃ research runner additionally implements physical site reflection.

| Target and comparison | Variational Ritz subtraction | Cross formula on the same Ritz states |
|---|---:|---:|
| HNC−HCN, 40 two-seed blocks | 8.015 | 3.606 |
| Cyclobutadiene square−rectangle, two blocks | 49.421 | 49.303 |
| H₃ stationary barrier, four fresh five-seed blocks | 0.00111 | 0.18431 |

Entries are MAEs in kcal/mol. The HCN result improves in 24/40 blocks. The same five seed pairs recur across eight settings. Both cyclobutadiene predictions have the wrong sign despite squared Ritz overlaps of 0.823 and 0.922. For the H₃ saddle, fresh seeds 4201–4220 gave an unpurified all-pairs MAE of 23.056 kcal/mol against a model barrier of 20.556 kcal/mol. Every block passed the overlap guard. The saddle uses frozen states from the nearby symmetric path point as documented. [HCN and cyclobutadiene, raw blocks and controls](../examples/reactions/cross-study.md) · [H₃ development and prospective barrier tests](../examples/reactions/transport_h3.md)

## Bounds transferred from an anchor

Let $[a_-,a_+]$ contain the anchor ground energy and let $d_- I\preceq D\preceq d_+ I$ in the common sector. Then the true ground gap lies in $[d_-,d_+]$. To compute the latter without constructing the many-body matrix, partition a fraction $t$ of the one-electron difference into the two-particle terms. At fixed $N\ge2$ add $t(h_i+h_j)/(N-1)$ to each pair, leaving $(1-t)\sum_i h_i$ in the one-body term. Sum extreme one-particle occupation energies by spin and extreme pair energies by the counts of like/unlike-spin pairs. Like-spin pairs occupy the antisymmetric spatial sector. Intersect the intervals at $t=0,1/4,1/2,3/4,1$. This specialization of subsystem lower bounds allows one- and two-electron changes to cancel before bounding. The implementation caps the dense spatial-pair eigensolve at 16 orbitals. [Hall–Post decomposition review](https://arxiv.org/abs/1910.08295)

Take an orthonormal block $U$ containing the lowest $k$ anchor eigenvectors (including multiplicities), $Q=I-UU^\dagger$. A lower bound on the first omitted anchor energy, plus $d_-$, yields $\gamma$ with $QH_BQ\succeq\gamma Q$. Compute $M=U^\dagger H_BU$ and $C=QH_BU$. Replacing only the complement block by $\gamma I$ decreases the Hamiltonian in operator order. Its lowest two ordered eigenvalues lower-bound $E_0(B)$ and $E_1(B)$. Diagonalize a matrix of size at most $2k$ using the singular values and right singular vectors of $C$, and include the uncoupled copies of $\gamma$ when ordering roots. The lowest Ritz energy of $M$ gives an upper bound. For approximate anchor columns the same reasoning needs a lower bound on the *actual complementary compression*. A missed low root invalidates using the first omitted exact energy directly. [Subspace acceleration for parameter-dependent Hermitian eigenproblems](https://doi.org/10.1137/15M1017181) · [Partitioning and lower bounds](https://doi.org/10.1103/PhysRev.139.A357)

An alternative using the same target actions keeps only $\rho=\|C\|_2$. Below $\gamma$, replace the Schur term $C^\dagger C/(\gamma-\lambda)$ by $\rho^2 I/(\gamma-\lambda)$. For each retained Ritz value $m_j$, this gives the lower estimate $(m_j+\gamma-\sqrt{(m_j-\gamma)^2+4\rho^2})/2$. Keeping $C^\dagger C$ preserves which retained directions couple to the discarded space. The resulting ground/first-excited floors are at least as tight in exact arithmetic. This order relation concerns interval widths; a better point prediction does not follow from it.

Any normalized target trial with full action yields a Rayleigh energy $\mu$ and variance $v=\|(H_B-\mu)\psi\|^2$. If a justified floor $L_1$ on the next level satisfies $L_1>\mu$, Temple's inequality gives $\mu-v/(L_1-\mu)\le E_0(B)\le\mu$. Intersect this interval with the other bounds, subtract the anchor interval outwards and intersect with $[d_-,d_+]$. When the threshold fails, retain the available variational, block and integral bounds. A projected or sampled variance cannot replace the full residual in this argument. An interval can be passed to the cross estimator for clipping. For a true gap inside the interval this cannot increase absolute error; its midpoint remains the reference-free minimax point for worst-case absolute error. [Temple bounds in electronic structure](https://doi.org/10.1021/acs.jctc.0c01301)

## Fixed molecular stretches and equal-action comparison

The STO-3G models use moving Löwdin orbitals with fixed atom and AO labels. The H₃ reference has consecutive H–H distances of 4.00 and 0.74 Å, with the short bond stretched. LiH starts at 1.60 Å. Both bonds of linear BeH₂ start at 1.34 Å and stretch equally. Each curve uses +0.005, +0.02, +0.08, +0.20, +0.50 and +1.00 Å. Fixed-$M_s$ determinant dimensions are 9, 225 and 1,225. H₃ and LiH informed development. The rank choices (2 and 4), displacements and threshold were fixed before the first BeH₂ score. The matrix-versus-norm comparison was added after inspecting the first block results and remains exploratory.

One dense diagonalization at each anchor supplies the spectrum and subspace. The response vector solves the first-order projected eigenvector equation at that anchor using a central integral difference at ±0.0001 Å. At each target take the lowest Ritz state in the span of the anchor ground vector and that response. Four anchor-root actions and one response action suffice, reusing the ground-vector action in both operations. A five-step target Krylov trial is a second control with the same target action budget and a scalar transported threshold. The anchor calculation, response preparation, target integral generation and pair eigensolves are real overhead. These comparisons equalize target action count only. Full target FCI enters solely in the scoring step.

| System and extension | Scalar threshold with response | Four roots, coupling norm | Four roots, coupling matrix | Five-step target Krylov, scalar threshold |
|---|---:|---:|---:|---:|
| H₃, +0.50 Å | 591.24 | 63.021 | 0.000770 | 591.24 |
| LiH, +0.08 Å | 73.169 | 0.03190 | 0.03165 | 73.177 |
| BeH₂, +0.02 Å | 0.000415 | 0.000408 | 0.000407 | 0.01244 |
| BeH₂, +0.08 Å | 306.10 | 146.44 | 146.44 | 306.11 |

Entries are **full interval widths** in kcal/mol. With a strict width threshold of 1 kcal/mol, the rank-four response calculation resolves 5/6 H₃, 3/6 LiH and 2/6 BeH₂ stretches. The norm-only control resolves 4/6, 3/6 and 2/6. All 18 target ground gaps lie in the corresponding numerical intervals. The practical gain from preserving coupling directions is concentrated in a single H₃ geometry. On LiH, most of the gain comes from transporting a low-energy block. In BeH₂ the interval at +0.08 Å remains too wide to guide a chemical decision. These are ordinary floating-point calculations with explicit numerical padding; the conditional inequalities hold in exact arithmetic. [Complete rows, including trial errors and all budgets](../examples/reactions/results/anchor-curve.csv)

![Interval width versus bond extension; dotted line at one kcal/mol](reaction-gap-width.png)

### Can neural anchor states supply the omitted-space information?

We tested five disjoint groups of four existing H₃ neural states. If $U$ approximates the lowest $k$ anchor states, let $s=L_k-\lambda_{\max}(U^\dagger H_A U)$ and $R=H_AU-U(U^\dagger H_AU)$, where $L_k$ bounds the first omitted root from below. For $s>0$ the separated residual equation gives a principal-angle sine bound $p=\min(1,\|R\|_2/s)$. Otherwise use $p=1$. A valid complementary floor is $(1-p^2)L_k+p^2 L_0$, given an independently justified ground floor $L_0$. The complement of the four-vector span also lies outside its lowest one-vector Ritz subspace. Both floors therefore apply, and their maximum requires no additional Hamiltonian action. This uses the available ordered spectral floors for both ranks.

All five neural blocks failed the rank-four separation check. Evaluating the nested rank-one floor tightened 10 of the 30 neural intervals, with 16/30 under 1 kcal/mol before and after. At +0.50 Å the widths fell from 591–601 to 214–291 kcal/mol. The widths remained too large for chemical use even where the trial-point errors were small. The nested comparison reused all four target columns. PySCF needed eight real contractions for four complex neural columns and four for the four real exact-anchor columns. Preparing a neural block used prior training and four anchor-vector actions. This experiment also paid for a dense anchor spectrum to supply independent floors. [Neural-anchor replay](../examples/reactions/anchor_neural_study.py) · [All intervals and separations](../examples/reactions/results/anchor-neural.csv)

## Reproduce from PowerShell

Run the commands from an installed HAAR-Q checkout. The first command produces a normal reaction run with snapshots. Supply two or more independently seeded, protocol-matched snapshots to compare multiple replicas.

```powershell
python -m haar_q -i examples/reactions/h3-saddle.yaml options.method.reaction.save_snapshots=true hydra.run.dir=outputs/h3-gap-demo
python -m haar_q.algorithms.reaction_cross_gap outputs/h3-gap-demo/REACTION_SNAPSHOTS/cycle_000003.pth --left R --right TS --integral-root examples/reactions
python -m haar_q.algorithms.reaction_anchor_gap --anchor examples/reactions/H3-r.FCIDUMP --target examples/reactions/H3-ts.FCIDUMP --rank 4 --orbital-convention "Fixed site labels in a moving Lowdin basis"
python examples/reactions/anchor_curve.py --output anchor-replay.csv
python examples/reactions/transport_h3.py --holdout --output holdout-replay.json
```

The generic anchor command accepts matched restricted FCIDUMPs and uses the anchor-root Ritz trial. Its default dense-anchor limit is 1,500 determinants. To enrich this block with a saved HAAR-VMC trial, pass `--trial-snapshot FILE --trial-label R` and use the same orbital convention string as the snapshot. On H₃ R→TS, a four-root interval was 0.435 Eh wide, and one additional neural action (seed 2333) reduced this to 0.349 Eh. The interval still included zero. The extra response vector in the curve experiment needs a geometry derivative and is supplied by its own runner. The reported intervals concern signed ground-energy differences in the chosen sector; they apply to an electronic barrier when the supplied target is the saddle and the reference is the designated reactant. Finding a stationary point, adding zero-point or thermal effects, and characterizing the anchor on a large active space are separate costs.

## 对 JCTC 稿件的含义

目前可提出两个可独立复核的判断。第一，固定训练得到的波函数，换一种读出能降低 HCN/HNC 的平均能差误差，但在新的 H₃ 种子和真实模型鞍点上，保留变分 Ritz 能量反而更准确。第二，在已知参考几何低能谱时，可以量化不同几何处**能差的不确定范围**。保留补空间耦合的方向信息，在 H₃ 一个伸长点决定了区间能否达到化学精度；在 LiH，主要贡献来自参考低能子空间本身；BeH₂ 的较大伸长仍有很宽的区间。

下一批计算应锁定秩、轨道映射、阈值及总成本，在完整保留的反应物到鞍点路径上，逐点比较区间宽度、实际误差、参考点代价和同预算经典方法。首先要展示可负担的锚点谱下界，再谈大活性空间。若新反应上的收益仍集中于近对称点，稿件主张应限定于该适用域。现有数据支持这一研究问题和可复现的局部结果；统一改善势垒、神经网络带来独立增益以及端到端加速仍需新的证据。
