# Testing balance in reaction electronic energies

The [follow-up experiments](reaction-innovation.md) evaluate state diagnostics
and examine the distinction between endpoint lowering and accuracy in a barrier.

HAAR-Q v0.10.0 provides a factorial comparison and an offline error analysis
for matched molecular FCIDUMPs. The proposed observable is a signed contrast of
fixed-geometry electronic state energies including each Hamiltonian's scalar
offset. The motivating question is whether two geometries recover *similar amounts
of missing energy* at a given cost. Each endpoint has its own neural wavefunction.

## Quantities that can be tested

At geometry $g$, let $S_g$ be the actual fitted determinant labels and let $v_g$
be the unit-normalized neural state on these labels, extended by zero outside.
Write $P_g$ for its support projector, $E_g=v_g^\dagger H_g v_g$, $R_g$ for the
lowest Ritz eigenvalue of $P_gH_gP_g$ on that support, and $F_g$ for the lowest
eigenvalue in the full fixed particle and spin-projection sector. Then

$$E_g-F_g=(E_g-R_g)+(R_g-F_g).$$

Both endpoint errors on the right are nonnegative up to solver tolerance. The
first measures the quality of the fitted coefficients on the selected labels.
The second measures what even the best coefficients on those labels miss.
Multiply each identity by the corresponding stoichiometric/contrast coefficient
and add. Either contribution to a *difference* can have either sign. Check them
separately before attributing a good barrier to selection or transfer. The FCI
reference uses the same integrals, frozen-space offset and sector. A larger
basis, dynamic correlation outside the active space, zero-point energy, and
thermal corrections change the chemistry being compared.

Within each fitting stage the support is fixed. For unnormalized coefficients
$u_g(\theta_g)$, set $r_g=(P_g H_g P_g-E_g)u_g$. For a real parameter
$\theta$, the implemented energy gradient is
$2\,\mathrm{Re}[(\partial_\theta u_g)^\dagger r_g]/(u_g^\dagger u_g)$.
The update therefore minimizes a variational endpoint energy. Directly
minimizing a signed barrier could lower it by worsening the subtracted
endpoint. Support construction is discrete and occurs between these
fixed-support optimization stages. A signed reaction energy has no
variational upper-bound guarantee.

The centering scalar cancels in a balanced contrast. In union mode the endpoint
contributions share labels; independent supports can be zero-extended onto their
union for the same algebra. Only the support proposals are sampled. Within a
fixed support the contraction is deterministic. Seed-to-seed scatter measures
selection and optimization variability. Balanced errors across a reaction
also have a different meaning from size consistency for separated fragments.

## Four arms and budgets

| Arm | `support_mode` | `transfer` | Intervention |
| --- | --- | --- | --- |
| A | independent | false | Independent endpoint training and selection |
| B | independent | true | Copy the reference parameters before endpoint training |
| C | union | false | Allow each geometry to contribute determinant labels for every endpoint |
| D | union | true | Combine parameter transfer and cross-geometry selection |

The keys are under `options.method.reaction`. Reference warm-up occurs in all
four arms. Each endpoint keeps its own optimizer. Independent mode also keeps
its residual shortlist local to the proposing geometry. In both modes a positive
`support_cap` limits the actual fitted support per endpoint, including reference
warm-up. When a candidate list exceeds the cap, rank by pre-fit probability
normalized over that list. For a union, take each row's largest such probability
over participating endpoints. Ties follow sorted packed labels. This rule may
discard low-probability, high-residual candidates, so test refinement separately.
`support_cap=0` retains all proposed rows. Determinant overlaps and duplicate
proposals can leave supports smaller than a positive cap. The default union,
uncapped setting retains the original method.

`REACTION.json` reports actual `proposal_sizes`, `support_sizes`,
`fit_evaluations`, `warmup_evaluations`, `matvec_calls` and `selection_calls`
per endpoint and cycle. `basis_size` counts distinct labels used across all
endpoints. The selection and matvec counts are counts of calls with variable
work per call. `training_wall_seconds` measures the synchronized numerical run,
including enabled snapshot writes, after model setup. The study runner separately
times the entire CLI process. Use common hardware, thread counts, cache policy,
precision, network, training budget and snapshot settings. Count the reference
warm-up and every failed restart. On GPU also record device-hours, hardware
configuration and peak process memory separately for a scaling claim.

Transferred parameter tensors assume the same spin-orbital indexing and
meaningful correspondence of orbital characters and phases across geometries.
The H₃ model uses atom-ordered orthogonalized orbitals. The HCN example
aligns the active occupied and virtual spaces separately across geometries.
The code checks electron sectors and records the declared orbital convention.
New geometries require a chemically justified mapping before using shared
labels or transferring weights, particularly near orbital crossings.

## Reference-free restart selection

For several predeclared restarts of the same Hamiltonians, select the lowest
endpoint variational energy among states that pass a total-spin test. The
screen is the dimensionless norm $\|(S^2-s(s+1))v\|$ in units with $\hbar=1$.
It distinguishes spin mixtures that can accidentally give the target mean
$\langle S^2\rangle$. The implementation applies spin raising and lowering
in the interleaved occupation ordering, including configurations outside
the saved support. It accumulates complex amplitudes before taking norms.
No FCI roots or reference barrier enter this decision. A low-energy state
of the right spin can still be an excited state of that spin.

Use a predeclared spin tolerance and identical budgets. The selections may
come from different replicas and supports at different endpoints. Report this
as a separate multistart method, give every input run its full cost, and
compare against a single start with comparable total work. A missing eligible
endpoint produces an explicit failure and no inferred contrast. Example for
three saved H₃ final cycles in a PowerShell environment (use paths accepted
by the Python interpreter):

```powershell
python examples/reactions/paired_study.py --case h3-exchange --profile study --arms D --seeds 2333 2334 2335 --output runs/h3-restarts
$states = @(2333,2334,2335 | ForEach-Object { "runs/h3-restarts/h3-exchange-$_-n9-D/REACTION_SNAPSHOTS/cycle_000003.pth" })
python -m haar_q.algorithms.reaction_restarts --spin 0.5 --spin-tolerance 0.1 @states
```

In this three-start run the seed-2335 product had a ground-state weight of
0.00000241 and a spin residual of 1.70485. Its first excited doublet and
quartet weights were 0.67703 and 0.32295. All nine determinants were present.
The apparent P−R difference of 0.60649362 Eh therefore came entirely from
coefficient fitting, within rounding. Screening the three final cycles with
the settings above selected seed 2333 for R and P and seed 2335 for S.
The resulting P−R was 0.00000522 Eh (exactly zero by symmetry in the model);
S−R was 0.03279357 Eh (FCI 0.03279469 Eh). These values characterize the
specified restart set. Use further seeds to measure the frequency of failures.

We also ran seeds 2333–2352 with a complete nine-determinant support in arms
C and D. This isolates the effect of copying the warmed reference parameters.
For this retrospective diagnostic we required a ground-manifold weight of
at least 0.90 at R, S and P, and an absolute error at most 1 kcal/mol in
each of S−R, S−P and P−R. Each seed counts once. The three contrasts obey
a linear identity.

| H₃ transfer setting | All three root weights ≥0.90 | All three energy errors ≤1 kcal/mol | Both criteria |
| --- | ---: | ---: | ---: |
| C, independently initialized | 8/20 | 6/20 | 6/20 |
| D, reference weights copied | 2/20 | 2/20 | 2/20 |

Grouping seeds 2333–2350 retrospectively into six disjoint consecutive
triplets and applying the spin screen above gave six eligible C triplets
and four eligible D triplets. Six C and two D triplets met both criteria.
Seeds 2351 and 2352 contributed only to the single-start comparison. These
counts suggest that a prospective, cost-matched test should evaluate transfer
and restart selection separately. The per-seed endpoint energies, spin
residuals, ground weights and contrast errors are in
[the H₃ data table](../examples/reactions/results/h3-transfer-roots.csv).

## Offline scoring

With `options.method.reaction.save_snapshots=true`, each cycle exports packed
labels and normalized post-update amplitudes for each endpoint under
`REACTION_SNAPSHOTS`. `REACTION.json` lists their relative paths. Each archive
includes the integral-file SHA-256, sector, signed contrasts, seed and software
version. Snapshot storage scales with the number of cycles, endpoints and retained
determinants. Point the scoring command at one cycle at a time:

```powershell
python -m haar_q.algorithms.reaction_diagnostics runs/h3-restarts/h3-exchange-2335-n9-D/REACTION_SNAPSHOTS/cycle_000003.pth --output h3-score.json
python examples/reactions/paired_study.py --case hcn-hnc-valence --profile smoke --output runs/hcn-smoke
python examples/reactions/paired_study.py --case hcn-hnc-valence --profile study --output runs/hcn-study --dry-run
```

The scorer reconstructs the fixed-sector Hamiltonian action with PySCF, converts
interleaved to alpha/beta-ordered determinant signs, checks the file hash, and
reports endpoint energies, the two error components, full and projected
residuals, total spin and ground-manifold weights. Use `--integral-root` or
`--fcidump LABEL=PATH` to relocate byte-identical inputs. Inspect the
reconstructed energy against the training snapshot. The reference solver is
intended for tractable sectors and preflights dimension and estimated memory.
Sparse diagonalization can still be expensive. For larger systems supply an
independently converged external reference with its uncertainty in a separate
analysis. The in-training screened external residual measures only the screened
rows and cannot certify either a full-space energy error or root identity.

## Independent selected-CI control

For tractable active spaces, run the deterministic ground-state CIPSI control
on the same integral files. At each endpoint it starts from a lowest-diagonal
determinant, solves the projected Ritz problem, and couples the state to every
external determinant in the fixed sector. For external row $a$ write
$t_a=|\langle a|H|v\rangle|^2/(R-H_{aa})$. The sum gives the
Epstein–Nesbet second-order correction. The correction is an estimate and
its magnitude is a convergence diagnostic, whereas the Ritz energy is
variational. Inspect intruders and stopping reasons at each endpoint.

```powershell
python -m haar_q.algorithms.reaction_cipsi -i examples/reactions/hcn-hnc-valence.yaml --support-cap 128 --batch-size 16 --pt2-target 0.001 --output cipsi-cap128.json
python -m haar_q.algorithms.reaction_cipsi -i examples/reactions/hcn-hnc-valence.yaml --support-cap 1024 --batch-size 16 --pt2-target 0.001 --output cipsi-pt2.json
```

The first run is a determinant-budget comparison. For the second, check each
endpoint actually attained its PT2 target before comparing truncation balance.
Report both variational and corrected contrasts and include classical solver
cost. The full-sector contraction confines this implementation to small
benchmark spaces (default dimension limit 20,000); larger systems require a
separately converged selected-CI solver.

For full-valence HCN/HNC at cap 128 and batch size 16, both classical
endpoints reached the cap first. Their PT2 contributions were −9.104 and
−7.926 mEh, respectively. The signed reaction-energy errors against FCI
were −0.576 kcal/mol for the variational energy and +0.163 kcal/mol after
PT2. On the same integrals and cap, the single-seed arm D neural error was
+3.925 kcal/mol. Its +24.325 mEh fitting contribution partially canceled
its −18.070 mEh selection contribution. See the
[four-arm pilot](../examples/reactions/README.md) for the other three fits.

Across ten paired seeds with 128 determinants per endpoint, A/B/C/D had
mean absolute contrast errors of 58.98/53.45/20.01/25.05 kcal/mol. The
estimated effect of union selection on absolute error was −53.69 mEh
(paired percentile 95% interval −126.82 to +8.93 mEh). The transfer effect
was −0.39 mEh (−49.51 to +53.11 mEh). These intervals reflect seed
variability for one Hamiltonian pair and one cap. See the
[40-run HCN/HNC table](../examples/reactions/results/hcn128-contrasts.csv).

With cap 1,024, each endpoint reached the 1 mEh PT2 target before the cap:
HCN used 545 determinants (−0.981 mEh PT2) and HNC used 577 (−0.970 mEh).
The variational and PT2-corrected contrasts were 0.05121745049 and
0.05122794718 Eh, respectively, giving signed errors of −0.0291 and
−0.0225 kcal/mol. The stop criterion controls the estimated perturbative
tail. Verifying the target electronic state remains a separate test.

## 投稿实验中的解释口径

以 H₃ 和 HCN/HNC 作为开发集。先复核 H₃ 每端的基态权重和自旋，再用全价层
HCN/HNC 的 A–D 四组对照区分权重迁移、选基及网络拟合的贡献。可用同一几何与积分的
HAAR-SCI 和按相当 PT2 精度收敛的经典 SCI 作外部对照，分别列出变分值与校正值。
对组态空间截断的波函数，离线 Ritz 和 FCI 默认在固定自旋投影扇区内取最低根。
涉及指定总自旋时另检自旋和目标态投影，近简并根优先比较子空间权重。

v0.10.0 制定的扩展方案沿用全价层 HCN/HNC 的十个配对种子，把每端行列式上限从 128 增到
512、2,048。各端各轮记录实际规模；每个上限分别估计共享选基、参数迁移及其交互的
有符号误差和绝对误差效应。对同一批快照做离线分解，检验扩大空间能否降低截断误差，
以及拟合误差是否同时增长。将三次重启的总预算与一次长训练配平，再评价自旋筛查
的收益。若经典 SCI/PT2 在同一积分上仍更准、更快，正文应同时报告这一结果。

v0.11.0 的[预算实验](../examples/reactions/scale-study.md)和[等成本重启实验](../examples/reactions/restart_cost.md)
记录了这些对照的结果。[环丁二烯留出小试](../examples/reactions/cbd.md)已覆盖基态特征变化；
OH 抽氢及独立反应集上的训练策略检验仍待开展。按反应报告每个种子的原始能差、
绝对误差、错根率、首次达标时间和未达标次数。正反向势垒与净反应能满足线性恒等式，
不能当成三个独立样本。组内可预设十次有九次同时满足态身份与 1 kcal/mol 门槛，
该门槛属于研究设计。不同轨道、基组或碎片分离约定下的文献值用于评价化学模型，
不能替代相同哈密顿量下的求解器参考值。

The original HAAR-SCI paper establishes the single-geometry selection and
diagonalization baseline. Prior CIPSI work addresses balanced truncation along a
curve, and NQS studies compare selected supports with stochastic training. The
four-arm design tests their relevance to reaction contrasts within this solver.
[HAAR-SCI](https://doi.org/10.1021/acs.jctc.5c01415) ·
[CIPSI along F₂](https://doi.org/10.1063/1.4905528) ·
[Selected-configuration NQS](https://doi.org/10.1021/acs.jpclett.6c00520) ·
[JCTC author guidelines](https://researcher-resources.acs.org/publish/author_guidelines?coden=jctcce)
