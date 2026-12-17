# Reaction energy differences · 反应能差算例

Start with [h3-saddle.yaml](h3-saddle.yaml) for a barrier or [hcn-hnc.yaml](hcn-hnc.yaml)
for an isomerization energy. To audit a calculation, [replay the convergence
checks](#checking-a-stable-barrier) or inspect the [archived data](results).
The larger [HCN/HNC study](scale-study.md) and [cyclobutadiene model](cbd.md)
have separate active spaces and references.

The three commands below run paired HAAR-VMC on six supplied Hamiltonians. The
endpoint totals include the scalar in each FCIDUMP. All differences compare
fixed nuclei, at zero electronic temperature, in a specified basis and spin
projection. A zero-point or thermal correction would require additional data.

```powershell
python -m haar_q -i examples/reactions/h3-exchange.yaml
python -m haar_q -i examples/reactions/h3-saddle.yaml
python -m haar_q -i examples/reactions/hcn-hnc.yaml
```

Read the final cycle in `REACTION.tsv` for contrasts in Eh and kcal/mol.
`REACTION.json` also records the individual total energies, common basis size
and residuals at every cycle. These independent PySCF FCI reference values
use the integrals read back from the six bundled FCIDUMPs.

| Endpoint | FCI total (Eh) | FCI ⟨S²⟩ |
| --- | ---: | ---: |
| H₃ reactant R | −1.603865688945 | 0.75 |
| H₃ symmetric point S | −1.571070999460 | 0.75 |
| H₃ exchange saddle TS | −1.571107300491 | 0.75 |
| H₃ product P | −1.603865688945 | 0.75 |
| HCN | −91.698000273015 | 0.00 |
| HNC | −91.667879933278 | 0.00 |

## Checking a stable barrier

From the repository root, replay the archived decisions with Python alone.
Append `--figure convergence.png` to draw the HCN/HNC example with Matplotlib.

```powershell
python examples/reactions/reliability.py
```

The [saddle table](results/h3-saddle-probes.csv) contains 72 endpoint records
from 12 paired seeds with transfer disabled (C) and enabled (D). HAAR-Q 0.13.1
ran three cycles per job on one CPU thread in float64. Each endpoint spans
all nine determinants. PySCF independently checked the final expectations,
full residuals and ground-state weights. The score uses the fixed-projection
FCI gap in this basis. An error above 1 kcal/mol counts as a miss.

| Check | Forward accepted | Forward misses | Misses at 5 accepted | Reverse accepted | Reverse misses | Misses at 3 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Change in the gap from cycle 2 to 3 | 20/24 | 16 | 4 | 20/24 | 17 | 2 |
| Larger endpoint Hamiltonian residual norm | 2/24 | 0 | 0 | 0/24 | — | 2 |
| Difference in response to a Ritz step | 5/24 | 0 | 0 | 6/24 | 3 | 3 |
| Larger endpoint spin residual | 12/24 | 7 | 2 | 9/24 | 6 | 2 |
| Response and spin together | 5/24 | 0 | 0 | 3/24 | 0 | 0 |
| Response using independent restarts | 8/24 | 3 | 1 | 8/24 | 5 | 2 |

For each of the internal and external residual directions take the absolute
difference in endpoint energy lowerings from a two-dimensional Ritz solve.
Use the larger difference. Here the external direction vanishes. The restart
control takes each endpoint's larger lowering from the next two seeds in the
same arm, wrapping around. This uses additional training. The cutoffs are
1 kcal/mol for energy scores and 0.1 for the doublet spin residual. The joint
score is the maximum of the two scores divided by their cutoffs. Rank each
check from smallest to largest with ties in arm and seed order. Compare at
the joint rule's accepted count. A dash denotes an empty accepted set.

For the forward barrier, the ordinary Hamiltonian residual ties the joint
score at five accepted. The directions share a saddle and the seeds repeat
one reaction. These counts measure behavior on this example only.

To regenerate the table, use a fresh output folder and CSV name. This step
requires the scientific installation with PySCF. Use one CPU thread.

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
foreach ($seed in 5101..5112) {
    foreach ($arm in @('C','D')) {
        $transfer = ($arm -eq 'D').ToString().ToLowerInvariant()
        python -m haar_q -i examples/reactions/h3-saddle.yaml "common.random_seed=$seed" "options.method.reaction.transfer=$transfer" options.method.reaction.save_snapshots=true "hydra.run.dir=outputs/h3-screen/$arm-$seed"
        if ($LASTEXITCODE) { throw "Run failed for $arm-$seed" }
    }
}
python examples/reactions/probe_study.py --case h3-saddle --runs outputs/h3-screen --output h3-check.csv
python examples/reactions/reliability.py --saddle h3-check.csv
```

### Changing the fitted space

The [six-row](results/h3-saddle-k6.csv) and [eight-row](results/h3-saddle-k8.csv)
tables use the same 24 runs per setting as the nine-row control above. HAAR-Q
0.14.0 used one CPU thread per run and float64. Repeating the uncapped case
reproduced the archived CSV byte for byte. All runs draw the complete set of
nine candidates. Only the number retained during warm-up and training changes.
The runs at different caps are separate fits. These tiny fixed-projection
examples deliberately stress truncation and may mix total spins.

In the loop above add `options.method.reaction.support_cap=6` or
`options.method.reaction.support_cap=8` and use a new run directory and CSV
per setting. The probe script checks that the cap was reached. Run the
following command to replay the bundled data without retraining.

```powershell
python examples/reactions/h3_support.py
```

Each line compares absolute errors against the same fixed-projection FCI
barrier, in kcal/mol. At each endpoint the update takes the larger lowering
from two separate two-dimensional Ritz solves, one along the internal
residual and one along the external residual. The enlarged trial can leave
the fitted support. There is no network update. The last columns count
errors above 1 kcal/mol among the 12 smallest scores for each check.

## H + H₂ → H₂ + H

Atoms A, B and C lie on the z axis in fixed label order. The A–B and B–C
distances in Å are (4.00, 0.74) at R, (0.93, 0.93) at S and (0.74, 4.00)
at P. In each geometry symmetric Löwdin orthogonalization of the three
STO-3G 1s atomic orbitals preserves the site labels. The two alpha and one
beta electrons span nine determinants. The finite separation and three
prescribed geometries define a path-height test. This example includes no
saddle search, frequency calculation, tunnelling or scattering treatment.
The high-accuracy physical barrier is about 0.42 eV. The model FCI path
height here is 0.032794689485 Eh (20.5790 kcal/mol). [Jankunas et al., Fig. 2](https://doi.org/10.1073/pnas.1315725111)

Exchange symmetry makes the exact P−R energy difference zero. This tests both
endpoint optimizations even when the forward height S−R looks good. With seed
2333, the third-cycle forward result was 0.032793686378 Eh and P−R was
0.000005219927 Eh. With seed 2335 the forward result was close to FCI but the
product remained 0.606494 Eh too high relative to the reactant. Its residual
norm was only 0.00199 Eh. A small residual can also describe an excited root.

### Verified first-order saddle

[saddle.py](saddle.py) optimizes the equal bond lengths on the full
STO-3G FCI doublet surface. The three H nuclei lie at z = −r, 0, +r with
r = 0.9367957272 Å. Central differences of all nine Cartesian coordinates
give the gradient and Hessian. Removing the three translations and two
rotations leaves four vibrational coordinates for the linear molecule.
All nuclei have equal mass. The table gives Cartesian energy curvatures.

| Step (bohr) | Max. absolute gradient (Eh/bohr) | Exchange | Bend 1 | Bend 2 | Symmetric stretch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.004 | 1.282 × 10⁻⁶ | −0.27696393 | +0.06195808 | +0.06195808 | +0.21728653 |
| 0.002 | 3.163 × 10⁻⁷ | −0.27698949 | +0.06195772 | +0.06195772 | +0.21728624 |

The four curvatures are in Eh/bohr². The single negative mode has unit
absolute overlap with the normalized axial vector (1, −2, 1)/√6. Displacing
by ±0.05 bohr along this vector lowers the energy by 0.000340754531 Eh on
each side. These checks establish the local saddle character. The example
does not trace a complete intrinsic reaction coordinate.

[h3-saddle.yaml](h3-saddle.yaml) evaluates TS, R and P with paired HAAR-VMC.
The barriers refer to the specified finite 4.00 Å reactant and product geometries.
Their model FCI values are both 0.032758388454 Eh (20.5562 kcal/mol).
With the default seed 2333, HAAR-Q gives 0.032776546918 Eh forward and
0.032771326991 Eh reverse (20.5676 and 20.5643 kcal/mol). The errors are
+0.0182 and +0.0129 mEh. The geometry and curvatures come from FCI,
and the tabulated barrier estimates come from HAAR-Q at that geometry.

## HCN → HNC

The origin is C and N is on +z in both geometries. The HCN input uses C–N
1.153 Å and C–H 1.065 Å with H on −z. In HNC, C–N is 1.169 Å and H is
0.994 Å beyond N. These rounded fixed geometries define the example.
RHF/STO-3G supplies a five-orbital valence σ space with six active electrons.
Two 1s cores and both occupied π orbitals stay doubly occupied. Both virtual π
orbitals are excluded. The scalar includes nuclear repulsion and the frozen
RHF contribution. The fixed spin-projection sector contains 100 determinants.
For a high-accuracy treatment of the physical isomerization see
[Makhnev et al.](https://doi.org/10.1021/acs.jpca.7b10483).

Reference HCN orbitals have phases fixed by their largest AO coefficients.
For HNC the generator forms the cross-geometry AO overlap, then aligns the
occupied and virtual active blocks separately by orthogonal Procrustes
rotation. With overlap decomposition UΣVᵀ, it rotates the target columns
by VUᵀ. This rotation preserves the active-space FCI spectrum. Singular
values were (0.9993, 0.9590, 0.8963) and (0.9738, 0.0553) respectively.
The small virtual singular value shows the weak correspondence of one
orbital when hydrogen moves to the other end of the molecule.

The model FCI isomerization energy is 0.030120339738 Eh (18.9008 kcal/mol).
In the seed-2333 transfer run HAAR-VMC gave 0.029350867236 Eh (18.4179 kcal/mol).
The endpoint absolute errors were about 8.21 and 7.44 mEh. Their partial
cancellation reduces the error of the difference to −0.769 mEh. Both runs
cover all 100 occupations in the full-sector control, so the outstanding
errors there come from the wavefunction fit. The electronic energies of this
restricted active space should be compared to its own FCI control.

## Reproduction and ablations

[prepare.py](prepare.py) regenerates the integrals and independent FCI results
in a directory of your choice. The measurements use the shipped integrals,
complex double precision, one CPU thread and a 24-unit MLP. Both endpoints
use a fresh Adam optimizer when the paired cycles start. The three-seed
transfer controls spend equal work on reference warmup in both arms.

```powershell
python examples/reactions/prepare.py --output regenerated-reactions
python examples/reactions/saddle.py --output regenerated-reactions
python -m haar_q -i examples/reactions/h3-saddle.yaml
foreach ($case in 'h3-exchange','hcn-hnc') {
    foreach ($seed in 2333,2334,2335) {
        foreach ($transfer in 'true','false') {
            python -m haar_q -i "examples/reactions/$case.yaml" "common.random_seed=$seed" "options.method.reaction.transfer=$transfer"
        }
    }
}
foreach ($k in 0,8) {
    python -m haar_q -i examples/reactions/hcn-hnc.yaml sampling_control.seed_count=8 sampling_control.target_basis_size=16 "options.method.reaction.refinement_count=$k"
}
```

[controls.csv](results/controls.csv) contains all 29 final signed contrasts for 15
runs, including the independent reference and signed error (HAAR-Q minus
FCI). With HCN/HNC, the three full-basis transfer runs gave absolute errors
of 0.765–0.771 mEh, compared with 11.81–15.35 mEh with independent target
initialization. The H₃ exchange symmetry check favored different
initializations at different seeds. These are optimizer and sampling
replicates on the same Hamiltonians.

For the smaller HCN/HNC supports, final absolute error was 0.960 mEh with
the refinement cap at zero and 1.909 mEh at eight. The final basis sizes
were 20 and 22. The filtered candidate pool in the last refined cycle
contained eight distinct determinants. Promoting residual candidates did
not improve this particular difference. The matching overrides above
control the proposal and optimizer budgets. Actual basis sizes and
Hamiltonian work may differ.

## 中文说明

氢交换的 R、S、P 为指定的三点。正向路径高度定义为 S−R，反向为 S−P，P−R 应由
交换对称性严格等于零。STO-3G 模型 FCI 的 S−R 为 20.5790 kcal/mol，高于真实体系
的高精度势垒。本例描述有限距离的电子能差，过渡态优化、振动和热力学修正均需另算。
种子 2335 的正向高度接近 FCI，同时 P−R 偏高约 0.6065 Eh，说明仅检查一条能差
有可能漏掉端点收敛到错误态的问题。

另一个算例 `h3-saddle.yaml` 使用已验证的一级鞍点。FCI 优化得到两个等长
H–H 键均为 0.9367957272 Å。投影后的四个振动曲率中，只有反对称伸缩方向
为负，两个弯曲方向简并。沿负模双向位移均降低能量。相对指定的有限距离
R/P，该模型 FCI 的双向电子势垒均为 20.5562 kcal/mol。HAAR-Q 在相同几何上
实算得到正向 20.5676、反向 20.5643 kcal/mol，未计入零点能或热修正。

HCN→HNC 采用六电子五轨道 σ 活性空间。构造积分时保持原子编号，使用跨几何
原子轨道重叠分别对齐已占和虚活性轨道。最小虚轨道重叠奇异值仅 0.0553，氢迁移
明显影响轨道对应。该模型的独立 FCI 异构化能为 18.9008 kcal/mol。种子 2333
的迁移计算给出 18.4179 kcal/mol，差异约 −0.48 kcal/mol。两个端点的能量仍分别
高约 8.21 和 7.44 mEh，误差在能差中部分抵消。

上方命令复现实算和消融。表格保留全部随机种子与失利的结果；截断支持集时，
外部残差筛选使本例第三轮的能差绝对误差从 0.960 mEh 增至 1.909 mEh。应同时
检查单端能量、同一模型参考值、正反向差值以及不同随机初态的一致性。

## Full-valence HCN/HNC and the four-arm comparison

[hcn-hnc-valence.yaml](hcn-hnc-valence.yaml) uses the same fixed nuclei as the
six-electron example. Only the two lowest σ orbitals (C and N 1s) remain frozen.
Ten electrons occupy nine STO-3G valence orbitals with 15,876 determinants at
zero spin projection. After independent RHF calculations, occupied and virtual
active orbitals are separately aligned to HCN by the cross-geometry overlap.
The virtual block's smallest singular value is 0.05533. Interpret transfer
in light of this weak correspondence. Nuclear repulsion and both core
contributions enter each scalar offset once.

| Endpoint | Scalar (Eh) | FCI total (Eh) | FCI ⟨S²⟩ |
| --- | ---: | ---: | ---: |
| HCN | −63.856863557220 | −91.840264550648 | 0.000000 |
| HNC | −63.523145268364 | −91.789000685509 | 0.000000 |

The model FCI isomerization energy is 0.051263865139 Eh (32.16856 kcal/mol).
The σ-only CAS(6e,5o) yields 18.9008 kcal/mol. The change of active space
therefore matters even with an exact active-space solver. The FCI values above
were obtained after reloading the distributed FCIDUMPs and agreed within
1 × 10⁻⁹ Eh with independently computed CASCI in the canonical RHF orbitals.

```powershell
python examples/reactions/prepare.py --valence-only --output regenerated-valence
python -m haar_q -i examples/reactions/hcn-hnc-valence.yaml
python examples/reactions/paired_study.py --profile smoke --output outputs/hcn-smoke
python examples/reactions/paired_study.py --profile study --dry-run --output outputs/hcn-study
python examples/reactions/paired_study.py --profile study --seeds 2333 --caps 128 --output outputs/hcn-pilot
```

| Arm | Support fitted at each geometry | Target initialization |
| --- | --- | --- |
| A | Independently selected | Independent |
| B | Independently selected | Copy reference |
| C | Union of proposals | Independent |
| D | Union of proposals | Copy reference |

All arms receive the reference warmup. The per-endpoint cap, proposal size,
optimizer settings and paired seed are held fixed. Each HCN endpoint draws
as many unique seeds as its cap and requests up to twice that many proposals.
The runner checks that every fitted support actually attains the cap. Underfilled
runs retain their numerical results and are flagged in the CSV. Sampling and selection
can still take different amounts of work across arms. The smoke profile runs a single
cycle of two updates with cap 16. The study profile runs three cycles of
200 updates, ten seeds and caps 128, 512 and 2,048 (120 paired-endpoint jobs).
It uses zero residual refinement in all arms. Remove `--dry-run` from the
fourth command to launch the complete matrix. Use a fresh output directory.

`plan.json` records the planned caps, arms, reference energies and seeds.
`contrasts.csv` preserves failed runs as well as the signed final differences
and FCI errors. Each job has its exact invocation in a sibling log and its
per-cycle data in `REACTION.json`. Elapsed time includes Python startup, I/O,
training and snapshots. Use separate, dedicated hardware time measurements
for efficiency comparisons. Offline reference costs should be reported separately.

For a study with all four arms, summarize paired effects within each cap and
chemical contrast. The analysis matches complete seeds from the sibling
`plan.json`, lists missing, failed or underfilled arms by seed, and computes
the transfer and union effects averaged over the other factor. The interaction
is D − C − B + A. Both signed and absolute errors enter the analysis. A
negative effect on absolute error indicates improvement. The 95% percentile
interval resamples whole seed blocks with a fixed RNG seed. It measures
variation across initializations for this reaction and cap. One matched seed
gives a point estimate only.

```powershell
python examples/reactions/paired_effects.py outputs/hcn-pilot/contrasts.csv --output outputs/hcn-pilot/effects.json
```

With cap 128 and seed 2333, all four arms retained exactly 128 rows at both
endpoints in each of the three cycles. The table gives the final difference
and its signed errors in **mEh**, where the full-valence FCI difference is
51.263865 mEh. Offline support-restricted Ritz and full-sector FCI solutions
split the total difference error into network fitting and support truncation.

| Arm | Network HNC − HCN | Fitting contribution | Truncation contribution | Total error |
| --- | ---: | ---: | ---: | ---: |
| A | 58.108443 | +12.457006 | −5.612429 | +6.844578 |
| B | 47.099774 | −0.062321 | −4.101770 | −4.164091 |
| C | 2.134198 | −37.976284 | −11.153383 | −49.129667 |
| D | 57.518799 | +24.325036 | −18.070102 | +6.254934 |

For seed 2333 in arm D, network and truncation errors have opposite signs.
Their partial cancellation explains the smaller error in the final difference.

### HCN → HNC across ten paired seeds

The [40-run table](results/hcn128-contrasts.csv) and its [calculation plan](results/hcn128-plan.json)
cover seeds 2333–2342 at cap 128. Each endpoint reached exactly 128 determinants
in all three cycles of all 40 runs. See the [budget study](scale-study.md)
for caps 512 and 2,048. Recompute the cap-128 statistics with this command.

```powershell
python examples/reactions/paired_effects.py examples/reactions/results/hcn128-contrasts.csv --plan examples/reactions/results/hcn128-plan.json
```

| Arm | Mean absolute reaction-energy error (kcal/mol) | Seeds within 1 kcal/mol of FCI |
| --- | ---: | ---: |
| A | 58.98 | 0/10 |
| B | 53.45 | 1/10 |
| C | 20.01 | 0/10 |
| D | 25.05 | 0/10 |

Each entry below gives the mean paired effect in mEh with its 95% seed-bootstrap
interval (10,000 draws, RNG seed 20261203). All ten four-arm blocks are complete.

| Effect | Signed reaction-energy error (mEh) | Absolute reaction-energy error (mEh) |
| --- | ---: | ---: |
| Transfer | −1.97 [−52.94, 47.38] | −0.39 [−49.51, 53.11] |
| Union | −19.45 [−92.27, 69.15] | −53.69 [−126.82, 8.93] |
| Interaction | −9.63 [−120.09, 95.46] | +16.85 [−86.61, 121.76] |

Union selection had a lower observed mean absolute error. Its interval spans
both improvement and deterioration, as do the transfer and interaction intervals.
Only arm B reached the 1 kcal/mol threshold, for one seed. This threshold checks
the energy difference alone. Elapsed times in the CSV include startup and I/O,
and some jobs ran concurrently on this host.

### Reproduce the H₃ wrong-root control

```powershell
python examples/reactions/paired_study.py --case h3-exchange --profile study --seeds 2335 --arms D --output outputs/h3-wrong-root
$run = 'outputs/h3-wrong-root/h3-exchange-2335-n9-D'
$job = Get-Content "$run/REACTION.json" -Raw | ConvertFrom-Json
$file = "$run/" + $job.snapshots[-1]
python -m haar_q.algorithms.reaction_diagnostics $file --output "$run/last-scores.json"
```

The nine determinants span the entire spin-projection sector. Transfer on/off
here isolates initialization. Use the matched model's FCI spin and overlap
diagnostics for each of R, S and P to distinguish a wrong root from ordinary
optimization error. The two low excited product roots near −0.99738 and
−0.99735 Eh include different total spins. The sign and size of a single
barrier cannot identify the root. Omit `--seeds` and `--arms` for the
20-seed study with both C and D.

The [40-run table](results/h3-transfer-roots.csv) contains every final-cycle endpoint
energy (Eh), spin and ground-manifold weight and every signed contrast error
(Eh) from the two arms. Regenerate the runs with `--profile study`, and apply
the scorer to the final snapshot of each seed. The
[protocol](../../docs/reaction-protocol.md) gives thresholds and joint counts.

At seed 2335, the scored product snapshot gave a ground-state weight of
0.000002406 and ⟨S²⟩ = 1.71884. Its overlaps squared with the first two
excited product roots were 0.677032 and 0.322946. R and S retained ground-state
weights 0.999997 and 0.99999998. The +0.606494 Eh exchange-energy error
therefore comes from the fitted wavefunction on the complete sector.

完整价层与原 σ 模型对应不同哈密顿量。四组比较应在同一对积分、相同预算和同一组随机种子上进行。
A/B 独立选取组态，C/D 使用组态并集；B/D 从已预热的参考网络复制权重。
比较每端误差、错根与失败率、反应能差和实际代价。不同种子及同一反应的正反势垒不可计作独立分子。

## Follow-up research data

The [variational probe study](../../docs/reaction-innovation.md),
[H₃ equal-budget restart experiment](restart_cost.md) and
[HCN/HNC support-size study](scale-study.md) include the protocols,
matched controls and reproduction commands.

The [HCN/HNC neural-training branches](probe_intervention.md) test actual
actions from identical checkpoints, and the [cyclobutadiene pilot](cbd.md)
tests the diagnostic on a distinct electronic rearrangement.
