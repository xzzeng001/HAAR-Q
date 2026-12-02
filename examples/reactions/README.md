# Reaction energy differences · 反应能差算例

The three YAML inputs run paired HAAR-VMC on six supplied Hamiltonians. The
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

[controls.csv](controls.csv) contains all 29 final signed contrasts for 15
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
