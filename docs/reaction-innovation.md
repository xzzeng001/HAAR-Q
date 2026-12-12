# Which intervention changes a neural reaction-energy error?

Working manuscript title: **When Lower Endpoint Energies Worsen Reaction
Energy Differences in Selected-Space Neural Wavefunctions**. This title
frames the experimentally identifiable failure mode. A claim to a more
accurate solver requires independent evidence from a successful decision rule.

## Prior art and the scope of the hypothesis

A rowwise sum of two normalized, projected energies equals their difference.
Aligning determinant labels makes shared proposals possible; the algebra alone
gives no new estimator or reduction in variance. Closely related primary work
sets the following boundaries.

| Existing result | Consequence for this study |
| --- | --- |
| [Difference-dedicated CI](https://doi.org/10.1016/0301-0104(93)80104-H) selected configurations for energy differences, including a bond energy. [Balanced CIPSI on F₂](https://doi.org/10.1063/1.4905528) controlled truncation along a curve. | Selecting for a difference and balancing the PT2 tail both have precedents. |
| [Coe's MLCI](https://doi.org/10.1021/acs.jctc.9b00828) tested information transfer along molecular potential curves. [Selected-configuration NQS](https://doi.org/10.1021/acs.jpclett.6c00520) optimized neural states on selected configurations. | Neither transfer nor the selected-support neural ansatz establishes priority. |
| [State-specific CIPSI/QMC](https://doi.org/10.1021/acs.jctc.9b00476) and [variance matching in neural VMC](https://doi.org/10.1088/2632-2153/ad1f75) address relative-energy accuracy. | Compare inexpensive variance and PT2 indicators with any new allocation policy. |
| [Adaptive CI](https://doi.org/10.1063/1.4948308) used a two-dimensional energy estimate; [many-body wavefunction interpolation](https://doi.org/10.1038/s41467-025-57134-9) projected Hamiltonians onto spaces supplied by other geometries. | A two-dimensional Ritz step and cross-geometry trial vectors are established tools. |

Our narrower hypothesis concerns a **nonstationary neural state** in a
truncated determinant space. Before spending the next block of computation,
can inexpensive interventions distinguish recoverable coefficient error,
missing configurations, and a competing low-energy state? Can that information
predict *which actual next action improves a held-out barrier per unit of
work*? These are distinct questions. The release replays the first stage
on saved states and tests its predictions against actual neural-training
branches on independently reserved HCN/HNC seeds.

## Three variational probes

For a normalized endpoint state $v$, support projector $P$, energy $E$ and
residual $r=(H-E)v$, construct the following directions:

| Trial direction before orthonormalization | What it tests |
| --- | --- |
| $Pr$ | Coefficient motion within the currently fitted determinants. |
| $(1-P)r$ | A coherent combination of external configurations coupled to the state. |
| $P v_h$ for another geometry $h$ | Whether a different wavefunction on the same labels supplies a competing direction. |

Remove the component along $v$ and normalize each surviving vector to $q$.
One further Hamiltonian application gives $d=q^\dagger Hq-E$ and
$b=q^\dagger r$ is already available. Diagonalizing the Hermitian matrix
of order two gives the accessible energy lowering

$$G(q)=\sqrt{(d/2)^2+|b|^2}-d/2.$$

An internal or projected peer gain is a lower bound on the endpoint's
coefficient error $E-E_{\rm Ritz}(P)$. Every gain is a lower bound on
$E-E_0$ in the fixed particle/spin-projection sector. The external gain
mixes coefficient relaxation and coupling to new configurations. An exact
excited eigenvector has zero residual; a peer can still reveal a lower
direction, but can also miss it. These lower bounds do not enclose a
barrier error. In particular, lowering both endpoint energies can make
their difference worse. Identity of the physical spin root needs separate
evidence.

A one-electron counterexample shows the information missing from the probes.
Let the trial and all transported peers occupy orbital 1. In units of Eh,
take $H_R=\mathrm{diag}(0,1)$ and either $H_P=\mathrm{diag}(0,1)$ or
$H_P=\mathrm{diag}(0,-M)$ for arbitrary $M>0$. Every accessible direction
and every measured energy are identical for the two problems. The exact
P−R gap is respectively 0 or $-M$. An independent ground-state bracket or
a trial that samples the missing sector can supply information the local
test lacks. This example concerns the measured subspace; an algorithm that
inspects the second diagonal element can of course distinguish the cases.

The public function `probe_state` takes a Hamiltonian application callback.
The research driver uses exact full-sector PySCF contractions on the two
bundled examples. For H₃ the sites stay in atom order, including R and P;
for HCN/HNC occupied and virtual subspaces were separately aligned before
the integrals were produced. No orbital remapping uses reference energies.
Transferring a vector between independently reordered or rephased orbitals
would change the test. Full-sector contractions and a coherent external
vector can involve many more rows than the training support.

## Reference-blind choice and retrospective controls

The largest of the three gains defines the provisional action. The driver
then scores that choice against reference energies. With several peers it
uses the largest peer gain. For each physical peer the controls supply
one vector from a different restart of the *same* geometry and one copy of
the physical peer with randomized determinant signs. The latter preserves
the support and coefficient magnitudes. Restart seeds follow cyclically in
sorted order within the same cap and arm. Tables include separate logical
Hamiltonian application counts for controls. A restart state requires its
own training budget when it is unavailable. Controls are excluded from the
action decision. A lower Ritz trial energy describes free linear coefficient
motion; the specified network and optimizer may realize less of that gain.

Reproduce the trajectories first using `paired_study.py` and the published
seed lists. Then run the probes on their final stored cycles:

```powershell
python examples/reactions/probe_study.py --case h3-exchange --runs runs/h3 --output probes-h3.csv
python examples/reactions/probe_study.py --case hcn-hnc-valence --runs runs/hcn128 --output probes-hcn128.csv
python examples/reactions/probe_summary.py examples/reactions/results/probe-h3.csv examples/reactions/results/probe-hcn128.csv
```

### What the probes actually found

The following counts use a 1 kcal/mol threshold on *each endpoint's*
coefficient-fitting error. The numerator counts endpoints for which a
trial lowering alone proves the error exceeds the threshold. The denominator
uses the independently computed support Ritz eigenvalue after the decision.

| Development data | Internal only | Internal or physical peer | Internal or sign-scrambled peer | Internal or same-geometry restart |
| --- | ---: | ---: | ---: | ---: |
| H₃, 120 endpoints, 56 above threshold | 43/56 | 51/56 | 44/56 | 53/56 |
| HCN/HNC, cap 128, 80 endpoints, 64 above threshold | 61/64 | 62/64 | 62/64 | 62/64 |

In HCN/HNC the external direction gave the largest accessible lowering in
75 of 80 endpoints. Applying the endpoint's largest two-dimensional lowering
in postprocessing changed the 40-run mean absolute isomerization-energy error
from 39.37 to 16.67 kcal/mol. Always using the physical peer gave 12.66,
the independent-restart control 12.86 and the sign-scrambled peer 14.42.
These numbers describe the freely mixed trial states; they do not measure
what further neural training realizes. Choosing the largest individual
energy lowering did not minimize the measured reaction-energy MAE.

### When the recommended action is actually executed

Four fresh HCN/HNC checkpoints supplied eight endpoint decisions. At cap
32, all eight recommended exchanging four rows for external candidates;
every branch then received 40 further Adam updates. The signed error for
seed 2460 changed from +0.033 kcal/mol under a fixed-support refit to
+1.504 kcal/mol under the recommended action. Across four seeds the MAEs
were 51.02 kcal/mol for the recommended row exchange, 50.32 for refitting
and 50.14 for copying the other endpoint's network and training. The action
with the lowest endpoint energies can break pre-existing cancellation.
The adaptive and always-expand policies chose identical branches, and the
adaptive policy incurred the probe overhead. This pilot provides a concrete
counterexample to the endpoint rule. See the [fork protocol and raw
results](../examples/reactions/probe_intervention.md).

The larger factorial study supplies another check. Compare separately trained
runs at adjacent caps, within the same seed and arm. On going from 128 to
512 determinants, both endpoint energies fell in 24 of 40 pairs; in five
of those 24, the absolute reaction-energy error increased. From 512 to
2,048 the corresponding counts were 21 of 40 and nine of 21. These are
paired budget comparisons on a single molecule pair, not independent
reactions or nested variational spaces. Points above and to the right of
the origin in the figure illustrate the loss of cancellation.

![Changes in endpoint energies and in absolute HCN/HNC contrast error](reaction-endpoint-changes.png)

The [plot script](../examples/reactions/scale_contrast_plot.py) uses the
[archived energies](../examples/reactions/results/scale-contrasts.csv). The
[full study](../examples/reactions/scale-study.md) gives the equal-cap
CIPSI comparison, actual run costs and endpoint error decomposition.

### A separate electronic rearrangement

The [cyclobutadiene automerization pilot](../examples/reactions/cbd.md)
uses a four-site π active space on rectangular and square geometries. Both
model ground states are singlets, but the square structure has two frontier
natural occupations of 1. The independent model FCI Q−R energy is 3.482
kcal/mol. Four held-out seeds with 16 retained determinants gave a raw MAE
of 60.57 kcal/mol; endpoint-wise best trial lowerings gave 59.90, always
using the physical peer 55.30 and the same-geometry restart control 55.26.
Each policy met the 1 kcal/mol threshold zero times. This four-seed,
minimal-space transfer test cautions against extrapolating the H₃ recovery
to a distinct multiconfigurational rearrangement. The reference is for
the distributed Hamiltonians. [Cyclobutadiene benchmark and geometries](https://doi.org/10.1021/acs.jpca.2c02480)

The [follow-up experiments and mathematical bounds](reaction-gap-bounds.md)
test direct cross-Hamiltonian estimators using frozen and fresh replicas,
and measure which ground-state energy changes can be resolved from a
characterized anchor.

## What would justify a methods paper?

### A contrast-level decision to test next

The largest descent at each geometry is an endpoint policy. A genuinely
reaction-directed decision would choose the *pair* of actions jointly.
Write $b=\sum_g w_g(E_g-E_{0,g})$ for the current signed bias and
$t(a)=\sum_g w_g(E_g-E'_g(a_g))$ for the signed energy change produced
by the actual continuations. The future bias is exactly $b-t(a)$.
The endpoint gains measured above supply features for predicting $t(a)$;
they do not establish either $t(a)$ or $b$. Using exact $b$ to select actions
on the test set would invalidate the experiment.

One testable design is to learn intervals $I_b$ and $I_{t(a)}$ using
development reactions with references and all counterfactual continuations.
For actions that fit the remaining total budget, including probe costs,
minimize $\sup_{b\in I_b,t\in I_{t(a)}} |b-t|$. Include continuing unchanged
as an action; abstain if intervals are too wide to distinguish a material
benefit. Calibrate on entire reactions held apart from training. Measure
empirical interval coverage, decision coverage, and errors among accepted
barriers on a third, chemically distinct set. Coverage can deteriorate near
an orbital crossing or a change in spin character. These would be empirical
intervals, not spectral bounds. With only H₃ and HCN/HNC the data do not
support fitting or calibrating this policy. The present release supplies
the counterfactual measurements for deciding whether this direction merits
the larger data campaign.

A physical alternative for $I_b$ is available on nearly equivalent geometries.
Transport the two Hamiltonians to the same sector and let $D=H_B-UH_AU^\dagger$.
Rayleigh's principle gives $\lambda_{\min}(D)\le E_{0,B}-E_{0,A}\le\lambda_{\max}(D)$.
The [integral-only example](../examples/reactions/gap_enclosure.py) bounds
these extrema by adding the core shift, the extreme occupied one-electron
eigenvalue sums for each spin, and $\binom{N}{2}$ times the extreme
two-particle interaction eigenvalues. It uses neither a neural state nor a
many-electron reference. For H₃ P−R, reversing the three site orbitals
gives bounds within $2\times10^{-14}$ Eh of zero in double precision.
For H₃ S−R the interval is [−1.0922, +1.3785] Eh, and for full-valence
HCN→HNC it is [−31.7050, +32.6472] Eh (outward-rounded here).
Those latter intervals give no chemically useful discrimination. The
inequality is exact in exact arithmetic; the implementation uses floating
point, without verified rounding. The point is to separate the special
case where the sign of an error can be constrained from those that
require additional evidence. This use of the variational principle is a
baseline, not a proposed new theorem.

Freeze thresholds and rules on the development reactions. At a held-out
checkpoint, calculate the signals **before** continuing training. Fork its
optimizer, support, random stream and state into three continuations. Spend
the same additional measured budget on coefficient optimization, external
selection plus refitting, or a competing initialization. Score the actual
resulting barrier with an independent reference. The primary comparison is
the signed paired change in absolute barrier error against the best fixed
policy chosen on development data. Also report error relative to an oracle
that retrospectively picked the best continuation, failure/abstention rates,
and probe overhead. The oracle serves only for evaluation.

Use a path with a stationary saddle and a separate net reaction energy.
Stratify by measurable changes in occupations, spin, and overlap of active
orbital subspaces. Near a crossing, state in advance whether the target is
the lowest adiabatic state or a tracked diabatic character. Include a
non-neural selected-CI/PT2 calculation with matched integrals, an
iso-variance or iso-PT2 policy where applicable, energy-only multistart, and
a policy based solely on residual norm. A nonpositive advantage under this
comparison would support a diagnostic paper or a negative result; it would
leave an adaptive reaction-barrier solver unvalidated.

**中文定位。** 论文应回答一个可以被实验推翻的问题：面对相同的剩余机时，先修正神经
系数、先扩充组态，还是换一个候选态，哪个决定能真正降低未知势垒的误差？三种探针
把这些行动各自可触及的变分能下降量定义清楚。候选方向自身的降能和后续网络训练的
收益是两种观测量。涉及自旋交叉、轨道重排或多参考性突变时，要分别检查目标根，
并允许算法返回“证据不足”。现有两个体系属于开发集，单一分子上的多个种子不能
充当多个独立反应；创新性最终取决于留出反应和等总成本干预试验。
