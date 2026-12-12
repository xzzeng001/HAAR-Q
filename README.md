# HAAR-Q

HAAR-Q computes electronic energies in spaces of determinants selected by neural sampling and Hamiltonian connectivity. Its two core solvers share molecular integrals, packed determinants and CPU/CUDA Hamiltonian operations. HAAR-SCI solves for Ritz states in the selected space. Hamiltonian-guided VMC fits neural coefficients there by minimizing the Rayleigh quotient.

## Getting started

From the checkout, use Python 3.12 or later with a compatible C++20 compiler. Native Hamiltonian extensions compile on first use. See the [installation guide](docs/user-guide.md#installation) and [Windows PowerShell / WSL instructions](docs/user-guide.md#running-from-windows-powershell-with-wsl).

```powershell
python -m pip install -e .
python -m haar_q -i input.yaml
```

The distributed [input.yaml](input.yaml) runs a small H₂ VMC calculation. Read the cycle energies in `OSZICAR` and the settings, units and timing in `OUTCAR`. Append `--show-input` to inspect a composed job before running it.

## Choose a calculation

| Question | Entry point from the project root | Result or guide |
| --- | --- | --- |
| What energy does the neural state attain on its selected configurations? | `python -m haar_q -i input.yaml method=vmc` | [Projected energy and sampling](docs/user-guide.md#hamiltonian-guided-vmc) |
| What are the lowest energies supported by a selected CI space? | `python -m haar_q -i input.yaml method=haar` or `method=excited` | [Ritz energies, roots and analytical forces](docs/user-guide.md#excited-states-and-analytical-nuclear-forces) |
| What is the electronic energy difference between matched geometries? | `python -m haar_q -i examples/reactions/h3-saddle.yaml` | Signed contrasts in `REACTION.json`. [Molecular inputs and energy conventions](docs/reaction-vmc.md) |
| How do I start from coordinates, a signed trial, or a checkpoint? | Set `system=geometry`, `method=pretrain`, or the relevant post-processing method | [Input selectors and examples](docs/user-guide.md#editing-the-standard-input) |
| How do spin and system size affect the calculation? | Use the supplied molecule-specific inputs | [Spin-projected VMC and P-cluster](examples/spin_backflow/README.md) · [benzene, Cr₂ and iron–sulfur benchmarks](docs/user-guide.md#molecular-benchmarks) · [memory and timing](docs/performance.md) |

The [user guide](docs/user-guide.md) covers all eleven method selectors, Python interfaces, CPU/GPU settings and output files.

## Repository layout

| Location | Contents |
| --- | --- |
| [Algorithms](haar_q/algorithms) | VMC, selected CI, molecular observables and reaction drivers. [Shared VMC objective](haar_q/algorithms/vmc_objective.py) and [spin support](haar_q/algorithms/spin_support.py) serve both single-geometry and reaction workflows. |
| [Models](haar_q/models), [networks](haar_q/networks), [Hamiltonian kernels](haar_q/hamiltonian) | Physical models, wavefunctions and numerical backends. [Configuration groups](haar_q/conf) select them from one input. |
| [Examples](examples), [benchmarks](benchmarks), [tests](tests) | Runnable chemical examples, performance measurements and regression tests. |
| [Reaction studies](examples/reactions/README.md) | [Replay the convergence checks](examples/reactions/README.md#checking-a-stable-barrier) or browse the [archived results](examples/reactions/results). The [second JCTC study design (中文)](docs/jctc2-reaction-barriers.zh-CN.md) separates current evidence from proposed blind tests. |

## Research background

The original HAAR-SCI study introduced Hamiltonian-guided autoregressive selection for strongly correlated systems. Cite it when reporting HAAR-SCI results, along with the HAAR-Q version, Hamiltonian and input file. The reaction and spin-backflow guides document the subsequent VMC experiments. [JCTC article](https://doi.org/10.1021/acs.jctc.5c01415)

## Authorship and Provenance

The current author and maintainer is **xiongzhi zeng**
([xzzeng001](https://github.com/xzzeng001)). For questions, bug reports, or
collaboration, please contact [xzzeng@ustc.edu.cn](mailto:xzzeng@ustc.edu.cn).

The project repository is [xzzeng001/HAAR-Q](https://github.com/xzzeng001/HAAR-Q).

HAAR-Q continues the original project developed collaboratively by
[Hao Zhang (hzhangxyz)](https://github.com/hzhangxyz) and
[xzzeng001](https://github.com/xzzeng001). Hao Zhang was the principal original
developer. The historical source is
[USTC-KnowledgeComputingLab/qmp-kit](https://github.com/USTC-KnowledgeComputingLab/qmp-kit).
Original author credit, contributor history, and the GPL license are preserved
as development continues independently under the HAAR-Q name.

## Contributing

See the [contribution guide](CONTRIBUTING.md) for development and validation.
The [version policy](docs/versioning.md) defines how each delivery is numbered
and pushed to GitHub. The [changelog](CHANGELOG.md) records the changes in each release.

## License

HAAR-Q is distributed under **GPL-3.0-or-later**. See [LICENSE.md](LICENSE.md)
for the GPLv3 license text. The project rename does not change the license or
remove original author and contributor attribution.
