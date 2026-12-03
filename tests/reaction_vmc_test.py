"""Small dense checks for paired support, energy origins and post-update variational estimates."""

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import torch

from haar_q.algorithms.reaction_vmc import ReactionVMCSettings, run_reaction_vmc
from haar_q.models.fcidump import MlpConfig, Model, ModelConfig
from haar_q.utility.context import RuntimeContext
from haar_q.utility.model_dict import ModelProto, NetworkProto
from haar_q.utility.parallel_wavefunction import ParallelWavefunction


class Dense:
    def __init__(self, matrix: torch.Tensor, neighbor: int) -> None:
        self.matrix = matrix
        self.neighbor = neighbor

    def find_relative(
        self, rows: torch.Tensor, psi: torch.Tensor, count: int, configs_exclude: torch.Tensor
    ) -> torch.Tensor:
        return rows.new_tensor([[self.neighbor]])

    def apply_within(self, source: torch.Tensor, psi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.matrix[target[:, 0].long()][:, source[:, 0].long()] @ psi


class Table(torch.nn.Module):
    def __init__(self, weights: list[float], seed: int) -> None:
        super().__init__()
        self.psi = torch.nn.Parameter(torch.tensor(weights, dtype=torch.complex128))
        self.seed = seed

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.psi[rows[:, 0].long()]

    def generate_unique(self, n: int) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        rows = torch.tensor([[self.seed]], dtype=torch.uint8)
        return rows, self(rows), None, None


class ScreeningDense(Dense):
    def find_relative(
        self, rows: torch.Tensor, psi: torch.Tensor, count: int, configs_exclude: torch.Tensor
    ) -> torch.Tensor:
        if (configs_exclude == self.neighbor).all(dim=1).any():
            return rows[:0]
        return rows.new_tensor([[self.neighbor]])


def test_explicit_external_residual_selects_after_path_cancellation_and_expires() -> None:
    matrix = torch.tensor([[0, 0, 1, 2], [0, 0, -1, 2], [1, -1, 0, 0], [2, 2, 0, 0]], dtype=torch.complex128)
    models = cast(dict[str, ModelProto], {"A": ScreeningDense(matrix, 2), "B": ScreeningDense(matrix / 2, 3)})
    nets = cast(dict[str, NetworkProto], {"A": Table([1, 1, 0, 0], 0), "B": Table([1, 1, 0, 0], 1)})
    settings = ReactionVMCSettings(1, 1, 1, 3, 0, refinement_count=1)
    trace = run_reaction_vmc(
        models, nets, lambda net: torch.optim.SGD(net.parameters(), lr=0), {"d": {"A": -1, "B": 1}}, settings, "A"
    )
    # Row 2 has two cancelling paths. Row 3 survives on A despite being proposed only by B.
    assert [c.basis_size for c in trace] == [2, 3, 2]
    assert [c.candidate_size for c in trace] == [2, 1, 2]
    assert [c.refinement_size for c in trace] == [1, 0, 1]
    for c in (trace[0], trace[-1]):
        assert c.external_residual_norms == pytest.approx({"A": 2 * 2**0.5, "B": 2**0.5})
    assert trace[1].external_residual_norms == {"A": 0, "B": 0}


def optimizer(net: NetworkProto) -> torch.optim.Optimizer:
    return torch.optim.SGD(net.parameters(), lr=0.05)


@pytest.mark.parametrize("mode", ["union", "independent"])
@pytest.mark.parametrize("transfer", [False, True])
def test_support_and_initialization_are_independent_factors(mode: str, transfer: bool) -> None:
    h = torch.diag(torch.tensor([1, 2, 5, 10], dtype=torch.complex128))
    models = cast(dict[str, ModelProto], {"A": Dense(h, 1), "B": Dense(h, 3)})
    nets = cast(dict[str, NetworkProto], {"A": Table([1, 2, 3, 4], 0), "B": Table([4, 3, 2, 1], 2)})
    seen = {}

    def capture(cycle: int, name: str, basis: torch.Tensor, state: torch.Tensor, energy: float) -> None:
        rows = basis.flatten().long()
        seen[name] = rows.tolist()
        assert cycle == 1 and state.norm().item() == pytest.approx(1.0)
        expected_weights = [1, 2, 3, 4] if name == "A" or transfer else [4, 3, 2, 1]
        expected = torch.tensor(expected_weights, dtype=torch.complex128)[rows]
        torch.testing.assert_close(state, expected / expected.norm())
        assert energy == pytest.approx(torch.vdot(state, h[rows][:, rows] @ state).real.item())

    c = run_reaction_vmc(
        models,
        nets,
        lambda net: torch.optim.SGD(net.parameters(), lr=0),
        {"d": {"B": 1, "A": -1}},
        ReactionVMCSettings(1, 2, 1, 1, 0, transfer, support_mode=mode),
        "A",
        observer=capture,
    )[0]
    assert seen == ({"A": [0, 1], "B": [2, 3]} if mode == "independent" else dict.fromkeys(models, list(range(4))))
    assert c.differences["d"] == pytest.approx(c.energies["B"] - c.energies["A"], abs=1e-13)
    assert c.support_sizes == {name: len(rows) for name, rows in seen.items()}
    assert c.proposal_sizes == {"A": 2, "B": 2}
    assert c.basis_size == 4
    assert c.fit_evaluations == {"A": 1, "B": 1}
    assert c.matvec_calls == {"A": 2, "B": 2}
    assert c.selection_calls == {"A": 1, "B": 1}


def test_cap_ranks_normalized_probabilities_with_packed_row_ties() -> None:
    # After normalization each endpoint has the same probabilities in reverse order.
    # The maximum probabilities tie on rows 0 and 3; the tie must select row 0.
    h = torch.eye(4, dtype=torch.complex128)
    models = cast(dict[str, ModelProto], {"A": Dense(h, 1), "B": Dense(h, 3)})
    nets = cast(dict[str, NetworkProto], {"A": Table([4, 2, 1, 1], 0), "B": Table([64, 64, 128, 256], 2)})
    rows_seen = []
    trace = run_reaction_vmc(
        models,
        nets,
        lambda net: torch.optim.SGD(net.parameters(), lr=0),
        {"d": {"B": 1, "A": -1}},
        ReactionVMCSettings(1, 2, 1, 2, 1, False, 1, support_cap=1),
        "A",
        observer=lambda cycle, name, basis, psi, energy: rows_seen.append(basis.tolist()),
    )
    assert rows_seen == [[[0]]] * 4
    assert trace[0].warmup_evaluations == {"A": 1, "B": 0}
    assert trace[0].matvec_calls == {"A": 3, "B": 2}
    assert trace[1].selection_calls == {"A": 1, "B": 1}


def test_independent_refinement_proposals_stay_at_their_source() -> None:
    h = torch.ones((4, 4), dtype=torch.complex128)
    models = cast(dict[str, ModelProto], {"A": ScreeningDense(h, 1), "B": ScreeningDense(h, 3)})
    nets = cast(dict[str, NetworkProto], {"A": Table([1, 1, 1, 1], 0), "B": Table([1, 1, 1, 1], 2)})
    rows = {}
    history = run_reaction_vmc(
        models,
        nets,
        lambda net: torch.optim.SGD(net.parameters(), lr=0),
        {"d": {"B": 1, "A": -1}},
        ReactionVMCSettings(1, 1, 1, 2, 0, False, refinement_count=1, support_mode="independent"),
        "A",
        observer=lambda cycle, name, basis, psi, energy: rows.update({(cycle, name): basis.flatten().tolist()}),
    )
    assert rows == {(1, "A"): [0], (1, "B"): [2], (2, "A"): [0, 1], (2, "B"): [2, 3]}
    assert history[0].external_residual_norms == {"A": 1, "B": 1}
    assert history[0].matvec_calls == {"A": 3, "B": 3}
    assert history[0].candidate_size == history[0].refinement_size == 2
    assert history[1].candidate_size == history[1].refinement_size == 0


def test_invalid_support_parameters() -> None:
    with pytest.raises(ValueError, match="support_mode"):
        ReactionVMCSettings(support_mode="combined")
    with pytest.raises(ValueError, match="support_cap"):
        ReactionVMCSettings(support_cap=-1)


@pytest.mark.parametrize("batch", [0, 1])
def test_shift_transfer_and_union(batch: int) -> None:
    matrix = torch.tensor([[1, -1j, 0], [1j, -1, 0.5], [0, 0.5, 2]], dtype=torch.complex128)
    shift = 22.25
    left, right = Table([1, 0, 0.4], 0), Table([-0.6, 1, 0.2], 2)
    models = {"A": Dense(matrix, 1), "B": Dense(matrix + shift * torch.eye(3), 1)}
    settings = ReactionVMCSettings(1, 2, 2, 2, 3, True, batch)
    trace = run_reaction_vmc(
        cast(dict[str, ModelProto], models),
        cast(dict[str, NetworkProto], {"A": left, "B": right}),
        optimizer,
        {"forward": {"A": -1, "B": 1}, "backward": {"A": 1, "B": -1}},
        settings,
        "A",
    )
    for i, cycle in enumerate(trace, 1):
        assert (cycle.cycle, cycle.basis_size) == (i, 3)
        assert cycle.differences["forward"] == pytest.approx(shift, abs=3e-14)
        assert cycle.differences["backward"] == pytest.approx(-shift, abs=3e-14)
    torch.testing.assert_close(left.psi, right.psi, atol=1e-14, rtol=1e-14)
    for label, net in (("A", left), ("B", right)):
        psi = net.psi.detach()
        hpsi = models[label].matrix @ psi
        energy = (torch.vdot(psi, hpsi) / torch.vdot(psi, psi)).real
        residual = torch.linalg.vector_norm(hpsi - energy * psi) / psi.norm()
        assert trace[-1].energies[label] == pytest.approx(energy.item(), abs=5e-14)
        assert trace[-1].residual_norms[label] == pytest.approx(residual.item(), abs=3e-14)


def test_ablation_starts_from_independent_weights() -> None:
    left, right = Table([1, 0], 0), Table([0, 1], 1)
    even = Dense(torch.diag(torch.tensor([2, 3], dtype=torch.complex128)), 1)
    settings = ReactionVMCSettings(1, 1, 1, 1, 0, False)
    models = cast(dict[str, ModelProto], {"A": even, "B": even})
    nets = cast(dict[str, NetworkProto], {"A": left, "B": right})
    contrast = {"delta": {"A": -1.0, "B": 1.0}}
    independent = run_reaction_vmc(models, nets, optimizer, contrast, settings, "A")[0]
    shared = run_reaction_vmc(models, nets, optimizer, contrast, replace(settings, transfer=True), "A")[0]
    assert independent.differences["delta"] == 1
    assert shared.differences["delta"] == 0
    with pytest.raises(ValueError, match="balanced"):
        run_reaction_vmc(models, nets, optimizer, {"bad": {"A": -1, "B": 2}}, settings, "A")
    with pytest.raises(ValueError, match="independent network"):
        run_reaction_vmc(models, {"A": nets["A"], "B": nets["A"]}, optimizer, contrast, settings, "A")


def test_common_support_rejects_zero_norm_endpoint() -> None:
    m = cast(ModelProto, Dense(torch.eye(2, dtype=torch.complex128), 1))
    nets = cast(dict[str, NetworkProto], {"A": Table([0, 0], 0), "B": Table([1, 1], 0)})
    with pytest.raises(ValueError, match="positive norm"):
        run_reaction_vmc(
            {"A": m, "B": m}, nets, optimizer, {"d": {"B": 1, "A": -1}}, ReactionVMCSettings(1, 2, 1, 1, 0), "A"
        )


def test_positive_endpoint_objectives_use_the_exact_projected_gradient() -> None:
    nets = {k: Table([0.7, -0.2], 0) for k in ("A", "B", "C")}
    models = {
        k: Dense(torch.tensor([[j, 0.2j], [-0.2j, 2.0]], dtype=torch.complex128), 1) for j, k in enumerate(nets, 1)
    }
    expected = {}
    for k, net in nets.items():
        psi = net.psi.detach()
        hpsi = models[k].matrix @ psi
        norm2 = torch.vdot(psi, psi).real
        e = torch.vdot(psi, hpsi).real / norm2
        expected[k] = psi - 0.1 * (hpsi - e * psi) / norm2
    result = run_reaction_vmc(
        cast(dict[str, ModelProto], models),
        cast(dict[str, NetworkProto], nets),
        optimizer,
        {"second_difference": {"A": 1.0, "B": -2.0, "C": 1.0}},
        ReactionVMCSettings(1, 2, 1, 1, 0, False),
        "B",
    )[0]
    for k in nets:
        torch.testing.assert_close(nets[k].psi, expected[k], atol=1e-14, rtol=1e-14)
    assert result.differences["second_difference"] == pytest.approx(
        result.energies["A"] - 2 * result.energies["B"] + result.energies["C"], abs=1e-14
    )


@pytest.mark.parametrize(
    "devices",
    [(), pytest.param((0, 1), marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs"))],
)
def test_native_paired_shift_lbfgs_under_cli_no_grad(tmp_path: Path, devices: tuple[int, ...]) -> None:
    template = (Path(__file__).resolve().parents[1] / "examples/hamiltonians/H2.FCIDUMP").read_text().splitlines()
    scalar, *indices = template[-1].split()
    assert indices == ["0"] * 4
    device = torch.device("cuda:0" if devices else "cpu")
    ctx = RuntimeContext(device=device, gpu_devices=devices, hamiltonian_term_batch_size=3)
    models: dict[str, ModelProto] = {}
    nets: dict[str, NetworkProto] = {}
    for name, shift in (("a", 0.0), ("b", 0.5)):
        path = tmp_path / name
        path.write_text("\n".join([*template[:-1], f" {float(scalar) + shift} 0 0 0 0", ""]))
        model = Model(ModelConfig(path))
        ctx.configure_model_devices(model)
        net = MlpConfig(hidden=(8,)).create(model).to(device=device, dtype=torch.float64)
        models[name] = model
        nets[name] = cast(NetworkProto, ParallelWavefunction(net, devices, transformer=False)) if devices else net

    def lbfgs(net: NetworkProto) -> torch.optim.Optimizer:
        return torch.optim.LBFGS(net.parameters(), lr=0.1, max_iter=3, line_search_fn="strong_wolfe")

    # CLI execution runs under a no-gradient scope. Its optimizer closures must override it.
    with torch.no_grad():
        trace = run_reaction_vmc(
            models, nets, lbfgs, {"shift": {"a": -1, "b": 1}}, ReactionVMCSettings(4, 4, 2, 1, 2, True, 2, 2), "a"
        )
    assert trace[0].basis_size == 4
    assert trace[0].differences["shift"] == pytest.approx(0.5, abs=1e-8)
    assert (trace[0].candidate_size, trace[0].refinement_size) == (0, 0)
    assert trace[0].external_residual_norms == {"a": 0, "b": 0}
