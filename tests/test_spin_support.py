"""Fixed-Ms spin-complete selection, budgets, and contact with the VMC objective."""

from typing import cast

import pytest
import torch
from omegaconf import OmegaConf

from haar_q.algorithms.reaction_restarts import spin_residual
from haar_q.algorithms.reaction_vmc import ReactionVMCSettings, run_reaction_vmc
from haar_q.algorithms.spin_support import complete_spin_support
from haar_q.algorithms import vmc
from haar_q.utility.model_dict import ModelProto, NetworkProto


def test_vmc_spin_diagnostic_matches_the_post_update_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from vmc_test import _Context, _Finished, _Model, _Network, _Writer

    class MolecularModel(_Model):
        n_qubits, n_electrons, n_spins = 4, 2, 0

    net = _Network()
    net.amplitude = torch.nn.Parameter(torch.linspace(1, 2, 16, dtype=torch.float64).to(torch.complex128))
    net.samples = torch.tensor([[9]], dtype=torch.uint8)
    model = MolecularModel([])
    model.matrix = torch.diag(torch.arange(16, dtype=torch.float64)).to(torch.complex128)
    ctx = _Context(model, net)
    writer = _Writer()
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", lambda **kwargs: writer)
    runtime = OmegaConf.create({"model": {}, "network": {}, "optimizer": {}})
    options = vmc.VmcConfig(
        sampling_count=1, relative_count=2, local_step=1, spin_complete_support=True, spin_diagnostic_twice_s=0
    )
    with torch.no_grad(), pytest.raises(_Finished):
        options.main(cast(vmc.RuntimeContext, ctx), runtime, {})
    saved = ctx.saved[0][0]
    measured = saved["vmc"]["spin_diagnostic"]
    rows = measured["basis"]
    expected = saved["network"]["amplitude"][rows[:, 0].long()]
    psi = expected / expected.norm()
    torch.testing.assert_close(measured["amplitudes"], psi)
    assert (measured["s2"], measured["residual"]) == pytest.approx(spin_residual(rows, psi, 2, 2, 0, 0))
    assert writer.values["vmc/spin/s2"] == [measured["s2"]]


def test_spin_closure_keeps_complete_blocks_and_pure_singlet() -> None:
    # |alpha,beta> and |beta,alpha> belong to a single spin-coupling block.
    rows = torch.tensor([[9], [3], [9], [12]], dtype=torch.uint8)
    full = complete_spin_support(rows, 3)
    assert full.flatten().tolist() == [9, 6, 3]
    trial = torch.tensor([1j, -1j, 2], dtype=torch.complex128)
    assert spin_residual(full, trial / trial.norm(), 2, 2, 0, 0) == pytest.approx((0, 0), abs=1e-13)
    assert spin_residual(full[:1], trial[:1], 2, 2, 0, 0)[1] > 1
    assert complete_spin_support(rows, 1).flatten().tolist() == [3]
    assert complete_spin_support(rows, 3, min_singles=2).flatten().tolist() == [9, 6]
    with pytest.raises(ValueError, match="smallest proposed block: 2"):
        complete_spin_support(rows[:1], 1)
    with pytest.raises(ValueError, match="carry the target spin"):
        complete_spin_support(rows[1:2], 2, min_singles=2)
    with pytest.raises(ValueError, match="fixed"):
        complete_spin_support(torch.tensor([[9], [1]], dtype=torch.uint8), 5)


def test_more_than_64_spin_orbitals_and_combinatorial_preflight() -> None:
    # Packed sites 0 and 40 extend beyond a native uint64 word.
    raw = (1 | (2 << 80)).to_bytes(11, "little")
    rows = torch.tensor([list(raw)], dtype=torch.uint8)
    members = [int.from_bytes(bytes(x), "little") for x in complete_spin_support(rows, 2).tolist()]
    assert set(members) == {1 | (2 << 80), 2 | (1 << 80)}
    # C(40,20) cannot fit; enumeration would be intractable.
    same = sum((1 if i % 2 else 2) << (2 * i) for i in range(40))
    with pytest.raises(ValueError, match="137846528820"):
        complete_spin_support(torch.tensor([list(same.to_bytes(10, "little"))], dtype=torch.uint8), 100)


def test_reaction_warmup_and_final_fit_keep_complete_blocks() -> None:
    from reaction_vmc_test import Dense, Table

    models = cast(dict[str, ModelProto], {g: Dense(torch.eye(16, dtype=torch.complex128), 3) for g in ("A", "B")})

    class SpinTrial(Table):
        requires_spin_complete_support = True
        twice_spin = 2

    nets = cast(dict[str, NetworkProto], {g: SpinTrial([1.0] * 16, 9) for g in models})
    fitted: list[list[int]] = []
    for net in nets.values():
        cast(SpinTrial, net).register_forward_hook(
            lambda module, args, output: fitted.append(args[0].flatten().tolist())
        )
    snapshots: list[list[int]] = []
    history = run_reaction_vmc(
        models,
        nets,
        lambda net: torch.optim.SGD(net.parameters(), lr=0.0),
        {"d": {"A": -1, "B": 1}},
        ReactionVMCSettings(1, 2, 1, 1, 1, support_cap=2),
        "A",
        observer=lambda cycle, name, basis, psi, energy: snapshots.append(basis.flatten().tolist()),
    )
    assert snapshots == [[9, 6], [9, 6]]
    assert history[0].warmup_evaluations["A"] == 1
    assert fitted.count([9, 6]) >= 3
