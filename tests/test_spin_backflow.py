import pytest
import torch

from haar_q.algorithms.reaction_restarts import spin_residual
from haar_q.networks.spin_backflow import SpinBackflow
from haar_q.utility.losses import infidelity


@pytest.mark.parametrize("representation", ["electron", "auto", "hole"])
@pytest.mark.parametrize("two_s", [0, 2])
def test_selected_network_spin_and_restart(representation: str, two_s: int) -> None:
    torch.manual_seed(24)
    net = SpinBackflow(4, 3, 3, hidden=3, twice_spin=two_s, representation=representation).double()
    rows, amps, _, _ = net.generate_unique(99)
    assert len(torch.unique(rows, dim=0)) == len(rows) == 16
    assert net.nparticles == (6 if representation == "electron" else 2)
    s2, residual = spin_residual(rows, amps / amps.norm(), 4, 6, 0, two_s / 2)
    assert s2 == pytest.approx(two_s * (two_s + 2) / 4, abs=1e-11)
    assert residual < 1e-11
    clone = SpinBackflow(4, 3, 3, hidden=3, twice_spin=two_s, representation=representation).double()
    clone.load_state_dict(net.state_dict())
    torch.testing.assert_close(clone(rows), amps)
    other = SpinBackflow(4, 3, 3, hidden=3, twice_spin=2 - two_s, representation=representation)
    with pytest.raises(ValueError, match="checkpoint"):
        other.load_state_dict(net.state_dict())


def test_trial_overlap_respects_relative_signs_and_ignores_global_phase() -> None:
    a = torch.tensor([1.0, -1.0], dtype=torch.complex128)
    assert infidelity(a, 3j * a).item() == pytest.approx(0, abs=1e-15)
    assert infidelity(a, torch.ones_like(a)).item() == pytest.approx(1)


def test_extra_unique_seed_does_not_change_wavefunction() -> None:
    torch.manual_seed(51)
    base = SpinBackflow(3, 2, 2, reference_occupation="2ab")
    torch.manual_seed(51)
    net = SpinBackflow(3, 2, 2, reference_occupation="2ab", proposal_occupation="a2b")
    for count in (2, 5, 9):
        rows, amps, _, _ = net.generate_unique(count)
        assert len(torch.unique(rows, dim=0)) == count
        assert rows[:2].tolist() == [[39], [45]]
        torch.testing.assert_close(amps, base(rows))
    with pytest.raises(ValueError, match="at least two"):
        net.generate_unique(1)
    with pytest.raises(ValueError, match="unique_seeds"):
        net.generate(2)


@pytest.mark.parametrize("trial", ["2ab", "2aa", "220", "a2b0"])
def test_invalid_extra_seed(trial: str) -> None:
    with pytest.raises(ValueError, match="proposal_occupation"):
        SpinBackflow(3, 2, 2, twice_spin=2, reference_occupation="2ab", proposal_occupation=trial)
