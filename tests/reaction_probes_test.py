"""Independent small Hamiltonians for one-direction Rayleigh–Ritz probes."""

import numpy as np
import pytest

from haar_q.algorithms.reaction_probes import probe_state


def test_exact_excited_root_with_a_lower_peer_and_no_residual() -> None:
    h = np.diag([0.0, 2.0, 3.0])
    psi = np.array([0, 1j, 0])
    peers = {"copy": -psi, "outside": np.array([0, 0, 1]), "lower": np.array([1, 0, 0])}
    answer = probe_state(psi, h @ psi, np.array([True, True, False]), peers, h.__matmul__)
    assert answer["probes"]["in"]["usable"] is False
    assert answer["probes"]["out"]["usable"] is False
    assert answer["probes"]["peer"]["peer"] == "lower"
    assert answer["recommended_action"] == "challenge_root"
    assert answer["extra_matvecs"] == 1
    assert answer["endpoint_error_lower_bound_Eh"] == pytest.approx(2.0)
    blind = probe_state(psi, h @ psi, np.array([True, True, False]), {}, h.__matmul__)
    assert blind["recommended_action"] == "inconclusive"
    assert blind["endpoint_error_lower_bound_Eh"] == 0 and blind["extra_matvecs"] == 0


def test_complex_probes_match_two_dimensional_ritz_and_survive_phase_shift() -> None:
    h = np.array([[2.0, 1.0, -1.0], [1.0, 3.0, 0.5], [-1.0, 0.5, 4.0]])
    psi = np.array([1, 2j, 0]) / 5**0.5
    mask = np.array([True, True, False])
    peer = np.array([3j, 0.5, 5])
    reference = probe_state(psi, h @ psi, mask, {"p": peer}, h.__matmul__)
    # On a two-determinant support the two independent internal vectors span its entirety.
    energy = np.vdot(psi, h @ psi).real
    inner = energy - np.linalg.eigvalsh(h[:2, :2])[0]
    z = np.column_stack((psi, [0, 0, 1]))
    outer = energy - np.linalg.eigvalsh(z.conj().T @ h @ z)[0]
    for label, gain in (("in", inner), ("peer", inner), ("out", outer)):
        assert reference["probes"][label]["energy_gain_Eh"] == pytest.approx(gain)
    assert reference["extra_matvecs"] == 3
    assert 0 <= reference["endpoint_error_lower_bound_Eh"] <= energy - np.linalg.eigvalsh(h)[0] + 1e-12
    h = h + 200.0 * np.eye(3)
    shifted = probe_state(7j * psi, 7j * (h @ psi), mask, {"p": -3j * peer}, h.__matmul__)
    for label in ("in", "out", "peer"):
        assert shifted["probes"][label]["energy_gain_Eh"] == pytest.approx(reference["probes"][label]["energy_gain_Eh"])


def test_candidate_outside_support_reveals_missing_coupling() -> None:
    h = np.array([[0.0, -1.0], [-1.0, 0.0]])
    psi = np.array([1.0, 0.0])
    answer = probe_state(psi, h @ psi, np.array([True, False]), {}, h.__matmul__)
    assert answer["recommended_action"] == "expand"
    assert answer["endpoint_error_lower_bound_Eh"] == pytest.approx(1.0)
    assert answer["extra_matvecs"] == 1
    with pytest.raises(ValueError, match="support"):
        probe_state(psi, h @ psi, np.array([False, True]), {}, h.__matmul__)
    with pytest.raises(ValueError, match="finite"):
        probe_state(psi, h @ psi, np.array([True, True]), {"bad": psi * np.nan}, h.__matmul__)


def test_control_peers_are_billed_separately_and_never_trigger_actions() -> None:
    h = np.diag([-1.0, 1.0, 5.0])
    psi = np.array([0.0, 1.0, 0.0])
    mask = np.array([True, True, True])
    controls = {"same": psi, "lower": np.array([1.0, 0.0, 0.0])}
    result = probe_state(psi, h @ psi, mask, {}, h.__matmul__, control_peers=controls)
    assert result["control_probes"]["lower"]["energy_gain_Eh"] == pytest.approx(2.0)
    assert not result["control_probes"]["same"]["usable"]
    assert result["control_matvecs"] == 1 and result["extra_matvecs"] == 0
    assert result["recommended_action"] == "inconclusive"
    assert result["endpoint_error_lower_bound_Eh"] == 0
