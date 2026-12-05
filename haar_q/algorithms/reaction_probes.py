"""Test three variational descent directions for a fixed-support neural state."""

from collections.abc import Callable
import math
from typing import Any

import numpy as np


_ROUND_OFF = 128 * float(np.finfo(np.float64).eps)


def probe_state(
    psi: np.ndarray,
    hpsi: np.ndarray,
    support_mask: np.ndarray,
    peers: dict[str, np.ndarray],
    apply: Callable[[np.ndarray], np.ndarray],
    *,
    control_peers: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Measure accessible lowering without using a reference energy or full eigensolve.

    Supply a state and its exact Hamiltonian action in the same determinant
    coordinates as the Boolean support and transported peers. The callback must
    apply the same Hermitian Hamiltonian to a complex vector. Each usable direction
    costs one call beyond the supplied action. A lower energy in a two-dimensional
    trial space proves that at least this much endpoint energy can be recovered.
    A missing descent direction leaves the ground-state identity unresolved.
    Optional control vectors use the same peer test and have a separate work
    count. They do not participate in the recommendation or its lower bound.
    """
    v = np.asarray(psi, dtype=np.complex128)
    hv = np.asarray(hpsi, dtype=np.complex128)
    mask = np.asarray(support_mask)
    if v.ndim != 1 or hv.shape != v.shape or mask.shape != v.shape or mask.dtype != np.bool_:
        raise ValueError("Expected state, Hamiltonian action and Boolean support vectors of identical length.")
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm <= 0 or not np.isfinite(hv).all():
        raise ValueError("Supply a finite nonzero state and a finite Hamiltonian action.")
    if np.any(v[~mask] != 0):
        raise ValueError("The state has nonzero coefficients outside its support.")
    v, hv = v / norm, hv / norm
    expectation = complex(np.vdot(v, hv))
    hv_norm = float(np.linalg.norm(hv))
    if abs(expectation.imag) > _ROUND_OFF * max(1.0, abs(expectation), hv_norm):
        raise ValueError("The input energy must be real for a Hermitian Hamiltonian.")
    energy = float(expectation.real)
    residual = hv - energy * v

    def measure(direction: np.ndarray, tolerance: float) -> dict[str, Any]:
        # Reorthogonalize to suppress the phase/normalization component of nearly parallel peers.
        q = direction - v * np.vdot(v, direction)
        q -= v * np.vdot(v, q)
        length = float(np.linalg.norm(q))
        row = {"direction_norm": length, "usable": False, "energy_gain_Eh": 0.0, "extra_matvecs": 0}
        if length <= tolerance:
            return row
        q /= length
        hq = np.asarray(apply(q), dtype=np.complex128)
        if hq.shape != q.shape or not np.isfinite(hq).all():
            raise ValueError("A probe Hamiltonian action must be finite and match the state dimension.")
        q_energy = np.vdot(q, hq)
        coupling = np.vdot(q, residual)
        scale = max(1.0, float(np.linalg.norm(hq)), hv_norm)
        if max(abs(q_energy.imag), abs(np.vdot(hq, v) - coupling)) > 1e-10 * scale:
            raise ValueError("Probe matrix elements disagree with a common Hermitian Hamiltonian.")
        # Subtract the trial energy first and evaluate the smaller eigenvalue stably.
        half = 0.5 * (float(q_energy.real) - energy)
        off = float(abs(coupling))
        radius = math.hypot(half, off)
        gain = off * (off / (radius + half)) if half > 0 else radius - half
        return {"direction_norm": length, "usable": True, "energy_gain_Eh": gain, "extra_matvecs": 1}

    tolerance = _ROUND_OFF * max(1.0, float(np.linalg.norm(residual)))
    inside = measure(np.where(mask, residual, 0), tolerance)
    outside = measure(np.where(mask, 0, residual), tolerance)

    def measure_peers(states: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
        measured = {}
        for name in sorted(states):
            other = np.asarray(states[name], dtype=np.complex128)
            other_norm = float(np.linalg.norm(other))
            if other.shape != v.shape or not math.isfinite(other_norm) or other_norm <= 0:
                raise ValueError("Each peer must be a finite, nonzero vector in the same determinant coordinates.")
            measured[name] = {**measure(np.where(mask, other / other_norm, 0), _ROUND_OFF), "peer": name}
        return measured

    peer_probes = measure_peers(peers)
    controls = measure_peers(control_peers or {})
    empty_peer: dict[str, Any] = {
        "direction_norm": 0.0,
        "usable": False,
        "energy_gain_Eh": 0.0,
        "extra_matvecs": 0,
        "peer": None,
    }
    best_peer = max(peer_probes.values(), key=lambda row: (row["energy_gain_Eh"], row["usable"]), default=empty_peer)
    probes = {"in": inside, "out": outside, "peer": best_peer}
    best = max(probes, key=lambda label: probes[label]["energy_gain_Eh"])
    gain = probes[best]["energy_gain_Eh"]
    actions = {"in": "refit", "out": "expand", "peer": "challenge_root"}
    return {
        "energy_Eh": energy,
        "probes": probes,
        "peer_probes": peer_probes,
        "control_probes": controls,
        "control_matvecs": sum(row["extra_matvecs"] for row in controls.values()),
        "recommended_action": actions[best] if gain > tolerance else "inconclusive",
        "endpoint_error_lower_bound_Eh": gain,
        "extra_matvecs": inside["extra_matvecs"]
        + outside["extra_matvecs"]
        + sum(r["extra_matvecs"] for r in peer_probes.values()),
    }
