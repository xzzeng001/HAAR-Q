"""Build fixed-Ms determinant supports and measure their total spin."""

from itertools import combinations
import logging
import math
from math import comb

import numpy as np
import torch


def complete_spin_support(rows: torch.Tensor, max_rows: int, *, min_singles: int = 0) -> torch.Tensor:
    """Admit entire spatial-occupation blocks in priority order within a determinant budget.

    S² interchanges spin labels on singly occupied orbitals. A diagonal
    projector keeping every assignment at fixed Ms for a spatial pattern
    therefore commutes with S². The caller orders proposals by priority;
    each distinct block is admitted once if its exact size fits.
    """
    if rows.ndim != 2 or rows.dtype != torch.uint8 or not rows.shape[0] or not rows.shape[1]:
        raise ValueError("Spin completion requires nonempty packed determinant rows.")
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("Spin completion requires a positive determinant budget.")
    if type(min_singles) is not int or min_singles < 0:
        raise ValueError("min_singles must be a nonnegative integer (twice the target spin).")
    width = rows.shape[1]
    alpha_mask = int.from_bytes(b"\x55" * width, "little")
    seen: set[tuple[int, int]] = set()
    result = bytearray()
    remaining = max_rows
    smallest = None
    sector = None
    accepted = 0
    spin_excluded = 0
    for row in rows.detach().cpu().numpy():
        det = int.from_bytes(row.tobytes(), "little")
        alpha, beta = det & alpha_mask, (det >> 1) & alpha_mask
        counts = (alpha.bit_count(), beta.bit_count())
        if sector is None:
            sector = counts
        elif sector != counts:
            raise ValueError("Spin completion requires one fixed (Nα, Nβ) sector.")
        double, single = alpha & beta, alpha ^ beta
        key = (double, single)
        if key in seen:
            continue
        seen.add(key)
        n_alpha = (alpha & single).bit_count()
        n_single = single.bit_count()
        if n_single < min_singles:
            spin_excluded += 1
            continue
        size = comb(n_single, n_alpha)
        smallest = size if smallest is None else min(size, smallest)
        if size > remaining:
            continue
        remaining -= size
        accepted += 1
        # Enumerate the minority spin to reduce work in high-spin blocks.
        bits = []
        mask = single
        while mask:
            bit = mask & -mask
            bits.append(bit)
            mask ^= bit
        for subset in combinations(bits, min(n_alpha, n_single - n_alpha)):
            occupied = sum(subset)
            up = occupied if n_alpha <= n_single - n_alpha else single ^ occupied
            down = single ^ up
            member = (double | up) | ((double | down) << 1)
            result.extend(member.to_bytes(width, "little"))
    if smallest is None:
        raise ValueError(
            f"No proposed pattern can carry the target spin (requires at least {min_singles} single occupations)."
        )
    if not result:
        raise ValueError(
            f"No complete spin block fits the budget of {max_rows} rows; smallest proposed block: {smallest}."
        )
    logging.info(
        "Spin-complete support: %d of %d spatial patterns retained, %d spin-forbidden, %d over remaining budget, %d/%d determinants",
        accepted,
        len(seen),
        spin_excluded,
        len(seen) - accepted - spin_excluded,
        max_rows - remaining,
        max_rows,
    )
    # Each emitted determinant is unique. No sorting or arbitrary spin
    # truncation is needed before a native selected-space Hamiltonian action.
    return torch.from_numpy(np.frombuffer(result, dtype=np.uint8).reshape(-1, width)).to(rows.device)


def spin_residual(
    basis: torch.Tensor,
    amplitudes: torch.Tensor,
    norb: int,
    nelec: int,
    ms2: int,
    spin: float,
    max_updates: int = 10_000_000,
) -> tuple[float, float]:
    """Return <S²> and ||(S²-S(S+1))v|| for the zero-extended normalized state."""
    if (
        not math.isfinite(spin)
        or spin < abs(ms2) / 2
        or spin > min(nelec, 2 * norb - nelec) / 2
        or not (spin - abs(ms2) / 2).is_integer()
    ):
        raise ValueError("Target spin is incompatible with the fixed sector.")
    if (
        basis.dtype != torch.uint8
        or basis.ndim != 2
        or basis.shape[1] * 8 < 2 * norb
        or amplitudes.shape != (len(basis),)
        or not len(basis)
    ):
        raise ValueError("Invalid packed determinants or amplitude shape.")
    alpha_mask = ((1 << (2 * norb)) - 1) // 3
    state = {}
    for raw, value in zip(basis.cpu().numpy(), amplitudes.detach().cpu().tolist(), strict=True):
        det = int.from_bytes(raw.tobytes(), "little")
        if (
            det in state
            or det.bit_length() > 2 * norb
            or det.bit_count() != nelec
            or (det & alpha_mask).bit_count() * 2 - nelec != ms2
        ):
            raise ValueError("Snapshot contains a duplicate or out-of-sector determinant.")
        state[det] = complex(value)
    norm = math.fsum(abs(v) ** 2 for v in state.values())
    if not math.isfinite(norm) or abs(norm - 1) > 2e-5:
        raise ValueError("Expected a normalized finite wavefunction.")
    # S² = S- S+ + M(M+1). In the interleaved orbital ordering each
    # on-site spin flip joins adjacent spin orbitals, with positive Fock sign.
    raised: dict[int, complex] = {}
    updates = 0
    for det, value in state.items():
        bits = (det >> 1) & ~det & alpha_mask
        updates += bits.bit_count()
        if updates > max_updates:
            raise ValueError("Spin diagnostic exceeds max_updates.")
        while bits:
            bit = bits & -bits
            dest = det ^ (3 * bit)
            raised[dest] = raised.get(dest, 0j) + value
            bits ^= bit
    m = ms2 / 2
    expectation = m * (m + 1) + math.fsum(abs(v) ** 2 for v in raised.values()) / norm
    offset = m * (m + 1) - spin * (spin + 1)
    residual = {det: offset * value for det, value in state.items()}
    for det, value in raised.items():
        bits = det & ~(det >> 1) & alpha_mask
        updates += bits.bit_count()
        if updates > max_updates:
            raise ValueError("Spin diagnostic exceeds max_updates.")
        while bits:
            bit = bits & -bits
            dest = det ^ (3 * bit)
            residual[dest] = residual.get(dest, 0j) + value
            bits ^= bit
    return expectation, math.sqrt(math.fsum(abs(v) ** 2 for v in residual.values()) / norm)
