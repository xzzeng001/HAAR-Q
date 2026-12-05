"""Independently score a saved reaction cycle in the fixed-Ms PySCF determinant basis."""

import argparse
from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import lib  # type: ignore[import-untyped]
from pyscf.fci import cistring, direct_spin1, spin_op  # type: ignore[import-untyped]
from scipy.sparse.linalg import LinearOperator, eigsh, lobpcg  # type: ignore[import-untyped]
import torch

from ..models.fcidump import _load_integrals
from ..utility.spin_order import spin_order_sign


_DENSE_LIMIT = 256
_ROOT_COUNT = 6
_DEGENERACY_EH = 1e-7
_RITZ_TOLERANCE_EH = 1e-8


def _decode(
    basis: torch.Tensor, amplitudes: torch.Tensor, n: int, counts: tuple[int, int], nb: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convert interleaved little-endian occupations and phases to PySCF alpha-major addresses."""
    if basis.dtype != torch.uint8 or basis.ndim != 2 or basis.shape[1] != (2 * n + 7) // 8:
        raise ValueError("Invalid packed occupation dtype or shape.")
    if amplitudes.ndim != 1 or len(amplitudes) != len(basis) or not len(basis):
        raise ValueError("Need one amplitude per determinant on a nonempty support.")
    bits = np.unpackbits(basis.cpu().numpy(), axis=1, bitorder="little")
    alpha = bits[:, : 2 * n : 2]
    beta = bits[:, 1 : 2 * n : 2]
    if bits[:, 2 * n :].any() or (alpha.sum(axis=1) != counts[0]).any() or (beta.sum(axis=1) != counts[1]).any():
        raise ValueError("Packed determinant outside the snapshot sector.")
    powers = np.left_shift(np.uint64(1), np.arange(n, dtype=np.uint64))
    a = cistring.strs2addr(n, counts[0], alpha @ powers)
    b = cistring.strs2addr(n, counts[1], beta @ powers)
    addr = a.astype(np.int64) * nb + b
    if len(np.unique(addr)) != len(addr):
        raise ValueError("Duplicate determinant on the selected support.")
    coeff = amplitudes.detach().to(device="cpu", dtype=torch.complex128).numpy() * spin_order_sign(alpha, beta)
    norm = np.linalg.norm(coeff)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Snapshot amplitudes must have a finite positive norm.")
    return addr, coeff / norm


def _lowest(apply: Callable[[np.ndarray], np.ndarray], dim: int, nroots: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric matrix-free Krylov solve with a deterministic, symmetry-unrestricted initial guess."""
    if dim <= max(5 * nroots, 2):
        eye = np.eye(dim)
        matrix = np.column_stack([apply(col) for col in eye])
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        return eigenvalues, eigenvectors
    operator = LinearOperator((dim, dim), matvec=lambda col: apply(col.ravel()), dtype=np.float64)
    rng = np.random.default_rng(7831)
    if nroots > 1:
        # A single Krylov seed spans just one direction in an exactly degenerate eigenspace.
        # Start a full-rank block so an isolated low-energy multiplet can be resolved.
        vectors = rng.standard_normal((dim, nroots))
        for _ in range(2):
            values, vectors = lobpcg(operator, vectors, largest=False, tol=1e-10, maxiter=500)
            if all(
                np.linalg.norm(apply(vector) - value * vector) <= _RITZ_TOLERANCE_EH
                for value, vector in zip(values, vectors.T, strict=True)
            ):
                break
            # Restart the block recurrence from the returned Ritz vectors when
            # a clustered root stalls. Keep the same residual acceptance threshold.
        else:
            raise ValueError("FCI eigensolver residual exceeds 1e-8 Eh after block continuation.")
    else:
        values, vectors = eigsh(operator, k=nroots, which="SA", tol=1e-12, v0=rng.standard_normal(dim))
    order = np.argsort(values)
    return values[order], vectors[:, order]


def score_endpoint(
    data: dict[str, Any], path: Path, sector: tuple[int, int, int], max_dimension: int, max_memory_mib: int
) -> dict[str, Any]:
    """Re-evaluate the zero-padded neural state and the same-support Ritz minimum."""
    actual, _ = _load_integrals(path, headonly=True)
    if actual != sector:
        raise ValueError(f"FCIDUMP sector {actual} differs from snapshot sector {sector}.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != data["sha256"]:
        raise ValueError(f"FCIDUMP SHA-256 mismatch: {path}")
    n, electrons, ms2 = actual
    counts = ((electrons + ms2) // 2, (electrons - ms2) // 2)
    na, nb = (math.comb(n, k) for k in counts)
    dim = na * nb
    # FCIcontract_2e_spin1 uses 160-string blocks with thread-private orbital-pair and
    # alpha-string buffers. S² temporarily creates each reachable adjacent-Ms sector.
    adjacent = [
        math.comb(n, counts[0] + shift) * math.comb(n, counts[1] - shift)
        for shift in (-1, 1)
        if 0 <= counts[0] + shift <= n and 0 <= counts[1] - shift <= n
    ]
    thread_work = lib.num_threads() * (160 * (na + n * (n + 1)) + 4)
    estimate = 8 * (128 * dim + 6 * n**4 + 6 * (na + nb) * n * n + thread_work + max(adjacent, default=0))
    estimate = max(estimate, 40 * n * len(data["basis"]))
    if dim <= _DENSE_LIMIT:
        estimate += 8 * 6 * dim**2
    if n >= 64 or dim > max_dimension or estimate > max_memory_mib * 1024**2:
        raise ValueError(
            f"Offline FCI exceeds limits: {n} orbitals, {dim} determinants, estimated {estimate / 2**20:.1f} MiB."
        )
    if len(data["basis"]) > dim:
        raise ValueError("Support exceeds the fixed-sector dimension.")
    addr, coeff = _decode(data["basis"], data["amplitudes"], n, counts, nb)
    _, integrals = _load_integrals(path)
    assert integrals is not None
    scalar, h1, eri = integrals
    links = tuple(cistring.gen_linkstr_index_trilidx(range(n), k) for k in counts)
    reduced = direct_spin1.absorb_h1e(h1, eri, n, counts, 0.5)

    def apply(vector: np.ndarray) -> np.ndarray:
        return np.asarray(direct_spin1.contract_2e(reduced, np.ascontiguousarray(vector), n, counts, links)).reshape(-1)

    psi = np.zeros(dim, dtype=np.complex128)
    psi[addr] = coeff
    hpsi = apply(psi.real) + 1j * apply(psi.imag)
    e = float(np.vdot(psi, hpsi).real)
    total = e + scalar
    discrepancy = total - data["energy_Eh"]
    # Scale by both energy terms: electronic and nuclear contributions may nearly cancel.
    tolerance = max(1e-8, 64 * torch.finfo(data["amplitudes"].dtype).eps * max(1.0, abs(e), abs(scalar)))
    if not math.isfinite(discrepancy) or abs(discrepancy) > tolerance:
        raise ValueError(
            f"Independent energy disagrees with snapshot by {discrepancy:.6g} Eh (tolerance {tolerance:.6g})."
        )
    if dim <= _DENSE_LIMIT:
        _, matrix = direct_spin1.pspace(h1, eri, n, counts, np=dim)
        levels, roots = np.linalg.eigh(matrix)
        ritz = levels[0] if len(addr) == dim else np.linalg.eigvalsh(matrix[np.ix_(addr, addr)])[0]
    else:
        levels, roots = _lowest(apply, dim, _ROOT_COUNT)
        if len(addr) == dim:
            ritz = levels[0]
        else:

            def project(vector: np.ndarray) -> np.ndarray:
                full = np.zeros(dim)
                full[addr] = vector
                return apply(full)[addr]

            selected_levels, selected_roots = _lowest(project, len(addr), 1)
            ritz = selected_levels[0]
            if not np.linalg.norm(project(selected_roots[:, 0]) - ritz * selected_roots[:, 0]) <= _RITZ_TOLERANCE_EH:
                raise ValueError("Selected-space eigensolver residual exceeds 1e-8 Eh.")
    ground = levels <= levels[0] + _DEGENERACY_EH
    if ground.all() and len(levels) < dim:
        raise ValueError("Computed root window does not resolve the ground-manifold boundary.")
    for energy, vector in zip(levels[:_ROOT_COUNT], roots[:, :_ROOT_COUNT].T, strict=True):
        if not np.linalg.norm(apply(vector) - energy * vector) <= _RITZ_TOLERANCE_EH:
            raise ValueError("FCI eigensolver residual exceeds 1e-8 Eh.")
    weights = np.abs(roots.T @ psi) ** 2
    # PySCF's S² operator is real. Contract the real and imaginary parts separately.
    ss = 0.0
    for part in (psi.real, psi.imag):
        if np.any(part):
            v = np.ascontiguousarray(part.reshape(na, nb))
            ss += float(np.vdot(v, spin_op.contract_ss(v, n, counts)))
    residual = hpsi - e * psi
    return {
        "fcidump": str(path),
        "sha256": digest,
        "dimension": dim,
        "support_size": len(addr),
        "estimated_workspace_MiB": estimate / 2**20,
        "network_Eh": total,
        "snapshot_energy_discrepancy_Eh": discrepancy,
        "snapshot_energy_tolerance_Eh": tolerance,
        "ritz_Eh": float(ritz + scalar),
        "fci_Eh": float(levels[0] + scalar),
        "fit_error_Eh": float(e - ritz),
        "selection_error_Eh": float(ritz - levels[0]),
        "total_error_Eh": float(e - levels[0]),
        "projected_residual_Eh": float(np.linalg.norm(residual[addr])),
        "full_residual_Eh": float(np.linalg.norm(residual)),
        "spin_square": ss,
        "ground_manifold_size": int(ground.sum()),
        "ground_manifold_weight": float(weights[ground].sum()),
        "low_roots_Eh": (levels[:_ROOT_COUNT] + scalar).tolist(),
        "low_root_weights": weights[:_ROOT_COUNT].tolist(),
    }


def score_snapshot(
    path: Path,
    overrides: dict[str, Path] | None = None,
    integral_root: Path | None = None,
    max_dimension: int = 1_000_000,
    max_memory_mib: int = 1024,
) -> dict[str, Any]:
    if max_dimension < 1 or max_memory_mib < 1:
        raise ValueError("FCI dimension and memory limits must be positive.")
    snapshot = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if snapshot["format"] != "haar-q-reaction-snapshot-v1":
        raise ValueError("Unsupported HAAR-Q reaction snapshot format.")
    overrides = overrides or {}
    if overrides.keys() - snapshot["endpoints"].keys():
        raise ValueError("An integral override refers to an unknown endpoint.")
    sector = snapshot["sector"]
    endpoints = {}
    for name, data in snapshot["endpoints"].items():
        # Both Windows and POSIX integral paths can be relocated on a different host.
        original = str(data["fcidump"])
        reroot = integral_root / Path(original.replace("\\", "/")).name if integral_root else Path(original)
        endpoints[name] = score_endpoint(
            data,
            overrides.get(name, reroot),
            (sector["norb"], sector["nelec"], sector["ms2"]),
            max_dimension,
            max_memory_mib,
        )
    contrasts = {}
    for label, weights in snapshot["contrasts"].items():
        contrasts[label] = {
            field: math.fsum(w * endpoints[g][field] for g, w in weights.items())
            for field in ("network_Eh", "ritz_Eh", "fci_Eh", "fit_error_Eh", "selection_error_Eh", "total_error_Eh")
        }
    return {
        "format": "haar-q-reaction-diagnostics-v1",
        "snapshot_version": snapshot["version"],
        "cycle": snapshot["cycle"],
        "seed": snapshot["seed"],
        "sector": sector,
        "ground_manifold_tolerance_Eh": _DEGENERACY_EH,
        "endpoints": endpoints,
        "contrasts": contrasts,
        "contrast_weights": snapshot["contrasts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON to a new file (default: stdout).")
    parser.add_argument("--fcidump", action="append", default=[], metavar="LABEL=PATH", help="Relocate one endpoint.")
    parser.add_argument("--integral-root", type=Path, help="Resolve every endpoint filename under this directory.")
    parser.add_argument("--max-dimension", type=int, default=1_000_000)
    parser.add_argument("--max-memory-mib", type=int, default=1024)
    args = parser.parse_args()
    overrides = {}
    for specification in args.fcidump:
        name, sep, value = specification.partition("=")
        if not sep or not name or not value or name in overrides:
            parser.error("--fcidump expects a unique LABEL=PATH")
        overrides[name] = Path(value)
    result = score_snapshot(args.snapshot, overrides, args.integral_root, args.max_dimension, args.max_memory_mib)
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
