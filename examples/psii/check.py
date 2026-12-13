"""Recompute energy, spin and active-space diagnostics from a PSII checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from haar_q.algorithms.spin_support import spin_residual
from haar_q.models._selected_spin import build_selected
from haar_q.models.fcidump import _load_integrals


def diagonal(integrals, alpha, beta):
    """Compute a determinant expectation directly from the spatial J and K integrals."""
    core, h, eri = integrals

    def pair(i, j):
        hi, lo = max(i, j), min(i, j)
        return hi * (hi + 1) // 2 + lo

    def v(i, j, k, last):
        return eri[pair(pair(i, j), pair(k, last))]

    occupied = alpha + beta
    direct = sum(v(i, i, j, j) for i in occupied for j in occupied)
    exchange = sum(v(i, j, j, i) for spin in (alpha, beta) for i in spin for j in spin)
    return float(core + sum(h[i, i] for i in occupied) + 0.5 * (direct - exchange))


def strongest_transfer(integrals, reference):
    """Rank added donor-to-Mn configurations by absolute coupling to the unprojected trial."""
    from haar_q.utility.bitspack import pack_int

    trials = [reference]
    for i in range(35, 69):
        for j in range(15, 29):
            x = list(reference)
            x[i], x[j] = x[j], "2"
            trials.append("".join(x))
    bits = torch.tensor([[int(c in spin) for c in row for spin in ("2a", "2b")] for row in trials], dtype=torch.uint8)
    matrix = build_selected(pack_int(bits, 1), integrals)
    k = 1 + int(np.abs(matrix[1:, 0].toarray()).argmax())
    return trials[k], float(matrix[k, 0])


def analyze(file, checkpoint):
    (n, nel, ms), ints = _load_integrals(file)
    if (n, nel, ms) not in [(35, 44, 0), (73, 112, 0)]:
        raise ValueError("Expected one of the PSII model sectors.")
    doubles = list(range(15)) + (list(range(35, 69)) if n == 73 else [])
    ref = diagonal(ints, doubles + list(range(15, 29)), doubles)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if "vmc" in state:
        diag = state["vmc"]["spin_diagnostic"]
        rows, psi = diag["basis"], diag["amplitudes"]
        method = "vmc"
    else:
        # The sampling pool stores magnitudes only. Read the signed Ritz vector.
        roots = state["haar"]["excited"]
        reported, rows, psi = roots[max(roots)][0]
        method = "haar"
    psi = psi.to(torch.complex128)
    psi = psi / torch.linalg.vector_norm(psi)
    s2, residual = spin_residual(rows, psi, n, nel, ms, 0.0)
    matrix = build_selected(rows, ints)
    v = psi.numpy()
    hv = matrix @ v
    energy = float(np.vdot(v, hv).real)
    if method == "haar":
        np.testing.assert_allclose(energy, float(reported), atol=1e-7, rtol=0)
    raw = build_selected(rows, ints, screen=False)
    unscreened = float(np.vdot(v, raw @ v).real)
    occupation = np.unpackbits(rows.numpy(), axis=1, bitorder="little")[:, : 2 * n].reshape(len(rows), n, 2)
    dominant = np.argmax(abs(v))
    alpha, beta = [list(map(int, np.flatnonzero(occupation[dominant, :, spin]))) for spin in (0, 1)]
    np.testing.assert_allclose(raw[dominant, dominant], diagonal(ints, alpha, beta), atol=1e-8, rtol=0)
    spatial = occupation.sum(axis=2)
    outside = (spatial[:, 35:69] != 2).any(axis=1) | (spatial[:, 69:] != 0).any(axis=1)
    return dict(
        method=method,
        norb=n,
        nelec=nel,
        rows=len(rows),
        patterns=len(np.unique(spatial, axis=0)),
        extended_rows=int(outside.sum()),
        extended_weight=float(np.vdot(v[outside], v[outside]).real),
        scalar_Eh=ints[0],
        ferromagnetic_Eh=ref,
        energy_Eh=energy,
        unscreened_Eh=unscreened,
        screening_shift_Eh=energy - unscreened,
        selected_residual_Eh=float(np.linalg.norm(hv - energy * v)),
        s2=s2,
        spin_residual=residual,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbitals", choices=(35, 73), type=int)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--rank-transfer", action="store_true", help="Verify the extended input's extra seed.")
    args = parser.parse_args()
    path = Path(__file__).with_name(f"S1-{args.orbitals}.FCIDUMP.gz")
    if args.rank_transfer:
        if args.orbitals != 73 or args.checkpoint is not None:
            parser.error("Use 73 --rank-transfer without a checkpoint.")
        cfg = yaml.safe_load(path.with_name("extended.yaml").read_text(encoding="utf-8"))
        settings = cfg["options"]["ansatz"]["spin_backflow"]
        trial, value = strongest_transfer(_load_integrals(path)[1], settings["reference_occupation"])
        if trial != settings["proposal_occupation"]:
            raise ValueError(f"Check the ordering of the orbitals. Expected proposal {trial}.")
        print(json.dumps({"proposal_occupation": trial, "coupling_Eh": value}, indent=2))
    elif args.checkpoint is None:
        parser.error("Specify the data.pth checkpoint or use 73 --rank-transfer.")
    else:
        print(json.dumps(analyze(path, args.checkpoint), indent=2, allow_nan=False))
