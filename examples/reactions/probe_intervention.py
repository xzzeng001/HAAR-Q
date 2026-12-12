"""Fork matched HCN/HNC neural checkpoints into three fixed-budget training actions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any
from collections.abc import Callable
from itertools import product

import numpy as np
from pyscf import lib  # type: ignore[import-untyped]
from pyscf.fci import cistring, direct_spin1  # type: ignore[import-untyped]
import torch

from haar_q.algorithms.reaction_diagnostics import _decode
from haar_q.algorithms.reaction_probes import probe_state
from haar_q.models.fcidump import _load_integrals
from haar_q.networks.mlp import WaveFunctionElectronUpDown
from haar_q.utility.spin_order import spin_order_sign


HERE = Path(__file__).resolve().parent
SEEDS = range(2460, 2464)
NAMES = ("HCN", "HNC")
ACTIONS = ("refit", "expand", "challenge_root")
CAP = 32


def prepare(root: Path) -> None:
    """Use arm C of the public solver to prepare four frozen parent checkpoints."""
    root.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        destination = root / str(seed)
        cmd = [
            sys.executable,
            "-m",
            "haar_q",
            "-i",
            str(HERE / "hcn-hnc-valence.yaml"),
            f"hydra.run.dir={json.dumps(destination.as_posix())}",
            f"common.random_seed={seed}",
            "common.max_relative_step=1",
            "sampling_control.seed_count=32",
            "sampling_control.target_basis_size=64",
            "options.method.reaction.support_cap=32",
            "options.method.reaction.transfer=false",
            "training.optimizer_steps=80",
            "options.method.reaction.warmup_steps=30",
            "options.method.reaction.save_networks=true",
        ]
        with (root / f"{seed}.log").open("x", encoding="utf-8") as out:
            subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT)
        print(f"Prepared {seed}", flush=True)


def fci_action(path: Path) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
    sector, integrals = _load_integrals(path)
    assert sector == (9, 10, 0) and integrals is not None
    scalar, h1, eri = integrals
    reduced = direct_spin1.absorb_h1e(h1, eri, 9, (5, 5), 0.5)
    links = [cistring.gen_linkstr_index_trilidx(range(9), 5)] * 2

    def apply(vector: np.ndarray) -> np.ndarray:
        def real_action(part: np.ndarray) -> np.ndarray:
            return np.asarray(direct_spin1.contract_2e(reduced, np.ascontiguousarray(part), 9, (5, 5), links)).ravel()

        out = real_action(vector.real)
        return out + 1j * real_action(vector.imag) if np.any(vector.imag) else out

    return scalar, apply


def occupations() -> tuple[torch.Tensor, np.ndarray]:
    """Map PySCF FCI addresses to the packed occupation labels used by HAAR-Q."""
    strings = cistring.make_strings(range(9), 5)
    bits = (strings[:, None] >> np.arange(9)) & 1
    alpha, beta = np.repeat(bits, len(bits), axis=0), np.tile(bits, (len(bits), 1))
    interleaved = np.stack((alpha, beta), axis=2).reshape(len(alpha), 18)
    return torch.from_numpy(np.packbits(interleaved.astype(np.uint8), axis=1, bitorder="little")), spin_order_sign(
        alpha, beta
    )


def projected(
    addresses: np.ndarray,
    signs: np.ndarray,
    apply: Callable[[np.ndarray], np.ndarray],
) -> torch.Tensor:
    columns = []
    source = np.zeros(len(signs))
    for row in addresses:
        source[row] = signs[row]
        columns.append(signs[addresses] * apply(source)[addresses])
        source[row] = 0
    matrix = np.column_stack(columns)
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10):
        raise ValueError("Projected Hamiltonian is not symmetric.")
    return torch.tensor(matrix, dtype=torch.complex128)


def train(
    weights: dict[str, torch.Tensor], labels: torch.Tensor, h: torch.Tensor, scalar: float
) -> tuple[float, float]:
    model = WaveFunctionElectronUpDown(
        double_sites=18, physical_dim=2, is_complex=True, spin_up=5, spin_down=5, hidden_size=(24,), ordering=1
    ).double()
    model.load_state_dict(weights)
    # The parent saves network parameters only. All three arms discard Adam history.
    opt = torch.optim.Adam(model.parameters(), lr=0.008)

    def energy() -> torch.Tensor:
        state = model(labels)
        return torch.vdot(state, h @ state).real / torch.vdot(state, state).real

    initial = 0.0
    for step in range(40):
        opt.zero_grad()
        loss = energy()
        if step == 0:
            initial = float(loss.detach()) + scalar
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    with torch.no_grad():
        return initial, float(energy()) + scalar


def run(root: Path) -> dict[str, Any]:
    lib.num_threads(1)
    torch.set_num_threads(1)
    labels, signs = occupations()
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        folder = root / str(seed)
        manifest = json.loads((folder / "REACTION.json").read_text())
        snap = torch.load(folder / manifest["snapshots"][-1], weights_only=True, map_location="cpu")
        expected = {
            "seed_count": 32,
            "target_basis_size": 64,
            "optimizer_steps": 80,
            "warmup_steps": 30,
            "cycles": 1,
            "support_mode": "union",
            "support_cap": 32,
            "transfer": False,
        }
        if seed != snap["seed"] or any(snap["settings"][key] != val for key, val in expected.items()):
            raise ValueError("Parent does not match the frozen protocol.")
        states, networks, supports = {}, {}, {}
        for name in NAMES:
            e = snap["endpoints"][name]
            addr, coeff = _decode(e["basis"], e["amplitudes"], 9, (5, 5), 126)
            assert torch.equal(labels[addr], e["basis"]) and len(addr) == CAP
            supports[name] = np.sort(addr)
            states[name] = np.zeros(len(labels), dtype=np.complex128)
            states[name][addr] = coeff
            archive = torch.load(folder / manifest["network_checkpoints"][name], weights_only=True, map_location="cpu")
            networks[name] = archive["network"]
        if not np.array_equal(supports["HCN"], supports["HNC"]):
            raise ValueError("Arm C needs a common initial support.")
        endpoints = {}
        for name, peer in (NAMES, NAMES[::-1]):
            t0 = perf_counter()
            psi = states[name]
            own = supports[name]
            mask = np.zeros(len(psi), dtype=bool)
            mask[own] = True
            path = HERE / (name + "-valence.FCIDUMP")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != snap["endpoints"][name]["sha256"]:
                    raise ValueError("Parent FCIDUMP fingerprint mismatch.")
            scalar, apply = fci_action(path)
            hv = apply(psi)
            result = probe_state(psi, hv, mask, {peer: states[peer]}, apply)
            parent = snap["endpoints"][name]["energy_Eh"]
            if abs(result["energy_Eh"] + scalar - parent) > 1e-8:
                raise ValueError("Failed to reconstruct the parent energy.")
            t1 = perf_counter()
            # Sort ties by ascending determinant address and preserve exactly 32 labels.
            keep = own[np.argsort(-abs(psi[own]), kind="stable")[: CAP - 4]]
            external = np.flatnonzero(~mask)
            additions = external[np.argsort(-abs(hv[external]), kind="stable")[:4]]
            changed = np.sort(np.concatenate((keep, additions)))
            t2 = perf_counter()
            retained_matrix = projected(own, signs, apply)
            t3 = perf_counter()
            changed_matrix = projected(changed, signs, apply)
            t4 = perf_counter()
            outcomes = {}
            for action in ACTIONS:
                swapped = action == "expand"
                started = perf_counter()
                first, last = train(
                    networks[peer if action == "challenge_root" else name],
                    labels[changed if swapped else own],
                    changed_matrix if swapped else retained_matrix,
                    scalar,
                )
                if action == "refit" and abs(first - parent) > 1e-8:
                    raise ValueError("Checkpoint network does not reproduce its variational energy.")
                outcomes[action] = {"initial_Eh": first, "final_Eh": last, "train_seconds": perf_counter() - started}
            endpoints[name] = {
                "parent_Eh": parent,
                "action": result["recommended_action"],
                "probes": result["probes"],
                "actions": outcomes,
                "full_hv_calls": 1,
                "probe_matvecs": result["extra_matvecs"],
                "projected_setup_matvecs_per_support": CAP,
                "probes_and_input_seconds": t1 - t0,
                "selection_seconds": t2 - t1,
                "retained_matrix_seconds": t3 - t2,
                "changed_matrix_seconds": t4 - t3,
                "added_addresses": additions.tolist(),
                "removed_addresses": np.setdiff1d(own, keep).tolist(),
            }
        records.append({"seed": seed, "parent_software_version": manifest["version"], "endpoints": endpoints})
        print(f"Evaluated {seed}", flush=True)
    # Exact scores are read only after all branches, actions and diagnostic recommendations are fixed.
    plan = json.loads((HERE / "results" / "hcn128-plan.json").read_text())
    for name in NAMES:
        data = (HERE / (name + "-valence.FCIDUMP")).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != plan["reference_fcidump_sha256_lf"][name]:
            raise ValueError("The bundled reference belongs to different electronic integrals.")
    energies = plan["reference_endpoint_energies_Eh"]
    exact = energies["HNC"] - energies["HCN"]
    for record in records:
        end = record["endpoints"]
        differences = {}
        for left, right in product(ACTIONS, repeat=2):
            differences[(left, right)] = (
                end["HNC"]["actions"][right]["final_Eh"] - end["HCN"]["actions"][left]["final_Eh"]
            )
        left, right = (end[g]["action"] if end[g]["action"] in ACTIONS else "refit" for g in NAMES)
        fixed = {action: differences[(action, action)] for action in ACTIONS}
        record["contrasts_Eh"] = {
            **fixed,
            "recommended": differences[(left, right)],
            "parent": end["HNC"]["parent_Eh"] - end["HCN"]["parent_Eh"],
            "hindsight_best": min(differences.values(), key=lambda value: abs(value - exact)),
        }
    return {"format": "haar-q-probe-intervention-v1", "FCI_contrast_Eh": exact, "runs": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Write results to a new JSON file.")
    args = parser.parse_args()
    if args.prepare_only and args.evaluate_only:
        parser.error("Select only one stage.")
    if not args.prepare_only and (args.output is None or args.output.exists()):
        parser.error("Supply a fresh --output path for the scored report.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    if not args.evaluate_only:
        prepare(args.root.resolve())
    if not args.prepare_only:
        report = run(args.root.resolve())
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
