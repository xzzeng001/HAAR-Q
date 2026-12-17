"""Replay variational probes on saved molecular states and then score against independent references."""

import argparse
import csv
from functools import cache, lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from paired_study import ARMS, FCIDUMP_HASHES as STUDY_HASHES, FCI_EH as STUDY_ENERGIES
from pyscf.fci import cistring, direct_spin1  # type: ignore[import-untyped]

from haar_q.algorithms.reaction_diagnostics import _decode, _lowest, score_snapshot
from haar_q.algorithms.reaction_probes import probe_state
from haar_q.algorithms.spin_support import spin_residual
from haar_q.models.fcidump import _load_integrals
from haar_q.utility.reaction_data import integral_path, load_snapshot, snapshot_sector


FCI_EH = {
    **STUDY_ENERGIES,
    "cbd": {"R": -151.84777963113845, "Q": -151.84223119352203},
    "h3-saddle": {"R": -1.603865688945, "TS": -1.571107300491, "P": -1.603865688945},
}
FCIDUMP_HASHES = {
    **STUDY_HASHES,
    "h3-saddle": {
        "R": STUDY_HASHES["h3-exchange"]["R"],
        "P": STUDY_HASHES["h3-exchange"]["P"],
        "TS": "29c166539c18a18c28ae163e38740e220e5bfb5904df0a9560c049deade7aa7e",
    },
    "cbd": {
        "R": "82d217c358cb979038ed4f8fa2d1282b4a6bf5b79097b799b6689ff2fe8c90c4",
        "Q": "ca086274425161cbb21730248485e85f40fa72447bc5885795ec08f9637362ca",
    },
}


class Endpoint:
    """Matrix-free contractions in a common alpha-major determinant convention."""

    def __init__(self, path: Path, case: str, label: str) -> None:
        raw = path.read_bytes()
        self.sha = sha256(raw).hexdigest()
        if sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != FCIDUMP_HASHES[case][label]:
            raise ValueError(f"The bundled reference belongs to different integrals: {path}")
        (self.n, ne, ms), integrals = _load_integrals(path)
        assert integrals is not None
        self.scalar, h1, eri = integrals
        self.sector = self.n, ne, ms
        self.counts = (ne + ms) // 2, (ne - ms) // 2
        na, self.nb = (math.comb(self.n, k) for k in self.counts)
        self.dim = na * self.nb
        self.links = tuple(cistring.gen_linkstr_index_trilidx(range(self.n), k) for k in self.counts)
        self.h2 = direct_spin1.absorb_h1e(h1, eri, self.n, self.counts, 0.5)

    def real_action(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(
            direct_spin1.contract_2e(self.h2, np.ascontiguousarray(v), self.n, self.counts, self.links)
        ).ravel()

    def apply(self, v: np.ndarray) -> np.ndarray:
        hv = self.real_action(v.real)
        return hv + 1j * self.real_action(v.imag) if np.any(v.imag) else hv

    def ritz(self, mask: np.ndarray) -> float:
        def project(v: np.ndarray) -> np.ndarray:
            full = np.zeros(self.dim)
            full[mask] = v
            return self.real_action(full)[mask]

        levels, roots = _lowest(project, int(mask.sum()), 1)
        value = float(levels[0])
        if np.linalg.norm(project(roots[:, 0]) - value * roots[:, 0]) > 1e-8:
            raise ValueError("Selected-space reference did not converge.")
        return value + self.scalar


@cache
def endpoint(path: Path, case: str, name: str) -> Endpoint:
    return Endpoint(path, case, name)


@lru_cache(maxsize=4)
def read_run(
    case: str, summary: Path, integral_root: Path
) -> tuple[dict[str, Any], dict[str, Endpoint], dict[str, np.ndarray], dict[str, np.ndarray]]:
    manifest = json.loads(summary.read_text(encoding="utf-8"))
    state = load_snapshot(summary.parent / manifest["snapshots"][-1])
    if set(state["endpoints"]) != set(FCI_EH[case]):
        raise ValueError(f"Unexpected snapshot or endpoint labels: {summary}")
    if (
        state["seed"] != manifest["seed"]
        or state["sector"] != manifest["sector"]
        or state["cycle"] != manifest["cycles"][-1]["cycle"]
    ):
        raise ValueError("Snapshot and manifest refer to different runs or cycles.")
    models, masks, vectors = {}, {}, {}
    for name, saved in state["endpoints"].items():
        path = integral_path(saved["fcidump"], integral_root)
        model = endpoint(path, case, name)
        if model.sha != saved["sha256"] or model.sector != snapshot_sector(state):
            raise ValueError(f"Snapshot and integral fingerprints or sectors differ at {name}.")
        addr, coeff = _decode(saved["basis"], saved["amplitudes"], model.n, model.counts, model.nb)
        vec = np.zeros(model.dim, dtype=coeff.dtype)
        mask = np.zeros(model.dim, dtype=bool)
        vec[addr], mask[addr] = coeff, True
        vectors[name], masks[name], models[name] = vec, mask, model
    return manifest, models, masks, vectors


def evaluate(case: str, summary: Path, integral_root: Path, replicas: list[Path]) -> list[dict[str, Any]]:
    manifest, models, masks, vectors = read_run(case, summary, integral_root)
    modes = manifest["settings"]
    arm = next(k for k, pair in ARMS.items() if pair == (modes["support_mode"], modes["transfer"]))
    additional = [read_run(case, path, integral_root) for path in replicas]
    for other, _, _, _ in additional:
        if other["settings"] != modes or other["orbital_convention"] != manifest["orbital_convention"]:
            raise ValueError("Restart controls must have matched settings and orbital conventions.")
    rows = []
    for index, name in enumerate(sorted(models)):
        model = models[name]
        v, mask = vectors[name], masks[name]
        peers = {g: vec for g, vec in vectors.items() if g != name}
        # One paired control of each type for each available physical peer.
        rng = np.random.default_rng([20261205, manifest["seed"], index])
        controls = {"phase:" + g: vec * rng.choice([-1, 1], size=len(vec)) for g, vec in sorted(peers.items())}
        controls.update({"restart:" + str(other["seed"]): vs[name] for other, _, _, vs in additional})
        probe = probe_state(v, model.apply(v), mask, peers, model.apply, control_peers=controls)
        energy = probe["energy_Eh"] + model.scalar
        if abs(energy - manifest["cycles"][-1]["energies"][name]) > 1e-8:
            raise ValueError(f"Endpoint energy differs from the saved snapshot at {name}.")
        # The candidate and action have already been chosen; reference quantities enter only below.
        ritz = model.ritz(mask)
        exact = FCI_EH[case][name]
        gains = {k: probe["probes"][k]["energy_gain_Eh"] for k in ("in", "out", "peer")}
        if max(gains["in"], gains["peer"]) > energy - ritz + 1e-8 or max(gains.values()) > energy - exact + 1e-8:
            raise ValueError("Measured lowering violates the variational reference ordering.")
        rows.append(
            {
                "case": case,
                "cap": modes["support_cap"],
                "seed": manifest["seed"],
                "arm": arm,
                "cycle": manifest["cycles"][-1]["cycle"],
                "endpoint": name,
                "n_support": int(mask.sum()),
                "energy_Eh": energy,
                "in_gain_Eh": gains["in"],
                "out_gain_Eh": gains["out"],
                "peer_gain_Eh": gains["peer"],
                "peer": probe["probes"]["peer"].get("peer"),
                "action": probe["recommended_action"],
                "probe_matvecs": probe["extra_matvecs"],
                "control_matvecs": probe["control_matvecs"],
                "phase_gain_Eh": max(
                    row["energy_gain_Eh"] for k, row in probe["control_probes"].items() if k.startswith("phase:")
                ),
                "restart_gain_Eh": max(
                    (row["energy_gain_Eh"] for k, row in probe["control_probes"].items() if k.startswith("restart:")),
                    default=None,
                ),
                "fit_error_Eh": energy - ritz,
                "selection_error_Eh": ritz - exact,
                "fci_Eh": exact,
            }
        )
    if case == "h3-saddle":
        # Retain the previous cycle separately so a stopping rule never sees the reference energy.
        if len(manifest["cycles"]) < 2:
            raise ValueError("The saddle convergence study requires two consecutive cycles.")
        archive = summary.parent / manifest["snapshots"][-1]
        final = load_snapshot(archive)
        scored = score_snapshot(archive, integral_root=integral_root)
        dimension = manifest["sector"]["dimension"]
        expected = min(modes["support_cap"] or dimension, dimension)
        for row in rows:
            name = row["endpoint"]
            state = final["endpoints"][name]
            control = scored["endpoints"][name]
            if row["n_support"] != expected or abs(row["fci_Eh"] - control["fci_Eh"]) > 1e-9:
                raise ValueError("The saddle control requires the requested support size and matching FCI energies.")
            _, residual = spin_residual(state["basis"], state["amplitudes"], *snapshot_sector(final), 0.5)
            row["spin_residual"] = residual
            row["previous_Eh"] = manifest["cycles"][-2]["energies"][name]
            row["full_residual_Eh"] = control["full_residual_Eh"]
            row["ground_weight"] = control["ground_manifold_weight"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=FCI_EH)
    parser.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="One or more study folders or single run folders."
    )
    parser.add_argument("--integral-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True, help="New endpoint CSV.")
    args = parser.parse_args()
    rows = []
    groups: dict[tuple[int, str, bool], dict[int, Path]] = {}
    for folder in args.runs:
        summaries = (
            [folder / "REACTION.json"]
            if (folder / "REACTION.json").is_file()
            else sorted(folder.glob("*/REACTION.json"))
        )
        if not summaries:
            raise ValueError(f"No run summaries found under {folder}")
        for summary in summaries:
            spec = json.loads(summary.read_text(encoding="utf-8"))
            modes = spec["settings"]
            group = groups.setdefault((modes["support_cap"], modes["support_mode"], modes["transfer"]), {})
            if spec["seed"] in group:
                raise ValueError(f"Repeated seed within arm and budget: {summary}")
            group[spec["seed"]] = summary
    for group in groups.values():
        paths = [group[seed] for seed in sorted(group)]
        count = len(FCI_EH[args.case]) - 1
        for i, summary in enumerate(paths):
            rivals = [paths[(i + j + 1) % len(paths)] for j in range(count)] if len(paths) > count else []
            rows.extend(evaluate(args.case, summary, args.integral_root, rivals))
    rows.sort(key=lambda r: (r["cap"], r["seed"], r["arm"], r["endpoint"]))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
