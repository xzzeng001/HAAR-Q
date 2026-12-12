"""Export a portable copy of the 20 frozen HAAR-VMC pairs used for H3 transport."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from probe_study import read_run


HERE = Path(__file__).resolve().parent
SEEDS = range(2333, 2353)
HOLDOUT_SEEDS = range(4201, 4221)


def export(root: Path, *, holdout: bool = False) -> dict[str, Any]:
    states, sources, versions = {}, {}, {}
    seeds = HOLDOUT_SEEDS if holdout else SEEDS
    for seed in seeds:
        summary = root / f"h3-exchange-{seed}-n9-C" / "REACTION.json"
        manifest, models, _, vecs = read_run("h3-exchange", summary, HERE)
        settings = manifest["settings"]
        if (
            manifest["seed"] != seed
            or settings["support_mode"] != "union"
            or settings["transfer"]
            or settings["support_cap"] != 9
            or manifest["cycles"][-1]["cycle"] != 3
        ):
            raise ValueError(f"Wrong protocol at {summary}")
        pair = {}
        for name in ("R", "P", "S") if holdout else ("R", "P"):
            v = vecs[name]
            model = models[name]
            energy = np.vdot(v, model.apply(v)).real + model.scalar
            if abs(energy - manifest["cycles"][-1]["energies"][name]) > 1e-8:
                raise ValueError(f"Endpoint-energy reconstruction failed at {seed} {name}")
            pair[name] = np.column_stack((v.real, v.imag)).tolist()
        states[str(seed)] = pair
        versions[str(seed)] = manifest["version"]
        path = summary.parent / manifest["snapshots"][-1]
        sources[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "format": "haar-q-frozen-h3-v1",
        "source": "paired_study.py --case h3-exchange --profile study --arms C",
        "training_version": versions,
        "cycle": 3,
        "basis": "PySCF alpha-string-major/beta-string-minor, native atom order, real/imag columns",
        "snapshot_sha256": sources,
        "states": states,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing all 20 original arm C runs.")
    parser.add_argument("--holdout", action="store_true", help="Export the 4201–4220 prospective barrier dataset.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = args.output or HERE / "results" / (
        "transport_h3_holdout_states.json" if args.holdout else "transport_h3_states.json"
    )
    dest.write_text(
        json.dumps(export(args.study, holdout=args.holdout), separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
