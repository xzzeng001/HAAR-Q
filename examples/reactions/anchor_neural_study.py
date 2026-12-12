"""Compare four transported exact roots and four frozen neural states at fixed target-column count."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from anchor_curve import Geometry
import numpy as np
from pyscf import lib  # type: ignore[import-untyped]
from transport_h3 import matrix

from haar_q.algorithms.anchor_leakage import nested_anchor_floors
from haar_q.algorithms.anchored_gap import anchored_gap, restricted_difference_bounds, transported_block


def study(path: Path) -> list[dict[str, Any]]:
    anchor = Geometry("H3", 0)
    eye = np.eye(anchor.dim)
    ha = np.column_stack([anchor.apply(v) for v in eye])
    packaged = matrix(Path(__file__).with_name("H3-r.FCIDUMP"))
    np.testing.assert_allclose(ha, packaged, rtol=0, atol=1e-12)
    e, roots = np.linalg.eigh(ha)
    pad = 1e-10
    archive = json.loads(path.read_text(encoding="utf-8"))
    if archive["format"] != "haar-q-frozen-h3-v1" or archive["cycle"] != 3:
        raise ValueError("Expected the frozen final-cycle H3 archive.")
    bases = {0: roots[:, :4]}
    for seed in range(2333, 2353, 4):
        pair = [np.asarray(archive["states"][str(i)]["R"]) for i in range(seed, seed + 4)]
        columns = np.column_stack([z[:, 0] + 1j * z[:, 1] for z in pair])
        np.testing.assert_allclose(np.linalg.norm(columns, axis=0), 1, rtol=0, atol=1e-12)
        u, singular, _ = np.linalg.svd(columns, full_matrices=False)
        if singular[-1] <= 1e-10 * singular[0]:
            raise ValueError(f"Four independent neural replicas required for seed block {seed}.")
        bases[seed] = u
    floors = {
        key: nested_anchor_floors(u, ha @ u, ground_lower=e[0] - pad, next_lower_by_rank={1: e[1] - pad, 4: e[4] - pad})
        for key, u in bases.items()
    }
    rows = []
    for d in (0.005, 0.02, 0.08, 0.20, 0.50, 1.00):
        target = Geometry("H3", d)
        lo, hi = restricted_difference_bounds(
            target.core - anchor.core, target.h - anchor.h, target.g - anchor.g, target.counts
        )
        lo, hi = lo - pad, hi + pad
        local = []
        for key, u in bases.items():
            hu = np.column_stack([target.apply(v) for v in u.T])
            small = u.conj().T @ hu
            coeff = np.linalg.eigh((small + small.conj().T) / 2)[1][:, 0]
            trial, h_trial = u @ coeff, hu @ coeff
            base = anchored_gap(
                trial,
                h_trial,
                anchor_ground=(e[0] - pad, e[0] + pad),
                anchor_excited_lower=e[1] - pad,
                operator_interval=(lo, hi),
            )
            leak = floors[key][4]
            nested_floor = max(v.complement_lower for v in floors[key].values())
            results = []
            for complement in (leak.complement_lower, nested_floor):
                block = transported_block(u, hu, complement_lower=complement + lo)
                results.append(
                    anchored_gap(
                        trial,
                        h_trial,
                        anchor_ground=(e[0] - pad, e[0] + pad),
                        anchor_excited_lower=e[1] - pad,
                        operator_interval=(lo, hi),
                        block=block,
                    )
                )
            result, nested = results
            local.append(
                dict(
                    displacement_A=d,
                    method="neural4" if key else "exact4",
                    first_seed=key,
                    target_actions=4,
                    target_real_contractions=8 if np.iscomplexobj(u) else 4,
                    anchor_ground_lower_Eh=e[0] - pad,
                    anchor_next_lower_Eh=e[4] - pad,
                    separation_Eh=leak.separation,
                    residual_norm_Eh=leak.residual_norm,
                    sin_upper=leak.sin_upper,
                    anchor_complement_lower_Eh=leak.complement_lower,
                    rank1_sin_upper=floors[key][1].sin_upper,
                    nested_anchor_complement_lower_Eh=nested_floor,
                    trial_gap_Eh=result.energy - e[0],
                    temple_used=result.temple_used,
                    lower_Eh=result.lower,
                    upper_Eh=result.upper,
                    width_kcal_mol=result.width * 627.509474,
                    nested_lower_Eh=nested.lower,
                    nested_upper_Eh=nested.upper,
                    nested_width_kcal_mol=nested.width * 627.509474,
                    same_trial_without_block_width_kcal_mol=base.width * 627.509474,
                )
            )
        true_gap = target.reference() - e[0]
        for row in local:
            if not row["lower_Eh"] - 1e-11 <= true_gap <= row["upper_Eh"] + 1e-11:
                raise RuntimeError(f"Target reference outside the predicted interval: {row}")
            if not row["nested_lower_Eh"] - 1e-11 <= true_gap <= row["nested_upper_Eh"] + 1e-11:
                raise RuntimeError(f"Target reference outside the nested interval: {row}")
            row["reference_gap_Eh"] = true_gap
            row["absolute_error_kcal_mol"] = abs(row["trial_gap_Eh"] - true_gap) * 627.509474
        rows.extend(local)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--states", type=Path, default=Path(__file__).resolve().parent / "results" / "transport_h3_states.json"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    lib.num_threads(1)
    rows = study(args.states)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
