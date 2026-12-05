"""Compare three independent starts against one long fit on full-space H3 exchange."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from haar_q.algorithms.reaction_diagnostics import score_snapshot
from haar_q.algorithms.reaction_restarts import select_restarts
from haar_q.version import __version__


FIRST_SEED = 2450
BLOCKS = 8
SPIN_TOL = 0.1
MIN_WEIGHT = 0.90
KCAL_PER_EH = 627.509474
ENDPOINTS = ("R", "S", "P")


def work(folder: Path, arm: str, seed: int, long: bool) -> dict[str, Any]:
    factor = 3 if long else 1
    key = f"{arm}-{seed}-{'long' if long else 'short'}"
    dest = folder / key
    recipe = Path(__file__).resolve().with_name("h3-exchange.yaml")
    args = [
        sys.executable,
        "-m",
        "haar_q",
        "-i",
        str(recipe),
        f"common.random_seed={seed}",
        f"common.max_relative_step={3 * factor}",
        "training.optimizer_steps=150",
        f"options.method.reaction.warmup_steps={50 * factor}",
        f"options.method.reaction.transfer={str(arm == 'D').lower()}",
        "options.method.reaction.support_mode=union",
        "options.method.reaction.support_cap=9",
        "options.method.reaction.refinement_count=0",
        "options.method.reaction.save_snapshots=true",
        "hydra.run.dir=" + json.dumps(dest.as_posix()),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    started = time.perf_counter()
    with (folder / f"{key}.log").open("x", encoding="utf-8") as out:
        print(json.dumps(args), file=out, flush=True)
        result = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, env=env, check=False)
    duration = time.perf_counter() - started
    print(f"{key} exit {result.returncode}, wall {duration:.2f} s", flush=True)
    base: dict[str, Any] = {"seed": seed, "status": "failed" if result.returncode else "ok", "wall_s": duration}
    if result.returncode:
        return base
    data = json.loads((dest / "REACTION.json").read_text(encoding="utf-8"))
    trace = data["cycles"]
    calls = {g: sum(c["matvec_calls"][g] for c in trace) for g in ENDPOINTS}
    expected = {g: ((50 if g == "R" else 0) + 3 * 151) * factor for g in ENDPOINTS}
    if (
        len(trace) != 3 * factor
        or any(c["support_sizes"] != dict.fromkeys(ENDPOINTS, 9) for c in trace)
        or calls != expected
    ):
        raise ValueError(f"Unmatched support or projected Hx budget in {key}: {calls}")
    return dict(
        base,
        calls=calls,
        contrast=data["contrasts"],
        snapshot=dest / data["snapshots"][-1],
        training_s=data["training_wall_seconds"],
    )


def assess(runs: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Freeze endpoint choices using spin and/or energy before requesting any FCI diagnostics."""
    base: dict[str, Any] = {"policy": mode, "status": "failed", "pass": False, "wall_s": sum(r["wall_s"] for r in runs)}
    if any(r["status"] != "ok" for r in runs):
        return base
    for g in ENDPOINTS:
        base[f"{g}_matvecs"] = sum(r["calls"][g] for r in runs)
    base["training_s"] = sum(r["training_s"] for r in runs)
    start = time.perf_counter()
    # For this three-electron Ms=1/2 sector the largest possible doublet spin residual is 3.
    # The unrestricted control uses a loose cutoff to pass every physical spin state.
    cutoff = SPIN_TOL if mode.endswith("screened") else 4.0
    selection = select_restarts([r["snapshot"] for r in runs], 0.5, cutoff, 100000)
    base["selection_s"] = time.perf_counter() - start
    base["missing_endpoints"] = ",".join(selection["missing_endpoints"])
    for g, trial in selection["selected"].items():
        base[f"{g}_seed"] = trial["seed"]
        base[f"{g}_spin_residual"] = trial["spin_residual"]
    if selection["missing_endpoints"]:
        base["status"] = "no_eligible_state"
        return base
    selected = {}
    for g, trial in selection["selected"].items():
        run = next(r for r in runs if r["seed"] == trial["seed"])
        if "score" not in run:
            run["score"] = score_snapshot(run["snapshot"])
        end = run["score"]["endpoints"][g]
        selected[g] = end
        base[f"{g}_ground_weight"] = end["ground_manifold_weight"]
        base[f"{g}_energy_Eh"] = end["network_Eh"]
    errors = {}
    for label, weights in runs[0]["contrast"].items():
        exact = math.fsum(w * selected[g]["fci_Eh"] for g, w in weights.items())
        errors[label] = selection["differences_Eh"][label] - exact
        base[f"{label}_error_Eh"] = errors[label]
    base["status"] = "ok"
    base["roots_pass"] = all(x["ground_manifold_weight"] >= MIN_WEIGHT for x in selected.values())
    base["energy_pass"] = max(map(abs, errors.values())) * KCAL_PER_EH <= 1
    base["pass"] = base["roots_pass"] and base["energy_pass"]
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent single-threaded CPU CLI jobs.")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED, help="First seed of a consecutive triple.")
    parser.add_argument("--blocks", type=int, default=BLOCKS, help="Number of consecutive disjoint triples.")
    parser.add_argument("--arms", choices=("C", "D"), nargs="+", default=["C", "D"])
    args = parser.parse_args()
    if args.workers < 1 or args.blocks < 1 or args.first_seed < 0 or len(args.arms) != len(set(args.arms)):
        parser.error("Use positive worker/block counts, a nonnegative seed and distinct arms.")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    plan = dict(
        version=__version__,
        seeds=list(range(args.first_seed, args.first_seed + 3 * args.blocks)),
        blocks=args.blocks,
        arms=args.arms,
        short_cycles=3,
        long_cycles=9,
        optimizer_steps=150,
        short_warmup=50,
        long_warmup=150,
        support=9,
        spin_tolerance=SPIN_TOL,
        min_ground_weight=MIN_WEIGHT,
        max_error_kcal_per_mol=1,
        workers=args.workers,
    )
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    keys = [
        (arm, seed, long)
        for k in range(args.blocks)
        for arm in args.arms
        for seed in range(args.first_seed + 3 * k, args.first_seed + 3 * k + 3)
        for long in ((False, True) if (seed - args.first_seed) % 3 == 0 else (False,))
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {key: pool.submit(work, folder, *key) for key in keys}
        results = {key: future.result() for key, future in futures.items()}
    rows = []
    for i in range(args.blocks):
        first = args.first_seed + 3 * i
        for arm in args.arms:
            shorts = [results[arm, j, False] for j in range(first, first + 3)]
            long_run = [results[arm, first, True]]
            for mode, runs in (
                ("long", long_run),
                ("long_screened", long_run),
                ("restart", shorts),
                ("restart_screened", shorts),
            ):
                rows.append(dict(first_seed=first, arm=arm, **assess(runs, mode)))
    keys_in_order = list(dict.fromkeys(field for row in rows for field in row))
    with (folder / "restart_cost.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, keys_in_order, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(r["status"] == "failed" for r in rows):
        raise SystemExit("One or more HAAR-Q fits failed; see the protocol table and job logs.")


if __name__ == "__main__":
    main()
