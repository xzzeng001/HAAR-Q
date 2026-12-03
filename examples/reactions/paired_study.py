"""Run reproducible paired-selection/transfer comparisons and retain every endpoint result."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from haar_q.version import __version__


ARMS = {"A": ("independent", False), "B": ("independent", True), "C": ("union", False), "D": ("union", True)}
# Independently evaluated with prepare.py from the distributed Hamiltonians.
FCI_EH = {
    "h3-exchange": {"R": -1.603865688945, "S": -1.571070999460, "P": -1.603865688945},
    "hcn-hnc-valence": {"HCN": -91.840264550648, "HNC": -91.789000685509},
}
# Line-ending normalization makes the integral fingerprints independent of a Git checkout's EOL settings.
FCIDUMP_HASHES = {
    "h3-exchange": {
        "R": "e64aba0dc27a6cc28f4d5cc629dc53df5ed64f049b83b9126711d0394225113e",
        "S": "d666996011de2857388147e30bdd43b5c9d4e3be3af92897c52b7fc997228241",
        "P": "0cb88481333784b2372fa1dbab7e6822d4f3ef1c9344fcaed87039b1b17ae89d",
    },
    "hcn-hnc-valence": {
        "HCN": "b2bc2d5494365e17360109661d990dc10c1d20eb30bc426f41a1826848bf6d83",
        "HNC": "a20f90d647295d92b907a832f16c69a37086fa7decb90d145e91c24c2935dc82",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=FCI_EH, default="hcn-hnc-valence")
    parser.add_argument("--profile", choices=("smoke", "study"), default="smoke")
    parser.add_argument("--output", type=Path, required=True, help="Fresh study directory.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Paired random seeds applied to each arm.")
    parser.add_argument("--caps", type=int, nargs="+", help="Maximum retained determinants per endpoint.")
    parser.add_argument("--arms", choices=ARMS, nargs="+", help="Defaults to A–D for HCN, C and D for full-space H3.")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and job count before allocating output.")
    args = parser.parse_args()
    h3 = args.case == "h3-exchange"
    smoke = args.profile == "smoke"
    seeds = args.seeds or ([2335 if h3 else 2333] if smoke else list(range(2333, 2353 if h3 else 2343)))
    caps = args.caps or ([9] if h3 else ([16] if smoke else [128, 512, 2048]))
    arms = args.arms or (["C", "D"] if h3 else list(ARMS))
    if any(len(values) != len(set(values)) for values in (caps, seeds, arms)):
        parser.error("Caps, seeds and arms must contain distinct values.")
    if h3 and caps != [9]:
        parser.error("The H3 wrong-root control requires all nine determinants.")
    if min(caps) < 1 or max(caps) > (9 if h3 else 15876):
        parser.error("The support cap must lie within the fixed-spin sector.")
    source = Path(__file__).resolve().with_name(args.case + ".yaml")
    manifest = {
        "version": __version__,
        "case": args.case,
        "input": str(source),
        "profile": args.profile,
        "arms": {arm: ARMS[arm] for arm in arms},
        "seeds": seeds,
        "caps": caps,
        "runs": len(arms) * len(seeds) * len(caps),
        "contrast_names": ["forward_path", "reverse_path", "exchange"] if h3 else ["isomerization"],
        "reference_endpoint_energies_Eh": FCI_EH[args.case],
        "reference_fcidump_sha256_lf": FCIDUMP_HASHES[args.case],
    }
    print(json.dumps(manifest, indent=2), flush=True)
    if args.dry_run:
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    failed = []
    with (root / "contrasts.csv").open("x", newline="", encoding="utf-8") as output:
        csvout = csv.writer(output)
        csvout.writerow(
            ["run", "seed", "cap", "arm", "status", "elapsed_s", "contrast", "delta_Eh", "fci_Eh", "error_Eh"]
        )
        for cap in caps:
            for seed in seeds:
                for arm in arms:
                    mode, transfer = ARMS[arm]
                    key = f"{args.case}-{seed}-n{cap}-{arm}"
                    dest = root / key
                    opts = [
                        f"common.random_seed={seed}",
                        f"sampling_control.seed_count={cap}",
                        f"sampling_control.target_basis_size={9 if h3 else min(2 * cap, 15876)}",
                        f"options.method.reaction.support_mode={mode}",
                        f"options.method.reaction.transfer={str(transfer).lower()}",
                        f"options.method.reaction.support_cap={cap}",
                        "options.method.reaction.refinement_count=0",
                        "options.method.reaction.save_snapshots=true",
                        "hydra.run.dir=" + json.dumps(dest.as_posix()),
                    ]
                    if smoke:
                        opts.extend(
                            [
                                "common.max_relative_step=1",
                                "training.optimizer_steps=2",
                                "options.method.reaction.warmup_steps=2",
                            ]
                        )
                    cmd = [sys.executable, "-m", "haar_q", "-i", str(source), *opts]
                    start = time.perf_counter()
                    with (root / (key + ".log")).open("x", encoding="utf-8") as log:
                        print(json.dumps(cmd), file=log, flush=True)
                        run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                    seconds = round(time.perf_counter() - start, 6)
                    print(f"{key} exit={run.returncode} wall={seconds:.2f} s", flush=True)
                    if run.returncode:
                        failed.append(key)
                        csvout.writerow([key, seed, cap, arm, "failed", seconds, "", "", "", ""])
                    else:
                        data = json.loads((dest / "REACTION.json").read_text(encoding="utf-8"))
                        hashes = {
                            name: sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                            for name, path in data["endpoints"].items()
                        }
                        if hashes != FCIDUMP_HASHES[args.case]:
                            raise ValueError(
                                f"Integral fingerprint changed in {key}; the bundled FCI reference is invalid."
                            )
                        attained = all(
                            count == cap for cycle in data["cycles"] for count in cycle["support_sizes"].values()
                        )
                        status = "ok" if attained else "support_underfilled"
                        if not attained:
                            failed.append(key)
                        for label, coefficients in data["contrasts"].items():
                            value = data["cycles"][-1]["differences"][label]
                            exact = sum(weight * FCI_EH[args.case][name] for name, weight in coefficients.items())
                            csvout.writerow([key, seed, cap, arm, status, seconds, label, value, exact, value - exact])
                    output.flush()
    if failed:
        raise SystemExit(f"{len(failed)} runs failed. Inspect their logs in {root}.")


if __name__ == "__main__":
    main()
