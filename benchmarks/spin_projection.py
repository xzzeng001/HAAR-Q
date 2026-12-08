"""Single-thread CPU comparison of two algebraically exact 32-hole spin projections."""

import argparse
import csv
import statistics
import sys
import time

import torch

from haar_q.networks.spin_projection import SpinProjector


class _FixedRule(SpinProjector):
    def node_count(self, unpaired: int) -> int:
        return super().node_count(self.n_alpha + self.n_beta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--repeats", type=int, default=15)
    args = p.parse_args()
    if args.batch < 1 or args.repeats < 1:
        p.error("Use positive batch and repeat counts.")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(321)
    fixed, adaptive = _FixedRule(16, 16, 0), SpinProjector(16, 16, 0)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "batch",
            "open_sites",
            "fixed_nodes",
            "adaptive_nodes",
            "fixed_ms",
            "adaptive_ms",
            "relative_amplitude_error",
            "relative_gradient_error",
        ]
    )
    for unpaired in (2, 8, 16, 32):
        nd = (32 - unpaired) // 2
        x = torch.randn((args.batch, 73, 32), dtype=torch.float64, generator=rng, requires_grad=True)
        occ = torch.zeros((args.batch, 73, 2), dtype=torch.bool)
        for row in occ:
            sites = torch.randperm(73, generator=rng)
            row[sites[:nd]] = True
            row[sites[nd : nd + unpaired // 2], 0] = True
            row[sites[nd + unpaired // 2 : nd + unpaired], 1] = True
        occ = occ.flatten(1)
        expected, actual = fixed(x, occ), adaptive(x, occ)
        df = torch.autograd.grad(expected.sum(), x)[0]
        da = torch.autograd.grad(actual.sum(), x)[0]
        amp_error = float((expected - actual).detach().norm() / expected.detach().norm())
        grad_error = float((df - da).norm() / df.norm())
        if max(amp_error, grad_error) > 1e-10:
            raise RuntimeError("The fixed and adaptive integrals disagree.")
        elapsed: list[list[float]] = [[], []]
        projectors = (fixed, adaptive)
        for repeat in range(args.repeats + 2):
            for idx in (repeat % 2, 1 - repeat % 2):
                start = time.perf_counter()
                torch.autograd.grad(projectors[idx](x, occ).sum(), x)
                if repeat >= 2:
                    elapsed[idx].append((time.perf_counter() - start) * 1000)
        writer.writerow(
            [
                args.batch,
                unpaired,
                9,
                adaptive.node_count(unpaired),
                *(statistics.median(t) for t in elapsed),
                amp_error,
                grad_error,
            ]
        )


if __name__ == "__main__":
    main()
