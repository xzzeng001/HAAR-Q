"""Spin-projected spatial backflow and fixed-sector proposals for selected-space VMC."""

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import random
from typing import Any, Protocol

import torch

from ..utility.bitspack import pack_int, unpack_int
from .spin_projection import SpinProjector


class _Sector(Protocol):
    n_qubits: int
    n_electrons: int
    n_spins: int


@dataclass
class SpinBackflowConfig:
    hidden: int = 32
    twice_spin: int | None = None
    representation: str = "auto"
    reference_occupation: str = ""
    proposal_occupation: str = ""

    def create(self, model: _Sector) -> "SpinBackflow":
        net = SpinBackflow(
            model.n_qubits // 2,
            (model.n_electrons + model.n_spins) // 2,
            (model.n_electrons - model.n_spins) // 2,
            self.hidden,
            self.twice_spin,
            self.representation,
            self.reference_occupation,
            self.proposal_occupation,
        )
        logging.info(
            "Spin backflow: 2S=%d, %d %s, hidden=%d",
            net.twice_spin,
            net.nparticles,
            "holes" if net.holes else "electrons",
            self.hidden,
        )
        return net


def _unrank(rank: int, n: int, count: int) -> tuple[int, ...]:
    """Decode a colexicographic combination, including arbitrarily large sectors."""
    result = []
    for k in range(count, 0, -1):
        lo, hi = k - 1, n
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if math.comb(mid, k) <= rank:
                lo = mid
            else:
                hi = mid
        result.append(lo)
        rank -= math.comb(lo, k)
        n = lo
    return tuple(reversed(result))


def _rank(occupied: tuple[int, ...]) -> int:
    return sum(math.comb(i, j) for j, i in enumerate(occupied, 1))


class SpinBackflow(torch.nn.Module):
    """Real spin-projected determinants with configuration-dependent spatial orbitals."""

    requires_spin_complete_support = True
    _sector: torch.Tensor

    def __init__(
        self,
        norb: int,
        spin_up: int,
        spin_down: int,
        hidden: int = 32,
        twice_spin: int | None = None,
        representation: str = "auto",
        reference_occupation: str = "",
        proposal_occupation: str = "",
    ) -> None:
        super().__init__()
        self.norb, self.spin_up, self.spin_down = norb, spin_up, spin_down
        if not 0 <= min(spin_up, spin_down) <= max(spin_up, spin_down) <= norb or norb < 1:
            raise ValueError("Invalid spatial-orbital or electron counts.")
        self.twice_spin = abs(spin_up - spin_down) if twice_spin is None else twice_spin
        nel = spin_up + spin_down
        if (
            type(self.twice_spin) is not int
            or self.twice_spin < abs(spin_up - spin_down)
            or self.twice_spin > min(nel, 2 * norb - nel)
            or (self.twice_spin - nel) % 2
        ):
            raise ValueError("twice_spin must be compatible with the electron number, orbitals and MS2.")
        if type(hidden) is not int or hidden < 1 or representation not in {"auto", "electron", "hole"}:
            raise ValueError("Use positive hidden width and representation auto, electron or hole.")
        self.holes = representation == "hole" or (representation == "auto" and nel > norb)
        self.register_buffer("_sector", torch.tensor([norb, spin_up, spin_down, self.twice_spin, int(self.holes)]))
        if not reference_occupation:
            doubles = (nel - self.twice_spin) // 2
            reference_occupation = "2" * doubles + "a" * (spin_up - doubles) + "b" * (spin_down - doubles)
            reference_occupation = reference_occupation.ljust(norb, "0")

        def decode(value: str, name: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
            ref = value.lower()
            alpha = tuple(i for i, v in enumerate(ref) if v in "a2")
            beta = tuple(i for i, v in enumerate(ref) if v in "b2")
            if (
                len(ref) != norb
                or not set(ref) <= set("2ab0")
                or len(alpha) != spin_up
                or len(beta) != spin_down
                or ref.count("a") + ref.count("b") < self.twice_spin
            ):
                raise ValueError(f"{name} needs one 0/a/b/2 per orbital, the correct sector and at least 2S singles.")
            return alpha, beta

        self.ref_up, self.ref_down = decode(reference_occupation, "reference_occupation")
        self.beta_dim = math.comb(norb, spin_down)
        self.dimension = math.comb(norb, spin_up) * self.beta_dim
        self._seeds = [_rank(self.ref_up) * self.beta_dim + _rank(self.ref_down)]
        if proposal_occupation:
            a, b = decode(proposal_occupation, "proposal_occupation")
            extra = _rank(a) * self.beta_dim + _rank(b)
            if extra in self._seeds:
                raise ValueError("proposal_occupation must differ from reference_occupation.")
            self._seeds.append(extra)
        up, down = self.ref_up, self.ref_down
        if self.holes:
            up = tuple(i for i in range(norb) if i not in up)
            down = tuple(i for i in range(norb) if i not in down)
        self.nparticles = len(up) + len(down)
        # For the unique empty/full sector a constant amplitude still admits
        # the ordinary optimizer and a zero derivative.
        self.base = torch.nn.Parameter(torch.empty(norb, self.nparticles))
        if self.nparticles:
            with torch.no_grad():
                self.base.normal_(std=0.12 / math.sqrt(norb))
                self.base[list(up + down), torch.arange(self.nparticles)] += 1
            self.orbitals = torch.nn.Sequential(
                torch.nn.Linear(norb, hidden),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden, norb * self.nparticles, bias=False),
            )
            self.project = SpinProjector(len(up), len(down), self.twice_spin)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:
        # Different spin targets can have identical parameter shapes.
        saved = state_dict.get("_sector")
        if not isinstance(saved, torch.Tensor) or not torch.equal(saved.cpu(), self._sector.cpu()):
            raise ValueError(
                "Backflow checkpoint orbitals, electron counts, total spin or particle representation differ."
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, configs: torch.Tensor) -> torch.Tensor:
        occ = unpack_int(configs, 1, 2 * self.norb).bool()
        if self.holes:
            occ = ~occ
        if not self.nparticles:
            return ((self.base.sum() + 1) * ~occ.any(dim=1)).to(torch.complex128)
        spatial = occ.reshape(-1, self.norb, 2).sum(-1).to(self.base)
        orbitals = self.base + self.orbitals(spatial - 1).reshape(-1, self.norb, self.nparticles) / math.sqrt(self.norb)
        # Hodge-complement phase is constant at fixed N_beta for interleaved
        # spin orbitals. Dropping that global phase leaves electron amplitudes
        # directly compatible with the original electron Hamiltonian.
        values = self.project(orbitals, occ)
        return torch.complex(values, torch.zeros_like(values))

    def _draw(self, rng: random.Random) -> int:
        # Mix low-seniority near-reference seeds with unrestricted sector
        # exploration. This is a proposal for support selection, not Born sampling.
        if rng.random() < 0.5:
            return rng.randrange(self.dimension)
        parts = [self.ref_up, self.ref_down]
        move = rng.randrange(2)
        occ = parts[move]
        if 0 < len(occ) < self.norb:
            removed = rng.choice(occ)
            added = rng.choice([i for i in range(self.norb) if i not in occ])
            parts[move] = tuple(sorted((set(occ) - {removed}) | {added}))
        return _rank(parts[0]) * self.beta_dim + _rank(parts[1])

    def _rng(self) -> random.Random:
        return random.Random(int(torch.randint(2**62, (), device=self.base.device).item()))

    def _configs(self, ranks: list[int]) -> torch.Tensor:
        rows = torch.zeros(len(ranks), 2 * self.norb, dtype=torch.uint8)
        for j, rank in enumerate(ranks):
            a, b = divmod(rank, self.beta_dim)
            rows[j, [2 * i for i in _unrank(a, self.norb, self.spin_up)]] = 1
            rows[j, [2 * i + 1 for i in _unrank(b, self.norb, self.spin_down)]] = 1
        return pack_int(rows, 1).to(self.base.device)

    @torch.no_grad()
    def generate_unique(self, batch_size: int, block_num: int = 1) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        count = min(batch_size, self.dimension)
        if count < 1:
            raise ValueError("Request a positive number of seeds.")
        if count < len(self._seeds):
            raise ValueError("proposal_occupation requires at least two unique seeds.")
        rng = self._rng()
        if count == self.dimension:
            ranks = [*self._seeds, *(i for i in range(count) if i not in self._seeds)]
        else:
            picks = dict.fromkeys(self._seeds)
            for _ in range(2 * count):
                if len(picks) == count:
                    break
                picks[self._draw(rng)] = None
            # Fill without rejection even if the sector is nearly exhausted.
            offset = rng.randrange(self.dimension)
            while len(picks) < count:
                picks[offset] = None
                offset = (offset + 1) % self.dimension
            ranks = list(picks)
        x = self._configs(ranks)
        return x, self(x), None, None

    @torch.no_grad()
    def generate(self, batch_size: int, block_num: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        if len(self._seeds) > 1:
            raise ValueError("proposal_occupation requires unique_seeds=true.")
        if batch_size < 1:
            raise ValueError("Request a positive number of seeds.")
        rng = self._rng()
        counts: dict[int, int] = {}
        for _ in range(batch_size):
            r = self._draw(rng)
            counts[r] = counts.get(r, 0) + 1
        x = self._configs(list(counts))
        return x, self(x), torch.tensor(list(counts.values()), device=x.device), None
