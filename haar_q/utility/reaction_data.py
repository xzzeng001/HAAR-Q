"""Shared reaction snapshot format, integral identity and contrast checks."""

from collections.abc import KeysView
import hashlib
import math
from pathlib import Path
from typing import Any

import torch


SNAPSHOT_FORMAT = "haar-q-reaction-snapshot-v1"
_TRAINING_FIELDS = ("version", "reference", "reference_checkpoint_sha256", "settings", "network", "optimizer")


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def integral_path(original: str, root: Path | None) -> Path:
    """When relocating files, recognize both Windows and POSIX separators."""
    if root is None:
        return Path(original)
    return root / Path(str(original).replace("\\", "/")).name


def load_snapshot(path: Path) -> dict[str, Any]:
    """Load tensors on CPU. Each consumer validates the fields it uses from the v1 record."""
    snapshot = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(snapshot, dict) or snapshot.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(f"Unsupported HAAR-Q reaction snapshot format: {path}")
    return snapshot


def snapshot_sector(snapshot: dict[str, Any]) -> tuple[int, int, int]:
    sector = snapshot["sector"]
    return sector["norb"], sector["nelec"], sector["ms2"]


def training_protocol(snapshot: dict[str, Any]) -> tuple[Any, ...]:
    """Compare replicas across seeds, preserving optional metadata from older runs."""
    return (
        snapshot["sector"],
        snapshot["orbital_convention"],
        snapshot["cycle"],
        *(snapshot.get(field) for field in _TRAINING_FIELDS),
        snapshot.get("runtime", {}).get("precision"),
    )


def validate_contrasts(contrasts: dict[str, dict[str, float]], endpoints: KeysView[str]) -> None:
    """Require a signed energy difference invariant under a common change of energy origin."""
    if not contrasts:
        raise ValueError("Specify at least one reaction energy difference.")
    for label, weights in contrasts.items():
        if (
            not weights.keys() <= endpoints
            or not all(math.isfinite(w) for w in weights.values())
            or not any(w > 0 for w in weights.values())
            or not any(w < 0 for w in weights.values())
            or abs(math.fsum(weights.values())) > 1e-14 * max(abs(w) for w in weights.values())
        ):
            raise ValueError(f"Contrast {label} needs valid endpoints and finite balanced positive/negative weights.")


class SnapshotWriter:
    """Collect one cycle at a time inside the run's staging directory."""

    def __init__(self, staged: Path, endpoints: dict[str, Path], payload: dict[str, Any]) -> None:
        self.staged = staged
        (staged / "REACTION_SNAPSHOTS").mkdir()
        keys = (*_TRAINING_FIELDS, "sector", "seed", "contrasts", "orbital_convention", "runtime")
        self.metadata = {key: payload[key] for key in keys}
        self.inputs = {
            name: {"fcidump": str(path.resolve()), "sha256": file_sha256(path)} for name, path in endpoints.items()
        }
        self.pending: dict[str, dict[str, Any]] = {}
        self.paths: list[str] = []

    def __call__(self, cycle: int, name: str, basis: torch.Tensor, normalized: torch.Tensor, energy_Eh: float) -> None:
        if cycle != len(self.paths) + 1 or name in self.pending or name not in self.inputs:
            raise RuntimeError("Unexpected endpoint or cycle order in the reaction snapshot.")
        self.pending[name] = {
            **self.inputs[name],
            "basis": basis.detach().cpu(),
            "amplitudes": normalized.detach().cpu(),
            "energy_Eh": energy_Eh,
        }
        if self.pending.keys() == self.inputs.keys():
            path = f"REACTION_SNAPSHOTS/cycle_{cycle:06d}.pth"
            snapshot = {"format": SNAPSHOT_FORMAT, **self.metadata, "cycle": cycle, "endpoints": self.pending}
            torch.save(snapshot, self.staged / path)
            self.paths.append(path)
            self.pending.clear()
