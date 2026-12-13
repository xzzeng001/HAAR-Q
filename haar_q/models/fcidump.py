"""
This file provides an interface to work with FCIDUMP files.
"""

import logging
import dataclasses
import re
import gzip
import pathlib
import hashlib
import tempfile
import sys
import typing
import numpy as np
import torch
import yaml  # type: ignore[import-untyped]
from ._integrals import _packed_terms, _term_blocks
from ._mapped_terms import map_terms, write_mapped_terms
import platformdirs
from ..networks.mlp import WaveFunctionElectronUpDown as MlpWaveFunction
from ..networks.spin_backflow import SpinBackflowConfig
from ..networks.mlp import WaveFunctionElectron as MlpWaveFunctionElectron
from ..networks.transformers import WaveFunctionElectronUpDown as TransformersWaveFunction
from ..networks.transformers import WaveFunctionElectron as TransformersWaveFunctionElectron
from ..hamiltonian import Hamiltonian
from ..utility.model_dict import model_dict, ModelProto, NetworkProto, NetworkConfigProto


@dataclasses.dataclass
class ModelConfig:
    """
    The configuration of the model.
    """

    # The path of the model file
    model_path: pathlib.Path
    # The ref energy of the model, leave empty to read from FCIDUMP.yaml
    ref_energy: float | None = None
    # "mapped" writes the spin expansion directly to disk during the first import.
    cache_layout: str = "standard"
    # Reuse a sparse matrix when repeatedly applying H on one selected CPU basis.
    cache_selected: bool = False


def _load_integrals(
    file_name: pathlib.Path, *, headonly: bool = False
) -> tuple[tuple[int, int, int], tuple[float, np.ndarray, np.ndarray] | None]:
    """Read restricted spatial integrals in eightfold-packed chemists' notation."""
    with (
        gzip.open(file_name, "rt", encoding="utf-8") if file_name.suffix == ".gz" else file_name.open(encoding="utf-8")
    ) as stream:
        header = []
        for line in stream:
            header.append(line)
            if re.search(r"&end\b|/", line, flags=re.I):
                break
        else:
            raise ValueError("Missing FCIDUMP header terminator (&END or /).")
        fields = dict(re.findall(r"\b(NORB|NELEC|MS2)\s*=\s*([+-]?\d+)", " ".join(header).upper()))
        if fields.keys() != {"NORB", "NELEC", "MS2"}:
            raise ValueError("FCIDUMP must specify NORB, NELEC and MS2.")
        if re.search(r"\b(?:I?UHF)\s*=\s*(?:1\b|\.?T)", " ".join(header), flags=re.I):
            raise ValueError("The FCIDUMP model requires restricted spatial integrals.")
        n, nel, spin = (int(fields[key]) for key in ("NORB", "NELEC", "MS2"))
        if not 0 < n <= 16384 or (nel - spin) % 2 or not abs(spin) <= nel <= 2 * n - abs(spin):
            raise ValueError("Invalid FCIDUMP orbital count, electron count or spin projection.")
        if headonly:
            return (n, nel, spin), None
        pairs = n * (n + 1) // 2
        eri = np.zeros(pairs * (pairs + 1) // 2, dtype=np.float64)
        h1 = np.zeros((n, n), dtype=np.float64)
        core = 0.0
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            coeff, *indices = parts
            v = float(coeff.replace("D", "E").replace("d", "e"))
            i, j, k, ell = map(int, indices)
            if not all(0 <= index <= n for index in (i, j, k, ell)):
                raise ValueError(f"Orbital index outside 0..{n}: {indices}")
            if i == j == k == ell == 0:
                core = v
            elif j == k == ell == 0:
                continue  # Orbital energies in the Psi4 extension.
            elif i and j and k == ell == 0:
                h1[i - 1, j - 1] = h1[j - 1, i - 1] = v
            elif i and j and k and ell:
                p = max(i, j) * (max(i, j) - 1) // 2 + min(i, j) - 1
                q = max(k, ell) * (max(k, ell) - 1) // 2 + min(k, ell) - 1
                hi, lo = max(p, q), min(p, q)
                eri[hi * (hi + 1) // 2 + lo] = v
            else:
                raise ValueError(f"Invalid FCIDUMP integral indices: {indices}")
    return (n, nel, spin), (core, h1, eri)


def read_fcidump(
    file_name: pathlib.Path, *, headonly: bool = False
) -> tuple[tuple[int, int, int], dict[tuple[tuple[int, int], ...], complex]]:
    """Read metadata and optionally return the historical dictionary representation."""
    header, integrals = _load_integrals(file_name, headonly=headonly)
    terms = {}
    if integrals is not None:
        for sites, values in _term_blocks(*integrals):
            for row, value in zip(sites, values):
                key = tuple((int(site), int(k < len(row) // 2)) for k, site in enumerate(row))
                terms[key] = complex(value)
    return header, terms


class Model(ModelProto[ModelConfig]):
    """
    This class handles the models from FCIDUMP files.
    """

    network_dict: dict[str, type[NetworkConfigProto["Model"]]] = {}

    config_t = ModelConfig

    def __init__(self, args: ModelConfig) -> None:
        model_path = args.model_path
        model_name = model_path.name
        ref_energy = args.ref_energy

        if args.cache_layout not in {"standard", "mapped"}:
            raise ValueError("FCIDUMP cache_layout must be 'standard' or 'mapped'.")
        if type(args.cache_selected) is not bool:
            raise ValueError("cache_selected must be a boolean.")
        self._selected_integrals: tuple[float, np.ndarray, np.ndarray] | None = None
        self._selected_rows: torch.Tensor | None = None
        self._selected_matrix: typing.Any = None
        with model_path.open("rb") as raw:
            checksum = hashlib.file_digest(raw, "sha256").hexdigest()
        cache_root = platformdirs.user_cache_path("haar-q", "HAAR-Q")
        cache_file = cache_root / (checksum + "v6")
        if args.cache_layout == "mapped":
            directory = cache_root / (checksum + "-mapped-v1-" + sys.byteorder)
            cached = directory.is_dir()
            (n_orbit, n_electron, n_spin), integrals = _load_integrals(
                model_path, headonly=cached and not args.cache_selected
            )
            if args.cache_selected:
                self._selected_integrals = integrals
            if not cached:
                assert integrals is not None
                write_mapped_terms(directory, integrals)
                del integrals
            self.hamiltonian = Hamiltonian(map_terms(directory), kind="fermi")
            logging.info("Mapped %d FCIDUMP terms from %s", len(self.hamiltonian.site), directory)
        elif cache_file.exists():
            logging.info("Loading FCIDUMP metadata from file: %s", model_path)
            (n_orbit, n_electron, n_spin), self._selected_integrals = _load_integrals(
                model_path, headonly=not args.cache_selected
            )
            logging.info("FCIDUMP metadata successfully loaded")

            logging.info("Mapping FCIDUMP Hamiltonian from cache")
            # Private mappings keep the cache immutable and let the OS reclaim clean
            # CPU pages under memory pressure without a separate anonymous copy.
            packed_hamiltonian = torch.load(cache_file, map_location="cpu", weights_only=True, mmap=True)
            self.hamiltonian = Hamiltonian(packed_hamiltonian, kind="fermi")
            logging.info("FCIDUMP Hamiltonian successfully loaded")
        else:
            logging.info("Loading FCIDUMP Hamiltonian from file: %s", model_path)
            (n_orbit, n_electron, n_spin), integrals = _load_integrals(model_path)
            assert integrals is not None
            logging.info("FCIDUMP Hamiltonian successfully loaded")

            logging.info("Packing restricted spatial integrals into normal-ordered Hamiltonian terms")
            self.hamiltonian = Hamiltonian(_packed_terms(integrals), kind="fermi")
            if args.cache_selected:
                self._selected_integrals = integrals
            del integrals
            self.hamiltonian._sort_site_kind_coef()
            logging.info("Internal Hamiltonian representation has been successfully created")

            logging.info("Caching packed FCIDUMP Hamiltonian")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache_file.parent) as tmp:
                staging = pathlib.Path(tmp) / "terms"
                torch.save((self.hamiltonian.site, self.hamiltonian.kind, self.hamiltonian.coef), staging)
                staging.replace(cache_file)
            logging.info("FCIDUMP Hamiltonian successfully cached")

        self.n_qubits: int = n_orbit * 2
        self.n_electrons: int = n_electron
        self.n_spins: int = n_spin
        logging.info(
            "Identified %d qubits, %d electrons and %d spin",
            self.n_qubits,
            self.n_electrons,
            self.n_spins,
        )

        self.ref_energy: float
        if ref_energy is not None:
            self.ref_energy = ref_energy
        else:
            fcidump_ref_energy_file = model_path.parent / "FCIDUMP.yaml"
            if fcidump_ref_energy_file.exists():
                with open(fcidump_ref_energy_file, "rt", encoding="utf-8") as file:
                    fcidump_ref_energy_data = yaml.safe_load(file)
                self.ref_energy = fcidump_ref_energy_data.get(model_name, 0)
            else:
                self.ref_energy = 0
        logging.info("Reference energy for model is %.10f", self.ref_energy)

    def apply_within(self, configs_i: torch.Tensor, psi_i: torch.Tensor, configs_j: torch.Tensor) -> torch.Tensor:
        if (
            self._selected_integrals is not None
            and configs_i is configs_j
            and configs_i.device.type == psi_i.device.type == "cpu"
            and psi_i.ndim == 1
            and not psi_i.requires_grad
            and psi_i.dtype in (torch.float64, torch.complex128)
        ):
            from ._selected_spin import MAX_ROWS, build_selected

            if 0 < len(configs_i) <= MAX_ROWS:
                if self._selected_rows is None or not torch.equal(configs_i, self._selected_rows):
                    self._selected_rows = None
                    self._selected_matrix = None
                    try:
                        self._selected_matrix = build_selected(configs_i, self._selected_integrals)
                    except (MemoryError, ValueError) as error:
                        logging.info("Using the native matvec for this support: %s", error)
                    self._selected_rows = configs_i.clone()
                if self._selected_matrix is not None:
                    return torch.from_numpy(self._selected_matrix @ psi_i.resolve_conj().resolve_neg().numpy())
        return self.hamiltonian.apply_within(configs_i, psi_i, configs_j)

    def find_relative(
        self,
        configs_i: torch.Tensor,
        psi_i: torch.Tensor,
        count_selected: int,
        configs_exclude: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.hamiltonian.find_relative(configs_i, psi_i, count_selected, configs_exclude)

    def list_relative(
        self,
        configs_i: torch.Tensor,
        psi_i: torch.Tensor,
        configs_exclude: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.hamiltonian.list_relative(configs_i, psi_i, configs_exclude)

    def diagonal_term(self, configs: torch.Tensor) -> torch.Tensor:
        return self.hamiltonian.diagonal_term(configs)

    def show_config(self, config: torch.Tensor) -> str:
        string = "".join(f"{i:08b}"[::-1] for i in config.cpu().numpy())
        return (
            "["
            + "".join(self._show_config_site(string[index : index + 2]) for index in range(0, self.n_qubits, 2))
            + "]"
        )

    def _show_config_site(self, string: str) -> str:
        match string:
            case "00":
                return " "
            case "10":
                return "↑"
            case "01":
                return "↓"
            case "11":
                return "↕"
            case _:
                raise ValueError(f"Invalid string: {string}")


model_dict["fcidump"] = Model


@dataclasses.dataclass
class MlpConfig:
    """
    The configuration of the MLP network.
    """

    # The hidden widths of the network
    hidden: tuple[int, ...] = (512,)

    def create(self, model: Model) -> NetworkProto:
        """
        Create a MLP network for the model.
        """
        logging.info("Hidden layer widths: %a", self.hidden)

        network = MlpWaveFunction(
            double_sites=model.n_qubits,
            physical_dim=2,
            is_complex=True,
            spin_up=(model.n_electrons + model.n_spins) // 2,
            spin_down=(model.n_electrons - model.n_spins) // 2,
            hidden_size=self.hidden,
            ordering=+1,
        )

        return network


Model.network_dict["mlp/u1u1"] = MlpConfig


Model.network_dict["spin_backflow/u1u1"] = SpinBackflowConfig


@dataclasses.dataclass
class TransformersConfig:
    """
    The configuration of the transformers network.
    """

    # Embedding dimension
    embedding_dim: int = 512
    # Heads number
    heads_num: int = 8
    # Feedforward dimension
    feed_forward_dim: int = 2048
    # Shared expert number
    shared_expert_num: int = 1
    # Routed expert number
    routed_expert_num: int = 0
    # Selected expert number
    selected_expert_num: int = 0
    # Network depth
    depth: int = 6

    def create(self, model: Model) -> NetworkProto:
        """
        Create a transformers network for the model.
        """
        logging.info(
            "Transformers network configuration: "
            "embedding dimension: %d, "
            "number of heads: %d, "
            "feed-forward dimension: %d, "
            "shared expert number: %d, "
            "routed expert number: %d, "
            "selected expert number: %d, "
            "depth: %d",
            self.embedding_dim,
            self.heads_num,
            self.feed_forward_dim,
            self.shared_expert_num,
            self.routed_expert_num,
            self.selected_expert_num,
            self.depth,
        )

        network = TransformersWaveFunction(
            double_sites=model.n_qubits,
            physical_dim=2,
            is_complex=True,
            spin_up=(model.n_electrons + model.n_spins) // 2,
            spin_down=(model.n_electrons - model.n_spins) // 2,
            embedding_dim=self.embedding_dim,
            heads_num=self.heads_num,
            feed_forward_dim=self.feed_forward_dim,
            shared_num=self.shared_expert_num,
            routed_num=self.routed_expert_num,
            selected_num=self.selected_expert_num,
            depth=self.depth,
            ordering=+1,
        )

        return network


Model.network_dict["transformers/u1u1"] = TransformersConfig


@dataclasses.dataclass
class MlpElectronConfig:
    """
    The configuration of the MLP network with total electron number conservation.
    """

    # The hidden widths of the network
    hidden: tuple[int, ...] = (512,)

    def create(self, model: Model) -> NetworkProto:
        """
        Create a MLP network for the model.
        """
        logging.info("Hidden layer widths: %a", self.hidden)

        network = MlpWaveFunctionElectron(
            sites=model.n_qubits,
            physical_dim=2,
            is_complex=True,
            electrons=model.n_electrons,
            hidden_size=self.hidden,
            ordering=+1,
        )

        return network


Model.network_dict["mlp/u1"] = MlpElectronConfig


@dataclasses.dataclass
class TransformersElectronConfig:
    """
    The configuration of the transformers network with total electron number conservation.
    """

    # Embedding dimension
    embedding_dim: int = 512
    # Heads number
    heads_num: int = 8
    # Feedforward dimension
    feed_forward_dim: int = 2048
    # Shared expert number
    shared_expert_num: int = 1
    # Routed expert number
    routed_expert_num: int = 0
    # Selected expert number
    selected_expert_num: int = 0
    # Network depth
    depth: int = 6

    def create(self, model: Model) -> NetworkProto:
        """
        Create a transformers network for the model.
        """
        logging.info(
            "Transformers network configuration: "
            "embedding dimension: %d, "
            "number of heads: %d, "
            "feed-forward dimension: %d, "
            "shared expert number: %d, "
            "routed expert number: %d, "
            "selected expert number: %d, "
            "depth: %d",
            self.embedding_dim,
            self.heads_num,
            self.feed_forward_dim,
            self.shared_expert_num,
            self.routed_expert_num,
            self.selected_expert_num,
            self.depth,
        )

        network = TransformersWaveFunctionElectron(
            sites=model.n_qubits,
            physical_dim=2,
            is_complex=True,
            electrons=model.n_electrons,
            embedding_dim=self.embedding_dim,
            heads_num=self.heads_num,
            feed_forward_dim=self.feed_forward_dim,
            shared_num=self.shared_expert_num,
            routed_num=self.routed_expert_num,
            selected_num=self.selected_expert_num,
            depth=self.depth,
            ordering=+1,
        )

        return network


Model.network_dict["transformers/u1"] = TransformersElectronConfig
