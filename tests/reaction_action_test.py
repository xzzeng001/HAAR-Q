"""Exercise the public reaction input, actual FCIDUMP models and scientific output files."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch

from haar_q import __main__ as cli
from haar_q.algorithms.reaction import _load_reference, _staged_results


@pytest.fixture
def endpoint_input(tmp_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    job = tmp_path / "job files"
    integrals = job / "matched orbitals"
    integrals.mkdir(parents=True)
    template = (root / "examples/hamiltonians/H2.FCIDUMP").read_text()
    origin = integrals / "reference.FCIDUMP"
    origin.write_text(template)
    # Add a constant to the total Hamiltonian while keeping every molecular integral.
    rows = template.splitlines()
    scalar, *indices = rows[-1].split()
    assert indices == ["0"] * 4
    shifted = integrals / "shifted.FCIDUMP.gz"
    with gzip.open(shifted, "wt") as output:
        output.write("\n".join([*rows[:-1], f"{float(scalar) + 0.25:.12f} 0 0 0 0", ""]))
    cfg = OmegaConf.load(root / "input.yaml")
    cfg.defaults[0].method = "reaction"
    cfg.reaction = {
        "reference": "reactant",
        "endpoints": {
            "reactant": str(origin.relative_to(job)),
            "replica": str(origin.relative_to(job)),
            "product": str(shifted.relative_to(job)),
        },
        "contrasts": {"duplicate": {"reactant": -1, "replica": 1}, "energy_shift": {"product": 1, "reactant": -1}},
        "orbital_convention": "Same two ordered H2 molecular orbitals including nuclear repulsion.",
    }
    cfg.common.max_relative_step = 1
    cfg.sampling_control.seed_count = cfg.sampling_control.target_basis_size = 4
    cfg.training.optimizer_steps = 2
    cfg.options.method.reaction = {"warmup_steps": 1, "amplitude_batch_size": 2, "refinement_count": 2}
    path = job / "input.yaml"
    OmegaConf.save(cfg, path)
    return path


def test_reaction_cli_path_resolution_and_scientific_output(
    endpoint_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), "--show-input"])
    cli.main()
    effective = OmegaConf.create(capsys.readouterr().out)
    params = effective.action.params
    expected = endpoint_input.parent / "matched orbitals" / "shifted.FCIDUMP.gz"
    assert Path(params.endpoints.product) == expected
    assert Path(params.endpoints.replica).is_file()
    assert params.refinement_count == 2
    assert effective.model.params.model_path is None and effective.model.params.ref_energy is None
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), f"hydra.run.dir={run}"])
    cli.main()
    data = json.loads((run / "REACTION.json").read_text())
    assert data["network_checkpoints"] == {} and data["reference_checkpoint"] is None
    assert data["units"] == "Eh"
    assert data["reference"] == "reactant"
    assert data["orbital_convention"] == params.orbital_convention
    assert data["endpoints"]["product"] == str(expected)
    assert data["sector"] == {"norb": 2, "nelec": 2, "ms2": 0, "dimension": 4}
    (cycle,) = data["cycles"]
    assert (cycle["cycle"], cycle["basis_size"], cycle["candidate_size"], cycle["refinement_size"]) == (1, 4, 0, 0)
    assert cycle["external_residual_norms"] == dict.fromkeys(params.endpoints, 0)
    assert cycle["differences"] == pytest.approx({"duplicate": 0, "energy_shift": 0.25}, abs=1e-10)
    assert cycle["energies"]["product"] - cycle["energies"]["reactant"] == pytest.approx(0.25, abs=1e-10)
    with (run / "REACTION.tsv").open() as stream:
        tsv = {row["contrast"]: row for row in csv.DictReader(stream, delimiter="\t")}
    assert set(tsv) == set(data["contrasts"])
    for name, row in tsv.items():
        assert (row["cycle"], row["basis"]) == ("1", "4")
        assert float(row["delta_Eh"]) == pytest.approx(cycle["differences"][name], abs=1e-12)
        assert float(row["delta_kcal_per_mol"]) == pytest.approx(cycle["differences"][name] * 627.509474, abs=1e-8)


def test_reaction_cli_rejects_mismatched_fcidump_sector(
    endpoint_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = OmegaConf.load(endpoint_input)
    mismatch = endpoint_input.parent / "one electron.FCIDUMP"
    mismatch.write_text(" &FCI NORB=2,NELEC=1,MS2=1,\n &END\n 0.0 0 0 0 0\n")
    cfg.reaction.endpoints.product = mismatch.name
    OmegaConf.save(cfg, endpoint_input)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    run = tmp_path / "rejected"
    monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), f"hydra.run.dir={run}"])
    with pytest.raises(ValueError, match=r"All endpoints must match \(NORB, NELEC, MS2\)"):
        cli.main()
    assert not (run / "REACTION.json").exists()
    assert not (run / "REACTION.tsv").exists()


def test_vmc_checkpoint_roundtrip_through_saved_endpoint(
    endpoint_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = endpoint_input.parent / "trained"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "haar-q",
            "-i",
            str(endpoint_input),
            "method=vmc",
            "files.fcidump=matched orbitals/reference.FCIDUMP",
            f"hydra.run.dir={source}",
        ],
    )
    with pytest.raises(SystemExit) as completed:
        cli.main()
    assert completed.value.code == 0
    checkpoint = torch.load(source / "data.pth", map_location="cpu", weights_only=True)
    assert checkpoint["sector"] == (2, 2, 0)
    assert checkpoint["network_config"] == {"name": "mlp/u1u1", "params": {"hidden": [16]}}
    capsys.readouterr()
    cfg = OmegaConf.load(endpoint_input)
    cfg.reaction.reference_checkpoint = "trained/data.pth"
    cfg.options.method.reaction.save_networks = True
    cfg.options.method.reaction.save_snapshots = True
    cfg.options.method.reaction.warmup_steps = 0
    cfg.training.learning_rate = 0
    OmegaConf.save(cfg, endpoint_input)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), "--show-input"])
    cli.main()
    effective = OmegaConf.create(capsys.readouterr().out)
    assert effective.action.params.reference_checkpoint == str(source / "data.pth")
    final_weights = checkpoint["network"]
    for label in ("initial", "reused"):
        run = tmp_path / label
        monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), f"hydra.run.dir={run}"])
        cli.main()
        payload = json.loads((run / "REACTION.json").read_text())
        assert set(payload["network_checkpoints"]) == set(cfg.reaction.endpoints)
        state = torch.load(run / payload["snapshots"][0], weights_only=True, map_location="cpu")
        assert len(state["reference_checkpoint_sha256"]) == 64
        assert state["reference_checkpoint_sha256"] == payload["reference_checkpoint_sha256"]
        for rel in payload["network_checkpoints"].values():
            endpoint = torch.load(run / rel, map_location="cpu", weights_only=True)
            assert endpoint["network"].keys() == final_weights.keys()
            for key, tensor in final_weights.items():
                torch.testing.assert_close(tensor, endpoint["network"][key], atol=0, rtol=0)
        cfg.reaction.reference_checkpoint = str(run / payload["network_checkpoints"]["replica"])
        OmegaConf.save(cfg, endpoint_input)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    report = (run / "REACTION.json").read_bytes()
    with pytest.raises(ValueError, match="fresh output directory"):
        cli.main()
    assert (run / "REACTION.json").read_bytes() == report


def test_reference_checkpoint_rejects_incompatible_network(
    endpoint_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = OmegaConf.load(endpoint_input)
    cfg.reaction.reference_checkpoint = "incompatible.pth"
    OmegaConf.save(cfg, endpoint_input)
    torch.save({"network": {"bad_weight": torch.ones(1)}}, endpoint_input.parent / "incompatible.pth")
    run = tmp_path / "wrong-network"
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(sys, "argv", ["haar-q", "-i", str(endpoint_input), f"hydra.run.dir={run}"])
    with pytest.raises(ValueError, match="incompatible"):
        cli.main()
    assert not (run / "REACTION.json").exists()


def test_legacy_vmc_sidecar_detects_same_shape_architecture_change(tmp_path: Path) -> None:
    sidecar = tmp_path / ".hydra"
    sidecar.mkdir()
    config = OmegaConf.create({"network": {"name": "transformers/u1u1", "params": {"heads_num": 4}}})
    OmegaConf.save(config, sidecar / "config.yaml")
    path = tmp_path / "data.pth"
    torch.save({"network": {"weight": torch.ones(3)}}, path)
    assert _load_reference(path, config.network, (2, 2, 0))["weight"].shape == (3,)
    # Attention head count changes the forward pass even when the tensor shapes match.
    config.network.params.heads_num = 2
    with pytest.raises(ValueError, match="architecture is incompatible"):
        _load_reference(path, config.network, (2, 2, 0))


def test_publication_failure_leaves_no_partial_network_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Path.rename

    def fail_table_publish(source: Path, target: Path) -> Path:
        if target == tmp_path / "REACTION.tsv":
            raise OSError("simulated publication failure")
        return original(source, target)

    monkeypatch.setattr(Path, "rename", fail_table_publish)
    with pytest.raises(OSError, match="simulated publication failure"), _staged_results(tmp_path) as stage:
        (stage / "REACTION_NETWORKS").mkdir()
        (stage / "REACTION.tsv").touch()
        (stage / "REACTION.json").touch()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", ["independent", "union"])
def test_snapshot_from_public_input_matches_report(
    mode: str, endpoint_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / mode
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "haar-q",
            "-i",
            str(endpoint_input),
            f"options.method.reaction.support_mode={mode}",
            "options.method.reaction.support_cap=2",
            "options.method.reaction.save_snapshots=true",
            f"hydra.run.dir={run}",
        ],
    )
    cli.main()
    data = json.loads((run / "REACTION.json").read_text())
    (snapshot,) = data["snapshots"]
    state = torch.load(run / snapshot, weights_only=True, map_location="cpu")
    assert state["format"] == "haar-q-reaction-snapshot-v1"
    assert state["sector"] == data["sector"]
    assert state["cycle"] == 1 and data["training_wall_seconds"] > 0
    for name, endpoint in state["endpoints"].items():
        assert len(endpoint["basis"]) == data["cycles"][0]["support_sizes"][name] == 2
        assert endpoint["energy_Eh"] == data["cycles"][0]["energies"][name]
        assert torch.linalg.vector_norm(endpoint["amplitudes"]).item() == pytest.approx(1)
        assert endpoint["sha256"] == hashlib.sha256(Path(endpoint["fcidump"]).read_bytes()).hexdigest()
