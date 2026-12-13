"""The PSII packaged inputs must contain a complete open-shell reference."""

from pathlib import Path

import pytest
import yaml

from haar_q.models.fcidump import _load_integrals


@pytest.mark.parametrize("name,n,nel", [("input", 35, 44), ("extended", 73, 112)])
def test_psii_mn_occupations(name: str, n: int, nel: int) -> None:
    folder = Path(__file__).resolve().parents[1] / "examples/psii"
    cfg = yaml.safe_load((folder / f"{name}.yaml").read_text(encoding="utf-8"))
    sector, _ = _load_integrals(folder / cfg["files"]["fcidump"], headonly=True)
    assert sector == (n, nel, 0)
    assert cfg["sampling_control"]["target_basis_size"] >= 3432
    options = cfg["options"]
    assert options["ansatz"]["spin_backflow"]["twice_spin"] == 0
    ref = options["ansatz"]["spin_backflow"]["reference_occupation"]
    assert len(ref) == n and ref[15:29] == "aaaabbbaaabbbb"
    refs = [r["occupation"] for r in options["method"]["haar"]["initial_references"]]
    assert refs == [ref, ref.translate(str.maketrans("ab", "ba"))]
    assert ref.count("a") == ref.count("b") == 7
    assert ref.count("2") == (nel - 14) // 2
    assert (374 - nel) // 2 == (165 if n == 35 else 131)
    if n == 73:
        proposal = options["ansatz"]["spin_backflow"]["proposal_occupation"]
        assert sorted(proposal) == sorted(ref)
        assert [i for i, (x, y) in enumerate(zip(ref, proposal, strict=True), 1) if x != y] == [25, 50]
