"""Installed transfer contract and optional native conformance runs."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import pytest
from rdkit import Chem

pytest.importorskip("caddforge.host", reason="Published Core without the Host API")
from caddforge.host.conformance import (
    Client,
    check_descriptor,
    check_review,
    check_results,
)


def _upload(client: Client, smiles: str, count: int = 1) -> list[str]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    data = ((Chem.MolToMolBlock(mol) + "$$$$\n") * count).encode()
    return [
        client.call(
            "upload",
            data=base64.b64encode(data).decode(),
            suffix=".sdf",
            sha256=hashlib.sha256(data).hexdigest(),
        )["handle"]
    ]


def test_transfer_contract(tmp_path: Path) -> None:
    client = Client(
        sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(tmp_path / "state")}
    )
    tool = check_descriptor(client, "qm/transfer-free-energy")
    assert [p["semantics"]["role"] for p in tool["inputs"]] == ["ligand", "solvent"]
    assert tool["outputs"][0]["semantics"]["unit"] == "kcal/mol"
    assert tool["outputs"][1]["semantics"]["format"] == "zip"
    assert tool["schema"]["properties"]["cosmo_backend"]["enum"] == ["dft", "xtb"]
    assert {"backend", "xtb_path", "cache_dir", "workdir"}.isdisjoint(
        tool["spec"]["editable"]
    )
    inputs = {"ligand": _upload(client, "C"), "solvent": _upload(client, "CCO")}
    draft = dict(
        tool=tool["id"], descriptor=tool["descriptor_fingerprint"], inputs=inputs
    )
    for extra in ({}, {"solvent_density_g_ml": 0}):
        assert client.request(
            "validate", **draft, settings={"standard_state": "c", **extra}
        )["fields"]
    multiple = {**draft, "inputs": {**inputs, "ligand": _upload(client, "C", 2)}}
    assert client.request("validate", **multiple)["fields"][0]["loc"] == [
        "inputs",
        "ligand",
        0,
    ]
    no_xtb = Client(
        sys.executable,
        {
            **os.environ,
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
            "PATH": str(tmp_path),
        },
    )
    assert no_xtb.request("validate", **draft, settings={"cosmo_backend": "xtb"})[
        "fields"
    ]
    assert (
        no_xtb.request("review", **draft, settings={"cosmo_backend": "dft"})["error"]
        == "local_not_ready"
    )
    check_review(client, tool, inputs, {"cosmo_backend": "dft", "standard_state": "x"})


@pytest.mark.parametrize(
    "method", ["dft", "xtb"] if os.environ.get("QM_NATIVE_TESTS") == "1" else []
)
@pytest.mark.parametrize("optimize", [True, False])
def test_native(tmp_path: Path, method: str, optimize: bool) -> None:
    client = Client(
        sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(tmp_path / "state")}
    )
    tool = check_descriptor(client, "qm/transfer-free-energy")
    inputs = {"ligand": _upload(client, "C"), "solvent": _upload(client, "CCO")}
    settings = {
        "cosmo_backend": method,
        "standard_state": "c",
        "temperature_K": 298.15,
        "solvent_density_g_ml": 0.789,
        "basis": "def2-TZVP" if optimize else "sto-3g",
        "do_geomopt": optimize,
    }
    review = check_review(client, tool, inputs, settings)
    job = client.call(
        "submit",
        key="native",
        review=review["review"],
        fingerprint=review["fingerprint"],
    )["job"]
    for _ in range(300):
        status = client.call("status", job=job)["status"]
        if status not in ("PENDING", "RUNNING"):
            break
        time.sleep(1)
    assert status == "COMPLETED", client.call("logs", job=job)
    page = client.call("results", job=job)
    assert page["snapshot"] == review["snapshot"]
    artifacts = {}
    for row in page["rows"]:
        if row["kind"] == "artifact":
            if row["name"] == "cosmo_surfaces_dir":
                assert not row["available"]
                continue
            asset = row["asset"]
            data = base64.b64decode(
                client.call("download", handle=asset["handle"])["data"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
            artifacts[row["name"]] = data
    check_results(
        client, job, review["snapshot"], {**artifacts, "cosmo_surfaces_dir": None}
    )
    report = json.loads(artifacts["results_json"])
    assert report["basis"] == (
        ("def2-SVP" if optimize else "sto-3g") if method == "dft" else None
    )
    assert report["compute_backend"] == "local"
    for key in (
        "cosmo_backend",
        "standard_state",
        "temperature_K",
        "solvent_density_g_ml",
    ):
        assert report[key] == settings[key]
    assert (
        report["direction"] == "water_to_organic"
        and report["reference"] == "pure_component"
    )
    assert report["delta_g_kcal_mol"] == pytest.approx(
        report["g_org_kcal_mol"] - report["g_water_kcal_mol"] + 0.694972858, abs=1e-6
    )
    with ZipFile(io.BytesIO(artifacts["cosmo_surfaces_zip"])) as package:
        assert set(package.namelist()) == {
            "ligand-1.cosmo",
            "solvent.cosmo",
            "water.cosmo",
        }
        assert {
            n: hashlib.sha256(package.read(n)).hexdigest() for n in package.namelist()
        } == report["surface_sha256"]


@pytest.mark.parametrize("method", ["dft", "xtb"])
@pytest.mark.parametrize(
    ("state", "expected"), [("x", -0.592484950), ("c", 0.102487908)]
)
def test_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    state: str,
    expected: float,
) -> None:
    """Independent expectation for ln gamma = 1 in water and 0 in ethanol."""
    from cadd_qm.cosmors.engine import CosmoRSEngine
    from cadd_qm.cosmors.workflow import CosmoRSConfig, CosmoRSWorkflow

    for name, smiles in (("ligand", "C"), ("solvent", "CCO")):
        Chem.MolToMolFile(
            Chem.AddHs(Chem.MolFromSmiles(smiles)), str(tmp_path / (name + ".sdf"))
        )
    config = CosmoRSConfig(
        ligand_sdf=tmp_path / "ligand.sdf",
        solvent_sdf=tmp_path / "solvent.sdf",
        standard_state=state,
        solvent_density_g_ml=0.789,
        cosmo_backend=method,
    )
    engine = CosmoRSEngine(
        ligand_sdf=config.ligand_sdf,
        solvent_sdf=config.solvent_sdf,
        standard_state=state,
        solvent_density_g_ml=0.789,
        cosmo_backend=method,
        workdir=tmp_path,
        cache_dir=tmp_path,
    )

    def surface(role: str) -> Path:
        folder = tmp_path / role
        folder.mkdir()
        target = folder / "same.cosmo"
        target.write_text(role)
        return target

    engine.water_cosmo = surface("water")
    engine.solvent_cosmo = surface("organic")
    ligand = surface("ligand")
    monkeypatch.setattr(
        engine, "_cosmo_for_ligand_conformers", lambda: ([ligand], [0.0])
    )
    monkeypatch.setattr(
        engine,
        "_mu_infinite_dilution",
        lambda solvent, solute: 2478.9570296 if solvent == engine.water_cosmo else 0.0,
    )
    transfer = engine.run_transfer()
    assert transfer.delta_g_kcal_mol == pytest.approx(expected, abs=1e-8)
    workflow = CosmoRSWorkflow(config)
    payload = workflow._result_payload(
        transfer, tmp_path / "output", tmp_path / "files.zip", "local"
    )
    assert payload["standard_state"] == state and payload["cosmo_backend"] == method
    with ZipFile(tmp_path / "files.zip") as package:
        assert package.read(payload["solvent_cosmo_file"]) == b"organic"
        assert package.read(payload["water_cosmo_file"]) == b"water"
        assert package.read(payload["solute_cosmo_files"][0]) == b"ligand"
    ligand.unlink()
    with pytest.raises(FileNotFoundError):
        workflow._result_payload(
            transfer, tmp_path / "output", tmp_path / "bad.zip", "local"
        )


@pytest.mark.parametrize("role", ["ligand", "solvent"])
def test_explicit_atoms_required(role: str, tmp_path: Path) -> None:
    from cadd_qm.host import inspect_input

    path = tmp_path / "implicit.sdf"
    path.write_text(Chem.MolToMolBlock(Chem.MolFromSmiles("CCO")) + "$$$$\n")
    with pytest.raises(ValueError, match="Explicit hydrogens"):
        inspect_input(role, path, 0, {})


def test_pipeline_outputs(tmp_path: Path) -> None:
    from caddforge.core.job import JobStatus
    from caddforge.core.result import Result
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.spec import PipelineSpec, PipelineStageSpec
    from cadd_qm.tool import TransferFreeEnergyTool

    stage = PipelineStageSpec(id="qm", tool="qm/transfer-free-energy")
    executor = PipelineExecutor(PipelineSpec(stages=[stage]))
    paths = {
        key: tmp_path / key
        for key in ("results_json", "cosmo_surfaces_dir", "cosmo_surfaces_zip")
    }
    result = Result(
        job_id="example",
        tool_name="transfer-free-energy",
        status=JobStatus.COMPLETED,
        paths=paths,
    )
    artifacts = executor._artifacts_from_result(stage, result, TransferFreeEnergyTool())
    assert {name: a.path for name, a in artifacts.items()} == paths


def test_solvent_embedding_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cadd_qm.cosmors.engine import AllChem, CosmoRSEngine

    path = tmp_path / "explicit.sdf"
    Chem.MolToMolFile(Chem.AddHs(Chem.MolFromSmiles("C")), str(path))
    engine = CosmoRSEngine(
        ligand_sdf=path, solvent_sdf=path, workdir=tmp_path, cache_dir=tmp_path
    )
    before = engine.ligand_rdkit
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *args, **kwargs: [])
    with pytest.raises(ValueError, match="solvent"):
        engine._create_conformers(engine.solvent_rdkit)
    assert engine.ligand_rdkit is before
