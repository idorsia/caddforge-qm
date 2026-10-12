import json
from pathlib import Path

import pytest
import sys


def _write_stub_sdf(path: Path) -> None:
    path.write_text(
        """
  RDKit          2D

  0  0  0  0  0  0  0  0  0  0999 V2000
M  END
""".strip()
    )


def _load_workflow_modules():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    pytest.importorskip("pyscf")
    pytest.importorskip("rdkit")
    pytest.importorskip("pyocl")
    pytest.importorskip("opencosmorspy")
    from cadd_qm.cosmors.workflow import CosmoRSConfig, CosmoRSWorkflow

    return CosmoRSConfig, CosmoRSWorkflow


def test_prepare_job_writes_metadata(tmp_path: Path) -> None:
    CosmoRSConfig, CosmoRSWorkflow = _load_workflow_modules()

    ligand = tmp_path / "ligand.sdf"
    solvent = tmp_path / "solvent.sdf"
    _write_stub_sdf(ligand)
    _write_stub_sdf(solvent)

    config = CosmoRSConfig(
        ligand_sdf=ligand,
        solvent_sdf=solvent,
        run_directory=tmp_path / "run",
    )
    workflow = CosmoRSWorkflow(config)

    job = workflow.prepare_job()

    assert job.run_directory is not None
    metadata_path = job.run_directory / "metadata.json"
    config_path = job.run_directory / "config.json"
    assert metadata_path.exists()
    assert config_path.exists()
    saved = json.loads(metadata_path.read_text())
    assert saved["tool_name"] == workflow.tool_name
    assert saved["metadata"]["section"] == workflow.section
    assert saved["metadata"]["standard_state"] == config.standard_state


def test_requires_density_for_molar_standard_state(tmp_path: Path) -> None:
    CosmoRSConfig, _ = _load_workflow_modules()

    ligand = tmp_path / "ligand.sdf"
    solvent = tmp_path / "solvent.sdf"
    _write_stub_sdf(ligand)
    _write_stub_sdf(solvent)

    with pytest.raises(ValueError):
        CosmoRSConfig(
            ligand_sdf=ligand,
            solvent_sdf=solvent,
            standard_state="c",
        )


def test_example_dict_contains_required_fields() -> None:
    CosmoRSConfig, _ = _load_workflow_modules()
    example = CosmoRSConfig.example_dict()
    for key in ("ligand_sdf", "solvent_sdf", "cosmo_backend", "standard_state", "random_seed"):
        assert key in example


def test_entry_points_declared() -> None:
    content = Path("pyproject.toml").read_text()
    assert "qm-transfer-free-energy" in content
    assert "qm-cosmo-rs" not in content


def test_primary_tool_properties() -> None:
    from cadd_qm.tool import TransferFreeEnergyTool

    tool = TransferFreeEnergyTool()
    assert tool.name == "transfer-free-energy"
    assert tool.section == "qm"
