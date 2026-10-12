"""Workflow wiring for COSMO-RS transfer free energy calculations."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from .engine import CosmoRSEngine, CosmoRSTransfer, DEFAULT_CACHE_ROOT

logger = logging.getLogger(__name__)


class CosmoRSConfig(BaseConfig):
    """Validated configuration for COSMO-RS workflows."""

    ligand_sdf: Path = Field(..., description="Path to the ligand SDF file.")
    solvent_sdf: Path = Field(..., description="Path to the solvent SDF file.")
    n_confs: int = Field(1, ge=1, description="Number of conformers to generate.")
    basis: str = Field("def2-TZVP", description="Basis set for DFT calculations.")
    xc: str = Field("BP86", description="Exchange-correlation functional.")
    par_model: str = Field("default_turbomole", description="COSMO-RS parameter model to use.")
    do_geomopt: bool = Field(True, description="Optimize geometries before single-point calculations.")
    temperature_K: float = Field(298.15, gt=0, description="Temperature in Kelvin.")
    pressure_bar: float = Field(1.0, gt=0, description="Pressure in bar.")
    workdir: Path | None = Field(
        default=None,
        description="Optional scratch directory. Defaults to <run_dir>/workdir if not provided.",
    )
    cache_dir: Path | None = Field(
        default=None,
        description="Cache directory for COSMO surface reuse. Defaults to ~/.cache/caddforge/qm/cosmors.",
    )
    do_spin_probe: bool = Field(False, description="Probe multiple spin states to pick the lowest-energy multiplicity.")
    standard_state: str = Field(
        "x", description="Standard state convention: 'x' (mole-fraction/Raoult) or 'c' (1 mol/L molarity)."
    )
    random_seed: int | None = Field(
        42,
        description="Seed for stochastic components (conformer generation, embeddings). None disables deterministic seeding.",
        ge=0,
    )
    solvent_density_g_ml: float | None = Field(
        default=None,
        gt=0,
        description="Density of the organic solvent in g/mL (required if standard_state='c').",
    )
    cosmo_backend: str = Field("dft", description="Electronic structure backend for COSMO surfaces: 'dft' or 'xtb'.")
    xtb_path: str = Field("xtb", description="Path to the xTB executable when backend='xtb'.")
    verbose: bool = Field(True, description="Enable verbose logging inside the engine.")

    @model_validator(mode="after")
    def _validate_paths_and_choices(self) -> "CosmoRSConfig":
        if self.standard_state not in {"x", "c"}:
            raise ValueError("standard_state must be either 'x' or 'c'.")
        if self.cosmo_backend not in {"dft", "xtb"}:
            raise ValueError("cosmo_backend must be 'dft' or 'xtb'.")
        if self.standard_state == "c" and self.solvent_density_g_ml is None:
            raise ValueError("solvent_density_g_ml is required when using the molarity standard state ('c').")
        if not self.ligand_sdf.exists():
            raise ValueError(f"Ligand SDF file not found: {self.ligand_sdf}")
        if not self.solvent_sdf.exists():
            raise ValueError(f"Solvent SDF file not found: {self.solvent_sdf}")
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "ligand_sdf": "ligand.sdf",
                "solvent_sdf": "octanol.sdf",
                "n_confs": 3,
                "basis": "def2-TZVP",
                "xc": "BP86",
                "par_model": "default_turbomole",
                "do_geomopt": True,
                "temperature_K": 298.15,
                "standard_state": "x",
                "random_seed": 42,
                "cosmo_backend": "dft",
                "xtb_path": "xtb",
            }
        )
        return example


class CosmoRSWorkflow(Workflow):
    """Workflow that orchestrates transfer free energy calculations via COSMO-RS."""

    tool_name = "transfer-free-energy"
    section = "qm"

    def __init__(self, config: CosmoRSConfig, backend_name: str | None = None):
        self.config = config
        self.backend_name = backend_name or config.backend or "local"

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        date_folder = datetime.utcnow().date().isoformat()
        return Path("runs") / date_folder / job_id

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            backend=self.backend_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "backend": self.backend_name,
                "standard_state": self.config.standard_state,
                "cosmo_backend": self.config.cosmo_backend,
                "par_model": self.config.par_model,
            },
        )

        self._write_config(run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def _write_config(self, run_dir: Path) -> None:
        config_path = run_dir / "config.json"
        config_path.write_text(json.dumps(self.config.model_dump(), indent=2, default=str), encoding="utf-8")

    def _configure_logging(self, run_dir: Path) -> logging.Logger:
        log_path = run_dir / "stdout.log"
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)

        tool_logger = logging.getLogger("cadd_qm.cosmors")
        tool_logger.setLevel(logging.INFO if self.config.verbose else logging.WARNING)
        tool_logger.handlers.clear()
        tool_logger.addHandler(handler)
        tool_logger.propagate = False
        return tool_logger

    def _result_payload(self, transfer: CosmoRSTransfer, cosmo_dir: Path) -> dict[str, Any]:
        copied_paths = {
            "solute_cosmo_files": [str(cosmo_dir / path.name) for path in transfer.solute_cosmos],
            "solvent_cosmo_file": str(cosmo_dir / transfer.solvent_cosmo.name),
            "water_cosmo_file": str(cosmo_dir / transfer.water_cosmo.name),
        }
        return {
            "delta_g_kcal_mol": transfer.delta_g_kcal_mol,
            "g_water_kcal_mol": transfer.g_water_kcal_mol,
            "g_org_kcal_mol": transfer.g_org_kcal_mol,
            "standard_state": transfer.standard_state,
            "cosmo_backend": transfer.cosmo_backend,
            "n_conformers": transfer.n_conformers,
            "deltaE_J": transfer.deltaE_J,
            **copied_paths,
        }

    def _copy_cosmo_files(self, transfer: CosmoRSTransfer, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in [transfer.water_cosmo, transfer.solvent_cosmo, *transfer.solute_cosmos]:
            if src.is_file():
                shutil.copy2(src, dest_dir / src.name)

    def run(self, job: Job) -> Result:
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        tool_logger = self._configure_logging(run_dir)
        started_at = datetime.utcnow()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        results_json_path = results_dir / "results.json"
        cosmo_dir = results_dir / "cosmo_surfaces"
        result_obj: Result | None = None
        error: Exception | None = None

        try:
            engine = CosmoRSEngine(
                ligand_sdf=self.config.ligand_sdf,
                solvent_sdf=self.config.solvent_sdf,
                n_confs=self.config.n_confs,
                basis=self.config.basis,
                xc=self.config.xc,
                par_model=self.config.par_model,
                do_geomopt=self.config.do_geomopt,
                temperature_K=self.config.temperature_K,
                pressure_bar=self.config.pressure_bar,
                workdir=self.config.workdir or run_dir / "workdir",
                cache_dir=self.config.cache_dir or DEFAULT_CACHE_ROOT,
                do_spin_probe=self.config.do_spin_probe,
                standard_state=self.config.standard_state,
                solvent_density_g_ml=self.config.solvent_density_g_ml,
                cosmo_backend=self.config.cosmo_backend,
                xtb_path=self.config.xtb_path,
                verbose=self.config.verbose,
                logger=tool_logger,
                random_seed=self.config.random_seed,
            )
            transfer = engine.run_transfer()
            self._copy_cosmo_files(transfer, cosmo_dir)
            payload = self._result_payload(transfer, cosmo_dir)
            results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            status = JobStatus.COMPLETED
            metrics: dict[str, float | int | str] = {
                "delta_g_kcal_mol": transfer.delta_g_kcal_mol,
                "g_water_kcal_mol": transfer.g_water_kcal_mol,
                "g_org_kcal_mol": transfer.g_org_kcal_mol,
                "n_conformers": transfer.n_conformers,
                "random_seed": self.config.random_seed if self.config.random_seed is not None else "none",
                "cosmo_backend": self.config.cosmo_backend,
            }
            paths = {"results_json": results_json_path, "cosmo_surfaces_dir": cosmo_dir}
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=status,
                metrics=metrics,
                paths=paths,
                extra=payload,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            error = exc
            logger.exception("COSMO-RS workflow failed: %s", exc)
            status = JobStatus.FAILED
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=status,
                metrics={},
                paths={},
                extra={"error": str(exc)},
            )

        job.metadata.update(
            {
                "standard_state": self.config.standard_state,
                "compute_backend": job.backend,
                "n_conformers": getattr(result_obj, "metrics", {}).get("n_conformers", self.config.n_confs),
                "ligand_sdf": str(self.config.ligand_sdf),
                "solvent_sdf": str(self.config.solvent_sdf),
                "random_seed": self.config.random_seed,
                "cosmo_backend": self.config.cosmo_backend,
            }
        )

        finished_at = datetime.utcnow()
        job.finished_at = finished_at
        job.status = result_obj.status if result_obj else JobStatus.FAILED
        job.save_metadata(run_dir / "metadata.json")
        update_status(job.id, job.status, finished_at=finished_at, registry_path=self.config.registry_path)

        if result_obj is not None:
            result_obj.save(results_dir / "result_record.json")

        if error:
            raise error

        return result_obj
