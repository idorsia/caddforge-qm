"""COSMO-RS workflow engine adapted for CADDForge."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
import subprocess
import tempfile
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyocl
from caddforge.core.filesystem import copy_verified
from opencosmorspy import COSMORS as OpenCOSMORS
from pyscf import dft, gto
from pyscf.geomopt import geometric_solver
from pyscf.solvent.cosmors import write_cosmo_file
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from ._quiet_pyscf import suppress_pyscf_logs

warnings.filterwarnings(
    "ignore",
    message=r"Since PySCF-2\.3, B3LYP.*",
    category=UserWarning,
    module=r"pyscf\.dft\.libxc",
)


DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "caddforge" / "qm" / "cosmors"


@dataclass
class CosmoRSTransfer:
    """Structured output for a COSMO-RS calculation."""

    delta_g_kcal_mol: float
    g_water_kcal_mol: float
    g_org_kcal_mol: float
    standard_state: str
    n_conformers: int
    cosmo_backend: str
    solvent_cosmo: Path
    water_cosmo: Path
    solute_cosmos: list[Path]
    deltaE_J: list[float]


class CosmoRSEngine:
    """Compute transfer free energies ΔG_tr(H2O → organic) with COSMO-RS."""

    R = 8.314462618  # J/(mol·K)
    J_PER_KCAL = 4184.0
    JMOL_PER_HARTREE = 2625499.62  # 1 Hartree in J/mol

    def __init__(
        self,
        ligand_sdf: Path,
        solvent_sdf: Path,
        *,
        n_confs: int = 1,
        basis: str = "def2-TZVP",
        xc: str = "BP86",
        par_model: str = "default_turbomole",
        do_geomopt: bool = True,
        temperature_K: float = 298.15,
        pressure_bar: float = 1.0,
        workdir: Path | None = None,
        cache_dir: Path | None = None,
        do_spin_probe: bool = False,
        standard_state: str = "x",
        solvent_density_g_ml: float | None = None,
        cosmo_backend: str = "dft",
        xtb_path: str = "xtb",
        verbose: bool = True,
        logger: logging.Logger | None = None,
        random_seed: int | None = 42,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.verbose = verbose
        self.T = float(temperature_K)
        self.pressure = float(pressure_bar)
        self.par_model = par_model
        self.do_geomopt = do_geomopt
        self.ligand_sdf = Path(ligand_sdf)
        self.solvent_sdf = Path(solvent_sdf)
        self.n_confs = max(1, int(n_confs))
        self.basis = basis
        self.xc = xc
        self.do_spin_probe = do_spin_probe
        self.standard_state = standard_state
        self.solvent_density_g_ml = solvent_density_g_ml
        self.cosmo_backend = cosmo_backend.lower()
        self.xtb_path = xtb_path
        self.random_seed = random_seed if random_seed is None else int(random_seed)

        if self.standard_state not in {"x", "c"}:
            raise ValueError("standard_state must be 'x' (mole-fraction) or 'c' (molarity).")
        if self.cosmo_backend not in {"dft", "xtb"}:
            raise ValueError("COSMO backend must be 'dft' or 'xtb'.")
        if not self.ligand_sdf.exists():
            raise FileNotFoundError(f"Ligand SDF not found: {self.ligand_sdf}")
        if not self.solvent_sdf.exists():
            raise FileNotFoundError(f"Solvent SDF not found: {self.solvent_sdf}")

        self.cache_dir = cache_dir or DEFAULT_CACHE_ROOT
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_index_path = self.cache_dir / "cosmo_file_map.pkl"

        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="cosmors_"))
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.ligand_rdkit: Chem.rdchem.Mol = self._create_rdkit_mol(self.ligand_sdf)
        self.solvent_rdkit: Chem.rdchem.Mol = self._create_rdkit_mol(self.solvent_sdf)

        self.solvent_cosmo: Path | None = None
        self.water_cosmo: Path | None = None

    def _log(self, msg: str, level: str = "info") -> None:
        if not self.verbose:
            return
        if not hasattr(self.logger, level):
            raise ValueError(f"Unsupported log level '{level}'.")
        log_fn = getattr(self.logger, level)
        log_fn(msg)

    @staticmethod
    def _geom_hash(rdkit_mol: Chem.rdchem.Mol, conf_id: int = 0) -> str:
        conf = rdkit_mol.GetConformer(int(conf_id))
        coords = []
        for i in range(rdkit_mol.GetNumAtoms()):
            pt = conf.GetAtomPosition(i)
            coords.extend((round(pt.x, 1), round(pt.y, 1), round(pt.z, 1)))
        raw = json.dumps(coords, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha1(raw).hexdigest()[:12]

    def _get_compound_identifier(self, rdkit_molecule: Chem.rdchem.Mol, conf_id: int = 0) -> str:
        geom_hash = self._geom_hash(rdkit_molecule, conf_id)
        smiles = Chem.MolToSmiles(rdkit_molecule)  # type: ignore[arg-type]
        idcode = pyocl.convert.smiles_to_idcode(smiles)
        return (f"{self.cosmo_backend}-{idcode}-{geom_hash}-{self.xc}-{self.basis}"
                f"-opt{self.do_geomopt}-probe{self.do_spin_probe}")

    def _store_cosmo(
        self,
        rdkit_molecule: Chem.rdchem.Mol,
        cosmo_file: Path,
        *,
        conf_id: int = 0,
        energy: Optional[float] = None,
    ) -> None:
        try:
            identifier = self._get_compound_identifier(rdkit_molecule, conf_id)
        except ValueError:
            return

        try:
            cosmo_map = pickle.load(open(self.cache_index_path, "rb"))
        except Exception:
            cosmo_map = {}

        if identifier in cosmo_map:
            return

        new_cosmo_file = self.cache_dir / f"{uuid.uuid4()}.cosmo"
        copy_verified(cosmo_file, new_cosmo_file)
        cosmo_map[identifier] = (new_cosmo_file.name, float(energy) if energy is not None else None)
        pickle.dump(cosmo_map, open(self.cache_index_path, "wb"))

    def _load_cosmo(
        self, rdkit_molecule: Chem.rdchem.Mol, conf_id: int = 0
    ) -> Optional[tuple[Path, Optional[float]]]:
        if not self.cache_index_path.exists():
            return None
        try:
            cosmo_map = pickle.load(open(self.cache_index_path, "rb"))
        except Exception as exc:
            self._log(f"Failed to open COSMO file map: {exc}", "warning")
            return None
        try:
            identifier = self._get_compound_identifier(rdkit_molecule, conf_id)
        except ValueError:
            return None
        try:
            cosmo_file_name, energy = cosmo_map[identifier]
            return self.cache_dir / cosmo_file_name, energy
        except KeyError:
            return None

    @staticmethod
    def _create_rdkit_mol(sdf_file: Path) -> Chem.rdchem.Mol:
        mol = Chem.MolFromMolFile(str(sdf_file), removeHs=False)  # type: ignore[arg-type]
        if mol is None:
            raise ValueError(f"RDKit molecule from {sdf_file} is None.")
        return mol
    
    def _create_conformers_pyocl(self, mol: Chem.rdchem.Mol, n_conf: int) -> tuple[Chem.rdchem.Mol, list[int]]:
        stereo_mol = pyocl.convert.rdkit_to_stereo_molecule(mol)
        pyocl.bindings.AtomAssembler(stereo_mol.get_instance()).addImplicitHydrogens()
        confgen = pyocl.chem.conf.ConformerSetGenerator(max_nr_confs=n_conf)  # type: ignore
        conformer_set = confgen.generate_conformer_set(stereo_mol)
        ranked_confs = conformer_set.sort_by_likelihood()
        rdkit_mols_no_h = [pyocl.convert.stereo_molecule_to_rdkit(c.to_molecule()) for c in ranked_confs]
        rdkit_mols = [Chem.AddHs(m, addCoords=True) for m in rdkit_mols_no_h]

        if not rdkit_mols or len(rdkit_mols) == 0:
            raise(ValueError("Failed to create conformers for molecule"))
        
        base = Chem.Mol(rdkit_mols[0])
        base.RemoveAllConformers()
        ref = rdkit_mols[0]

        for i, m in enumerate(rdkit_mols):
            if m.GetNumAtoms() != ref.GetNumAtoms():
                raise ValueError(f"Atom count mismatch at index {i}")
            for conf in m.GetConformers():
                new_conf = Chem.Conformer(conf)
                _ = base.AddConformer(new_conf, assignId=True)

        ids = [conf.GetId() for conf in base.GetConformers()]
        return base, ids

    def _create_conformers(self, mol: Chem.rdchem.Mol, n: Optional[int] = None) -> list[int]:
        n_conf = n or self.n_confs
        ids = AllChem.EmbedMultipleConfs(
            mol,
            numConfs=n_conf * 10,
            randomSeed=self.random_seed if self.random_seed is not None else -1,
        )  # type: ignore[arg-type]
        if len(ids) == 0:  # Confgen might fail for macrocycles
            self._log(f"No RDKit conformers generated. Falling back to pyocl.", level="info")
            if mol is not self.ligand_rdkit:
                raise ValueError("Cannot generate solvent conformers")
            mol, ids = self._create_conformers_pyocl(mol, n_conf * 200)
            self.ligand_rdkit = mol
            self._log(f"Generated {len(ids)} conformers with pyocl")
        try:
            result = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0)  # type: ignore[arg-type]
        except ValueError:
            return [0]
        energies = [energy for _, energy in result]
        conformer_energies = sorted(zip(energies, ids), key=lambda x: x[0])
        return [cid for _, cid in conformer_energies[:n_conf]]

    def _etkdg_params(self) -> AllChem.ETKDGv3:
        params = AllChem.ETKDGv3()
        params.randomSeed = -1 if self.random_seed is None else int(self.random_seed)
        return params

    @staticmethod
    def _formal_charge_from_rdkit(mol: Chem.rdchem.Mol) -> int:
        return int(Chem.GetFormalCharge(mol))  # type: ignore[arg-type]

    def _guess_spin(self, rdkit_mol: Chem.rdchem.Mol, conf_id: int) -> int:
        """Guess PySCF spin (2S = # of unpaired electrons) with a cheap probe."""
        charge = self._formal_charge_from_rdkit(rdkit_mol)
        n_electrons = sum(atom.GetAtomicNum() for atom in rdkit_mol.GetAtoms()) - charge
        even = (n_electrons % 2 == 0)
        candidates = [0, 2] if even else [1, 3]

        if not self.do_spin_probe:
            return candidates[0]

        self._log(f"Guessing spin at charge {charge}", "info")
        _, coords = self._atoms_and_coords(rdkit_mol, conf_id)
        best_spin, best_e = candidates[0], float("inf")
        for spin in candidates:
            mol = gto.M(atom=coords, unit="Angstrom", basis="sto-3g", charge=charge, spin=spin)
            mf = dft.UKS(mol, xc="PBE")
            mf.verbose = 0
            try:
                energy = float(mf.kernel())  # type: ignore[call-arg]
            except Exception:
                energy = float("inf")
            if energy < best_e:
                best_e, best_spin = energy, spin
        self._log(f"Determined spin {best_spin}", "info")
        return best_spin

    def _atoms_and_coords(self, mol: Chem.rdchem.Mol, conf_id: int) -> tuple[list[str], list[str]]:
        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
        conf = mol.GetConformer(conf_id)
        coords = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
        atom_list = [f"{sym} {pt.x:.8f} {pt.y:.8f} {pt.z:.8f}" for sym, pt in zip(atoms, coords)]
        return atoms, atom_list

    @suppress_pyscf_logs
    def _optimize_conformer_geometry_cosmo(self, atom_list: list[str], charge: int, spin: int):
        """Optimize geometry in conductor-like COSMO at BP86/def2-SVP."""
        mol = gto.M(atom=atom_list, charge=charge, spin=spin, unit="Angstrom", basis="def2-SVP")

        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        mf.xc = "BP86"
        mf.grids.level = 1
        mf = mf.PCM()
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.eps = float("inf")

        self._log("Optimizing geometry", "info")
        converged, mol_opt = geometric_solver.kernel(
            mf,
            maxsteps=100,
            coordsys="dlc",
            tol_grms=3e-3,
            tol_maxg=5e-3,
            tol_drms=3e-3,
            tol_maxd=5e-3,
        )
        if not converged:
            raise RuntimeError("COSMO geometry optimization did not converge")
        return mol_opt

    @suppress_pyscf_logs
    def _singlepoints_for_conformer(
        self,
        mol_opt: gto.Mole,
        out_basename: str,
        rdkit_mol: Chem.rdchem.Mol,
        conf_id: int,
    ) -> tuple[float, float, Path]:
        """Run gas and COSMO single points and emit a .cosmo file."""
        self._log("Running gas-phase singlepoint", "info")
        mf_gas = dft.RKS(mol_opt) if mol_opt.spin == 0 else dft.UKS(mol_opt)
        mf_gas.xc = self.xc
        e_gas: float = mf_gas.kernel()  # type: ignore[assignment]

        if not mf_gas.converged:
            raise RuntimeError("Gas single point did not converge")
        self._log("Running COSMO singlepoint", "info")
        mf_cos = dft.RKS(mol_opt) if mol_opt.spin == 0 else dft.UKS(mol_opt)
        mf_cos.xc = self.xc
        mf_cos = mf_cos.PCM()
        mf_cos.with_solvent.method = "COSMO"
        mf_cos.with_solvent.eps = float("inf")
        e_cosmo = mf_cos.kernel()
        if not mf_cos.converged:
            raise RuntimeError("COSMO single point did not converge")

        cosmo_path = self.workdir / f"{out_basename}-{conf_id}.cosmo"
        with cosmo_path.open("w") as handle:
            write_cosmo_file(handle, mf_cos)
        self._store_cosmo(rdkit_mol, cosmo_path, conf_id=conf_id, energy=e_gas)

        return e_gas, float(e_cosmo), cosmo_path

    @suppress_pyscf_logs
    def _cosmo_from_rdkit_dft(
        self, rdkit_mol: Chem.rdchem.Mol, conf_id: int, out_basename: str
    ) -> tuple[Path, float, float]:
        stored = self._load_cosmo(rdkit_mol, conf_id)
        if stored is not None:
            cosmo_path, e_gas = stored
            if cosmo_path is not None and e_gas is not None:
                return Path(cosmo_path), e_gas, float("inf")

        charge = self._formal_charge_from_rdkit(rdkit_mol)
        try:
            spin = self._guess_spin(rdkit_mol, conf_id)
        except ValueError:
            spin = 0
        try:
            _, atom_list = self._atoms_and_coords(rdkit_mol, conf_id)
        except ValueError:
            return Path(), float("inf"), float("inf")

        if self.do_geomopt:
            mol = self._optimize_conformer_geometry_cosmo(atom_list, charge, spin)
        else:
            mol = gto.M(atom=atom_list, basis=self.basis, unit="Angstrom", charge=charge, spin=spin)

        e_gas, e_cosmo, cosmo_path = self._singlepoints_for_conformer(
            mol, out_basename, rdkit_mol, conf_id
        )
        return cosmo_path, e_gas, e_cosmo

    def _rdkit_conf_to_xyz(self, mol: Chem.rdchem.Mol, conf_id: int, xyz_path: Path) -> None:
        conf = mol.GetConformer(conf_id)
        num_atoms = mol.GetNumAtoms()
        with xyz_path.open("w") as handle:
            handle.write(f"{num_atoms}\n")
            handle.write("Generated by COSMORS xTB backend\n")
            for idx, atom in enumerate(mol.GetAtoms()):
                sym = atom.GetSymbol()
                point = conf.GetAtomPosition(idx)
                handle.write(f"{sym:.2s} {point.x:.8f} {point.y:.8f} {point.z:.8f}\n")

    @staticmethod
    def _parse_xtb_energy(xtb_json: Path) -> float:
        with xtb_json.open("r") as handle:
            data = json.load(handle)
        return float(data["total energy"])

    def _run_xtb_cosmo(self, rdkit_mol: Chem.rdchem.Mol, conf_id: int, out_basename: str) -> tuple[float, Path]:
        charge = self._formal_charge_from_rdkit(rdkit_mol)
        if self.do_spin_probe:
            try:
                spin = self._guess_spin(rdkit_mol, conf_id)
            except ValueError:
                spin = 0
        else:
            spin = 0
        uhf = max(int(spin), 0)

        subdir = self.workdir / f"{out_basename}_conf{conf_id}_xtb"
        subdir.mkdir(parents=True, exist_ok=True)

        xyz_path = subdir / "input.xyz"
        self._rdkit_conf_to_xyz(rdkit_mol, conf_id, xyz_path)

        if self.do_geomopt:
            self._log("xTB: geometry optimization with ddCOSMO(TM, ε=∞)", "info")
            cmd_opt = [
                self.xtb_path,
                str(xyz_path),
                "--gfn",
                "2",
                "--opt",
                "--tmcosmo",
                "infinity",
                "--chrg",
                str(charge),
                "--uhf",
                str(uhf),
            ]
            res = subprocess.run(
                cmd_opt,
                cwd=subdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"xTB geometry optimization failed in {subdir}.\n{res.stderr}")
            geom_xyz_raw = subdir / "xtbopt.xyz"
            if not geom_xyz_raw.is_file() or (subdir / "NOT_CONVERGED").exists():
                raise RuntimeError("xTB failed to produce a converged geometry")
            geom_xyz = self._sanitize_xtb_xyz(geom_xyz_raw, rdkit_mol, conf_id)
        else:
            geom_xyz = xyz_path

        self._log("xTB: Gas-phase singlepoint (GFN2-xTB)", "info")
        cmd_sp = [
            self.xtb_path,
            str(geom_xyz),
            "--gfn",
            "2",
            "--sp",
            "--chrg",
            str(charge),
            "--uhf",
            str(uhf),
            "--json",
        ]
        res_sp = subprocess.run(
            cmd_sp,
            cwd=subdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        if res_sp.returncode != 0:
            raise RuntimeError(f"xTB gas-phase singlepoint failed in {subdir}.\n{res_sp.stderr}")

        json_file = subdir / "xtbout.json"
        if not json_file.exists():
            raise RuntimeError(f"xTB did not write an output JSON file in {subdir}")
        e_gas = self._parse_xtb_energy(json_file)

        self._log("xTB: ddCOSMO(TM, ε=∞) singlepoint and COSMO surface", "info")

        def run_cosmo_sp(extra_args: list[str] | None = None) -> subprocess.CompletedProcess[bytes]:
            cmd_cosmo = [
                self.xtb_path,
                str(geom_xyz),
                "--gfn",
                "2",
                "--sp",
                "--tmcosmo",
                "infinity",
                "--chrg",
                str(charge),
                "--uhf",
                str(uhf),
            ]
            if extra_args:
                cmd_cosmo.extend(extra_args)
            return subprocess.run(
                cmd_cosmo,
                cwd=subdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
            )

        res_cosmo = run_cosmo_sp()
        if res_cosmo.returncode != 0:
            self._log(
                "xTB COSMO singlepoint failed; retrying with relaxed SCF (etemp=1000 K, iterations=500, sccacc=1e-6, norestart)",
                "warning",
            )
            res_cosmo = run_cosmo_sp(extra_args=["--etemp", "1000", "--iterations", "500", "--sccacc", "1e-6", "--norestart"])
        if res_cosmo.returncode != 0:
            raise RuntimeError(
                f"xTB COSMO singlepoint failed in {subdir} even after SCF relaxation.\n{res_cosmo.stderr}"
            )

        cosmo_files = [f for f in subdir.iterdir() if f.suffix == ".cosmo" and f.name != "xtb_esp.cosmo"]
        if not cosmo_files:
            raise RuntimeError(f"No .cosmo file found in {subdir} after xTB --tmcosmo run.")
        cosmo_path = cosmo_files[0]
        self._fix_xtb_cosmo_file(cosmo_path)
        return e_gas, cosmo_path

    def _cosmo_from_rdkit_xtb(
        self, rdkit_mol: Chem.rdchem.Mol, conf_id: int, out_basename: str
    ) -> tuple[Path, float, float]:
        stored = self._load_cosmo(rdkit_mol, conf_id)
        if stored is not None:
            cosmo_path, e_gas = stored
            if cosmo_path is not None and e_gas is not None:
                return cosmo_path, e_gas, float("inf")

        e_gas, cosmo_local = self._run_xtb_cosmo(rdkit_mol, conf_id, out_basename)
        self._store_cosmo(rdkit_mol, cosmo_local, conf_id=conf_id, energy=e_gas)
        loaded = self._load_cosmo(rdkit_mol, conf_id)
        if loaded is not None:
            cosmo_stored, e_stored = loaded
            return cosmo_stored, e_stored or e_gas, float("inf")
        return cosmo_local, e_gas, float("inf")

    def _cosmo_from_rdkit(
        self, rdkit_mol: Chem.rdchem.Mol, conf_id: int, out_basename: str, *, force_dft: bool = False
    ):
        if self.cosmo_backend == "dft" or force_dft:
            return self._cosmo_from_rdkit_dft(rdkit_mol, conf_id, out_basename)
        return self._cosmo_from_rdkit_xtb(rdkit_mol, conf_id, out_basename)

    def _build_solvent_cosmo(self, solvent_rdkit: Chem.rdchem.Mol, tag: str = "org") -> Path:
        ids = self._create_conformers(solvent_rdkit, n=1)
        conf_id = ids[0]
        base = self.solvent_sdf.stem
        self._log("Running DFT for organic solvent", "info")
        path, _, _ = self._cosmo_from_rdkit(solvent_rdkit, conf_id, out_basename=f"solvent_{tag}_{base}", force_dft=True)
        return path

    def _build_water_cosmo(self) -> Path:
        wat = Chem.AddHs(Chem.MolFromSmiles("O"))  # type: ignore[arg-type]
        params = self._etkdg_params()
        AllChem.EmbedMolecule(wat, params)  # type: ignore[arg-type]
        AllChem.MMFFOptimizeMolecule(wat)  # type: ignore[arg-type]
        ids = self._create_conformers(wat, n=1)
        conf_id = ids[0]
        self._log("Running DFT for water", "info")
        path, _, _ = self._cosmo_from_rdkit(wat, conf_id, out_basename="solvent_water", force_dft=True)
        return path

    def _build_solvent_cosmo_xtb(self, solvent_rdkit: Chem.rdchem.Mol, tag: str = "org") -> Path:
        ids = self._create_conformers(solvent_rdkit, n=1)
        conf_id = ids[0]
        base = self.solvent_sdf.stem
        self._log("Running xTB for organic solvent", "info")
        path, _, _ = self._cosmo_from_rdkit_xtb(solvent_rdkit, conf_id, out_basename=f"solvent_{tag}_{base}")
        return path

    def _build_water_cosmo_xtb(self) -> Path:
        wat = Chem.AddHs(Chem.MolFromSmiles("O"))  # type: ignore[arg-type]
        params = self._etkdg_params()
        AllChem.EmbedMolecule(wat, params)  # type: ignore[arg-type]
        AllChem.MMFFOptimizeMolecule(wat)  # type: ignore[arg-type]
        ids = self._create_conformers(wat, n=1)
        conf_id = ids[0]
        self._log("Running xTB for water", "info")
        path, _, _ = self._cosmo_from_rdkit_xtb(wat, conf_id, out_basename="solvent_water")
        return path

    @staticmethod
    def _fix_xtb_cosmo_file(cosmo_file: Path) -> None:
        """Ensure the .cosmo header matches what pyCOSMORS expects."""
        corrected: list[str] = []
        with cosmo_file.open("r") as handle:
            for line in handle:
                if line.startswith("prog.:"):
                    corrected.append(f"{line.strip()};solvation model: COSMO\n")
                else:
                    corrected.append(line)

        with cosmo_file.open("w") as handle:
            handle.writelines(corrected)

    def _sanitize_xtb_xyz(self, xtb_xyz: Path, rdkit_mol: Chem.rdchem.Mol, conf_id: int) -> Path:
        """Rebuild a clean ASCII XYZ from xTB output."""
        with xtb_xyz.open("rb") as handle:
            raw = handle.read()

        cleaned_bytes = bytearray()
        for b in raw:
            if b in (10, 13, 9) or 32 <= b <= 126:
                cleaned_bytes.append(b)
            else:
                cleaned_bytes.append(32)

        text = cleaned_bytes.decode("ascii", errors="ignore")
        lines = text.splitlines()
        if len(lines) < 2:
            raise RuntimeError(f"{xtb_xyz} does not look like a valid XYZ file")

        nat = rdkit_mol.GetNumAtoms()
        float_vals: list[float] = []
        for line in lines[2:]:
            for tok in line.split():
                try:
                    float_vals.append(float(tok))
                except ValueError:
                    continue

        if len(float_vals) < 3 * nat:
            raise RuntimeError(
                f"Not enough numeric values found in {xtb_xyz}: expected at least {3*nat}, got {len(float_vals)}"
            )

        coords = []
        for i in range(nat):
            x, y, z = float_vals[3 * i : 3 * i + 3]
            coords.append((x, y, z))

        clean_xyz = xtb_xyz.with_name(f"geom_conf{conf_id}_clean.xyz")
        with clean_xyz.open("w") as handle:
            handle.write(f"{nat}\n")
            handle.write("Sanitized xTB geometry (ASCII cleaned, streaming floats)\n")
            for idx, (x, y, z) in enumerate(coords):
                sym = rdkit_mol.GetAtomWithIdx(idx).GetSymbol()
                handle.write(f"{sym:2s} {x: .8f} {y: .8f} {z: .8f}\n")
        return clean_xyz

    def _cosmo_for_ligand_conformers(self) -> tuple[list[Path], list[float]]:
        ids = self._create_conformers(self.ligand_rdkit)
        cosmo_files: list[Path] = []
        energies_Eh: list[float] = []
        base = self.ligand_sdf.stem
        for i, cid in enumerate(ids, 1):
            self._log(
                f"Generating COSMO for conformer {i}/{len(ids)} (ID={cid} using {self.cosmo_backend})",
                "info",
            )
            path, e_gas, _ = self._cosmo_from_rdkit(self.ligand_rdkit, cid, out_basename=f"{base}_conf{cid}")
            if not path or not Path(path).is_file() or math.isinf(e_gas):
                continue
            cosmo_files.append(path)
            energies_Eh.append(e_gas)

        if not cosmo_files and not energies_Eh:
            return [], []

        e0 = min(energies_Eh)
        deltaE_J = [(e - e0) * self.JMOL_PER_HARTREE for e in energies_Eh]
        return cosmo_files, deltaE_J

    @staticmethod
    def _molar_mass(rdkit_mol: Chem.rdchem.Mol) -> float:
        return float(Descriptors.MolWt(rdkit_mol))

    def _molar_concentration(self, rdkit_mol: Chem.rdchem.Mol, density_g_ml: float) -> float:
        return 1000.0 * float(density_g_ml) / self._molar_mass(rdkit_mol)

    def _water_density_g_ml(self, T_K: float) -> float:
        T_C = float(T_K) - 273.15
        if T_C < 0.0 or T_C > 100.0:
            self._log(f"Water density formula extrapolated outside 0-100°C: T={T_C:.2f}°C", "warning")
        rho = 1000.0 * (1.0 - ((T_C + 288.9424) / (508929.2 * (T_C + 68.12963))) * (T_C - 3.9863) ** 2)
        return rho / 1000.0

    def _solvent_c_molar(self) -> tuple[float, float]:
        M_water = 18.01528
        rho_water = self._water_density_g_ml(self.T)
        c_water = 1000.0 * rho_water / M_water
        rho_org = self.solvent_density_g_ml if self.solvent_density_g_ml is not None else 0.8
        if self.solvent_density_g_ml is None:
            self._log("No solvent density provided; assuming 0.80 g/mL. Pass solvent_density_g_ml to override.", "warning")
        c_org = self._molar_concentration(self.solvent_rdkit, rho_org)
        return c_water, c_org

    def _extract_ln_gamma(self, results: dict, comp_index: int = 0) -> float:
        try:
            val = results["tot"]["lng"]
        except KeyError as exc:
            raise KeyError("Could not find ln(gamma) in COSMO-RS results.") from exc

        comp_val = val[comp_index]
        if isinstance(comp_val, (list, tuple)):
            return float(comp_val[0])
        try:
            arr = np.asarray(comp_val)
            return float(arr.flat[0])
        except Exception:
            return float(comp_val)

    def _mu_infinite_dilution(self, solvent_cosmo: Path, solute_cosmo: Path) -> float:
        """μ^ex(solute, ∞) for a single conformer in J/mol."""
        x_solute = 1e-9
        crs = OpenCOSMORS(par=self.par_model)
        crs.add_molecule([str(solute_cosmo)])  # Component 0: solute (one conformer)
        crs.add_molecule([str(solvent_cosmo)])  # Component 1: solvent
        crs.clear_jobs()
        crs.add_job(np.array([x_solute, 1 - x_solute]), self.T, refst="pure_component")
        results = crs.calculate()
        ln_gamma = self._extract_ln_gamma(results, comp_index=0)
        return self.R * self.T * ln_gamma

    def _ensemble_free_energy(self, solvent_cosmo: Path, solute_cosmos: list[Path], deltaE_J: list[float]) -> float:
        """Compute solvent-specific ensemble free energy G^S (J/mol) via log-sum-exp."""
        assert len(solute_cosmos) == len(deltaE_J)
        mu_list = [self._mu_infinite_dilution(solvent_cosmo, cosmo) for cosmo in solute_cosmos]
        f = np.array(deltaE_J, dtype=float) + np.array(mu_list, dtype=float)
        beta = 1.0 / (self.R * self.T)
        m = float(f.min())
        return m - self.R * self.T * float(np.log(np.sum(np.exp(-beta * (f - m)))))

    def _ensure_solvent_cosmos(self) -> None:
        if self.cosmo_backend == "dft":
            self.solvent_cosmo = self._build_solvent_cosmo(self.solvent_rdkit, tag="org")
            self.water_cosmo = self._build_water_cosmo()
        else:
            self.solvent_cosmo = self._build_solvent_cosmo_xtb(self.solvent_rdkit, tag="org")
            self.water_cosmo = self._build_water_cosmo_xtb()

    def run_transfer(self) -> CosmoRSTransfer:
        """Compute ΔG_tr(H2O → organic) in kcal/mol at the configured temperature."""
        self._log(f"Working directory: {self.workdir}", "info")

        if self.solvent_cosmo is None or self.water_cosmo is None:
            self._ensure_solvent_cosmos()

        self._log("Creating COSMO file(s) for solute", "info")
        solute_cosmos, deltaE_J = self._cosmo_for_ligand_conformers()
        if len(solute_cosmos) == 0 and len(deltaE_J) == 0:
            raise RuntimeError("Failed to calculate transfer free energy; no solute COSMO files were generated.")
        self._log(f"Solute COSMO file(s) written to {solute_cosmos}", "info")

        assert self.water_cosmo is not None and self.solvent_cosmo is not None
        self._log("Calculating G in water", "info")
        g_water = self._ensemble_free_energy(self.water_cosmo, solute_cosmos, deltaE_J)
        self._log(f"G in water: {g_water / self.J_PER_KCAL:.3f} kcal/mol", "info")
        self._log("Calculating G in organic solvent", "info")
        g_org = self._ensemble_free_energy(self.solvent_cosmo, solute_cosmos, deltaE_J)
        self._log(f"G in organic solvent: {g_org / self.J_PER_KCAL:.3f} kcal/mol", "info")

        delta_g_J = g_org - g_water
        if self.standard_state == "c":
            c_w, c_o = self._solvent_c_molar()
            delta_g_J += self.R * self.T * math.log(c_w / c_o)
        delta_g_kcal = delta_g_J / self.J_PER_KCAL

        return CosmoRSTransfer(
            delta_g_kcal_mol=float(delta_g_kcal),
            g_water_kcal_mol=float(g_water / self.J_PER_KCAL),
            g_org_kcal_mol=float(g_org / self.J_PER_KCAL),
            standard_state=self.standard_state,
            n_conformers=len(solute_cosmos),
            cosmo_backend=self.cosmo_backend,
            solvent_cosmo=self.solvent_cosmo,
            water_cosmo=self.water_cosmo,
            solute_cosmos=solute_cosmos,
            deltaE_J=deltaE_J,
        )
