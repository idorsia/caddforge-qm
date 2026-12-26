"""Portable, installed transfer workflow declarations."""

from pathlib import Path
from typing import Any

from caddforge.core import ArtifactKind, InputPort, OutputPort
from caddforge.host import (
    Capabilities,
    HostSpec,
    InputSemantics,
    Item,
    OutputSemantics,
    Requirement,
    Requirements,
    readiness,
)
from rdkit import Chem

XTB = Requirement(
    kind="executable",
    name="xtb",
    remedy="Required for cosmo_backend=xtb only. Install xTB on PATH.",
)
ENGINE = (
    Requirement(
        kind="package",
        name="pyscf",
        versions="==2.9.0",
        remedy="Install the QM dependencies, including PySCF for module loading",
    ),
    Requirement(
        kind="package",
        name="pyocl-idor",
        versions=">=0.8.3",
        remedy="Install pyocl-idor",
    ),
    Requirement(
        kind="package",
        name="caddforge-opencosmors",
        versions="==0.0.1",
        remedy="Install caddforge-opencosmors",
    ),
    Requirement(
        kind="executable",
        name="java",
        versions=">=21",
        arguments=("-version",),
        version_pattern=r'(?:openjdk|java) version "([0-9.]+)',
        remedy="Set PATH and JAVA_HOME to Java 21 or newer",
    ),
    XTB.model_copy(update={"required": False}),
)
SPEC = HostSpec(
    requirements=Requirements(
        planning=(Requirement(kind="package", name="rdkit", remedy="Install RDKit"),),
        local=ENGINE,
        allocated=ENGINE,
    ),
    editable=(
        "n_confs",
        "basis",
        "xc",
        "par_model",
        "do_geomopt",
        "temperature_K",
        "pressure_bar",
        "do_spin_probe",
        "standard_state",
        "random_seed",
        "solvent_density_g_ml",
        "cosmo_backend",
        "verbose",
    ),
    setup=Capabilities(),
    execution=Capabilities(),
    results=Capabilities(),
)
INPUTS = tuple(
    InputPort(
        role,
        ArtifactKind.MOLECULE_COLLECTION,
        role + "_sdf",
        semantics=InputSemantics(
            role,
            ("sdf",),
            constraints=(
                "One molecule with explicit hydrogens per SDF. Conformers are regenerated.",
            ),
        ),
    )
    for role in ("ligand", "solvent")
)
OUTPUTS = (
    OutputPort(
        "results_json",
        ArtifactKind.FILE,
        "results_json",
        description="Water to organic solvent at solute mole fraction 1e-9, pure component reference. Report includes temperature, state, density and relative gas energies in J/mol.",
        semantics=OutputSemantics(
            "transfer_free_energy", "json", "artifact", unit="kcal/mol"
        ),
    ),
    OutputPort(
        "cosmo_surfaces_zip",
        ArtifactKind.FILE,
        "cosmo_surfaces_zip",
        description="COSMO files for water, organic solvent and ordered ligand conformers. SHA-256 hashes in transfer report.",
        semantics=OutputSemantics("cosmo_surfaces", "zip", "artifact"),
    ),
    OutputPort(
        "cosmo_surfaces_dir",
        ArtifactKind.DIRECTORY,
        "cosmo_surfaces_dir",
        required=False,
        description="Local pipeline directory. Download cosmo_surfaces_zip for portable access.",
        semantics=OutputSemantics("local_surfaces", "directory", "artifact"),
    ),
)


def inspect_input(name: str, path: Path, index: int, settings: dict[str, Any]) -> Item:
    """Validate selected local method and reject silent first-record selection."""
    if (
        name == "ligand"
        and settings.get("cosmo_backend") == "xtb"
        and readiness(Requirements(local=(XTB,)), "local").status != "ready"
    ):
        raise ValueError("Install xtb on PATH for cosmo_backend=xtb")
    if (
        settings.get("cosmo_backend", "dft") == "dft"
        and settings.get("do_geomopt", True)
        and settings.get("basis", "def2-TZVP") not in ("def2-TZVP", "def2-SVP")
    ):
        raise ValueError("Disable optimization to customize the DFT basis")
    if Path(path).suffix.lower() != ".sdf":
        raise ValueError("Expected an SDF")
    with Path(path).open("rb") as stream:
        records = Chem.ForwardSDMolSupplier(stream, removeHs=False)
        molecule = next(records, None)
        if not molecule or not molecule.GetNumAtoms() or any(True for _ in records):
            raise ValueError(f"Expected exactly one molecule for {name}")
        if Chem.AddHs(molecule).GetNumAtoms() != molecule.GetNumAtoms():
            raise ValueError(f"Explicit hydrogens required for {name}")
    return Item(format="sdf", records=(f"{name}-1",))
