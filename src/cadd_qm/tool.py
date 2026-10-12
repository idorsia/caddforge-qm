"""QM tool plugin exposing the transfer free energy workflow."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputPort, ToolPlugin

from .cosmors.workflow import CosmoRSConfig, CosmoRSWorkflow


class TransferFreeEnergyTool(ToolPlugin):
    """Plugin entry class for transfer free energy calculations."""

    section = "qm"
    name = "transfer-free-energy"
    config_cls = CosmoRSConfig
    workflow_cls = CosmoRSWorkflow
    input_ports = (
        InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_sdf"),
        InputPort("solvent", ArtifactKind.MOLECULE_COLLECTION, "solvent_sdf"),
    )
