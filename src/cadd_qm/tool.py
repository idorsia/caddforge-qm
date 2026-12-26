"""QM tool plugin exposing the transfer free energy workflow."""

from __future__ import annotations

from importlib.util import find_spec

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

    if find_spec("caddforge.host") is not None:
        from . import host

        host_spec = host.SPEC
        input_ports = host.INPUTS
        output_ports = host.OUTPUTS
        inspect_host_input = staticmethod(host.inspect_input)
