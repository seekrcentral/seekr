from __future__ import annotations
"""
modules/engines/preparer.py

Import input classes and functions from the different engines
for easy access here.
"""

import os
import logging

import numpy as np
from attrs import define, field, validators, Factory
import mdtraj

import seekr.modules.base as base
import seekr.modules.structures as structures
import seekr.modules.engines.structures as engines_structures

logger = logging.getLogger(__name__)

POSITIONS_BASENAME = "positions"
_ITERLOAD_EXTENSIONS = {".dcd", ".xtc", ".trr", ".nc", ".netcdf", ".h5"}
_RESTART_EXTENSIONS = {".rst7", ".ncrst", ".inpcrd"}
_STRUCTURE_EXTENSIONS = {".pdb", ".gro"}

def _save_swarm_npz(
        output_directory: str,
        swarm_id: int,
        xyz: np.ndarray,
        box: np.ndarray | None,
        velocities: np.ndarray | None,
        ) -> None:
    """
    Write one swarm archive. xyz and velocities are in nanometers and
    nanometers/picosecond. box is (3, 3), or omitted when None.
    """
    payload = {
        "xyz": np.asarray(xyz, dtype=np.float32),
        "box": np.zeros((0, 3, 3), dtype=np.float64) if box is None
            else np.asarray(box, dtype=np.float64),
    }
    if velocities is not None:
        payload["velocities"] = np.asarray(velocities, dtype=np.float32)
    output_path = os.path.join(
        output_directory, f"{POSITIONS_BASENAME}.swarm_{swarm_id}.npz")
    logger.info(f"Writing positions file: {output_path}")
    np.savez(output_path, **payload)

def _write_one_frame_npz(
        frame: mdtraj.Trajectory,
        frame_index: int,
        output_directory: str,
        swarm_id: int,
        ) -> None:
    """
    Write one mdtraj frame. Velocities are stored only when the frame has them.
    """
    box = None
    if frame.unitcell_vectors is not None:
        box = np.asarray(frame.unitcell_vectors[frame_index], dtype=np.float64)
    velocities = None
    raw_velocities = getattr(frame, "velocities", None)
    if raw_velocities is not None:
        velocities = np.asarray(raw_velocities[frame_index], dtype=np.float32)
    _save_swarm_npz(
        output_directory, swarm_id, frame.xyz[frame_index], box, velocities)

def _require_topology(positions_filename: str, topology_filename: str | None) -> str:
    if topology_filename is None or topology_filename == "":
        raise Exception(
            f"{positions_filename} does not contain atom names. "
            "Set md_parameters_topology to an Amber prmtop, Gromacs gro, "
            "Charmm psf, or topology PDB.")
    return topology_filename

def write_swarm_coordinate_archives(
        positions_filename: str,
        output_directory: str,
        topology_filename: str | None,
        ) -> None:
    """
    Write positions.swarm_{id}.npz for every frame in positions_filename.
    """
    positions_filename = os.path.expanduser(positions_filename)
    topology_filename = os.path.expanduser(topology_filename)
    extension = os.path.splitext(positions_filename)[1].lower()
    if extension == ".chk":
        raise Exception(
            f"OpenMM checkpoint files are not supported ({positions_filename}). "
            "Save an OpenMM State XML and pass that .state or .xml file as positions.")
    if extension in _ITERLOAD_EXTENSIONS:
        topology_filename = _require_topology(positions_filename, topology_filename)
        swarm_id = 0
        for chunk in mdtraj.iterload(
                positions_filename, top=topology_filename, chunk=1):
            _write_one_frame_npz(chunk, 0, output_directory, swarm_id)
            swarm_id += 1
        if swarm_id == 0:
            raise Exception(f"No frames found in {positions_filename}.")
        return
    if extension in _STRUCTURE_EXTENSIONS:
        traj = mdtraj.load(positions_filename)
        if traj.n_frames == 0:
            raise Exception(f"No frames found in {positions_filename}.")
        for frame_id in range(traj.n_frames):
            _write_one_frame_npz(traj, frame_id, output_directory, frame_id)
        return
    if extension in _RESTART_EXTENSIONS:
        topology_filename = _require_topology(positions_filename, topology_filename)
        traj = mdtraj.load(positions_filename, top=topology_filename)
        for frame_id in range(traj.n_frames):
            _write_one_frame_npz(traj, frame_id, output_directory, frame_id)
        return
    if extension in {".state", ".xml"}:
        import openmm
        from openmm import unit
        with open(positions_filename, "r") as state_file:
            state = openmm.XmlSerializer.deserialize(state_file.read())
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        box_vectors = state.getPeriodicBoxVectors()
        if box_vectors is None:
            box = None
        else:
            box = np.array([
                np.array(vector.value_in_unit(unit.nanometers))
                for vector in box_vectors
            ], dtype=np.float64)
        raw_velocities = state.getVelocities()
        if raw_velocities is None:
            velocities = None
        else:
            velocities = state.getVelocities(asNumpy=True).value_in_unit(
                unit.nanometers / unit.picoseconds)
        _save_swarm_npz(output_directory, 0, xyz, box, velocities)
        return
    raise Exception(
        f"Unsupported positions file {positions_filename}. "
        "Use a single-frame PDB or GRO, a DCD, XTC, TRR, NetCDF, or HDF5 "
        "trajectory, an Amber restart, or an OpenMM State XML.")

@define
class MD_unpartitioned_settings_input:
    # To be used for a common set of parameters for all anchors
    # within MD simulations
    directory: str = field(default=base.UNPARTITIONED_DIRECTORY, 
                           validator=validators.instance_of(str))
    md_parameters_topology: engines_structures.Parameters_topology | None = None
    # This can be a position assignment to be automatically placed into an anchor
    positions: base.Positions_type = None
    selections: list[engines_structures.Selection] = field(
        default=Factory(list),
        validator=validators.deep_iterable(
            member_validator=validators.instance_of(engines_structures.Selection),
            iterable_validator=validators.instance_of(list),
        ))
    
    def make_unpartitioned_settings_for_model(
            self
            ) -> engines_structures.MD_unpartitioned_settings:
        new_md_unpartitioned_settings = engines_structures.MD_unpartitioned_settings()
        new_md_unpartitioned_settings.directory = self.directory
        new_md_unpartitioned_settings.selections = self.selections
        stage_parameters: dict[str, dict | None]
        if self.positions is not None and self.positions != "":
            stage_parameters = \
                {"initial":{"index": 0, "directory": base.INITIAL_DIRECTORY, 
                  "positions": self.positions}}
        else:
            stage_parameters = {"initial": None}
        new_md_unpartitioned_settings.stage_parameters = stage_parameters
        new_md_unpartitioned_settings.md_parameters_topology = self.md_parameters_topology
        return new_md_unpartitioned_settings

    def copy_initial_files(
            self, 
            root_directory: str,
            new_unpartitioned_settings: engines_structures.MD_unpartitioned_settings,
            toy_mode: bool
            ) -> None:
        """
        Copy the files for the initial 'stage' from this Anchor_input
        to the actual anchor.
        """
        if new_unpartitioned_settings.stage_parameters["initial"] is not None:
            unpartitioned_initial_directory = os.path.join(
                root_directory, self.directory, base.INITIAL_DIRECTORY)
            if self.md_parameters_topology is not None \
                    or (self.positions is not None \
                        and self.positions != ""):
                new_unpartitioned_settings.generate_filetree(root_directory)
            new_unpartitioned_settings.stage_parameters["initial"]["positions"] = POSITIONS_BASENAME
            if toy_mode:
                # MYPY: an error happens here because toy input positions take an array,
                # but non-toy inputs take str (representing the PDB file) - not sure 
                # how best to resolve it.
                for frame_id, frame_positions in enumerate(self.positions):
                    full_positions_path = os.path.join(unpartitioned_initial_directory,
                                                    f"{POSITIONS_BASENAME}.swarm_{frame_id}.txt")
                    logger.info(f"Writing positions file: {full_positions_path} with "
                                 "positions taken directly from input file.")
                    np.savetxt(full_positions_path, np.array(frame_positions))

            else:
                if self.md_parameters_topology is not None:
                    new_unpartitioned_settings.md_parameters_topology = self.md_parameters_topology
                    positions_pdb = self.positions if isinstance(
                        self.positions, str) else None
                    self.md_parameters_topology.copy_files(
                        unpartitioned_initial_directory,
                        new_unpartitioned_settings.md_parameters_topology,
                        positions_pdb=positions_pdb)

                if (self.positions is not None) and (self.positions != ""):
                    assert isinstance(self.positions, str), \
                        "MD_unpartitioned_settings.positions must be a string."
                    write_swarm_coordinate_archives(
                        self.positions,
                        unpartitioned_initial_directory,
                        engines_structures.resolve_mdtraj_topology(
                            self.md_parameters_topology,
                            unpartitioned_initial_directory),
                    )

    def get_atom_indices_by_selection_name(
            self,
            selection_name: str
            ) -> list[int]:
        """
        Get the atom indices for a selection by its name.
        """
        for selection in self.selections:
            if selection.name == selection_name:
                return selection.atom_indices
        raise ValueError(f"Selection with name {selection_name} not found.")

def get_spherical_milestones_and_cv_index_in_neighbor_anchor(
        model: structures.Seekr_model,
        neighbor_anchor: structures.Anchor,
        ) -> tuple[list[structures.Milestone], int]:
    cvs = model.collective_variables
    spherical_milestones_in_neighbor_anchor = []
    this_anchors_bd_cv_index = None
    for milestone in neighbor_anchor.milestones:
        found_variable_in_this_milestone = False
        for variable in milestone.variables:
            if variable.startswith("me"):
                cv_index = milestone.get_cv_index_from_variable(variable)
                if cvs[cv_index].type == "distance":
                    spherical_milestones_in_neighbor_anchor.append(
                        milestone)
                    if this_anchors_bd_cv_index is None:
                        this_anchors_bd_cv_index = cv_index
                    else:
                        assert this_anchors_bd_cv_index == cv_index, \
                            "BD anchor is attempting to use multiple cvs to "\
                            "define reaction criteria - not implemented."
                    if not found_variable_in_this_milestone:
                        found_variable_in_this_milestone = True
                    else:
                        raise AssertionError("Milestone has multiple distance CVs"\
                                            " - not implemented")

    assert len(spherical_milestones_in_neighbor_anchor) == 2, \
        "BD anchor must have exactly 2 spherical milestones - "\
        "other arrangements not yet implemented"
    # Sort by the average between the positions of the neighboring anchors
    spherical_milestones_in_neighbor_anchor.sort(
        key=lambda x: x.variables["avg_value"], reverse=True)
    return spherical_milestones_in_neighbor_anchor, this_anchors_bd_cv_index
