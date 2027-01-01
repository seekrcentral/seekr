from __future__ import annotations
"""
modules/check.py

Run pre- and post-simulation checks on the SEEKR model.
"""

import os
import sys
import re
import glob
import typing
import argparse
import functools
import weakref
import collections

import numpy as np
import mdtraj
import parmed

import seekr.modules.base as base
import seekr.modules.structures as structures
import seekr.modules.collective_variables.structures as cv_structures
import seekr.modules.engines.structures as engines_structures
import seekr.modules.scales.molecular_dynamics.structures as scale_md

# TODO: implement a check for a sequential series of bounces later in 
#  the simulation. Suggest that this could be remedied by using a
#  smaller friction coefficient.

# The charges of common ions
ION_CHARGE_DICT = {"li":1.0, "na":1.0, "k":1.0, "rb":1.0, "cs":1.0, "fr":1.0,
                   "be":2.0, "mg":2.0, "ca":2.0, "sr":2.0, "ba":2.0, "ra":2.0,
                   "f":-1.0, "cl":-1.0, "br":-1.0, "i":-1.0, "at":-1.0,
                   "he":0.0, "ne":0.0, "ar":0.0, "kr":0.0, "xe":0.0, "rn":0.0}

MAX_BD_STUCK = 5
AVOGADROS_NUMBER = 6.022e23
RECURSION_LIMIT = 100000

# Rings of 3-8 atoms. A host cavity is larger, so a guest inside it is not a hit.
MIN_RING_SIZE, MAX_RING_SIZE = 3, 8
MAX_RING_SPAN_NM = 0.5  # farther than this, the periodic box split the ring
MAX_BOND_LENGTH_NM = 0.3
PLANE_HEIGHT_EPS_NM = 1e-4
_rings_and_bonds_cache = weakref.WeakKeyDictionary()

def is_ion(atom) -> bool:
    """If a lone atom has no bonds, assume it's an ion."""
    return atom.n_bonds == 0

@functools.lru_cache(maxsize=8)
def _load_mdtraj_topology(topology_filename: str) -> mdtraj.Topology:
    ext = os.path.splitext(topology_filename)[1].lower()
    if ext in {".prmtop", ".parm7", ".prm7"}:
        return mdtraj.load_prmtop(topology_filename)
    if ext == ".psf":
        return mdtraj.load_psf(topology_filename)
    return mdtraj.load(topology_filename).topology

def _trajectory_from_positions_npz(
        npz_filename: str,
        topology_filename: str,
        ) -> mdtraj.Trajectory:
    """
    One frame from positions.swarm_*.npz plus the MD topology file.
    xyz and box are nanometers, matching engines/preparer.py.
    """
    topology = _load_mdtraj_topology(topology_filename)
    with np.load(npz_filename) as data:
        xyz = np.asarray(data["xyz"], dtype=np.float32)
        box = np.asarray(data["box"], dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise Exception(
            f"Positions archive {npz_filename} has xyz shape {xyz.shape}; "
            "expected (n_atoms, 3).")
    if xyz.shape[0] != topology.n_atoms:
        raise Exception(
            f"Atom count mismatch: {npz_filename} has {xyz.shape[0]} atoms, "
            f"topology {topology_filename} has {topology.n_atoms}.")
    traj = mdtraj.Trajectory(xyz.reshape(1, -1, 3), topology)
    if box.size != 0:
        traj.unitcell_vectors = np.reshape(box, (3, 3)).reshape(1, 3, 3)
    return traj

def _trajectory_from_openmm_state(
        state_filename: str,
        topology_filename: str,
        ) -> mdtraj.Trajectory:
    """
    One frame from an OpenMM State XML (.state or .xml) plus the MD topology.
    Positions and box vectors are nanometers, matching engines/preparer.py.
    """
    import openmm
    from openmm import unit

    topology = _load_mdtraj_topology(topology_filename)
    with open(state_filename, "r") as state_file:
        state = openmm.XmlSerializer.deserialize(state_file.read())
    xyz = np.asarray(
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometers),
        dtype=np.float32)
    traj = mdtraj.Trajectory(xyz.reshape(1, -1, 3), topology)
    box_vectors = state.getPeriodicBoxVectors()
    if box_vectors is not None:
        box = np.array([
            np.array(vector.value_in_unit(unit.nanometers))
            for vector in box_vectors
        ], dtype=np.float64)
        if box.size != 0 and np.all(np.linalg.norm(box, axis=1) > 0.0):
            traj.unitcell_vectors = box.reshape(1, 3, 3)
    return traj

def _mdtraj_topology_filename(
        model: structures.Seekr_model,
        anchor_or_unpartitioned: structures.Anchor \
            | engines_structures.MD_unpartitioned_settings,
        stage: scale_md.Stage_md,
        ) -> str:
    md_engine = model.get_engine_by_scale_type("molecular_dynamics")
    topo = None
    initial_dir = None
    if isinstance(anchor_or_unpartitioned, structures.Anchor):
        topo = anchor_or_unpartitioned.scale_parameters_topology.get(
            "molecular_dynamics")
        initial = anchor_or_unpartitioned.stage_parameters.get("initial")
        if topo is not None and initial is not None:
            initial_dir = os.path.join(
                model.directory, base.ANCHOR_SETS_DIR, stage.set_name,
                anchor_or_unpartitioned.directory, initial["directory"])
    if topo is None:
        settings = md_engine.unpartitioned_settings
        topo = settings.md_parameters_topology
        initial = settings.stage_parameters["initial"]
        assert initial is not None, \
            "Unpartitioned settings have no initial stage."
        initial_dir = os.path.join(
            model.directory, settings.directory, initial["directory"])
    topology_filename = engines_structures.resolve_mdtraj_topology(
        topo, initial_dir)
    assert topology_filename is not None and os.path.exists(topology_filename), \
        f"Topology file not found: {topology_filename}"
    return topology_filename

def _stage_check_directory(
        model: structures.Seekr_model,
        anchor_or_unpartitioned: structures.Anchor \
            | engines_structures.MD_unpartitioned_settings,
        stage: scale_md.Stage_md,
        ) -> str:
    """Directory that holds one stage's structures for an anchor or unpartitioned settings."""
    stage_directory = anchor_or_unpartitioned.stage_parameters[stage.name]["directory"]
    if isinstance(anchor_or_unpartitioned, structures.Anchor):
        set_name = stage.set_name or base.PREPARE_SET_NAME
        return os.path.join(
            model.directory, base.ANCHOR_SETS_DIR, set_name,
            anchor_or_unpartitioned.directory, stage_directory)
    return os.path.join(
        model.directory, anchor_or_unpartitioned.directory, stage_directory)

def _position_trajectory_filenames(
        directory: str,
        stage: scale_md.Stage_md,
        swarm_id: int,
        ) -> list[str]:
    """Restart files from this stage's position reporters, in time order.

    Uses the same name pattern as the logistic reporter reader:
    ``{basename}*.swarm_{id}.{reporter.name}.{extension}``. A reporter
    with no atom subset is preferred when more than one position
    reporter wrote files.
    """
    basename = stage.sampling_method.get_output_positions_basename_noext()
    reporters = [reporter for reporter in stage.reporters
                 if reporter.type == "position"]
    reporters.sort(key=lambda reporter: reporter.atom_subset is not None)
    for reporter in reporters:
        pattern = (f"{basename}*.swarm_{swarm_id}."
                   f"{reporter.name}.{reporter.get_reporter_extension()}")
        names = [path for path in base.glob_or([pattern], directory)
                 if os.path.getsize(path) > 0]
        if names:
            return sorted(names)
    return []

def _load_reporter_trajectory(
        traj_filenames: list[str],
        topology,
        last_frame_only: bool,
        ) -> mdtraj.Trajectory:
    ext = os.path.splitext(traj_filenames[0])[1].lower()
    if ext != ".pdb":
        # Subset DCD/XTC reporters write <stem>.topology.pdb beside the file.
        companion = os.path.splitext(traj_filenames[0])[0] + ".topology.pdb"
        if os.path.exists(companion):
            topology = companion
    top = None if ext == ".pdb" else _load_mdtraj_topology(topology)
    if not last_frame_only:
        return mdtraj.load(traj_filenames, top=top)
    last_file = traj_filenames[-1]
    last_index = len(mdtraj.open(last_file)) - 1
    return mdtraj.load_frame(last_file, last_index, top=top)

def load_structure_with_mdtraj(
        model: structures.Seekr_model,
        anchor_or_unpartitioned: structures.Anchor \
            | engines_structures.MD_unpartitioned_settings,
        stage: scale_md.Stage_md,
        swarm_id: int = 0,
        mode: str = "pdb",
        last_frame_only: bool = False,
        ) -> mdtraj.Trajectory | None:
    """
    Given the simulation inputs, load an anchor's structure for one of
    the checks and return the mdtraj Trajectory() object.
    """
    full_directory = _stage_check_directory(
        model, anchor_or_unpartitioned, stage)
    input_positions_filenames \
        = anchor_or_unpartitioned.get_positions_full_paths(
            model.directory, stage.input_stage_index, stage.set_name, swarm_id)
    if len(input_positions_filenames) == 0:
        return None
    assert len(input_positions_filenames) == 1, \
        "Only one input structure is allowed per anchor."
    input_positions_filename = input_positions_filenames[0]
    traj_filenames: list[str] = []
    if mode == "pdb":
        pass
    
    elif mode == "traj":
        traj_filenames = _position_trajectory_filenames(
            full_directory, stage, swarm_id)
        if len(traj_filenames) == 0:
            return None
    else:
        raise Exception("Check mode not implemented: {}".format(mode))
        
    if model.using_toy():
        pdb_filename = os.path.join(full_directory, "toy.pdb")
        if not os.path.exists(pdb_filename):
            return None
        if mode == "pdb":
            traj = mdtraj.load(pdb_filename)
            traj.xyz = np.loadtxt(input_positions_filename, ndmin=2)
            
        elif mode == "traj":
            if not len(traj_filenames) > 0:
                # TODO: log this?
                #warnings.warn("Empty mmvt trajectories were found in "\
                #      "anchor: {}.".format(anchor.index))
                return None
                
            traj = _load_reporter_trajectory(
                traj_filenames, pdb_filename, last_frame_only)
            
        return traj
    
    # TODO: load the model's md_parameters_topology
    else:
        topology_filename = _mdtraj_topology_filename(
            model, anchor_or_unpartitioned, stage)
        if mode == "pdb":
            ext = os.path.splitext(input_positions_filename)[1].lower()
            if ext == ".npz":
                traj = _trajectory_from_positions_npz(
                    input_positions_filename, topology_filename)
            elif ext in {".state", ".xml"}:
                traj = _trajectory_from_openmm_state(
                    input_positions_filename, topology_filename)
            elif ext in {".pdb", ".gro"}:
                traj = mdtraj.load(input_positions_filename)
            else:
                raise Exception(
                    "Unsupported positions file for checks: "
                    f"{input_positions_filename}")
        elif mode == "traj":
            if not len(traj_filenames) > 0:
                return None
            traj = _load_reporter_trajectory(
                traj_filenames, topology_filename, last_frame_only)
        return traj

def get_first_available_anchor_md_stage_structure(
        model: structures.Seekr_model,
        ) -> typing.Tuple[
            structures.Anchor | engines_structures.MD_unpartitioned_settings,
            scale_md.Stage_md]:
    """
    Get the first anchor and stage for a given model where a structure 
    can be loaded.
    """
    for stage_id, stage in enumerate(model.stages):
        if stage.type == "md_stage":
            # First, try unpartitioned
            md_engine = model.get_engine_by_scale_type("molecular_dynamics")
            if md_engine.unpartitioned_settings.stage_parameters[stage.name] \
                    is not None:
                structure_paths = md_engine.unpartitioned_settings\
                    .get_positions_full_paths(
                        model.directory, stage.input_stage_index, 0)
                if len(structure_paths) > 0:
                    return (md_engine.unpartitioned_settings, stage)
            # if that doesn't work, try anchor
            for anchor in model.anchors:
                if "molecular_dynamics" in anchor.scale_types:
                    structure_paths = anchor.get_positions_full_paths(
                        model.directory, stage.input_stage_index, stage.set_name, 0)
                    if len(structure_paths) > 0:
                        return (anchor, stage)
                    
    if model.using_scale("molecular_dynamics"):
        raise Exception("No available anchors or structures found in model.")

def check_pre_sim_MD_and_BD_salt_concentration(
        model: structures.Seekr_model
        ) -> bool:
    """
    Users might inadvertently define different salt concentrations 
    between the MD and BD stages. 
    Examine BD settings and count the numbers of ions in MD starting
    structures to ensure that ion concentrations are relatively 
    consistent to avoid situations where different salt concentrations
    exist between the various anchors and scales.
    """
    RELATIVE_TOLERANCE = 0.1
    ABSOLUTE_TOLERANCE = 0.01
    if model.using_scale("brownian_dynamics"):
        bd_engine = model.get_engine_by_scale_type("brownian_dynamics")
        bd_ionic_strength = 0.0
        for ion in bd_engine.ions:
            bd_ionic_strength += 0.5 * ion.concentration * ion.charge**2
    else:
        # No BD to check
        return True
    
    if not model.using_scale("molecular_dynamics"):
        # No MD to check
        return True
    
    anchor_or_unpartitioned, stage \
        = get_first_available_anchor_md_stage_structure(model)
    md_ionic_strength = 0.0
    traj = load_structure_with_mdtraj(model, anchor_or_unpartitioned, stage)
    if traj is None:
        return True
    if stage.scope == "unpartitioned":
        anchor_or_unpartitioned_str = "unpartitioned settings"
    else:
        anchor_or_unpartitioned_str = f"anchor {anchor_or_unpartitioned.index}"
    assert traj.unitcell_vectors is not None, "Unable to compute box volume for "\
        f"structures in anchor {anchor_or_unpartitioned_str}"
    a, b, c = traj.unitcell_vectors[0]
    box_volume = abs(np.dot(a, np.cross(b, c)))  # nm^3
    particle_concentration = 1.0e24 / (AVOGADROS_NUMBER * box_volume)
    for atom in traj.topology.atoms:
        if is_ion(atom):
            found_ion = False
            for key in ION_CHARGE_DICT:
                if atom.name.lower().startswith(key):
                    charge = ION_CHARGE_DICT[key]
                    md_ionic_strength += 0.5 * particle_concentration \
                        * charge**2
                    found_ion = True
                
            """ # creates a bunch of extra outputs for lipid atoms
            if not found_ion:
                if stage.scope == "unpartitioned":
                    anchor_or_unpartitioned_str = "unpartitioned settings"
                else:
                    anchor_or_unpartitioned_str = f"anchor {anchor_or_unpartitioned.index}"
                print("check_pre_sim_MD_and_BD_salt_concentration - Found "\
                    f"unbonded atom with anchor {anchor_or_unpartitioned_str}, "\
                    +f"index: {atom.index} and name: {atom.name}. "\
                    +"Charge is uncertain. Assuming its contribution to "\
                    "solvent ionic strength is zero.")
            """
    if not np.isclose(md_ionic_strength, bd_ionic_strength, 
                    rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE):
        print("CHECK FAILURE: BD simulation has significantly different "\
        f"ionic strength of {bd_ionic_strength:.3f} M*e^2 than MD simulation "\
        f"ionic strength of {md_ionic_strength:.3f} M*e^2 for "\
        f"{anchor_or_unpartitioned_str}. Please check the ion concentrations in the "\
        "BD simulation settings, and also count the number of ions "\
        "in the MD simulations. Counterions added to neutralize the protein in an "\
        "MD simulation may also trigger this failure. If that is the case, simply "\
        "skip this check.")
        return False
            
    return True

def check_systems_within_Voronoi_cells(
        model: structures.Seekr_model
        ) -> bool:
    """
    Users might provide the wrong starting structure for a given 
    anchor, and the structure may actually belong in a different one.
    When the model defines Voronoi cells (such as in MMVT), check that
    the starting structures lie within the expected Voronoi cells, and
    suggest corrections if the check fails. Otherwise, the SEEKR2
    backend would fail with a non-helpful error message.
    """
    returning_result = True
    curdir = os.getcwd()
    os.chdir(model.directory)
    
    for stage_id, stage in enumerate(model.stages):
        stage.load_sets_into_model(model)
        for anchor in model.anchors:
            if "molecular_dynamics" not in anchor.scale_types:
                continue

            if stage.name not in anchor.stage_parameters:
                continue
            stage_parameter = anchor.stage_parameters[stage.name]
            if not stage.type == "md_stage":
                continue
            if not stage.sampling_method.type == "mmvt":
                continue
            if stage_parameter is None:
                continue
            full_directory = os.path.join(
                model.directory, anchor.directory,
                anchor.stage_parameters[stage.name]["directory"])
            input_positions_filenames = anchor.get_positions_full_paths(
                model.directory, stage.input_stage_index, stage.set_name, 0)
            if len(input_positions_filenames) == 0:
                continue

            full_positions_pathname = os.path.join(full_directory, 
                                                   input_positions_filenames[0])
            if not os.path.exists(full_positions_pathname):
                continue
            
            traj = load_structure_with_mdtraj(model, anchor, stage, mode="pdb")
            if traj is None:
                continue

            for milestone in anchor.milestones:
                result = cv_structures.check_mdtraj_within_boundary(
                    model, traj, milestone.variables, frame_index=0)
                
                if result == False:
                    correct_anchor = None
                    for anchor2 in model.anchors:
                        within_milestones = True
                        for milestone2 in anchor2.milestones:
                            result2 = cv_structures.check_mdtraj_within_boundary(
                                model, traj, milestone2.variables, frame_index=0)
                            if not result2:
                                within_milestones = False
                                break
                        if within_milestones:
                            correct_anchor = anchor2
                            break
                    
                    warnstr = f"CHECK FAILURE: The provided initial starting "\
                    f"structure for anchor {anchor.index} does not lie within the "\
                    "anchor boundaries. The simulation would fail. Please "\
                    "carefully check this anchor's starting structure, as "\
                    "well as the collective variable's (CV) atom selections, "\
                    "and anchor/milestone variables."
                    print(warnstr)
                    if correct_anchor is not None:
                        print("It looks like the failed structure might belong in "\
                            f"anchor {correct_anchor.index}.")
                    returning_result = False
    
    os.chdir(curdir)
    return returning_result

def recurse_atoms(
        atom,
        bond_partners: dict[int, list],
        _visited_indices: typing.Set[int] = set()
        ) -> typing.Set[int]:
    """
    Recursively visit all atoms within a molecule for the purposes
    of determining the molecules (all sets of atoms connected by bonds)
    in the system.
    """
    
    _visited_indices.add(atom.index)
    for bonded_atom in bond_partners[atom.index]:
        if bonded_atom.index not in _visited_indices:
            branch_indices = recurse_atoms(
                bonded_atom, bond_partners, _visited_indices)
            _visited_indices.update(branch_indices)
    return _visited_indices

def check_atom_selections_on_same_molecule(
        model: structures.Seekr_model,
        ) -> bool:
    """
    The user might accidentally define atom selections that span
    multiple molecules. Check this possibility by finding all molecules
    in the system and ensure that atom selections only exist on one
    molecule.
    """
    sys.setrecursionlimit(RECURSION_LIMIT)
    warnstr1 = """CHECK FAILURE: the atom selection for collective variable 
    (CV) number {} is split over multiple molecules. Atom index {}, 
    which has the name {} and serial id {}, was the first atom to 
    be detected in a different molecule than the others. Please
    check the structure for anchor {} to ensure that atom indexing 
    is correct. Keep in mind: SEEKR2 atom indexing starts at 0 (but 
    PDB files often start with a different atom serial index, such
    as 1 or another number). This might also be caused by multimeric 
    sites or unclosed loops."""
    warnstr2 = """CHECK FAILURE: the atom index {} for collective variable
    (CV) number {} does not exist in the structure for anchor {}."""
    if not model.using_scale("molecular_dynamics"):
        # Skip this test if no MD.
        return True
    anchor_or_unpartitioned, stage = get_first_available_anchor_md_stage_structure(model)
    traj = load_structure_with_mdtraj(model, anchor_or_unpartitioned, stage)
    if traj is None:
        return True
    bond_partners: dict[int, list] = collections.defaultdict(list)
    for atom1, atom2 in traj.topology.bonds:
        bond_partners[atom1.index].append(atom2)
        bond_partners[atom2.index].append(atom1)
    molecules = []
    traversed_atoms = set()
    atoms = list(traj.topology.atoms)
    for atom in atoms:
        if atom.index in traversed_atoms:
            continue
        molecule = recurse_atoms(atom, bond_partners, set())
        traversed_atoms.update(molecule)
        molecules.append(molecule)
    
    md_engine = model.get_engine_by_scale_type("molecular_dynamics")
    for cv in model.collective_variables:
        atom_group_names = cv.get_atom_group_names()
        for atom_group_name in atom_group_names:
            in_molecule = None
            atom_group = md_engine.get_atom_indices_by_selection_name(atom_group_name)
            for atom_index in atom_group:
                index_found = False
                for mol_id, molecule in enumerate(molecules):
                    if atom_index in molecule :
                        if in_molecule is None:
                            in_molecule = mol_id
                            index_found = True
                        elif in_molecule == mol_id:
                            index_found = True
                        else:
                            if hasattr(anchor_or_unpartitioned, "index"):
                                anchor_index = anchor_or_unpartitioned.index
                            else:
                                anchor_index = "unpartitioned settings"
                            print(warnstr1.format(
                                cv.index, atom_index, 
                                atoms[atom_index].name, 
                                atoms[atom_index].serial, 
                                anchor_index))
                            return False
                if not index_found:
                    print(warnstr2.format(atom_index, cv.index, 
                                            anchor_or_unpartitioned.index))
                    return False
    return True

def check_atom_selections_MD_BD(
        model: structures.Seekr_model
        ) -> bool:
    """
    Users might accidentally select atoms that are not equivalent
    between the MD and BD stages. Detect whether this is the case.
    """
    warnstr1 = """CHECK FAILURE: The atom selection as defined for BD
    milestone includes atom index {} that does not exist 
    in the file {}. Please check the atom indices in Browndye
    inputs and also check the atom indices in your input PQR
    files."""
    warnstr2 = """CHECK FAILURE: Different atoms are selected between
    the MD and BD stages. The BD selection contains {} while the
    MD selection contains {}. Please check the input molecular
    structure files, as well as the input atom indices (keep in
    mind that SEEKR2 requires atom indexing to start from 0 in 
    each molecular structure input file, but PDB and PQR files
    might start their numbering at 1 or another number."""
    if model.using_scale("brownian_dynamics"):
        # First check to ensure that the selection indices are actually 
        # contained within the BD pqr files.
        bd_engine = model.get_engine_by_scale_type("brownian_dynamics")
        anchor_set_glob = os.path.join(
            model.directory, base.ANCHOR_SETS_DIR, "*", 
            bd_engine.b_surface_directory)
        b_surface_dir = glob.glob(anchor_set_glob)
        if len(b_surface_dir) == 0:
            raise Exception("No Browndye b_surface directories found "
                            "in anchor_sets/.")
        b_surface_dir = b_surface_dir[0]
        pqr_paths = []
        pqr_structures = []
        for bd_molecule in bd_engine.unpartitioned_settings.molecules:
            pqr_path = os.path.join(b_surface_dir, bd_molecule.pqr_filename)
            pqr_paths.append(pqr_path)
            pqr_structure = parmed.load_file(pqr_path)
            pqr_structures.append(pqr_structure)
            
        for indices in bd_molecule.original_indices.values():
            for index in indices:
                if index < 0 or index > len(pqr_structure.atoms):
                    print(warnstr1.format(index, pqr_path))
                    return False
    else:
        # No BD to check
        return True
    
    if not model.using_scale("molecular_dynamics"):
        # No MD to check
        return True
    
    md_engine = model.get_engine_by_scale_type("molecular_dynamics")
    for md_selection in md_engine.unpartitioned_settings.selections:
        for bd_mol_index, bd_molecule in enumerate(
                bd_engine.unpartitioned_settings.molecules):
            for bd_site_name, bd_site_indices in bd_molecule.original_indices.items():
                if md_selection.name == bd_site_name:
                    md_atom_group = md_selection.atom_indices
                    bd_atom_group = bd_site_indices
                    if len(md_atom_group) != len(bd_atom_group):
                        bd_error_str = "{} atom(s)".format(len(bd_atom_group))
                        md_error_str = "{} atom(s)".format(len(md_atom_group))
                        print(warnstr2.format(bd_error_str, md_error_str))
                        return False
                    
    return True

def check_pqr_residues(
        model: structures.Seekr_model
        ) -> bool:
    """
    Browndye will create lumped charges (test charges) out of entire
    residues. This check will suggest that users split their PQR
    atoms into individual residues to increase accuracy.
    """
    if model.using_scale("brownian_dynamics"):
        bd_engine = model.get_engine_by_scale_type("brownian_dynamics")
        anchor_set_glob = os.path.join(
            model.directory, base.ANCHOR_SETS_DIR, "*", bd_engine.b_surface_directory)
        b_surface_dir = glob.glob(anchor_set_glob)
        if len(b_surface_dir) == 0:
            raise Exception("No Browndye b_surface directories found "
                            "in anchor_sets/.")
        b_surface_dir = b_surface_dir[0]
        pqr_paths = []
        pqr_structures = []
        list_of_residue_lists = []
        for bd_molecule in bd_engine.unpartitioned_settings.molecules:
            pqr_path = os.path.join(b_surface_dir, bd_molecule.pqr_filename)
            pqr_paths.append(pqr_path)
            pqr_structure = parmed.load_file(pqr_path)
            pqr_structures.append(pqr_structure)
            residue_list = []
            for residue in pqr_structure.residues:
                if residue.name != "GHO":
                    residue_list.append(residue)

            list_of_residue_lists.append(residue_list)
        
    else:
        # No BD to check
        return True
    
    warnstr1 = """CHECK FAILURE: The PQR file {} is comprised of a single
    residue, named {}. By default, Browndye2 will lump all the charges in
    a residue into a single "test charge". This feature can be overridden by
    numbering every atom in your PQR file(s) as a different residue. If you
    don't mind this, and wish to proceed, then run this script again, skipping
    all checks."""
    for residue_list, pqr_path in zip(list_of_residue_lists, pqr_paths):
        assert len(residue_list) != 0, "Empty PQR file: {}".format(
            pqr_path)
        if len(residue_list) == 1:
            print(warnstr1.format(pqr_path, residue_list[0].name))
            return False
    
    return True

def check_mutual_neighbor_anchors(
        model: structures.Seekr_model
        ) -> bool:
    """
    Make sure that every anchor's neighbor recognizes the anchor itself
    as a neighbor
    """
    anchors_missing_neighbors = set()
    double_booked_neighbors = set()
    for anchor in model.anchors:
        for milestone in anchor.milestones:
            if not milestone.boundary:
                continue
            anchor2 = model.anchors[milestone.neighbor_anchor_index]
            # now check this anchor to ensure that it has me as a neighbor
            has_me_as_neighbor = False
            for milestone2 in anchor2.milestones:
                if not milestone2.boundary:
                    continue
                if anchor.index == milestone2.neighbor_anchor_index:
                    if has_me_as_neighbor:
                        double_booked_neighbors.add(anchor.index)
                    has_me_as_neighbor = True
                    
            if not has_me_as_neighbor:
                anchors_missing_neighbors.add(anchor.index)
    
    success = True
    if len(anchors_missing_neighbors) > 0:
        warnstr = """CHECK FAILURE: Anchors {} were found to have mismatched
        neighbor anchors. This is likely a bug. Please contact the 
        developers."""
        print(warnstr.format(anchors_missing_neighbors))
        success = False
        
    if len(double_booked_neighbors) > 0:
        warnstr = """CHECK FAILURE: Anchors {} were found to have double-
        booked neighbor anchors. This is likely a bug. Please contact the 
        developers."""
        print(warnstr.format(double_booked_neighbors))
        success = False
        
    return success

def check_mmvt_in_Voronoi_cell(
        model: structures.Seekr_model
        ) -> bool:
    """
    For some reason, a MMVT system may drift out of a Voronoi cell.
    This would most likely indicate a bug, so detect this situation.
    """
    
    for stage in model.stages:
        stage.load_sets_into_model(model)
        if stage.scale_type != "molecular_dynamics":
            continue
        if stage.sampling_method.type != "mmvt":
            continue
        if model.using_scale("molecular_dynamics") is not None:
            md_engine = model.get_engine_by_scale_type("molecular_dynamics")
            if md_engine.hydrogen_mass is not None:
                return True
        for anchor in model.anchors:
            traj = load_structure_with_mdtraj(model, anchor, stage, mode="traj")
            if traj is None:
                continue
            # CV atom indices refer to the full system, not a reporter subset.
            full_topology = _load_mdtraj_topology(
                _mdtraj_topology_filename(model, anchor, stage))
            if traj.n_atoms != full_topology.n_atoms:
                continue
            for frame_index in range(traj.n_frames):
                for milestone in anchor.milestones:
                    result = cv_structures.check_mdtraj_within_boundary(
                        model, traj, milestone.variables, frame_index=frame_index,
                        tolerance=0.001)
                    if result == False:
                        warnstr = "CHECK FAILURE: The MMVT trajectory(ies) "\
                        f"for anchor {anchor.index} do not lie within the "\
                        "anchor boundaries. This could be caused by incorrect "\
                        "modification of files or the model.xml file, or possibly a bug"
                        print(warnstr)
                        return False
    
    return True

def check_for_stuck_BD(
        model: structures.Seekr_model
        ) -> bool:
    """
    Examine BD output to ensure that too many BD trajectories weren't
    stuck.
    """
    for stage in model.stages:
        if stage.scale_type == "brownian_dynamics":
            set_name = stage.set_name
            break
    if model.using_scale("brownian_dynamics"):
        bd_engine = model.get_engine_by_scale_type("brownian_dynamics")
        bd_transition_counts \
            = bd_engine.get_bd_transition_counts(model.directory, set_name)
        if "stuck" in bd_transition_counts:
            if bd_transition_counts["stuck"] > MAX_BD_STUCK:
                warnstr = """CHECK FAILURE: A large number of BD
                trajectories stuck. {} stuck BD trajectories found."""
                print(warnstr.format(bd_transition_counts["stuck"]))
                return False
            else:
                return True
    return True

def _rings_and_bonds(topology):
    """Rings of 3-8 atoms, in cyclic order, and the unique bonds.

    Water rings are omitted. Water bonds stay in the bond list, so a
    water bond can still be found passing through a solute ring. The
    result is reused when the same topology object is checked again.
    """
    cached = _rings_and_bonds_cache.get(topology)
    if cached is not None:
        return cached
    neighbors = [[] for _ in range(topology.n_atoms)]
    bonds = []
    seen = set()
    for atom1, atom2 in topology.bonds:
        i, j = atom1.index, atom2.index
        key = (i, j) if i < j else (j, i)
        if key in seen:
            continue
        seen.add(key)
        bonds.append(key)
        neighbors[i].append(j)
        neighbors[j].append(i)

    def cycle_through(i, j):
        parent = {i: None}
        dist = {i: 0}
        queue = collections.deque([i])
        while queue:
            node = queue.popleft()
            if dist[node] >= MAX_RING_SIZE - 1:
                continue
            for nbr in neighbors[node]:
                if (node == i and nbr == j) or nbr in dist:
                    continue
                parent[nbr] = node
                dist[nbr] = dist[node] + 1
                if nbr == j:
                    cycle = []
                    cur = j
                    while cur is not None:
                        cycle.append(cur)
                        cur = parent[cur]
                    cycle.reverse()
                    return cycle
                queue.append(nbr)
        return None

    rings = {}
    for i, j in bonds:
        cycle = cycle_through(i, j)
        if cycle is None or len(cycle) < MIN_RING_SIZE:
            continue
        if all(topology.atom(atom).residue.is_water for atom in cycle):
            continue
        rings.setdefault(frozenset(cycle), cycle)
    result = list(rings.values()), bonds
    _rings_and_bonds_cache[topology] = result
    return result

def _point_in_polygon(x, y, polygon):
    """Even-odd ray cast. The boundary is not interior."""
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        yi, yj = float(polygon[i, 1]), float(polygon[j, 1])
        if (yi > y) != (yj > y):
            xi, xj = float(polygon[i, 0]), float(polygon[j, 0])
            if x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
        j = i
    return inside

def find_ring_penetrations(traj, frame_indices=None):
    """Bonds through a ring. Each hit is (frame, (atom_a, atom_b), ring atoms)."""
    rings, bonds = _rings_and_bonds(traj.topology)
    if not rings:
        return []
    n_frames = traj.n_frames
    frames = range(n_frames) if frame_indices is None else [
        i for i in frame_indices if 0 <= i < n_frames]
    bond_array = np.asarray(bonds, dtype=int)
    xyz_all = np.asarray(traj.xyz, dtype=np.float64)
    hits = []
    for ring in rings:
        ring_index = np.asarray(ring, dtype=int)
        in_ring = np.zeros(traj.n_atoms, dtype=bool)
        in_ring[ring_index] = True
        keep = bond_array[~(in_ring[bond_array[:, 0]] | in_ring[bond_array[:, 1]])]
        if len(keep) == 0:
            continue
        ring_atoms = tuple(ring)
        for frame in frames:
            xyz = xyz_all[frame]
            ring_xyz = xyz[ring_index]
            centroid = ring_xyz.mean(axis=0)
            centered = ring_xyz - centroid
            span = float(np.linalg.norm(centered, axis=1).max())
            if span > MAX_RING_SPAN_NM:
                continue
            _, singular, vh = np.linalg.svd(centered, full_matrices=False)
            if singular.shape[0] < 2 or float(singular[1]) < 1e-8:
                continue
            basis, normal = vh[:2], vh[-1]
            ring_2d = centered @ basis.T
            p0, p1 = xyz[keep[:, 0]], xyz[keep[:, 1]]
            short = np.linalg.norm(p1 - p0, axis=1) <= MAX_BOND_LENGTH_NM
            cutoff = span + MAX_BOND_LENGTH_NM
            near = ((np.linalg.norm(p0 - centroid, axis=1) <= cutoff)
                    & (np.linalg.norm(p1 - centroid, axis=1) <= cutoff))
            for k in np.flatnonzero(short & near):
                h0 = float(np.dot(p0[k] - centroid, normal))
                h1 = float(np.dot(p1[k] - centroid, normal))
                if h0 * h1 >= 0 or abs(h0) <= PLANE_HEIGHT_EPS_NM \
                        or abs(h1) <= PLANE_HEIGHT_EPS_NM:
                    continue
                t = h0 / (h0 - h1)
                if not 0.0 < t < 1.0:
                    continue
                cross = (p0[k] + t * (p1[k] - p0[k]) - centroid) @ basis.T
                if _point_in_polygon(float(cross[0]), float(cross[1]), ring_2d):
                    hits.append((int(frame),
                                 (int(keep[k, 0]), int(keep[k, 1])), ring_atoms))
    return hits

def _residue_atom(residue, name):
    try:
        return residue.atom(name).index
    except KeyError:
        return None

def _bonds_intact(xyz, indices):
    """False when a periodic image has split this dihedral."""
    for a, b in zip(indices, indices[1:]):
        if np.linalg.norm(xyz[a] - xyz[b]) > MAX_BOND_LENGTH_NM:
            return False
    return True

def find_stereo_problems(traj, frame_indices=None):
    """L alpha carbons, L Ile/Thr beta carbons, and non-Pro trans peptides.

    Each problem is (frame, message). A center is skipped when an atom is
    missing or the periodic box has split one of its bonds. Glycine has no
    CB and is not an alpha-carbon check. A peptide into proline may be cis.
    """
    n_frames = traj.n_frames
    frames = range(n_frames) if frame_indices is None else [
        i for i in frame_indices if 0 <= i < n_frames]
    xyz_all = np.asarray(traj.xyz, dtype=np.float64)
    bonded = set()  # only C-N bonds, stored as (C index, N index)
    for atom1, atom2 in traj.topology.bonds:
        if atom1.name == "C" and atom2.name == "N":
            bonded.add((atom1.index, atom2.index))
        elif atom1.name == "N" and atom2.name == "C":
            bonded.add((atom2.index, atom1.index))

    # (residue label, atom indices, failure text). L centers have a negative
    # dihedral: N-CA-C-CB, CA-CB-CG1-CG2 (Ile), CA-CB-OG1-CG2 (Thr).
    centers = []
    residues = [r for r in traj.topology.residues if not r.is_water]
    for residue in residues:
        if residue.name != "GLY":
            idx = [_residue_atom(residue, n) for n in ("N", "CA", "C", "CB")]
            if None not in idx:
                centers.append((str(residue), idx, "CA is not L"))
        if residue.name in ("ILE", "THR"):
            names = (("CA", "CB", "CG1", "CG2") if residue.name == "ILE"
                     else ("CA", "CB", "OG1", "CG2"))
            idx = [_residue_atom(residue, n) for n in names]
            if None not in idx:
                centers.append((str(residue), idx, "CB is not L"))

    peptides = []
    for r1, r2 in zip(residues, residues[1:]):
        if r1.chain.index != r2.chain.index or r2.name == "PRO":
            continue
        c_index = _residue_atom(r1, "C")
        n_index = _residue_atom(r2, "N")
        if c_index is None or n_index is None or (c_index, n_index) not in bonded:
            continue
        idx = [_residue_atom(r1, "CA"), c_index, n_index, _residue_atom(r2, "CA")]
        if None not in idx:
            peptides.append((f"{r1}-{r2}", idx))

    problems = []
    for frame in frames:
        xyz = xyz_all[frame]
        live = [(label, idx, text) for label, idx, text in centers
                if _bonds_intact(xyz, idx)]
        if live:
            angles = mdtraj.compute_dihedrals(
                traj.slice(frame, copy=False), [idx for _, idx, _ in live])[0]
            for (label, idx, text), angle in zip(live, angles):
                if angle >= 0.0:
                    problems.append((int(frame), f"{label} {text}"))
        live_pep = [(label, idx) for label, idx in peptides
                    if _bonds_intact(xyz, idx)]
        if live_pep:
            omegas = mdtraj.compute_dihedrals(
                traj.slice(frame, copy=False), [idx for _, idx in live_pep])[0]
            for (label, idx), omega in zip(live_pep, omegas):
                if abs(omega) < np.pi / 2:
                    problems.append((int(frame), f"cis peptide {label}"))
    return problems

def _md_check_targets(model, stage):
    if stage.scope == "unpartitioned":
        return [model.get_engine_by_scale_type(
            "molecular_dynamics").unpartitioned_settings]
    return [anchor for anchor in model.anchors
            if "molecular_dynamics" in anchor.scale_types]

def _swarm_ids_for_geometry_check(model, target, stage, mode):
    """Every swarm member: starting-structure ids, plus trajectory ids."""
    set_name = stage.set_name or ""
    swarm_ids = set(target.get_starting_structure_swarm_ids(
        model.directory, stage.input_stage_index, set_name) or [0])
    if mode == "traj":
        directory = _stage_check_directory(model, target, stage)
        for path in glob.glob(os.path.join(directory, "*swarm_*")):
            match = re.search(r"swarm_(\d+)", os.path.basename(path))
            if match:
                swarm_ids.add(int(match.group(1)))
    return sorted(swarm_ids)

def _md_stage_has_trajectory(model, stage) -> bool:
    stage.load_sets_into_model(model)
    for target in _md_check_targets(model, stage):
        if target.stage_parameters.get(stage.name) is None:
            continue
        directory = _stage_check_directory(model, target, stage)
        for swarm_id in _swarm_ids_for_geometry_check(
                model, target, stage, "traj"):
            if _position_trajectory_filenames(directory, stage, swarm_id):
                return True
    return False

def _geometry_check_stages(model, mode, last_trajectory_only):
    stages = [stage for stage in model.stages if stage.type == "md_stage"]
    if mode != "traj" or not last_trajectory_only:
        return stages
    last = None
    for stage in stages:
        if _md_stage_has_trajectory(model, stage):
            last = stage
    return [] if last is None else [last]

def _iter_geometry_structures(model, mode, last_trajectory_only):
    """Yield (stage, where, swarm_id, traj, frame) for ring and stereo checks."""
    last_only = mode == "traj" and last_trajectory_only
    for stage in _geometry_check_stages(model, mode, last_trajectory_only):
        stage.load_sets_into_model(model)
        for target in _md_check_targets(model, stage):
            if target.stage_parameters.get(stage.name) is None:
                continue
            where = (f"anchor {target.index}"
                     if isinstance(target, structures.Anchor)
                     else "unpartitioned settings")
            for swarm_id in _swarm_ids_for_geometry_check(
                    model, target, stage, mode):
                traj = load_structure_with_mdtraj(
                    model, target, stage, swarm_id=swarm_id, mode=mode,
                    last_frame_only=last_only)
                if traj is None or traj.n_frames == 0:
                    continue
                if last_only:
                    filenames = _position_trajectory_filenames(
                        _stage_check_directory(model, target, stage),
                        stage, swarm_id)
                    frame = sum(len(mdtraj.open(name)) for name in filenames) - 1
                    yield stage, where, swarm_id, traj, frame
                else:
                    yield stage, where, swarm_id, traj, 0

def check_protein_stereochemistry(model, mode="pdb", last_trajectory_only=True):
    """Fail on a D amino acid, an inverted Ile/Thr CB, or a non-Pro cis
    peptide. "pdb" checks starting structures. "traj" checks trajectories.
    If last_trajectory_only is True, "traj" checks only the last frame of
    the last stage that has a trajectory, for every swarm member. Missing
    files are skipped."""
    if model.using_toy() or not model.using_scale("molecular_dynamics"):
        return True
    passed = True
    for stage, where, swarm_id, traj, frame in _iter_geometry_structures(
            model, mode, last_trajectory_only):
        check_frame = 0 if (mode == "traj" and last_trajectory_only) else frame
        for _, message in find_stereo_problems(traj, [check_frame]):
            print("CHECK FAILURE: "
                  f"{message} in {where}, stage {stage.name}, "
                  f"swarm {swarm_id}, frame {frame}.")
            passed = False
    return passed

# TODO: this check is AI-generated, review and condense by hand.
def check_ring_penetrations(model, mode="pdb", last_trajectory_only=True):
    """Fail if a bond passes through a ring. "pdb" checks starting
    structures. "traj" checks trajectories. If last_trajectory_only is
    True, "traj" checks only the last frame of the last stage that has a
    trajectory, for every swarm member. Missing files are skipped."""
    if model.using_toy() or not model.using_scale("molecular_dynamics"):
        return True
    passed = True
    for stage, where, swarm_id, traj, frame in _iter_geometry_structures(
            model, mode, last_trajectory_only):
        check_frame = 0 if (mode == "traj" and last_trajectory_only) else frame
        for _, (i, j), ring in find_ring_penetrations(traj, [check_frame]):
            atom_a, atom_b = traj.topology.atom(i), traj.topology.atom(j)
            print("CHECK FAILURE: bond "
                  f"{atom_a.name} ({atom_a.residue.name}"
                  f"{atom_a.residue.resSeq}, index {atom_a.index}) -- "
                  f"{atom_b.name} ({atom_b.residue.name}"
                  f"{atom_b.residue.resSeq}, index {atom_b.index}) "
                  f"passes through ring {list(ring)} in {where}, "
                  f"stage {stage.name}, swarm {swarm_id}, frame {frame}.")
            passed = False
    return passed

def check_pre_simulation_all(
        model, 
        silent: bool = False):
    """
    After the completion of the prepare stage, check inputs for some
    of the most common problems and mistakes a user is likely to 
    encounter. If a check fails, raise an Exception.
    
    Parameters:
    -----------
    model : Model()
        The SEEKR2 model object containing all calculation information.
        
    Returns:
    None
    """
    curdir = os.getcwd()
    _load_mdtraj_topology.cache_clear()
    check_passed_list = []
    #check_passed_list.append(check_pre_sim_bubbles(model))
    if not model.using_toy():
        check_passed_list.append(check_pre_sim_MD_and_BD_salt_concentration(model))
        # Skipping for now since many molecules have multimers or missing loops.
        # Can rely on seekrflow selection and future visualization to catch.
        # IDEA: check if one is entirely on the protein.
        #check_passed_list.append(check_atom_selections_on_same_molecule(model))
        check_passed_list.append(check_atom_selections_MD_BD(model))
        check_passed_list.append(check_pqr_residues(model))
        check_passed_list.append(check_ring_penetrations(model, mode="pdb"))
        check_passed_list.append(check_protein_stereochemistry(model, mode="pdb"))
    else:
        # Checks for toy systems
        pass

    check_passed_list.append(check_systems_within_Voronoi_cells(model))
    # NOTE: removing this check because I want to implement multiple bulk anchors
    #  in the prepare and run stages (will be lumped into a single bulk for analyze).
    #check_passed_list.append(check_for_one_bulk_anchor(model))
    check_passed_list.append(check_mutual_neighbor_anchors(model))

    no_failures = True
    for check_passed in check_passed_list:
        if not check_passed:
            no_failures = False
    
    os.chdir(curdir)
    if no_failures:
        if not silent:
            print("All pre-simulation checks passed.")
        return
    else:
        check_fail_str = "One or more fatal pre-simulation checks failed. It "\
        "is highly recommended that you address and correct each of these "\
        "problems. However, you can force SEEKR to skip these checks by using "\
        "the --skip_checks (-s) argument on prepare.py. If these checks were "\
        "performed using prepare.py, the model was saved, and though it is "\
        "not recommended, you may choose to proceed with the calculation "\
        "regardless of these failed checks."
        print(check_fail_str)
        raise Exception("The SEEKR2 calculation should not proceed due "\
                        "to failed pre-simulation checks.")
    

def check_post_simulation_all(
        model: structures.Seekr_model,
        silent: bool = False,
        last_trajectory_only: bool = True,
        ) -> None:
    """
    After the completion of the run stage, check simulation files
    for some of the most common problems and mistakes a user is likely 
    to encounter. If a check fails, raise an Exception.
    
    Parameters:
    -----------
    model : Seekr_model()
        The seekr model object containing all calculation information.
    
    last_trajectory_only : bool, Default True
        If True, ring penetration and geometry checks use only the last
        frame of the last stage that has a trajectory, for every swarm
        member. If False, those checks run on frame 0 of every MD stage.
    
    Returns:
    None
    """
    
    curdir = os.getcwd()
    _load_mdtraj_topology.cache_clear()
    check_passed_list = []
    if model.using_toy():
        pass
    else:
        check_passed_list.append(check_mmvt_in_Voronoi_cell(model))
        check_passed_list.append(check_ring_penetrations(
            model, mode="traj", last_trajectory_only=last_trajectory_only))
        check_passed_list.append(check_protein_stereochemistry(
            model, mode="traj", last_trajectory_only=last_trajectory_only))
    
    check_passed_list.append(check_for_stuck_BD(model))
    
    no_failures = True
    for check_passed in check_passed_list:
        if not check_passed:
            no_failures = False
    
    os.chdir(curdir)
    if no_failures:
        if not silent:
            print("All post-simulation checks passed.")
        return
    else:
        check_fail_str = "One or more fatal post-simulation checks failed. It "\
        "is highly recommended that you address and correct each of these "\
        "problems. However, you can force SEEKR to skip these checks by using "\
        "the --skip_checks (-s) argument on analyze.py."
        print(check_fail_str)
        raise Exception("The SEEKR2 calculation can not proceed due "\
                        "to failed post-simulation checks.")
    
    return

if __name__ == "__main__":
    argparser = argparse.ArgumentParser(
        description="Check SEEKR2 calculations for common problems both "\
        "before and after simulations.")
    
    argparser.add_argument(
        "model_file", metavar="MODEL_FILE", type=str, 
        help="name of model file for OpenMMVT calculation. This would be the "\
        "XML file generated in the prepare stage.")
    
    args = argparser.parse_args() # parse the args into a dictionary
    args = vars(args)
    model_file = args["model_file"]
    model = structures.load_model(model_file)
    check_pre_simulation_all(model)
    check_post_simulation_all(model)
