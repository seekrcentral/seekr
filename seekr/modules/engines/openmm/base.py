from __future__ import annotations
"""
modules/engines/openmm/base.py

Base functions, types, and constants for the OpenMM engine.

Imports only allowed from modules/base.py, modules/engines/base.py 
and external libraries.
Imported by anything in the modules/engines/openmm subdirectory.
"""

import re
import typing

import numpy as np
import openmm

if typing.TYPE_CHECKING:
    import openmm.unit as unit

def assert_good_box_vectors(box_vectors: "unit.Quantity") -> None:
    """
    Assert that the box vectors are good.
    """
    assert box_vectors is not None, "No box vectors found in PDB"\
        "file. Box vectors for an anchor must be defined with a CRYST "\
        "line within the PDB file, or explicitly set in the model "\
        "input XML file."
    length1 = np.linalg.norm(box_vectors[0].value_in_unit(unit.nanometers))
    length2 = np.linalg.norm(box_vectors[1].value_in_unit(unit.nanometers))
    length3 = np.linalg.norm(box_vectors[2].value_in_unit(unit.nanometers))
    assert (length1 > 0.0) and (length2 > 0.0) and (length3 > 0.0), \
        "Box vector length(s) of zero detected. Please check box vectors in " \
        "input PDB."

# TODO: marked for removal
def get_box_vectors_from_pdb(pdb_filename: str) -> "unit.Quantity":
    """
    Extract the box_vectors from the CRYST line in a pdb file.
    """
    import openmm.unit as unit
    import openmm.app as openmm_app
    pdb_obj = openmm_app.PDBFile(pdb_filename)
    box_vectors = pdb_obj.topology.getPeriodicBoxVectors()
    assert_good_box_vectors(box_vectors)
    return box_vectors

def convert_openmm_to_python_expr(
        old_function_str: str) -> str:
    """
    Convert the expression from a form used by OpenMM
    to a form used by Python.
    """
    new_function_str = re.sub(r"\^", "**", old_function_str)
    return new_function_str

class Force_group_allocator:
    """
    Pass this object around to assign force groups from different objects
    to the OpenMM simulation, including sampling methods, reporters, and
    CVs.
    """
    def __init__(
            self, system: 
            openmm.System):
        self._system = system
        self._by_name: dict[str, int] = {}

    def reserve(
            self, 
            name: str) -> int:
        """
        Return the group already stored for name,
        or the lowest free group in 1..31.
        """
        if name in self._by_name:
            return self._by_name[name]
        used = {force.getForceGroup() for force in self._system.getForces()}
        used.update(self._by_name.values())
        free = [group for group in range(1, 32) if group not in used]
        if not free:
            raise RuntimeError(
                f"No free OpenMM force groups available for '{name}'.")
        group = free[0]
        self._by_name[name] = group
        return group

    def assign_energy_components(self) -> dict[str, int]:
        """
        Move group-0 bond, angle, torsion, and nonbonded forces 
        into reserved groups.

        A second call returns the groups reserved by the first 
        call. Forces that are not one of these types stay in group 0.
        """
        categories: dict[str, tuple[type, ...]] = {
            "bond": (openmm.HarmonicBondForce,),
            "angle": (openmm.HarmonicAngleForce,),
            "dihedral": (openmm.PeriodicTorsionForce,),
            "nonbonded": (openmm.NonbondedForce,),
        }
        assigned: dict[str, int] = {}
        for name, types in categories.items():
            if name in self._by_name:
                assigned[name] = self._by_name[name]
                continue
            forces = [
                force for force in self._system.getForces()
                if force.getForceGroup() == 0 and isinstance(force, types)
            ]
            if not forces:
                continue
            group = self.reserve(name)
            for force in forces:
                force.setForceGroup(group)
            assigned[name] = group
        return assigned