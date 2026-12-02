from __future__ import annotations
from __future__ import annotations
"""
modules/reporters/openmm_interface.py

Reporters that interface with OpenMM.
"""

import os
import sys
import re
import glob
import json
import time
import math
import typing
import importlib

from attrs import define, field
import numpy as np
import openmm
import openmm.app as openmm_app
import openmm.unit as unit

import seekr.modules.base as base
import seekr.modules.collective_variables.base as cv_base
import seekr.modules.structures as structures
import seekr.modules.reporters.structures as reporters_structures

if typing.TYPE_CHECKING:
    import seekr.modules.sampling_methods.openmm_interface as sampl_meth_omm_int

try:
    import bz2
    have_bz2 = True
except: have_bz2 = False

try:
    import gzip
    have_gzip = True
except: have_gzip = False

def _openmm_box_to_array(box_vectors) -> np.ndarray | None:
    """
    Convert OpenMM periodic box vectors (Quantity, Vec3 tuple, or array)
    to a (3, 3) array whose rows are box vectors in nanometers.
    """
    if box_vectors is None:
        return None
    if hasattr(box_vectors, "value_in_unit"):
        arr = np.asarray(
            box_vectors.value_in_unit(unit.nanometer), dtype=float)
    else:
        rows = []
        for v in box_vectors:
            if hasattr(v, "value_in_unit"):
                rows.append(np.asarray(
                    v.value_in_unit(unit.nanometer), dtype=float))
            elif hasattr(v, "x"):
                rows.append(np.array(
                    [float(v.x), float(v.y), float(v.z)], dtype=float))
            else:
                rows.append(np.asarray(v, dtype=float).reshape(3))
        arr = np.array(rows, dtype=float)
    if arr.shape != (3, 3):
        arr = np.reshape(arr, (3, 3))
    return arr


def _load_prior_filled(json_filename: str, format: str) -> frozenset:
    """
    Scan all reporter JSON files from prior restarts and return a frozenset of
    indices that were already filled. Only files other than json_filename itself
    are read (the current run's file may not exist yet).

    :param json_filename: absolute path of the *current* run's JSON file,
        e.g. ``.../conventional2.swarm_0.my_reporter.json``.
    :param format: ``"anchor"`` or ``"cv"``.
    :returns: frozenset of int — anchor indices ("anchor") or bin indices ("cv")
        that were filled in any prior restart.
    """
    directory = os.path.dirname(os.path.abspath(json_filename))
    basename = os.path.basename(json_filename)
    # Replace the first run of digits in the basename with '*' to match all restarts.
    glob_basename = re.sub(r'\d+', '*', basename, count=1)
    prior_files = sorted(glob.glob(os.path.join(directory, glob_basename)))
    # Exclude the current run's file (may not exist yet, but be safe).
    prior_files = [p for p in prior_files if os.path.abspath(p) != os.path.abspath(json_filename)]
    filled: set[int] = set()
    for path in prior_files:
        try:
            with open(path, "r") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if format == "anchor":
            for v in data.values():
                if v.get("filled", False):
                    filled.add(int(v["index"]))
        elif format == "cv":
            for v in data.values():
                if v.get("frame_index", -1) >= 0:
                    filled.add(int(v["index"]))
    return frozenset(filled)


class Base_reporter_openmm_interface(typing.Protocol):
    """
    A base class for a reporter using the OpenMM engine.
    """

    def get_progress(self) -> float:
        """
        Return simulation progress as a float in [0.0, 1.0].
        """
        ...

def _subset_topology(topology, atom_subset: list[int]) -> openmm_app.Topology:
    if len(atom_subset) == 0:
        raise ValueError("atomSubset cannot be an empty list")
    if sorted(set(atom_subset)) != list(atom_subset):
        raise ValueError(
            "atomSubset must be strictly increasing unique indices")
    if atom_subset[0] < 0 or atom_subset[-1] >= topology.getNumAtoms():
        raise ValueError(
            "atomSubset indices must lie in [0, number of atoms)")
    subset = openmm_app.Topology()
    chosen = set(atom_subset)
    index_to_atom = {}
    for chain in topology.chains():
        new_chain = None
        for res in chain.residues():
            chosen_atoms = [a for a in res.atoms() if a.index in chosen]
            if not chosen_atoms:
                continue
            if new_chain is None:
                new_chain = subset.addChain(chain.id)
            new_res = subset.addResidue(
                res.name, new_chain, res.id, res.insertionCode)
            for atom in chosen_atoms:
                index_to_atom[atom.index] = subset.addAtom(
                    atom.name, atom.element, new_res, atom.id)
    subset.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    for bond in topology.bonds():
        if bond[0].index in chosen and bond[1].index in chosen:
            subset.addBond(
                index_to_atom[bond[0].index],
                index_to_atom[bond[1].index],
                bond.type, bond.order)
    return subset

class _ArrayTrajectoryReporter:
    """Write a per-atom array into a DCD, XTC, or PDB file.
    The writers accept lengths only. ``native_unit`` is stripped and the
    numbers are stored as nanometers, so a reader that loads positions in
    nanometers recovers the original values. For a subset DCD or XTC,
    ``make_topology`` writes ``<stem>.topology.pdb`` beside the trajectory.
    """
    def __init__(self, file_path, reportInterval, native_unit, include,
                 append=False, extension="dcd", atomSubset=None,
                 make_topology=False, enforcePeriodicBox=True):
        if extension not in ("dcd", "xtc", "pdb"):
            raise ValueError(f"Unsupported extension {extension}.")
        if extension == "pdb" and append:
            raise ValueError("append must be False for a PDB file.")
        self._file_path = file_path
        self._reportInterval = reportInterval
        self._native_unit = native_unit
        self._include = include
        self._append = append
        self._extension = extension
        self._atomSubset = atomSubset
        self._make_topology = make_topology and atomSubset is not None
        self._enforcePeriodicBox = enforcePeriodicBox
        self._subsetTopology = None
        self._topology_written = False
        self._traj = None
        self._topology = None
        self._nextModel = 0
        self._out = None
        if extension == "dcd":
            self._out = open(file_path, "r+b" if append else "wb")
        elif extension == "pdb":
            self._out = open(file_path, "w")
        elif not append:
            open(file_path, "wb").close()
    def describeNextReport(self, simulation):
        steps = self._reportInterval - (
            simulation.currentStep % self._reportInterval)
        return {"steps": steps, "periodic": self._enforcePeriodicBox, 
                "include": [self._include]}
    def _frame(self, simulation, raw_values):
        arr = np.asarray(
            raw_values.value_in_unit(self._native_unit), dtype=float)
        topology = simulation.topology
        if self._atomSubset is not None:
            if self._subsetTopology is None:
                self._subsetTopology = _subset_topology(
                    topology, self._atomSubset)
            arr = arr[self._atomSubset]
            topology = self._subsetTopology
            if self._make_topology and not self._topology_written:
                zeros = unit.Quantity(
                    np.zeros((topology.getNumAtoms(), 3)), unit.nanometer)
                topo_path = os.path.splitext(self._file_path)[0] + ".topology.pdb"
                with open(topo_path, "w") as fh:
                    openmm_app.PDBFile.writeFile(topology, zeros, fh)
                self._topology_written = True
        return topology, unit.Quantity(arr, unit.nanometer)

    def _write(self, simulation, raw_values, periodic_box_vectors=None):
        topology, values = self._frame(simulation, raw_values)
        if self._extension == "dcd":
            if self._traj is None:
                self._traj = openmm_app.DCDFile(
                    self._out, topology, simulation.integrator.getStepSize(),
                    simulation.currentStep, self._reportInterval, self._append)
            self._traj.writeModel(values, periodicBoxVectors=periodic_box_vectors)
        elif self._extension == "xtc":
            if self._traj is None:
                self._traj = openmm_app.XTCFile(
                    self._file_path, topology,
                    simulation.integrator.getStepSize(),
                    simulation.currentStep, self._reportInterval, self._append)
            self._traj.writeModel(values, periodicBoxVectors=periodic_box_vectors)
        else:
            if periodic_box_vectors is not None:
                topology.setPeriodicBoxVectors(periodic_box_vectors)
            if self._nextModel == 0:
                openmm_app.PDBFile.writeHeader(topology, self._out)
                self._topology = topology
            self._nextModel += 1
            openmm_app.PDBFile.writeModel(
                topology, values, self._out, self._nextModel)
            self._out.flush()

    def __del__(self):
        if self._extension == "pdb" and self._topology is not None:
            openmm_app.PDBFile.writeFooter(self._topology, self._out)
        if self._out is not None and not self._out.closed:
            self._out.close()

class PositionOpenMMReporter(_ArrayTrajectoryReporter):
    def __init__(self, file_path, reportInterval, append=False,
                 extension="dcd", atomSubset=None, make_topology=False,
                 enforcePeriodicBox=True):
        super().__init__(
            file_path, reportInterval,
            native_unit=unit.nanometer,
            include="positions", append=append, extension=extension,
            atomSubset=atomSubset, make_topology=make_topology,
            enforcePeriodicBox=enforcePeriodicBox)
    def report(self, simulation, state):
        self._write(
            simulation, 
            state.getPositions(asNumpy=True),
            state.getPeriodicBoxVectors())

@define
class Position_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    A position reporter for SEEKR.
    """
    _reporter: reporters_structures.Position_reporter = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        filename = kwargs["filename"]
        toy_mode = kwargs["toy_mode"]
        if toy_mode:
            enforce_periodic_box = False
        else:
            enforce_periodic_box = self._reporter.enforce_periodic_box
        openmm_reporter = PositionOpenMMReporter(
            file_path=filename, reportInterval=self._reporter.interval, append=False,
            extension=self._reporter.extension,
            atomSubset=self._reporter.atom_subset,
            make_topology=self._reporter.make_topology,
            enforcePeriodicBox=enforce_periodic_box)
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()

    def get_progress(self) -> float:
        """
        Position reporters have no notion of partial progress.
        """
        return 1.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

class VelocityOpenMMReporter(_ArrayTrajectoryReporter):
    def __init__(self, file_path, reportInterval, append=False,
                 extension="dcd", atomSubset=None, make_topology=False):
        super().__init__(
            file_path, reportInterval,
            native_unit=unit.nanometer / unit.picosecond,
            include="velocities", append=append, extension=extension,
            atomSubset=atomSubset, make_topology=make_topology)
    def report(self, simulation, state):
        self._write(
            simulation, 
            state.getVelocities(asNumpy=True),
            state.getPeriodicBoxVectors())

@define
class Velocity_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    A velocity reporter for SEEKR.
    """
    _reporter: reporters_structures.Velocity_reporter = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        filename = kwargs["filename"]
        openmm_reporter = VelocityOpenMMReporter(
            file_path=filename, reportInterval=self._reporter.interval, append=False,
            extension=self._reporter.extension,
            atomSubset=self._reporter.atom_subset,
            make_topology=self._reporter.make_topology)
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()

    def get_progress(self) -> float:
        """
        Position reporters have no notion of partial progress.
        """
        return 1.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

class ForceOpenMMReporter(_ArrayTrajectoryReporter):
    def __init__(self, file_path, reportInterval, append=False,
                 extension="dcd", atomSubset=None, make_topology=False):
        super().__init__(
            file_path, reportInterval,
            native_unit=unit.kilojoules_per_mole / unit.nanometer,
            include="forces", append=append, extension=extension,
            atomSubset=atomSubset, make_topology=make_topology)
    def report(self, simulation, state):
        self._write(
            simulation, 
            state.getForces(asNumpy=True),
            state.getPeriodicBoxVectors())

@define
class Force_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    A force reporter for SEEKR.
    """
    _reporter: reporters_structures.Force_reporter = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        filename = kwargs["filename"]
        openmm_reporter = ForceOpenMMReporter(
            file_path=filename, reportInterval=self._reporter.interval, append=False,
            extension=self._reporter.extension,
            atomSubset=self._reporter.atom_subset,
            make_topology=self._reporter.make_topology)
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()

    def get_progress(self) -> float:
        """
        Position reporters have no notion of partial progress.
        """
        return 1.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

class DetailedStateDataReporter(object):
    """DetailedStateDataReporter outputs information about a simulation, 
    such as energy and temperature, to a file.

    To use it, create a StateDataReporter, then add it to the Simulation's 
    list of reporters.  The set of data to write is configurable using boolean 
    flags passed to the constructor.  By default the data is written in 
    comma-separated-value (CSV) format, but you can specify a different 
    separator to use.
    """

    def __init__(self, file, reportInterval, step=False, time=False, 
                 potentialEnergy=False, kineticEnergy=False, totalEnergy=False, 
                 temperature=False, volume=False, density=False, progress=False, 
                 remainingTime=False, speed=False, elapsedTime=False, 
                 bondEnergy=False, angleEnergy=False, dihedralEnergy=False,
                 nonbondedEnergy=False, xy_area=False, membrane_atom_indices=None,
                 separator=',', systemMass=None, totalSteps=None, append=False,
                 component_groups: dict[str, int] = {}):
        """Create a DetailedStateDataReporter.

        Parameters
        ----------
        file : string or file
            The file to write to, specified as a file name or file object
        reportInterval : int
            The interval (in time steps) at which to write frames
        step : bool=False
            Whether to write the current step index to the file
        time : bool=False
            Whether to write the current time to the file
        potentialEnergy : bool=False
            Whether to write the potential energy to the file
        kineticEnergy : bool=False
            Whether to write the kinetic energy to the file
        totalEnergy : bool=False
            Whether to write the total energy to the file
        temperature : bool=False
            Whether to write the instantaneous temperature to the file
        volume : bool=False
            Whether to write the periodic box volume to the file
        density : bool=False
            Whether to write the system density to the file
        progress : bool=False
            Whether to write current progress (percent completion) to the file.
            If this is True, you must also specify totalSteps.
        remainingTime : bool=False
            Whether to write an estimate of the remaining clock time until
            completion to the file.  If this is True, you must also specify
            totalSteps.
        speed : bool=False
            Whether to write an estimate of the simulation speed in ns/day to
            the file
        elapsedTime : bool=False
            Whether to write the elapsed time of the simulation in seconds to
            the file.
        bondEnergy : bool=False
            Whether to write the bond energy to the file.
        angleEnergy : bool=False
            Whether to write the angle energy to the file.
        dihedralEnergy : bool=False
            Whether to write the dihedral energy to the file.
        nonbondedEnergy : bool=False
            Whether to write the nonbonded energy to the file.
        xy_area : bool=False
            Whether to write the area of the xy plane to the file.
        membrane_atom_indices : list[int]=None
            The indices of the phosphorus atoms to use for the membrane thickness 
            calculation. If None, membrane thickness will not be reported.
        separator : string=','
            The separator to use between columns in the file
        systemMass : mass=None
            The total mass to use for the system when reporting density.  If
            this is None (the default), the system mass is computed by summing
            the masses of all particles.  This parameter is useful when the
            particle masses do not reflect their actual physical mass, such as
            when some particles have had their masses set to 0 to immobilize
            them.
        totalSteps : int=None
            The total number of steps that will be included in the simulation.
            This is required if either progress or remainingTime is set to True,
            and defines how many steps will indicate 100% completion.
        append : bool=False
            If true, append to an existing file.  This has two effects.  First,
            the file is opened in append mode.  Second, the header line is not
            written, since there is assumed to already be a header line at the
            start of the file.
        component_groups : dict[str, int] = {}
            The force groups to use for the reporter bond, angle, dihedral, and 
            nonbonded energies.
        """
        self._reportInterval = reportInterval
        self._openedFile = isinstance(file, str)
        if (progress or remainingTime) and totalSteps is None:
            raise ValueError("Reporting progress or remaining time requires total "\
                "steps to be specified")
        if self._openedFile:
            # Detect the desired compression scheme from the filename extension
            # and open all files unbuffered
            if file.endswith(".gz"):
                if not have_gzip:
                    raise RuntimeError("Cannot write .gz file because Python "\
                        "could not import gzip library")
                if append:
                    raise ValueError("Appending is not supported when writing "\
                        "to a compressed file")
                self._out = gzip.GzipFile(fileobj=open(file, "wb", 0))
            elif file.endswith(".bz2"):
                if not have_bz2:
                    raise RuntimeError("Cannot write .bz2 file because Python "\
                        "could not import bz2 library")
                if append:
                    raise ValueError("Appending is not supported when writing "\
                        "to a compressed file")
                self._out = bz2.BZ2File(file, "w", 0)
            else:
                self._out = open(file, "a" if append else "w")
        else:
            self._out = file
        self._step = step
        self._time = time
        self._potentialEnergy = potentialEnergy
        self._kineticEnergy = kineticEnergy
        self._totalEnergy = totalEnergy
        self._temperature = temperature
        self._volume = volume
        self._density = density
        self._progress = progress
        self._remainingTime = remainingTime
        self._speed = speed
        self._elapsedTime = elapsedTime
        self._bondEnergy = bondEnergy
        self._angleEnergy = angleEnergy
        self._dihedralEnergy = dihedralEnergy
        self._nonbondedEnergy = nonbondedEnergy
        self._xy_area = xy_area
        self._membrane_atom_indices = membrane_atom_indices
        self._separator = separator
        self._totalMass = systemMass
        self._totalSteps = totalSteps
        self._append = append
        self._component_groups = component_groups
        self._hasInitialized = False
        self._needsPositions = False
        self._needsVelocities = False
        self._needsForces = False
        self._needEnergy = potentialEnergy or kineticEnergy or totalEnergy or temperature
        self._includes = ['energy'] if self._needEnergy else []
        if self._membrane_atom_indices:
            self._includes.append('positions')

    def describeNextReport(self, simulation):
        """Get information about the next report this object will generate.

        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for

        Returns
        -------
        dict
            A dictionary describing the required information for the next report
        """
        steps = self._reportInterval - simulation.currentStep%self._reportInterval
        return {'steps':steps, 'periodic':None, 'include':self._includes}

    def report(self, simulation, state):
        """Generate a report.

        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for
        state : State
            The current state of the simulation
        """
        if not self._hasInitialized:
            self._initializeConstants(simulation)
            headers = self._constructHeaders()
            if not self._append:
                print('#"%s"' % ('"'+self._separator+'"').join(headers), file=self._out)
            try:
                self._out.flush()
            except AttributeError:
                pass
            self._initialClockTime = time.time()
            self._initialSimulationTime = state.getTime()
            self._initialSteps = simulation.currentStep
            self._hasInitialized = True

        # Check for errors.
        self._checkForErrors(simulation, state)

        # Query for the values
        values = self._constructReportValues(simulation, state)

        # Write the values.
        print(self._separator.join(str(v) for v in values), file=self._out)
        try:
            self._out.flush()
        except AttributeError:
            pass

    def _constructReportValues(self, simulation, state):
        """Query the simulation for the current state of our observables of interest.

        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for
        state : State
            The current state of the simulation

        Returns
        -------
        A list of values summarizing the current state of
        the simulation, to be printed or saved. Each element in the list
        corresponds to one of the columns in the resulting CSV file.
        """
        values = []
        box = state.getPeriodicBoxVectors()
        if self._volume or self._density:
            volume = state.getPeriodicBoxVolume()
        clockTime = time.time()
        energies = {}
        if self._bondEnergy or self._angleEnergy or self._dihedralEnergy \
                or self._nonbondedEnergy:
            for i, name in enumerate(
                    ['Bond', 'Angle', 'Dihedral', 'Nonbonded']):
                try:
                    group = self._component_groups.get(name.lower())
                    if group is None:
                        energies[name] = 0.0
                        continue
                    energy = simulation.context.getState(
                        getEnergy=True, groups={group}).getPotentialEnergy()
                    energies[name] = energy.value_in_unit(
                        unit.kilojoules_per_mole)
                except:
                    energies[name] = 0.0
        if self._progress:
            values.append('%.1f%%' % (100.0*simulation.currentStep/self._totalSteps))
        if self._step:
            values.append(simulation.currentStep)
        if self._time:
            values.append(state.getTime().value_in_unit(unit.picosecond))
        if self._potentialEnergy:
            values.append(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        if self._kineticEnergy:
            values.append(state.getKineticEnergy().value_in_unit(unit.kilojoules_per_mole))
        if self._totalEnergy:
            values.append((state.getKineticEnergy()+state.getPotentialEnergy()).value_in_unit(unit.kilojoules_per_mole))
        if self._temperature:
            integrator = simulation.context.getIntegrator()
            if hasattr(integrator, 'computeSystemTemperature'):
                values.append(integrator.computeSystemTemperature().value_in_unit(unit.kelvin))
            else:
                values.append((2*state.getKineticEnergy()/(self._dof*unit.MOLAR_GAS_CONSTANT_R)).value_in_unit(unit.kelvin))
        if self._volume:
            values.append(volume.value_in_unit(unit.nanometer**3))
        if self._density:
            values.append((self._totalMass/volume).value_in_unit(unit.gram/unit.item/unit.milliliter))
        if self._speed:
            elapsedDays = (clockTime-self._initialClockTime)/86400.0
            elapsedNs = (state.getTime()-self._initialSimulationTime).value_in_unit(unit.nanosecond)
            if elapsedDays > 0.0:
                values.append('%.3g' % (elapsedNs/elapsedDays))
            else:
                values.append('--')
        if self._elapsedTime:
            values.append(time.time() - self._initialClockTime)
        if self._remainingTime:
            elapsedSeconds = clockTime-self._initialClockTime
            elapsedSteps = simulation.currentStep-self._initialSteps
            if elapsedSteps == 0:
                value = '--'
            else:
                estimatedTotalSeconds = (self._totalSteps-self._initialSteps)*elapsedSeconds/elapsedSteps
                remainingSeconds = int(estimatedTotalSeconds-elapsedSeconds)
                remainingDays = remainingSeconds//86400
                remainingSeconds -= remainingDays*86400
                remainingHours = remainingSeconds//3600
                remainingSeconds -= remainingHours*3600
                remainingMinutes = remainingSeconds//60
                remainingSeconds -= remainingMinutes*60
                if remainingDays > 0:
                    value = "%d:%d:%02d:%02d" % (remainingDays, remainingHours, remainingMinutes, remainingSeconds)
                elif remainingHours > 0:
                    value = "%d:%02d:%02d" % (remainingHours, remainingMinutes, remainingSeconds)
                elif remainingMinutes > 0:
                    value = "%d:%02d" % (remainingMinutes, remainingSeconds)
                else:
                    value = "0:%02d" % remainingSeconds
            values.append(value)
        if self._bondEnergy:
            values.append(energies['Bond'])
        if self._angleEnergy:
            values.append(energies['Angle'])
        if self._dihedralEnergy:
            values.append(energies['Dihedral'])
        if self._nonbondedEnergy:
            values.append(energies['Nonbonded'])
        if self._xy_area:
            try:
                if box is not None:
                    # Calculate XY area using cross product to handle sheared boxes
                    vec_x = np.array([box[0][0].value_in_unit(unit.nanometer),
                                    box[0][1].value_in_unit(unit.nanometer),
                                    box[0][2].value_in_unit(unit.nanometer)])
                    vec_y = np.array([box[1][0].value_in_unit(unit.nanometer),
                                    box[1][1].value_in_unit(unit.nanometer),
                                    box[1][2].value_in_unit(unit.nanometer)])
                    cross_product = np.cross(vec_x, vec_y)
                    xy_area = np.linalg.norm(cross_product)
                else:
                    xy_area = 0.0
            except:
                xy_area = 0.0
            values.append(xy_area)
        if self._membrane_atom_indices:
            bilayer_thickness = 0.0
            if self._membrane_atom_indices is not None \
                    and len(self._membrane_atom_indices) > 0:
                try:
                    positions = state.getPositions(asNumpy=True)\
                        .value_in_unit(unit.nanometer)
                    p_z_coords = positions[self._membrane_atom_indices, 2]
                    
                    if len(p_z_coords) >= 2:
                        # Compute overall P COM z-coordinate
                        p_com_z = np.mean(p_z_coords)
                        
                        # Split into upper and lower leaflets
                        upper_leaflet_z = p_z_coords[p_z_coords > p_com_z]
                        lower_leaflet_z = p_z_coords[p_z_coords < p_com_z]
                        
                        # Calculate thickness if both leaflets have atoms
                        if len(upper_leaflet_z) > 0 and len(lower_leaflet_z) > 0:
                            upper_com_z = np.mean(upper_leaflet_z)
                            lower_com_z = np.mean(lower_leaflet_z)
                            bilayer_thickness = abs(upper_com_z - lower_com_z)
                except Exception as e:
                    bilayer_thickness = 0.0
            values.append(bilayer_thickness)
        return values

    def _initializeConstants(self, simulation):
        """Initialize a set of constants required for the reports

        Parameters
        - simulation (Simulation) The simulation to generate a report for
        """
        system = simulation.system
        if self._temperature:
            # Compute the number of degrees of freedom.
            dof = 0
            for i in range(system.getNumParticles()):
                if system.getParticleMass(i) > 0*unit.dalton:
                    dof += 3
            for i in range(system.getNumConstraints()):
                p1, p2, distance = system.getConstraintParameters(i)
                if system.getParticleMass(p1) > 0*unit.dalton \
                        or system.getParticleMass(p2) > 0*unit.dalton:
                    dof -= 1
            if any(type(system.getForce(i)) == openmm.CMMotionRemover \
                    for i in range(system.getNumForces())):
                dof -= 3
            self._dof = dof
        if self._density:
            if self._totalMass is None:
                # Compute the total system mass.
                self._totalMass = 0*unit.dalton
                for i in range(system.getNumParticles()):
                    self._totalMass += system.getParticleMass(i)
            elif not unit.is_quantity(self._totalMass):
                self._totalMass = self._totalMass*unit.dalton

    def _constructHeaders(self):
        """Construct the headers for the CSV output

        Returns: a list of strings giving the title of each observable being reported on.
        """
        headers = []
        if self._progress:
            headers.append('Progress (%)')
        if self._step:
            headers.append('Step')
        if self._time:
            headers.append('Time (ps)')
        if self._potentialEnergy:
            headers.append('Potential Energy (kJ/mole)')
        if self._kineticEnergy:
            headers.append('Kinetic Energy (kJ/mole)')
        if self._totalEnergy:
            headers.append('Total Energy (kJ/mole)')
        if self._temperature:
            headers.append('Temperature (K)')
        if self._volume:
            headers.append('Box Volume (nm^3)')
        if self._density:
            headers.append('Density (g/mL)')
        if self._speed:
            headers.append('Speed (ns/day)')
        if self._elapsedTime:
            headers.append('Elapsed Time (s)')
        if self._remainingTime:
            headers.append('Time Remaining')
        if self._bondEnergy:
            headers.append('Bond Energy (kJ/mole)')
        if self._angleEnergy:
            headers.append('Angle Energy (kJ/mole)')
        if self._dihedralEnergy:
            headers.append('Dihedral Energy (kJ/mole)')
        if self._nonbondedEnergy:
            headers.append('Nonbonded Energy (kJ/mole)')
        if self._xy_area:
            headers.append('XY Area (nm^2)')
        if self._membrane_atom_indices:
            headers.append('Bilayer Thickness (nm)')
        return headers

    def _checkForErrors(self, simulation, state):
        """Check for errors in the current state of the simulation

        Parameters
         - simulation (Simulation) The Simulation to generate a report for
         - state (State) The current state of the simulation
        """
        if self._needEnergy:
            energy = (state.getKineticEnergy()+state.getPotentialEnergy()).value_in_unit(unit.kilojoules_per_mole)
            if math.isnan(energy):
                raise ValueError('Energy is NaN.  For more information, see https://github.com/openmm/openmm/wiki/Frequently-Asked-Questions#nan')
            if math.isinf(energy):
                raise ValueError('Energy is infinite.  For more information, see https://github.com/openmm/openmm/wiki/Frequently-Asked-Questions#nan')

    def __del__(self):
        if self._openedFile:
            self._out.close()

@define
class State_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    A state reporter for SEEKR.
    """
    _reporter: reporters_structures.State_reporter = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        if self._reporter.to_stdout:
            filename = sys.stdout
        else:
            filename = kwargs["filename"]
        component_groups: dict[str, int] = {}
        if (self._reporter.bond_energy or self._reporter.angle_energy 
                or self._reporter.dihedral_energy or self._reporter.nonbonded_energy):
            component_groups = kwargs["force_group_allocator"]\
                .assign_energy_components()
            simulation.context.reinitialize(preserveState=True)

        openmm_reporter = DetailedStateDataReporter(
            file=filename, reportInterval=self._reporter.interval, append=False,
            step=self._reporter.step, time=self._reporter.time,
            potentialEnergy=self._reporter.potential_energy,
            kineticEnergy=self._reporter.kinetic_energy,
            totalEnergy=self._reporter.total_energy,
            temperature=self._reporter.temperature,
            volume=self._reporter.volume,
            density=self._reporter.density,
            speed=self._reporter.speed,
            elapsedTime=self._reporter.elapsed_time,
            bondEnergy=self._reporter.bond_energy,
            angleEnergy=self._reporter.angle_energy,
            dihedralEnergy=self._reporter.dihedral_energy,
            nonbondedEnergy=self._reporter.nonbonded_energy,
            xy_area=self._reporter.xy_area,
            membrane_atom_indices=self._reporter.membrane_atom_indices,
            component_groups=component_groups)
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()
    
    def get_progress(self) -> float:
        """
        State reporters have no notion of partial progress.
        """
        return 1.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

class CVValueReporter(object):
    """
    Custom reporter to write structures corresponding to certain CV values(ranges).
    """
    
    def __init__(
            self, 
            file: str, 
            checkInterval: int,
            cv_index: int, 
            cv_values: list[float],
            extension: str,
            sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface,
            enforcePeriodicBox: bool | None = None,
            swarm_id: int = 0,
            mode: str = "save_last_frame",
            json_filename: str | None = None,
            saveInterval: int | None = None
            ) -> None:
        if extension not in ("pdb", "dcd"):
            raise Exception(
                f"Unsupported extension {extension} for CV value reporter.")
        self._filepath = file
        self._checkInterval = checkInterval
        self._cv_index = cv_index
        assert len(cv_values) >= 2, \
            "At least two CV values must be provided for the CV value reporter."
        self._cv_values = cv_values
        n_bins = len(cv_values) - 1
        self._cv_values_indices = np.array([-1] * n_bins)
        self._extension = extension
        self._enforcePeriodicBox = enforcePeriodicBox
        self._swarm_id = swarm_id
        self._sampling_method_interface = sampling_method_interface
        assert mode in ["save_first_frame", "save_last_frame"] #, "save_closest_frame"]
        self._mode = mode
        if json_filename is None:
            # Use 'file' with .json extension in the same directory as the reporter file.
            base_filename = os.path.splitext(os.path.basename(file))[0]
            self._json_filename = os.path.join(os.path.dirname(os.path.abspath(file)), 
                                         base_filename + ".json")
        else:
            self._json_filename = json_filename
        if saveInterval is None:
            self._saveInterval = checkInterval
        else:
            assert saveInterval >= checkInterval, \
                "saveInterval must be >= checkInterval."
            assert saveInterval % checkInterval == 0, \
                "saveInterval must be a multiple of checkInterval."
            self._saveInterval = saveInterval
        # Load bin indices filled in previous restarts for cumulative progress.
        self._prior_filled: frozenset = _load_prior_filled(self._json_filename, format="cv")
        # One buffered frame per bin; written in bin order at finalize().
        self._buffered_positions = [None] * n_bins
        self._buffered_box_vectors = [None] * n_bins
        self._topology = None
        self._dt = None

    def __del__(self):
        try:
            self.finalize()
        except Exception:
            pass

    def describeNextReport(
            self, 
            simulation: openmm_app.Simulation):
        steps = self._checkInterval - simulation.currentStep % self._checkInterval
        return {'steps': steps, 'periodic': self._enforcePeriodicBox, 'include': ['positions']}

    def _write_json_to_tmp(self) -> str:
        full_dict = {}
        for i in range(len(self._cv_values) - 1):
            cv_value_dict = {}
            cv_value_dict["index"] = i
            cv_value_dict["range"] = (self._cv_values[i], self._cv_values[i+1])
            # If this bin was filled in a prior restart but not yet in this run,
            # write a sentinel frame_index of 0 so downstream readers count it.
            if self._cv_values_indices[i] >= 0:
                cv_value_dict["frame_index"] = int(self._cv_values_indices[i])
            elif i in self._prior_filled:
                cv_value_dict["frame_index"] = 0  # sentinel: filled in prior restart
            else:
                cv_value_dict["frame_index"] = -1
            full_dict[f"cv_value_{i}"] = cv_value_dict
        tmp_json = self._json_filename + ".tmp"
        with open(tmp_json, "w") as json_file:
            json.dump(full_dict, json_file, indent=4)
        return tmp_json

    def _write_json(self) -> None:
        os.replace(self._write_json_to_tmp(), self._json_filename)
        return

    def report(
            self, 
            simulation: openmm_app.Simulation, 
            state: openmm.State
            ) -> None:
        # Capture topology and timestep on first call regardless of interval throttle.
        if self._topology is None:
            self._topology = simulation.topology
            self._dt = simulation.integrator.getStepSize()

        cv_values = self._sampling_method_interface.get_cv_values()
        if cv_values is None:
            #There is a problem - previous restart had no CV values provided
            cv_value = None
        else:
            cv_value = cv_values[self._cv_index]
        
        if cv_value is None:
            return

        positions = state.getPositions(asNumpy=True)
        box_vectors = state.getPeriodicBoxVectors()

        # Buffer the frame for the matching bin every checkInterval.
        for i in range(len(self._cv_values) - 1):
            if self._cv_values[i] <= cv_value < self._cv_values[i+1]:
                if self._mode == "save_last_frame" \
                        or (self._mode == "save_first_frame" \
                            and self._buffered_positions[i] is None):
                    self._buffered_positions[i] = positions
                    self._buffered_box_vectors[i] = box_vectors
                break
        
        # Flush buffers to disk every saveInterval.
        if simulation.currentStep % self._saveInterval == 0:
            self.finalize()

        return

    def finalize(self) -> None:
        """
        Write all buffered frames to the output file in ascending bin order,
        then emit the JSON index file. Re-entrant: safe to call at every
        saveInterval and from __del__. Frames are written in bin order so
        _cv_values_indices is always monotonically increasing over sampled bins.
        """
        if not hasattr(self, '_buffered_positions'):
            return

        sampled_indices = [i for i, p in enumerate(self._buffered_positions)
                           if p is not None]
        if not sampled_indices or self._topology is None:
            return

        dt = self._dt if self._dt is not None else 1.0
        frame_counter = 0
        file_mode = "wb" if self._extension == "dcd" else "w"
        tmp_path = self._filepath + ".tmp"
        with open(tmp_path, file_mode) as f:
            if self._extension == "dcd":
                dcd = openmm_app.DCDFile(
                    f, self._topology, dt=dt,
                    firstStep=0, interval=1, append=False)
                for i in sampled_indices:
                    dcd.writeModel(
                        self._buffered_positions[i],
                        periodicBoxVectors=self._buffered_box_vectors[i])
                    self._cv_values_indices[i] = frame_counter
                    frame_counter += 1
            elif self._extension == "pdb":
                openmm_app.PDBFile.writeHeader(self._topology, f)
                for i in sampled_indices:
                    # PDB MODEL records are 1-indexed; frame_index in JSON is 0-indexed.
                    openmm_app.PDBFile.writeModel(
                        self._topology, self._buffered_positions[i],
                        f, frame_counter + 1)
                    self._cv_values_indices[i] = frame_counter
                    frame_counter += 1
                openmm_app.PDBFile.writeFooter(self._topology, f)
        json_tmp = self._write_json_to_tmp()
        os.replace(tmp_path, self._filepath)
        os.replace(json_tmp, self._json_filename)
        return

@define
class CV_value_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    A CV value reporter for SEEKR.
    """
    _reporter: reporters_structures.CV_value_reporter = field()
    _cv_index: int = field()
    _swarm_id: int = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    _openmm_reporter: CVValueReporter | None = field(default=None)
    _json_filename: str | None = field(default=None)

    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        filename = kwargs["filename"]
        toy_mode = kwargs["toy_mode"]
        if toy_mode:
            enforce_periodic_box = False
        else:
            enforce_periodic_box = self._reporter.enforce_periodic_box
        
        openmm_reporter = CVValueReporter(
            filename, self._reporter.interval, self._cv_index, 
            self._reporter.cv_values, self._reporter.extension,
            self._sampling_method_interface,
            self._reporter.enforce_periodic_box, 
            swarm_id=self._swarm_id, mode=self._reporter.mode,
            saveInterval=self._reporter.save_interval)
        self._openmm_reporter = openmm_reporter
        self._json_filename = openmm_reporter._json_filename
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()

    def get_progress(self) -> float:
        """
        Return the fraction of CV bins that have been sampled at least once.
        Uses in-memory state if the simulation is live, otherwise reads the
        JSON file written by the last finalize() call (restart-safe).
        """
        n_bins = len(self._reporter.cv_values) - 1
        if n_bins == 0:
            return 1.0
        if self._openmm_reporter is not None:
            current_filled = {i for i, v in enumerate(self._openmm_reporter._cv_values_indices)
                              if v >= 0}
            filled = len(current_filled | set(self._openmm_reporter._prior_filled))
            return filled / n_bins
        if self._json_filename is not None and os.path.exists(self._json_filename):
            with open(self._json_filename, "r") as f:
                data = json.load(f)
            filled = sum(
                1 for v in data.values() if v.get("frame_index", -1) >= 0
            )
            return filled / n_bins
        return 0.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

class Anchor_reporter(object):
    """
    Custom reporter to write structures corresponding to anchors in a model.
    """
    
    def __init__(
            self, 
            file: str, 
            checkInterval: int,
            extension: str,
            sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface,
            enforcePeriodicBox: bool | None = None,
            swarm_id: int = 0,
            mode: str = "save_last_frame",
            json_filename: str | None = None,
            saveInterval: int | None = None
            ) -> None:
        if extension not in ("pdb", "dcd"):
            raise Exception(
                f"Unsupported extension {extension} for CV value reporter.")
        self._filepath = file
        self._checkInterval = checkInterval
        self._extension = extension
        self._enforcePeriodicBox = enforcePeriodicBox
        self._swarm_id = swarm_id
        self._sampling_method_interface = sampling_method_interface
        assert mode in ["save_first_frame", "save_last_frame"] #, "save_closest_frame"]
        self._mode = mode
        if json_filename is None:
            # Use 'file' with .json extension in the same directory as the reporter file.
            base_filename = os.path.splitext(os.path.basename(file))[0]
            self._json_filename \
                = os.path.join(os.path.dirname(os.path.abspath(file)), 
                                base_filename + ".json")
        else:
            self._json_filename = json_filename
        if saveInterval is None:
            self._saveInterval = checkInterval
        else:
            assert saveInterval >= checkInterval, \
                "saveInterval must be >= checkInterval."
            assert saveInterval % checkInterval == 0, \
                "saveInterval must be a multiple of checkInterval."
            self._saveInterval = saveInterval
        # Only track anchors that participate in the molecular_dynamics scale.
        self._md_anchor_indices = [
            a.index for a in self._sampling_method_interface._model.anchors
            if "molecular_dynamics" in a.scale_types
        ]
        # One buffered frame per anchor; indexed by anchor.index.
        n_anchors = len(self._sampling_method_interface._model.anchors)
        self._buffered_positions = [None] * n_anchors
        self._buffered_box_vectors = [None] * n_anchors
        self._topology = None
        self._dt = None
        
    def __del__(self):
        try:
            self.finalize()
        except Exception:
            pass

    def describeNextReport(
            self, 
            simulation: openmm_app.Simulation):
        steps = self._checkInterval - simulation.currentStep % self._checkInterval
        return {'steps': steps, 'periodic': self._enforcePeriodicBox, 'include': ['positions']}

    def _write_json_to_tmp(self) -> str:
        full_dict = {}
        for i in self._md_anchor_indices:
            anchor_dict = {}
            anchor_dict["index"] = i
            # Mark filled only if visited during this run (per-file semantics).
            anchor_dict["filled"] = self._buffered_positions[i] is not None
            full_dict[f"anchor_{i}"] = anchor_dict
        tmp_json = self._json_filename + ".tmp"
        with open(tmp_json, "w") as json_file:
            json.dump(full_dict, json_file, indent=4)
        return tmp_json

    def _write_json(self) -> None:
        os.replace(self._write_json_to_tmp(), self._json_filename)
        return

    def report(
            self, 
            simulation: openmm_app.Simulation, 
            state: openmm.State
            ) -> None:
        # Capture topology and timestep on first call regardless of interval throttle.
        if self._topology is None:
            self._topology = simulation.topology
            self._dt = simulation.integrator.getStepSize()

        # Take CV values and positions from one live context snapshot. Using the
        # reporter's `state` for positions after get_cv_values()/getEnergy can
        # disagree with CustomCVForce CVs (observed: CV~1.4 nm while state
        # positions were ~0.5 nm), which mis-labels Anchor_reporter frames.
        synced = simulation.context.getState(getPositions=True, getEnergy=True)
        cv_values = self._sampling_method_interface.get_cv_values()
        pos_nm = np.array(
            synced.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            dtype=float)
        box_vectors = synced.getPeriodicBoxVectors()

        # Always classify distance CVs from the same positions we buffer.
        # CustomCVForce/Metadynamics CVs can disagree by <<0.05 nm near a
        # Voronoi face; that still mis-labels the saved structure.
        classify_cv_values = cv_values
        try:
            model = self._sampling_method_interface._model
            if (model is not None
                    and len(model.collective_variables) == 1
                    and getattr(model.collective_variables[0], "type", None)
                    == "distance"):
                cv = model.collective_variables[0]
                md_engine = model.get_engine_by_scale_type("molecular_dynamics")
                g1 = md_engine.get_atom_indices_by_selection_name(cv.group1_name)
                g2 = md_engine.get_atom_indices_by_selection_name(cv.group2_name)
                system = simulation.context.getSystem()
                masses = np.array([
                    system.getParticleMass(i).value_in_unit(unit.dalton)
                    for i in range(system.getNumParticles())
                ])
                self._distance_group1 = list(g1)
                self._distance_group2 = list(g2)
                self._distance_masses = masses
                box = _openmm_box_to_array(box_vectors)
                classify_cv_values = (
                    base.group_com_distance(
                        pos_nm, g1, g2, masses, box),)
        except Exception:
            pass

        anchor_index = self._sampling_method_interface\
            .find_current_anchor_index(classify_cv_values)
        if anchor_index is None or anchor_index not in self._md_anchor_indices:
            return

        # Independent copy — do not retain a view into OpenMM State memory.
        positions = unit.Quantity(pos_nm.copy(), unit.nanometer)

        # Buffer the frame for the matching bin every checkInterval.
        if self._mode == "save_last_frame" \
                or (self._mode == "save_first_frame" \
                    and self._buffered_positions[anchor_index] is None):
            self._buffered_positions[anchor_index] = positions
            self._buffered_box_vectors[anchor_index] = box_vectors
        
        # Flush buffers to disk every saveInterval.
        if simulation.currentStep % self._saveInterval == 0:
            self.finalize()

        return

    def _classify_positions_nm(
            self,
            pos_nm: np.ndarray,
            box_vectors=None,
            ) -> tuple[int | None, float | None]:
        """Voronoi-classify a position array using mass-weighted distance CV.

        When box_vectors are present, the COM–COM distance uses the
        minimum-image convention (same as OpenMM CustomCentroidBondForce).
        Returns (anchor_index, pos_distance).
        """
        model = self._sampling_method_interface._model
        if (model is None
                or not hasattr(self, "_distance_masses")
                or not hasattr(self, "_distance_group1")):
            return None, None
        masses = self._distance_masses
        g1 = self._distance_group1
        g2 = self._distance_group2
        box = _openmm_box_to_array(box_vectors)
        pos_distance = base.group_com_distance(pos_nm, g1, g2, masses, box)
        anchor_index = self._sampling_method_interface.find_current_anchor_index(
            (pos_distance,))
        return anchor_index, pos_distance

    def finalize(self) -> None:
        """
        Write all buffered frames to the output file in ascending anchor order,
        then emit the JSON index file. Re-entrant: safe to call at every
        saveInterval and from __del__.

        For a distance CV, buffers whose coordinates do not map to their
        slot are discarded so on-disk labels never disagree with structures
        (missing anchors are preferable to mislabeled ones). If distance-CV
        classification is not available (e.g. an external/toy CV), keep the
        live Voronoi label from report().
        """
        if not hasattr(self, '_buffered_positions'):
            return

        n = len(self._buffered_positions)
        new_positions = [None] * n
        new_boxes = [None] * n
        for i in self._md_anchor_indices:
            if self._buffered_positions[i] is None:
                continue
            pos_q = self._buffered_positions[i]
            pos_nm = np.array(
                pos_q.value_in_unit(unit.nanometer), dtype=float).copy()
            validated, _pos_distance = self._classify_positions_nm(
                pos_nm, self._buffered_box_vectors[i])
            # None means "could not classify" (non-distance CV), not "mismatch".
            if validated is not None and validated != i:
                continue
            new_positions[i] = unit.Quantity(pos_nm, unit.nanometer)
            new_boxes[i] = self._buffered_box_vectors[i]
        self._buffered_positions = new_positions
        self._buffered_box_vectors = new_boxes

        sampled_indices = [
            i for i in self._md_anchor_indices
            if self._buffered_positions[i] is not None
        ]
        if not sampled_indices or self._topology is None:
            return

        dt = self._dt if self._dt is not None else 1.0
        file_mode = "wb" if self._extension == "dcd" else "w"
        tmp_path = self._filepath + ".tmp"
        with open(tmp_path, file_mode) as f:
            if self._extension == "dcd":
                dcd = openmm_app.DCDFile(
                    f, self._topology, dt=dt,
                    firstStep=0, interval=1, append=False)
                for i in sampled_indices:
                    dcd.writeModel(
                        self._buffered_positions[i],
                        periodicBoxVectors=self._buffered_box_vectors[i])
            elif self._extension == "pdb":
                openmm_app.PDBFile.writeHeader(self._topology, f)
                for frame_counter, i in enumerate(sampled_indices):
                    # PDB MODEL records are 1-indexed.
                    openmm_app.PDBFile.writeModel(
                        self._topology, self._buffered_positions[i],
                        f, frame_counter + 1)
                openmm_app.PDBFile.writeFooter(self._topology, f)
        json_tmp = self._write_json_to_tmp()
        os.replace(tmp_path, self._filepath)
        os.replace(json_tmp, self._json_filename)
        return

@define
class Anchor_reporter_openmm_interface(Base_reporter_openmm_interface):
    """
    An anchor reporter for SEEKR.
    """
    _reporter: reporters_structures.Anchor_reporter = field()
    _swarm_id: int = field()
    _sampling_method_interface: sampl_meth_omm_int.Base_md_openmm_interface | None \
        = field(default=None)
    _openmm_reporter: Anchor_reporter | None = field(default=None)
    _json_filename: str | None = field(default=None)

    def add_reporter_to_simulation(
            self, 
            **kwargs: typing.Any
            ) -> None:
        """
        Add the reporter to the OpenMM simulation object.
        """
        simulation = kwargs["simulation"]
        filename = kwargs["filename"]
        toy_mode = kwargs["toy_mode"]
        if toy_mode:
            enforce_periodic_box = False
        else:
            enforce_periodic_box = self._reporter.enforce_periodic_box
        
        openmm_reporter = Anchor_reporter(
            filename, self._reporter.interval, self._reporter.extension,
            self._sampling_method_interface,
            self._reporter.enforce_periodic_box, 
            swarm_id=self._swarm_id, mode=self._reporter.mode,
            saveInterval=self._reporter.save_interval)
        self._openmm_reporter = openmm_reporter
        self._json_filename = openmm_reporter._json_filename
        simulation.reporters.append(openmm_reporter)
        return
    
    def get_reporter_extension(self) -> str:
        """
        Get the file extension for the reporter.
        """
        return self._reporter.get_reporter_extension()

    def get_progress(self) -> float:
        """
        Return the fraction of anchors that have been visited at least once.
        Uses in-memory state if the simulation is live, otherwise reads the
        JSON file written by the last finalize() call (restart-safe).
        """
        if self._openmm_reporter is not None:
            n_anchors = len(self._openmm_reporter._md_anchor_indices)
            if n_anchors == 0:
                return 1.0
            current_filled = {
                i for i in self._openmm_reporter._md_anchor_indices
                if self._openmm_reporter._buffered_positions[i] is not None
            }
            # Aggregate prior-restart per-file JSONs to get cumulative filled set.
            prior_filled = _load_prior_filled(
                self._openmm_reporter._json_filename, format="anchor")
            filled = len(current_filled | prior_filled)
            return filled / n_anchors
        if self._json_filename is not None:
            # Aggregate across ALL per-file restart JSONs on disk.
            directory = os.path.dirname(os.path.abspath(self._json_filename))
            basename = os.path.basename(self._json_filename)
            glob_basename = re.sub(r'\d+', '*', basename, count=1)
            all_json_files = sorted(glob.glob(os.path.join(directory, glob_basename)))
            if not all_json_files:
                return 0.0
            all_filled: set[int] = set()
            all_indices: set[int] = set()
            for jf in all_json_files:
                try:
                    with open(jf, "r") as f:
                        data = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                for v in data.values():
                    all_indices.add(int(v["index"]))
                    if v.get("filled", False):
                        all_filled.add(int(v["index"]))
            if not all_indices:
                return 0.0
            return len(all_filled) / len(all_indices)
        return 0.0

    def add_sampling_method_interface(
            self,
            sampling_method_interface
            ) -> None:
        self._sampling_method_interface = sampling_method_interface
        return

#Reporter_openmm_interface = typing.Union[
#    DCD_reporter_openmm_interface,
#    PDB_reporter_openmm_interface,
#    State_reporter_openmm_interface
#]

def cv_index_from_name(
        cv_name: str,
        collective_variables: list[cv_base.Base_CV]
        ) -> int:
    """
    Get the index of a CV from its name.
    """
    cv_index = None
    for cv in collective_variables:
        if cv.name == cv_name:
            cv_index = cv.index
    assert cv_index is not None, \
        f"No CV found by the name of {cv_name}"
    return cv_index

def assign_reporter_interface(
        reporter: reporters_structures.Base_reporter, 
        md_engine: structures.MD_engine,
        plugin_list: list[str],
        collective_variables: list[cv_base.Base_CV],
        swarm_id: int = 0,
        ) -> Base_reporter_openmm_interface | None:
    """
    Given a sampling_method and an md_engine, confirm that the OpenMM
    MD engine is being used, and return the corresponding interface
    """
    assert md_engine.type == "openmm", \
        "Only OpenMM engines can be used in the openmm_interface module."
    if reporter.type == "position":
        return Position_reporter_openmm_interface(reporter)
    elif reporter.type == "velocity":
        return Velocity_reporter_openmm_interface(reporter)
    elif reporter.type == "force":
        return Force_reporter_openmm_interface(reporter)
    elif reporter.type == "state":
        return State_reporter_openmm_interface(reporter)
    elif reporter.type == "cv_value":
        cv_index = cv_index_from_name(reporter.cv_name, collective_variables)
        interface = CV_value_reporter_openmm_interface(
            reporter, cv_index, swarm_id)
        return interface
    elif reporter.type == "anchor":
         return Anchor_reporter_openmm_interface(reporter, swarm_id)
    else:
        # Run through plugins
        for plugin_name in plugin_list:
            reporters_module_str = base.get_plugin_str(plugin_name, submodule_name="reporters")
            if reporters_module_str is not None:
                plugin_module_reporter_interface = importlib.import_module(
                    reporters_module_str+".openmm_interface")
                found, reporter_interface = plugin_module_reporter_interface.assign_reporter_interface(
                reporter)
            if found:
                return reporter_interface

    raise Exception("Reporter not found: " + reporter.type)