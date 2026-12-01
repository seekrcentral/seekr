from __future__ import annotations
"""
modules/reporters/preparer.py

Handle inputs for simulation reporters into SEEKR.
"""

import typing

from attrs import define, field, validators, Factory

import seekr.modules.reporters.structures as reporters_structures
import seekr.modules.engines.preparer as engines_preparer

class Base_reporter_input(typing.Protocol):
    """
    Base class for reporter inputs.
    """
    type: typing.Literal["base"] = "base"

    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.Base_reporter:
        """
        Make the reporter object for the model file.
        """
        raise NotImplementedError("Subclasses must implement this method.")

@define
class Position_reporter_input(Base_reporter_input):
    """
    Input for position reporter - DCD or PDB format.
    """
    type: typing.Literal["position"] = "position"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    interval: int = field(default=1000,
                          validator=[validators.instance_of(int),
                                     validators.gt(0)])
    enforce_periodic_box: bool = field(default=True,
                                       validator=validators.instance_of(bool))
    atom_subset: str | None = field(default=None,
                                     validator=validators.optional(
                                         validators.instance_of(str)))
    extension: str = field(default="dcd",
                          validator=validators.instance_of(str))

    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.Position_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.Position_reporter()
        if self.extension not in ["pdb", "xtc", "dcd"]:
            raise ValueError(f"Unsupported extension {self.extension} "\
                "for position reporter.")
        if self.atom_subset is not None:
            atom_indices = sorted(set(
                unpartitioned_settings.get_atom_indices_by_selection_name(
                    self.atom_subset)))
            if self.extension in ["dcd", "xtc"]:
                reporter.make_topology = True
            else: # PDB
                reporter.make_topology = False
        else:
            atom_indices = None
            reporter.make_topology = False

        reporter.name = self.name
        reporter.interval = self.interval
        reporter.enforce_periodic_box = self.enforce_periodic_box
        reporter.atom_subset = atom_indices
        reporter.extension = self.extension
        return reporter

@define
class Velocity_reporter_input(Base_reporter_input):
    """
    Input for velocity reporter - DCD, XTC, or PDB format.
    """
    type: typing.Literal["velocity"] = "velocity"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    interval: int = field(default=1000,
                          validator=[validators.instance_of(int),
                                     validators.gt(0)])
    atom_subset: str | None = field(default=None,
                                     validator=validators.optional(
                                         validators.instance_of(str)))
    extension: str = field(default="dcd",
                          validator=validators.instance_of(str))

    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.Velocity_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.Velocity_reporter()
        if self.extension not in ["pdb", "xtc", "dcd"]:
            raise ValueError(f"Unsupported extension {self.extension} "\
                "for velocity reporter.")
        if self.atom_subset is not None and self.extension in ("dcd", "xtc"):
            raise ValueError(
                "atom_subset is not supported yet for DCD or XTC reporters.")
        if self.atom_subset is not None:
            atom_indices = sorted(set(
                unpartitioned_settings.get_atom_indices_by_selection_name(
                    self.atom_subset)))
            if self.extension in ["dcd", "xtc"]:
                reporter.make_topology = True
            else: # PDB
                reporter.make_topology = False
        else:
            atom_indices = None
            reporter.make_topology = False

        reporter.name = self.name
        reporter.interval = self.interval
        reporter.atom_subset = atom_indices
        reporter.extension = self.extension
        return reporter

@define
class Force_reporter_input(Base_reporter_input):
    """
    Input for force reporter - DCD, XTC, or PDB format.
    """
    type: typing.Literal["force"] = "force"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    interval: int = field(default=1000,
                          validator=[validators.instance_of(int),
                                     validators.gt(0)])
    atom_subset: str | None = field(default=None,
                                     validator=validators.optional(
                                         validators.instance_of(str)))
    extension: str = field(default="dcd",
                          validator=validators.instance_of(str))

    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.Force_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.Force_reporter()
        if self.extension not in ["pdb", "xtc", "dcd"]:
            raise ValueError(f"Unsupported extension {self.extension} "\
                "for force reporter.")
        if self.atom_subset is not None and self.extension in ("dcd", "xtc"):
            raise ValueError(
                "atom_subset is not supported yet for DCD or XTC reporters.")
        if self.atom_subset is not None:
            atom_indices = sorted(set(
                unpartitioned_settings.get_atom_indices_by_selection_name(
                    self.atom_subset)))
            if self.extension in ["dcd", "xtc"]:
                reporter.make_topology = True
            else: # PDB
                reporter.make_topology = False
        else:
            atom_indices = None
            reporter.make_topology = False

        reporter.name = self.name
        reporter.interval = self.interval
        reporter.atom_subset = atom_indices
        reporter.extension = self.extension
        return reporter

@define
class State_reporter_input(Base_reporter_input):
    """
    Input for state reporter
    """
    type: typing.Literal["state"] = "state"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    to_stdout: bool = field(default=True,
                          validator=validators.instance_of(bool))
    interval: int = field(default=1000,
                          validator=[validators.instance_of(int),
                                     validators.gt(0)])
    step: bool = field(default=True,
                      validator=validators.instance_of(bool))
    time: bool = field(default=False,
                      validator=validators.instance_of(bool))
    potential_energy: bool = field(default=True,
                      validator=validators.instance_of(bool))
    kinetic_energy: bool = field(default=False,
                      validator=validators.instance_of(bool))
    total_energy: bool = field(default=False,
                      validator=validators.instance_of(bool))
    temperature: bool = field(default=True,
                      validator=validators.instance_of(bool))
    volume: bool = field(default=True,
                        validator=validators.instance_of(bool))
    density: bool = field(default=False,
                        validator=validators.instance_of(bool))
    speed: bool = field(default=False,
                        validator=validators.instance_of(bool))
    elapsed_time: bool = field(default=False,
                        validator=validators.instance_of(bool))
    bond_energy: bool = field(default=False,
                        validator=validators.instance_of(bool))
    angle_energy: bool = field(default=False,
                        validator=validators.instance_of(bool))
    dihedral_energy: bool = field(default=False,
                        validator=validators.instance_of(bool))
    nonbonded_energy: bool = field(default=False,
                        validator=validators.instance_of(bool))
    xy_area: bool = field(default=False,
                        validator=validators.instance_of(bool))
    membrane_selection: str | None = field(default=None,
                        validator=validators.optional(validators.instance_of(str)))

    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.State_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.State_reporter()
        reporter.name = self.name
        reporter.to_stdout = self.to_stdout
        reporter.interval = self.interval
        reporter.step = self.step
        reporter.time = self.time
        reporter.potential_energy = self.potential_energy
        reporter.kinetic_energy = self.kinetic_energy
        reporter.total_energy = self.total_energy
        reporter.temperature = self.temperature
        reporter.volume = self.volume
        reporter.density = self.density
        reporter.speed = self.speed
        reporter.elapsed_time = self.elapsed_time
        reporter.bond_energy = self.bond_energy
        reporter.angle_energy = self.angle_energy
        reporter.dihedral_energy = self.dihedral_energy
        reporter.nonbonded_energy = self.nonbonded_energy
        reporter.xy_area = self.xy_area
        if self.membrane_selection is not None:
            reporter.membrane_atom_indices = sorted(set(
                unpartitioned_settings.get_atom_indices_by_selection_name(
                    self.membrane_selection)))
        else:
            reporter.membrane_atom_indices = None
        return reporter
    
@define
class CV_value_reporter_input(Base_reporter_input):
    """
    Input for CV value reporter - write structures that correspond to specific CV values.
    """
    type: typing.Literal["cv_value"] = "cv_value"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    cv_name: str = field(default="main",
                         validator=validators.instance_of(str))
    cv_values: list[float] = field(default=Factory(list),
                                  validator=validators.instance_of(list))
    interval: int = field(
        default=1000,
        validator=[validators.instance_of(int),
                   validators.gt(0)])
    enforce_periodic_box: bool = field(
        default=True,
        validator=validators.instance_of(bool))
    extension: str = field(
        default="dcd",
        validator=validators.instance_of(str))
    save_interval: int | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(int)))
    mode: str = field(
        default="save_last_frame",
        validator=validators.in_(["save_last_frame", "save_first_frame"]))
    
    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.CV_value_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.CV_value_reporter()
        reporter.name = self.name
        reporter.cv_name = self.cv_name
        reporter.cv_values = self.cv_values
        reporter.interval = self.interval
        reporter.enforce_periodic_box = self.enforce_periodic_box
        assert self.extension in ["dcd", "pdb"], \
            f"Unsupported extension {self.extension} for CV value reporter."
        reporter.extension = self.extension
        reporter.save_interval = self.save_interval
        reporter.mode = self.mode
        return reporter

@define
class Anchor_reporter_input(Base_reporter_input):
    """
    Input for anchor reporter - write structures that exist within certain
    anchors.
    """
    type: typing.Literal["anchor"] = "anchor"
    name: str | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(str)))
    interval: int = field(
        default=1000,
        validator=[validators.instance_of(int),
                   validators.gt(0)])
    enforce_periodic_box: bool = field(
        default=True,
        validator=validators.instance_of(bool))
    atom_subset: typing.Optional[typing.List[int]] = field(
        default=None,
        validator=validators.optional(
            validators.deep_iterable(
                member_validator=validators.instance_of(int),
                iterable_validator=validators.instance_of(list))))
    extension: str = field(
        default="dcd",
        validator=validators.instance_of(str))
    save_interval: int | None = field(
        default=None,
        validator=validators.optional(validators.instance_of(int)))
    mode: str = field(
        default="save_last_frame",
        validator=validators.in_(["save_last_frame", "save_first_frame"]))
    
    def make_reporter(
            self,
            unpartitioned_settings: engines_preparer.MD_unpartitioned_settings_input
        ) -> reporters_structures.Anchor_reporter:
        """
        Make the reporter object for the model file.
        """
        reporter = reporters_structures.Anchor_reporter()
        reporter.name = self.name
        reporter.interval = self.interval
        reporter.enforce_periodic_box = self.enforce_periodic_box
        reporter.atom_subset = self.atom_subset
        if self.extension == "dcd":
            reporter.make_topology = True
        elif self.extension == "pdb":
            reporter.make_topology = False
        else:
            raise ValueError(f"Unsupported extension {self.extension} for CV value reporter.")
        reporter.extension = self.extension
        reporter.mode = self.mode
        return reporter
