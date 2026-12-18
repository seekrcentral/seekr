from __future__ import annotations
"""
test_check.py

Smoke tests for seekr.modules.check — verify that check_pre_simulation_all()
and check_post_simulation_all() complete without exception for every scenario.
"""

import numpy as np
import mdtraj
import pytest

import seekr.modules.check as check


def _ring_trajectory(ring_size, bond_points):
    """A planar ring, plus an optional bond through or beside it."""
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("RNG", chain)
    atoms = [topology.add_atom(f"C{i}", mdtraj.element.carbon, residue)
             for i in range(ring_size)]
    for i in range(ring_size):
        topology.add_bond(atoms[i], atoms[(i + 1) % ring_size])
    if bond_points:
        other = topology.add_residue("BND", chain)
        extras = [topology.add_atom(f"X{i}", mdtraj.element.carbon, other)
                  for i in range(len(bond_points))]
        topology.add_bond(extras[0], extras[1])
    xyz = np.zeros((1, ring_size + len(bond_points), 3), dtype=np.float32)
    for i in range(ring_size):
        angle = 2.0 * np.pi * i / ring_size
        xyz[0, i, :2] = 0.14 * np.cos(angle), 0.14 * np.sin(angle)
    for i, point in enumerate(bond_points):
        xyz[0, ring_size + i] = point
    return mdtraj.Trajectory(xyz, topology)

def test_ring_penetrations():
    through = _ring_trajectory(6, [(0.0, 0.0, -0.1), (0.0, 0.0, 0.1)])
    hits = check.find_ring_penetrations(through)
    assert len(hits) == 1 and hits[0][0] == 0
    assert hits[0][1] == (6, 7) and set(hits[0][2]) == set(range(6))
    assert check.find_ring_penetrations(
        _ring_trajectory(6, [(0.3, 0.0, -0.1), (0.3, 0.0, 0.1)])) == []
    assert check.find_ring_penetrations(
        _ring_trajectory(6, [(0.0, 0.0, 0.1), (0.0, 0.0, 0.2)])) == []
    assert check.find_ring_penetrations(_ring_trajectory(6, [])) == []
    assert check.find_ring_penetrations(
        _ring_trajectory(9, [(0.0, 0.0, -0.1), (0.0, 0.0, 0.1)])) == []


def test_check_pre_simulation_all(seekr_prepared):
    """check_pre_simulation_all() must not raise for any prepared scenario."""
    model, _, scenario_name = seekr_prepared
    try:
        check.check_pre_simulation_all(model)
    except Exception as exc:
        pytest.fail(
            f"[{scenario_name}] check_pre_simulation_all() raised: {exc}"
        )

def test_check_post_simulation_all(seekr_run):
    """check_post_simulation_all() must not raise after all stages have run."""
    model, _, scenario_name = seekr_run
    try:
        check.check_post_simulation_all(model)
    except Exception as exc:
        pytest.fail(
            f"[{scenario_name}] check_post_simulation_all() raised: {exc}"
        )
