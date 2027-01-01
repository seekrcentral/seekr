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
    clean = _ring_trajectory(6, [(0.3, 0.0, -0.1), (0.3, 0.0, 0.1)])
    threaded = _ring_trajectory(6, [(0.0, 0.0, -0.1), (0.0, 0.0, 0.1)])
    two_frames = clean.join(threaded)
    assert check.find_ring_penetrations(two_frames, [0]) == []
    last_hits = check.find_ring_penetrations(two_frames, [two_frames.n_frames - 1])
    assert len(last_hits) == 1 and last_hits[0][0] == 1
    water = mdtraj.Topology()
    chain = water.add_chain()
    residue = water.add_residue("HOH", chain)
    atoms = [water.add_atom(name, element, residue) for name, element in (
        ("O", mdtraj.element.oxygen), ("H1", mdtraj.element.hydrogen),
        ("H2", mdtraj.element.hydrogen))]
    water.add_bond(atoms[0], atoms[1])
    water.add_bond(atoms[0], atoms[2])
    water.add_bond(atoms[1], atoms[2])
    water_xyz = np.array([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]],
                         dtype=np.float32)
    rings, bonds = check._rings_and_bonds(water)
    assert rings == [] and len(bonds) == 3
    assert check.find_ring_penetrations(mdtraj.Trajectory(water_xyz, water)) == []
    ring = _ring_trajectory(6, [(0.0, 0.0, -0.1), (0.0, 0.0, 0.1)])
    rings_again, _ = check._rings_and_bonds(ring.topology)
    assert rings_again is check._rings_and_bonds(ring.topology)[0]


def _residue_trajectory(residues, bonds=()):
    """residues: list of (name, {atom name: xyz}). bonds: pairs of atom indices."""
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    xyz = []
    atoms = []
    for name, coords in residues:
        residue = topology.add_residue(name, chain)
        for atom_name, point in coords.items():
            element = mdtraj.element.nitrogen if atom_name == "N" else (
                mdtraj.element.oxygen if atom_name.startswith("O")
                else mdtraj.element.carbon)
            atoms.append(topology.add_atom(atom_name, element, residue))
            xyz.append(point)
    for i, j in bonds:
        topology.add_bond(atoms[i], atoms[j])
    return mdtraj.Trajectory(np.asarray([xyz], dtype=np.float32), topology)

def _mirror_cb(coords):
    """Reflect CB through the plane of N, CA, and C."""
    n, ca, c, cb = (np.asarray(coords[k], dtype=float) for k in ("N", "CA", "C", "CB"))
    normal = np.cross(n - ca, c - ca)
    normal /= np.linalg.norm(normal)
    mirrored = dict(coords)
    mirrored["CB"] = cb - 2.0 * np.dot(cb - ca, normal) * normal
    return mirrored

# Coordinates from PDB 1CRN, an L protein.
_ALA = {"N": [0.5606, 0.4546, 1.1941], "CA": [0.5598, 0.5767, 1.1082],
        "C": [0.6441, 0.5527, 0.9850], "CB": [0.6022, 0.6977, 1.1891]}
_ILE = {"N": [0.8881, 0.3075, 1.4358], "CA": [0.8912, 0.2083, 1.3258],
        "C": [0.7581, 0.2090, 1.2506], "CB": [0.9207, 0.0677, 1.3924],
        "CG1": [1.0714, 0.0702, 1.4312], "CG2": [0.8811, -0.0477, 1.2969]}
_THR = {"N": [1.7047, 1.4099, 0.3625], "CA": [1.6967, 1.2784, 0.4338],
        "C": [1.5685, 1.2755, 0.5133], "CB": [1.8170, 1.2703, 0.5337],
        "OG1": [1.9334, 1.2829, 0.4463], "CG2": [1.8150, 1.1546, 0.6304]}

def test_protein_stereochemistry():
    assert check.find_stereo_problems(_residue_trajectory([("ALA", _ALA)])) == []
    assert check.find_stereo_problems(
        _residue_trajectory([("ALA", _mirror_cb(_ALA))]))
    assert check.find_stereo_problems(_residue_trajectory([
        ("GLY", {"N": [0.0, 0.0, 0.0], "CA": [0.14, 0.0, 0.0],
                 "C": [0.20, 0.12, 0.0]})])) == []

    assert check.find_stereo_problems(_residue_trajectory([("ILE", _ILE)])) == []
    ile_flip = dict(_ILE)
    ile_flip["CG1"], ile_flip["CG2"] = _ILE["CG2"], _ILE["CG1"]
    assert check.find_stereo_problems(_residue_trajectory([("ILE", ile_flip)]))
    assert check.find_stereo_problems(_residue_trajectory([("THR", _THR)])) == []
    thr_flip = dict(_THR)
    thr_flip["OG1"], thr_flip["CG2"] = _THR["CG2"], _THR["OG1"]
    assert check.find_stereo_problems(_residue_trajectory([("THR", thr_flip)]))

    trans = _residue_trajectory([
        ("ALA", {"CA": [-0.12, 0.10, 0.0], "C": [0.0, 0.0, 0.0]}),
        ("ALA", {"N": [0.13, 0.0, 0.0], "CA": [0.20, -0.10, 0.0]}),
    ], bonds=[(1, 2)])
    cis = _residue_trajectory([
        ("ALA", {"CA": [-0.12, 0.10, 0.0], "C": [0.0, 0.0, 0.0]}),
        ("ALA", {"N": [0.13, 0.0, 0.0], "CA": [0.20, 0.10, 0.0]}),
    ], bonds=[(1, 2)])
    cis_pro = _residue_trajectory([
        ("ALA", {"CA": [-0.12, 0.10, 0.0], "C": [0.0, 0.0, 0.0]}),
        ("PRO", {"N": [0.13, 0.0, 0.0], "CA": [0.20, 0.10, 0.0]}),
    ], bonds=[(1, 2)])
    assert check.find_stereo_problems(trans) == []
    assert check.find_stereo_problems(cis)
    assert check.find_stereo_problems(cis_pro) == []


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
