"""Validation of the frame solver against closed-form solutions.

Covers the two physically independent modes:
  * axial   : bar extension under axial load  -> delta = P L / (E A)
  * bending : cantilever tip deflection       -> delta = P L^3 / (3 E I)

The cantilever is a single beam fully fixed at one end with a tip load, which
exercises the full 6-DOF frame assembly, the local->global rotation and the
support constraint handling.
"""

import numpy as np

from solver import FrameSolver, E_MODULUS, _radius_for


def _cantilever(stiffness=1.0):
    """One horizontal beam from (0,0,0) to (L,0,0), fixed at origin."""
    L = 2.0
    r = _radius_for(stiffness)
    vertices = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0]])
    edges = np.array([[0, 1]])
    return L, r, vertices, edges


def test_axial():
    L, r, vertices, edges = _cantilever()
    A = np.pi * r * r
    P = 1.0
    expected = P * L / (E_MODULUS * A)

    s = FrameSolver()
    deformed = s.solve(vertices, edges, [1.0], anchors=[0],
                       load_index=1, force=[P, 0.0, 0.0])

    delta = deformed[1, 0] - vertices[1, 0]
    assert np.isclose(delta, expected, rtol=1e-4), f"axial: {delta} != {expected}"
    # transverse directions stay put for a pure axial load
    assert np.isclose(deformed[1, 1], 0.0, atol=1e-12)
    assert np.isclose(deformed[1, 2], 0.0, atol=1e-12)
    print(f"axial     OK  delta={delta:.6e} (expected {expected:.6e})")


def test_bending():
    L, r, vertices, edges = _cantilever()
    I = np.pi * r ** 4 / 4.0
    P = 1.0
    expected = P * L ** 3 / (3.0 * E_MODULUS * I)

    s = FrameSolver()
    deformed = s.solve(vertices, edges, [1.0], anchors=[0],
                       load_index=1, force=[0.0, P, 0.0])

    delta = deformed[1, 1] - vertices[1, 1]
    assert np.isclose(delta, expected, rtol=1e-3), f"bending: {delta} != {expected}"
    # fixed end stays put
    assert np.allclose(deformed[0], vertices[0], atol=1e-12)
    print(f"bending   OK  delta={delta:.6e} (expected {expected:.6e})")


def test_rotation_invariance():
    """A 45-degree-rotated cantilever must deflect the same magnitude."""
    L, r, vertices, edges = _cantilever()
    I = np.pi * r ** 4 / 4.0
    P = 1.0
    expected = P * L ** 3 / (3.0 * E_MODULUS * I)

    theta = np.radians(45.0)
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta), np.cos(theta), 0],
                   [0, 0, 1]])
    rot_vertices = vertices @ Rz.T
    # load perpendicular to the member, in the rotated plane
    force_dir = np.array([-np.sin(theta), np.cos(theta), 0.0])  # perp to member

    s = FrameSolver()
    deformed = s.solve(rot_vertices, edges, [1.0], anchors=[0],
                       load_index=1, force=P * force_dir)

    delta = np.linalg.norm(deformed[1] - rot_vertices[1])
    assert np.isclose(delta, expected, rtol=1e-3), f"rotation: {delta} != {expected}"
    print(f"rotation  OK  |delta|={delta:.6e} (expected {expected:.6e})")


if __name__ == "__main__":
    test_axial()
    test_bending()
    test_rotation_invariance()
    print("all solver checks passed")
