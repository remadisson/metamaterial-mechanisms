"""Native 3D frame FEM solver — a Karamba3D-free replacement for the
metamaterial-mechanisms simulation backend.

This reproduces the linear-static structural analysis that the original
Grasshopper definition delegated to Karamba3D ("line -> beam" elements, fixed
supports at anchors, a single nodal load), so the JavaScript editor can run
unchanged on macOS (Apple Silicon) without Rhino, Grasshopper or Karamba.

Model
-----
* Every mesh edge becomes a 3D Euler-Bernoulli beam element (2 nodes, 6 DOF
  each: ux, uy, uz, rx, ry, rz) — the same element family Karamba3D uses.
* The cross-section is circular, so the element is isotropic in bending
  (Iy == Iz) and the local frame orientation does not affect the result.
* ``stiffness`` (the per-edge scalar the editor already sends, range ~0.01..1.0)
  scales the cross-section radius. Thin, flexible members ("hinges") have low
  stiffness, thick members high stiffness. The original .gh dropped this value;
  here it is honoured, which is closer to the intent of the metamaterial model.
* Anchors become fully fixed supports (all 6 DOF constrained).
* The load vertex receives the force vector on its 3 translational DOF.

Units are the editor's dimensionless voxel units. The absolute value of E only
scales the *magnitude* of the deformation (linear elasticity), not its shape;
tune E / RADIUS_* below to make the deformation visually pleasing.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

# --- Material (dimensionless, arbitrary consistent units) -------------------
E_MODULUS = 1.0e4      # Young's modulus. Higher -> stiffer -> smaller deflections.
POISSON = 0.3          # Poisson's ratio (steel-like)
SHEAR_MODULUS = E_MODULUS / (2.0 * (1.0 + POISSON))

# --- Cross-section (radius in voxel units) -----------------------------------
RADIUS_HINGE = 0.05     # radius at stiffness == 0.0 (thin flexure)
RADIUS_MEMBER = 0.30    # radius at stiffness == 1.0 (thick member)
DEFAULT_STIFFNESS = 0.5  # used when no per-edge stiffness is supplied

# Tiny relative regularization added to the stiffness matrix diagonal as a
# fallback for singular systems (disconnected / unconstrained nodes). Kept
# small enough to be negligible for well-posed problems.
_REGULARIZATION = 1.0e-9


def _radius_for(stiffness: float) -> float:
    s = float(np.clip(stiffness, 0.0, 1.0))
    return RADIUS_HINGE + (RADIUS_MEMBER - RADIUS_HINGE) * s


def _beam_local_k(length, radius):
    """12x12 Euler-Bernoulli 3D beam stiffness matrix in local coordinates.

    Local DOF order: [u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]
    where x is along the member (axial), y/z transverse.
    """
    E, G = E_MODULUS, SHEAR_MODULUS
    r = radius
    A = np.pi * r * r
    Iy = Iz = np.pi * r**4 / 4.0   # second moment of area (circular)
    J = Iy + Iz                    # polar / torsional constant

    L = length
    L2 = L * L
    L3 = L2 * L

    k = np.zeros((12, 12))

    a = E * A / L                  # axial
    t = G * J / L                  # torsion

    # bending about local z (transverse in y)
    b1 = 12.0 * E * Iz / L3
    b2 = 6.0 * E * Iz / L2
    b3 = 4.0 * E * Iz / L
    b4 = 2.0 * E * Iz / L

    # bending about local y (transverse in z)
    c1 = 12.0 * E * Iy / L3
    c2 = 6.0 * E * Iy / L2
    c3 = 4.0 * E * Iy / L
    c4 = 2.0 * E * Iy / L

    # axial (x)
    k[0, 0] = a
    k[0, 6] = -a
    k[6, 0] = -a
    k[6, 6] = a

    # transverse y (bending about z)
    k[1, 1] = b1
    k[1, 5] = b2
    k[1, 7] = -b1
    k[1, 11] = b2
    k[5, 5] = b3
    k[5, 7] = -b2
    k[5, 11] = b4
    k[7, 7] = b1
    k[7, 11] = -b2
    k[11, 11] = b3

    # transverse z (bending about y)
    k[2, 2] = c1
    k[2, 4] = -c2
    k[2, 8] = -c1
    k[2, 10] = -c2
    k[4, 4] = c3
    k[4, 8] = c2
    k[4, 10] = c4
    k[8, 8] = c1
    k[8, 10] = c2
    k[10, 10] = c3

    # torsion (rx)
    k[3, 3] = t
    k[3, 9] = -t
    k[9, 3] = -t
    k[9, 9] = t

    # symmetrize (fill lower triangle from upper)
    k = np.triu(k) + np.triu(k, 1).T
    return k


def _local_axes(pi, pj):
    """Return rotation matrix R (3x3) mapping local -> global vectors.

    R has the local axes (x along the member, y/z transverse) as its columns.
    The section is circular, so the transverse orientation is arbitrary.
    """
    x = pj - pi
    length = np.linalg.norm(x)
    x = x / length
    # pick a reference axis not parallel to x
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(x, ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    z = np.cross(x, ref)
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)  # right-handed: x x y = z
    return np.column_stack([x, y, z]), length


class FrameSolver:
    """Assemble and solve K u = f for a 3D frame of beam elements."""

    def solve(self, vertices, edges, stiffness, anchors, load_index, force):
        """Return the deformed vertex positions (same length as ``vertices``).

        Parameters
        ----------
        vertices : array-like (N, 3)
        edges : array-like (M, 2) of vertex indices
        stiffness : array-like (M,) or None — per-edge scalar
        anchors : iterable of vertex indices (fully fixed supports)
        load_index : int vertex index receiving the force
        force : array-like (3,) force vector
        """
        vertices = np.asarray(vertices, dtype=float)
        edges = np.asarray(edges, dtype=int)
        n = vertices.shape[0]

        if edges.size == 0 or n == 0:
            return vertices.copy()

        if stiffness is None:
            stiffness = np.full(edges.shape[0], DEFAULT_STIFFNESS, dtype=float)
        else:
            stiffness = np.asarray(stiffness, dtype=float)

        anchors = set(anchors)

        # active nodes = nodes touched by an edge, an anchor, or the load
        active = set()
        for e in edges:
            active.add(int(e[0]))
            active.add(int(e[1]))
        active.update(anchors)
        active.add(int(load_index))
        active = sorted(active)
        index_of = {node: i for i, node in enumerate(active)}
        n_active = len(active)

        ndof = n_active * 6

        rows = []
        cols = []
        vals = []

        for ei in range(edges.shape[0]):
            i_glob, j_glob = int(edges[ei, 0]), int(edges[ei, 1])
            if i_glob == j_glob:
                continue
            pi = vertices[i_glob]
            pj = vertices[j_glob]
            r = _radius_for(stiffness[ei])
            R, length = _local_axes(pi, pj)
            if length <= 1.0e-12:
                continue
            k_local = _beam_local_k(length, r)

            # 12x12 transformation: block_diag(R, R, R, R)
            T = np.zeros((12, 12))
            for b in range(4):
                T[b * 3:(b + 1) * 3, b * 3:(b + 1) * 3] = R
            k_global = T @ k_local @ T.T

            # local DOF 0..5 -> node i, 6..11 -> node j
            dof = np.empty(12, dtype=int)
            dof[0:6] = [index_of[i_glob] * 6 + kk for kk in range(6)]
            dof[6:12] = [index_of[j_glob] * 6 + kk for kk in range(6)]

            for a in range(12):
                for b in range(12):
                    if k_global[a, b] != 0.0:
                        rows.append(dof[a])
                        cols.append(dof[b])
                        vals.append(k_global[a, b])

        K = csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))

        # load vector
        f = np.zeros(ndof)
        li = index_of[int(load_index)]
        f[li * 6:li * 6 + 3] = np.asarray(force, dtype=float)

        # constrained DOF (fixed anchors)
        constrained = set()
        for a in anchors:
            base = index_of[a] * 6
            constrained.update(range(base, base + 6))
        free = [d for d in range(ndof) if d not in constrained]

        if not free:
            # everything fixed: no deformation
            return vertices.copy()

        free_arr = np.array(free, dtype=int)
        K_ff = K[free_arr][:, free_arr]
        f_f = f[free_arr]

        u_active = np.zeros(ndof)
        try:
            u_free = spsolve(K_ff, f_f)
        except Exception:
            u_free = None
        if u_free is None or not np.all(np.isfinite(u_free)):
            # singular system (disconnected / unconstrained): regularize
            diag = K_ff.diagonal()
            scale = np.abs(diag).mean() if diag.size else 1.0
            if scale == 0.0:
                scale = 1.0
            u_free = spsolve(K_ff + _REGULARIZATION * scale * csr_matrix(
                np.eye(K_ff.shape[0])), f_f)
        u_active[free_arr] = u_free

        # expand back to full vertex order; inactive nodes stay put
        u = np.zeros((n, 3))
        for node in active:
            u[node] = u_active[index_of[node] * 6:index_of[node] * 6 + 3]

        return vertices + u
