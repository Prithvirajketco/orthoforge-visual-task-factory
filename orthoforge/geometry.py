"""Analytical 3D voxel-CSG geometry, isometric faces, and exact orthographic edge projections."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Literal

import numpy as np

Edge2D = tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class OrthoProjection:
    """Exact 2D orthographic projection split into solid visible edges and dashed hidden edges."""

    width: int
    height: int
    solid_edges: frozenset[Edge2D]
    hidden_edges: frozenset[Edge2D]

    def signature(self) -> tuple[frozenset[Edge2D], frozenset[Edge2D]]:
        return (self.solid_edges, self.hidden_edges)


@dataclass(frozen=True)
class Face3D:
    """Exposed quad face on the boundary of a 3D voxel solid."""

    vertices: tuple[tuple[float, float, float], ...]
    normal: tuple[int, int, int]
    centroid: tuple[float, float, float]


def _canonical_edge(p1: tuple[int, int], p2: tuple[int, int]) -> Edge2D:
    return (p1, p2) if p1 <= p2 else (p2, p1)


def _merge_collinear_edges(edges: set[Edge2D]) -> frozenset[Edge2D]:
    """Merge adjacent collinear unit segments into clean continuous CAD edges."""
    horiz: dict[int, list[tuple[int, int]]] = {}
    vert: dict[int, list[tuple[int, int]]] = {}
    for (x1, y1), (x2, y2) in edges:
        if y1 == y2:
            a, b = min(x1, x2), max(x1, x2)
            horiz.setdefault(y1, []).append((a, b))
        elif x1 == x2:
            a, b = min(y1, y2), max(y1, y2)
            vert.setdefault(x1, []).append((a, b))

    merged: set[Edge2D] = set()
    for y, segs in horiz.items():
        segs.sort()
        cur_a, cur_b = segs[0]
        for a, b in segs[1:]:
            if a <= cur_b:
                cur_b = max(cur_b, b)
            else:
                merged.add(((cur_a, y), (cur_b, y)))
                cur_a, cur_b = a, b
        merged.add(((cur_a, y), (cur_b, y)))

    for x, segs in vert.items():
        segs.sort()
        cur_a, cur_b = segs[0]
        for a, b in segs[1:]:
            if a <= cur_b:
                cur_b = max(cur_b, b)
            else:
                merged.add(((x, cur_a), (x, cur_b)))
                cur_a, cur_b = a, b
        merged.add(((x, cur_a), (x, cur_b)))

    return frozenset(merged)


def generate_machined_part(rng: random.Random, difficulty: str) -> np.ndarray:
    """Generate a realistic asymmetric machined solid on an integer 3D grid (X, Y, Z).

    Convention:
      +X = Right, +Y = Back (Front view looks toward +Y from Y=0), +Z = Up (Top view looks down from +Z).
    """
    if difficulty == "easy":
        nx, ny, nz = 3, 3, 2
    elif difficulty == "medium":
        nx, ny, nz = 4, 3, 3
    else:
        nx, ny, nz = 4, 4, 3

    grid = np.ones((nx, ny, nz), dtype=bool)

    # Start with a solid base plate (z=0 always mostly intact for structural continuity)
    # Carve steps, corner notches, through-slots, or L/U-cuts depending on difficulty.
    num_cuts = {"easy": 2, "medium": 3, "hard": 5}[difficulty]
    for _ in range(num_cuts):
        cut_type = rng.choice(["step_top", "corner_notch", "slot", "back_pocket"])
        if cut_type == "step_top":
            x_end = rng.randint(1, nx - 1)
            y_start = rng.randint(0, ny - 1)
            z_start = rng.randint(1, nz - 1)
            if rng.random() < 0.5:
                grid[:x_end, y_start:, z_start:] = False
            else:
                grid[x_end:, y_start:, z_start:] = False
        elif cut_type == "corner_notch":
            x_idx = rng.choice([0, nx - 1])
            y_idx = rng.choice([0, ny - 1])
            z_start = rng.randint(0 if difficulty == "hard" else 1, nz - 1)
            grid[x_idx, y_idx, z_start:] = False
        elif cut_type == "slot":
            # Vertical or side channel that creates hidden dashed lines in front/side views
            x_mid = rng.randint(1, max(1, nx - 2))
            z_top = rng.randint(1, nz - 1)
            y_cut = rng.randint(1, ny - 1)
            grid[x_mid, y_cut:, z_top:] = False
        elif cut_type == "back_pocket":
            # Back-wall recess (visible from top or hidden from front)
            x_a = rng.randint(0, nx - 2)
            x_b = rng.randint(x_a + 1, nx)
            grid[x_a:x_b, ny - 1, 1:] = False

    # Ensure base stays connected and non-empty
    grid[:, 0, 0] = True
    if not np.any(grid[:, :, -1]):
        grid[0, 0, -1] = True

    return grid


def extract_boundary_faces(grid: np.ndarray) -> list[Face3D]:
    """Return all exposed exterior quad faces of the 3D voxel solid."""
    nx, ny, nz = grid.shape
    faces: list[Face3D] = []

    def is_solid(x: int, y: int, z: int) -> bool:
        if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
            return bool(grid[x, y, z])
        return False

    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if not grid[x, y, z]:
                    continue
                # 6 neighbor directions and counter-clockwise quad vertices
                specs = [
                    ((1, 0, 0), ((x + 1, y, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x + 1, y, z + 1))),
                    ((-1, 0, 0), ((x, y, z), (x, y, z + 1), (x, y + 1, z + 1), (x, y + 1, z))),
                    ((0, 1, 0), ((x, y + 1, z), (x, y + 1, z + 1), (x + 1, y + 1, z + 1), (x + 1, y + 1, z))),
                    ((0, -1, 0), ((x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1))),
                    ((0, 0, 1), ((x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1), (x, y + 1, z + 1))),
                    ((0, 0, -1), ((x, y, z), (x, y + 1, z), (x + 1, y + 1, z), (x + 1, y, z))),
                ]
                for normal, verts in specs:
                    dx, dy, dz = normal
                    if not is_solid(x + dx, y + dy, z + dz):
                        cx = sum(v[0] for v in verts) / 4.0
                        cy = sum(v[1] for v in verts) / 4.0
                        cz = sum(v[2] for v in verts) / 4.0
                        faces.append(
                            Face3D(
                                vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in verts),
                                normal=normal,
                                centroid=(cx, cy, cz),
                            )
                        )
    return faces


def project_orthographic(
    grid: np.ndarray,
    view: Literal["front", "top", "right"],
) -> OrthoProjection:
    """Compute exact 1st/3rd-angle CAD orthographic edges (solid visible vs dashed hidden).

    View conventions (Third-Angle Projection):
      - "front": looking from -Y toward +Y. Horizontal = +X (0..nx), Vertical = +Z (0..nz).
      - "top":   looking from +Z toward -Z. Horizontal = +X (0..nx), Vertical = +Y (0..ny, front at bottom y=0).
      - "right": looking from +X toward -X. Horizontal = +Y (0..ny, front at left), Vertical = +Z (0..nz).
    """
    nx, ny, nz = grid.shape

    if view == "front":
        # u = x, v = z, depth = y (0 is closest to viewer)
        u_len, v_len, d_len = nx, nz, ny
        occ = np.transpose(grid, (0, 2, 1))  # (u, v, d)
    elif view == "top":
        # u = x, v = y, depth = nz - 1 - z (0 is top-most, closest to viewer)
        u_len, v_len, d_len = nx, ny, nz
        occ = np.transpose(grid[:, :, ::-1], (0, 1, 2))  # (u, v, d)
    elif view == "right":
        # u = y, v = z, depth = nx - 1 - x (0 is right-most, closest to viewer)
        u_len, v_len, d_len = ny, nz, nx
        occ = np.transpose(grid[::-1, :, :], (1, 2, 0))  # (u, v, d)
    else:
        raise ValueError(f"Unknown view: {view}")

    # Depth of first solid along ray (d_len means empty)
    first_solid = np.full((u_len, v_len), d_len, dtype=int)
    for u in range(u_len):
        for v in range(v_len):
            hits = np.flatnonzero(occ[u, v, :])
            if len(hits) > 0:
                first_solid[u, v] = int(hits[0])

    raw_solid: set[Edge2D] = set()
    raw_hidden: set[Edge2D] = set()

    # Check every depth slice d for silhouette / step boundary edges
    def cell_occ(u: int, v: int, d: int) -> bool:
        if 0 <= u < u_len and 0 <= v < v_len and 0 <= d < d_len:
            return bool(occ[u, v, d])
        return False

    # 1) Outer silhouette & front-facing step edges on the visible surface
    for u in range(u_len + 1):
        for v in range(v_len):
            d_left = first_solid[u - 1, v] if u > 0 else d_len
            d_right = first_solid[u, v] if u < u_len else d_len
            if d_left != d_right:
                raw_solid.add(_canonical_edge((u, v), (u, v + 1)))

    for u in range(u_len):
        for v in range(v_len + 1):
            d_bot = first_solid[u, v - 1] if v > 0 else d_len
            d_top = first_solid[u, v] if v < v_len else d_len
            if d_bot != d_top:
                raw_solid.add(_canonical_edge((u, v), (u + 1, v)))

    # 2) Hidden interior transitions behind an already-solid front face
    for d in range(1, d_len):
        for u in range(u_len + 1):
            for v in range(v_len):
                # Edge between (u-1, v) and (u, v) at depth d
                l_here = cell_occ(u - 1, v, d)
                r_here = cell_occ(u, v, d)
                if l_here != r_here:
                    # Only if not already a solid edge on the visible front
                    edge = _canonical_edge((u, v), (u, v + 1))
                    if edge not in raw_solid:
                        # Hidden if there is a solid cell in front of d on at least one side
                        occluded_l = (u > 0 and first_solid[u - 1, v] < d)
                        occluded_r = (u < u_len and first_solid[u, v] < d)
                        if occluded_l or occluded_r:
                            raw_hidden.add(edge)

        for u in range(u_len):
            for v in range(v_len + 1):
                b_here = cell_occ(u, v - 1, d)
                t_here = cell_occ(u, v, d)
                if b_here != t_here:
                    edge = _canonical_edge((u, v), (u + 1, v))
                    if edge not in raw_solid:
                        occluded_b = (v > 0 and first_solid[u, v - 1] < d)
                        occluded_t = (v < v_len and first_solid[u, v] < d)
                        if occluded_b or occluded_t:
                            raw_hidden.add(edge)

    return OrthoProjection(
        width=u_len,
        height=v_len,
        solid_edges=_merge_collinear_edges(raw_solid),
        hidden_edges=_merge_collinear_edges(raw_hidden),
    )


def isometric_project_point(
    x: float,
    y: float,
    z: float,
    azim_deg: float = -45.0,
    elev_deg: float = 30.0,
) -> tuple[float, float, float]:
    """Project 3D point (x, y, z) to 2D screen (sx, sy) and camera depth (closer = larger depth).

    Default azim=-45 deg places camera in the (+X, -Y, +Z) octant looking toward (-X, +Y, -Z),
    so Front (-Y), Right (+X), and Top (+Z) faces are all facing the camera.
    """
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera view unit vector pointing FROM target TO camera:
    cx = math.cos(el) * math.cos(az)
    cy = math.cos(el) * math.sin(az)
    cz = math.sin(el)

    # Right vector = normalize(cross(world_up, cam_dir))? Wait: cam_dir points to camera, so forward = -cam_dir
    # right = normalize(cross(forward, (0, 0, 1)))
    fx, fy, fz = -cx, -cy, -cz
    rx = fy * 1.0 - fz * 0.0
    ry = fz * 0.0 - fx * 1.0
    rz = 0.0
    r_norm = math.hypot(rx, ry) or 1.0
    rx, ry = rx / r_norm, ry / r_norm

    # Screen up = cross(right, forward)
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx

    sx = x * rx + y * ry + z * rz
    sy = x * ux + y * uy + z * uz
    depth = x * cx + y * cy + z * cz  # larger = closer to camera
    return (sx, sy, depth)


def count_visible_isometric_faces(
    grid: np.ndarray,
    azim_deg: float = -45.0,
    elev_deg: float = 30.0,
) -> tuple[int, int]:
    """Return (front_facing_count, total_faces) for quality gate visibility checks."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    cam_vec = (
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    )
    faces = extract_boundary_faces(grid)
    visible = sum(
        1
        for f in faces
        if f.normal[0] * cam_vec[0] + f.normal[1] * cam_vec[1] + f.normal[2] * cam_vec[2] > 0.05
    )
    return visible, len(faces)


def generate_distinct_distractor_grids(
    grid: np.ndarray,
    view: Literal["front", "top", "right"],
    rng: random.Random,
    count: int = 3,
) -> list[tuple[np.ndarray, OrthoProjection, str]]:
    """Create structurally plausible distractor solids whose projection in `view` is strictly unique."""
    true_proj = project_orthographic(grid, view)
    seen_sigs = {true_proj.signature()}
    distractors: list[tuple[np.ndarray, OrthoProjection, str]] = []

    candidates: list[tuple[np.ndarray, str]] = [
        (grid[::-1, :, :].copy(), "mirrored_left_right"),
        (grid[:, ::-1, :].copy(), "mirrored_front_back"),
    ]

    # Single-feature localized mutations (realistic CAD drawing mistakes)
    nx, ny, nz = grid.shape
    for _ in range(40):
        mut = grid.copy()
        op = rng.choice(["flip_cell", "fill_pocket", "carve_step", "shift_col"])
        if op == "flip_cell":
            x, y, z = rng.randrange(nx), rng.randrange(ny), rng.randrange(1, nz)
            mut[x, y, z] = not mut[x, y, z]
            desc = "altered_step_feature"
        elif op == "fill_pocket":
            mut[:, ny - 1, 1:] = True
            desc = "missing_hidden_pocket"
        elif op == "carve_step":
            x = rng.randrange(nx)
            mut[x, :, nz - 1] = False
            desc = "extra_top_cutout"
        else:
            mut = np.roll(mut, shift=1, axis=0)
            desc = "shifted_profile"
        candidates.append((mut, desc))

    rng.shuffle(candidates)
    for cand_grid, desc in candidates:
        proj = project_orthographic(cand_grid, view)
        sig = proj.signature()
        if sig not in seen_sigs and len(proj.solid_edges) >= 4:
            seen_sigs.add(sig)
            distractors.append((cand_grid, proj, desc))
            if len(distractors) == count:
                break

    return distractors
