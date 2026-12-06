"""Crisp vector-to-PNG engineering blueprint renderer with pixel-level bounding-box tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from orthoforge.geometry import extract_boundary_faces, isometric_project_point
from orthoforge.schemas import Difficulty, TaskFamily, TaskPackage

BBox = tuple[float, float, float, float]  # (x0, y0, x1, y1) in pixels


@dataclass
class RenderMetadata:
    """Rendered image layout telemetry used by automated quality gates."""

    image_width_px: int
    image_height_px: int
    label_bboxes: list[tuple[str, BBox]]


def _draw_sheet_frame(fig: plt.Figure, task: TaskPackage) -> list[Any]:
    """Add standard CAD drawing border, grid ticks, and title block."""
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    bg_color = "#F8FAFC" if task.difficulty != Difficulty.HARD else "#F3F6FA"
    ax_bg.add_patch(Rectangle((0, 0), 1, 1, facecolor=bg_color, edgecolor="none"))

    # Subtle drafting grid for medium/hard
    if task.difficulty in (Difficulty.MEDIUM, Difficulty.HARD):
        for gx in np.linspace(0.05, 0.95, 19):
            ax_bg.plot([gx, gx], [0.03, 0.97], color="#E2E8F0", lw=0.45, zorder=0)
        for gy in np.linspace(0.03, 0.97, 13):
            ax_bg.plot([0.025, 0.975], [gy, gy], color="#E2E8F0", lw=0.45, zorder=0)

    # Outer & inner border
    ax_bg.add_patch(Rectangle((0.02, 0.025), 0.96, 0.95, fill=False, edgecolor="#1E293B", lw=1.6))

    # Title block bottom-right
    ax_bg.add_patch(Rectangle((0.63, 0.025), 0.35, 0.075, facecolor="#FFFFFF", edgecolor="#1E293B", lw=1.2))
    texts = []
    texts.append(
        ax_bg.text(
            0.645,
            0.073,
            f"ORTHOFORGE CAD BENCHMARK  |  {task.task_id}",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            family="monospace",
        )
    )
    texts.append(
        ax_bg.text(
            0.645,
            0.043,
            f"FAMILY: {task.family.value.upper()}   UNITS: MM   PROJ: 3RD-ANGLE",
            fontsize=7.5,
            color="#475569",
            family="monospace",
        )
    )
    return texts


def _draw_dim_vertical(
    ax: plt.Axes,
    x_anchor: float,
    y1: float,
    y2: float,
    x_dim: float,
    label: str,
    text_artists: list[Any],
    side: str = "right",
    fontsize: float = 8.5,
) -> None:
    """Draw a vertical CAD dimension line with extension lines and arrows."""
    ext_overshoot = 2.0 if side == "right" else -2.0
    ax.plot([x_anchor, x_dim + ext_overshoot], [y1, y1], color="#1E3A8A", lw=0.8)
    ax.plot([x_anchor, x_dim + ext_overshoot], [y2, y2], color="#1E3A8A", lw=0.8)
    ax.annotate(
        "",
        xy=(x_dim, y2),
        xytext=(x_dim, y1),
        arrowprops=dict(arrowstyle="<->", color="#1E3A8A", lw=1.0, shrinkA=0, shrinkB=0),
    )
    tx = x_dim + (2.5 if side == "right" else -2.5)
    ha = "left" if side == "right" else "right"
    t = ax.text(
        tx,
        0.5 * (y1 + y2),
        label,
        va="center",
        ha=ha,
        fontsize=fontsize,
        fontweight="bold",
        color="#0F172A",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6),
    )
    text_artists.append(t)


def _draw_dim_horizontal(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_anchor: float,
    y_dim: float,
    label: str,
    text_artists: list[Any],
    above: bool = True,
    fontsize: float = 8.5,
) -> None:
    """Draw a horizontal CAD dimension line with extension lines and arrows."""
    ext = 2.0 if above else -2.0
    ax.plot([x1, x1], [y_anchor, y_dim + ext], color="#1E3A8A", lw=0.8)
    ax.plot([x2, x2], [y_anchor, y_dim + ext], color="#1E3A8A", lw=0.8)
    ax.annotate(
        "",
        xy=(x2, y_dim),
        xytext=(x1, y_dim),
        arrowprops=dict(arrowstyle="<->", color="#1E3A8A", lw=1.0, shrinkA=0, shrinkB=0),
    )
    ty = y_dim + (2.2 if above else -2.2)
    va = "bottom" if above else "top"
    t = ax.text(
        0.5 * (x1 + x2),
        ty,
        label,
        va=va,
        ha="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#0F172A",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6),
    )
    text_artists.append(t)


def _render_tolerance_fit(fig: plt.Figure, task: TaskPackage) -> list[Any]:
    spec = task.part_spec
    shaft = spec["shaft"]
    housing = spec["housing"]
    texts: list[Any] = []

    # Left panel: Stepped Shaft
    ax_s = fig.add_axes([0.04, 0.13, 0.43, 0.80])
    ax_s.set_xlim(-28, 134)
    ax_s.set_ylim(-58, 56)
    ax_s.set_aspect("equal")
    ax_s.axis("off")

    texts.append(
        ax_s.text(52, 50, "PART 1: STEPPED SHAFT", ha="center", fontsize=11, fontweight="bold", color="#0F172A")
    )

    d_sh = shaft["shoulder_diam"]
    d_mat = shaft["nominal"]
    d_tail = shaft["tail_diam"]

    # Draw shaft steps centered on y=0
    steps = [
        (5, 35, d_sh / 2.0, "#E2E8F0"),
        (35, 78, d_mat / 2.0, "#DBEAFE"),
        (78, 102, d_tail / 2.0, "#E2E8F0"),
    ]
    for x0, x1, r, col in steps:
        ax_s.add_patch(Rectangle((x0, -r), x1 - x0, 2 * r, facecolor=col, edgecolor="#0F172A", lw=1.8))

    # Centerline
    ax_s.plot([-2, 108], [0, 0], linestyle="-.", color="#DC2626", lw=1.0)

    # Label Journal A cleanly above
    texts.append(
        ax_s.annotate(
            "Journal A",
            xy=(56, d_mat / 2.0),
            xytext=(56, 36),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1D4ED8",
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#3B82F6", lw=0.8),
        )
    )

    # Vertical diameter dimension line inside Journal A, with callout box placed cleanly below
    ax_s.annotate(
        "",
        xy=(56, d_mat / 2.0),
        xytext=(56, -d_mat / 2.0),
        arrowprops=dict(arrowstyle="<->", color="#1E3A8A", lw=1.1, shrinkA=0, shrinkB=0),
    )
    tol_str = f"Ø {d_mat:.2f}  {shaft['upper_dev']:+.2f} / {shaft['lower_dev']:+.2f}"
    texts.append(
        ax_s.annotate(
            tol_str,
            xy=(56, -d_mat / 2.0),
            xytext=(56, -42),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            family="monospace",
            arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#93C5FD", lw=0.8),
        )
    )

    if shaft["num_distractor_steps"] >= 1:
        _draw_dim_vertical(ax_s, 5, -d_sh / 2.0, d_sh / 2.0, -4, f"Ø {d_sh:.1f}", texts, side="left", fontsize=7.8)
    if shaft["num_distractor_steps"] >= 2:
        _draw_dim_vertical(ax_s, 102, -d_tail / 2.0, d_tail / 2.0, 109, f"Ø {d_tail:.1f}", texts, side="right", fontsize=7.8)

    # Right panel: Mating Housing Section View
    ax_h = fig.add_axes([0.52, 0.13, 0.44, 0.80])
    ax_h.set_xlim(-26, 138)
    ax_h.set_ylim(-58, 56)
    ax_h.set_aspect("equal")
    ax_h.axis("off")

    texts.append(
        ax_h.text(52, 50, "PART 2: HOUSING (SECTION A-A)", ha="center", fontsize=11, fontweight="bold", color="#0F172A")
    )

    r_out = housing["outer_diam"] / 2.0
    r_bore = housing["nominal"] / 2.0
    r_cb = housing["counterbore_diam"] / 2.0

    top_poly = Polygon(
        [(10, r_cb), (36, r_cb), (36, r_bore), (94, r_bore), (94, r_out), (10, r_out)],
        closed=True,
        facecolor="#F1F5F9",
        edgecolor="#0F172A",
        lw=1.8,
        hatch="///",
    )
    bot_poly = Polygon(
        [(10, -r_cb), (36, -r_cb), (36, -r_bore), (94, -r_bore), (94, -r_out), (10, -r_out)],
        closed=True,
        facecolor="#F1F5F9",
        edgecolor="#0F172A",
        lw=1.8,
        hatch="///",
    )
    ax_h.add_patch(top_poly)
    ax_h.add_patch(bot_poly)
    ax_h.plot([10, 10], [-r_cb, r_cb], color="#0F172A", lw=1.2, linestyle=":")
    ax_h.plot([94, 94], [-r_bore, r_bore], color="#0F172A", lw=1.2, linestyle=":")
    ax_h.plot([2, 102], [0, 0], linestyle="-.", color="#DC2626", lw=1.0)

    texts.append(
        ax_h.annotate(
            "Bore B",
            xy=(65, r_bore),
            xytext=(65, 38),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#B45309",
            arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.8),
        )
    )

    ax_h.annotate(
        "",
        xy=(65, r_bore),
        xytext=(65, -r_bore),
        arrowprops=dict(arrowstyle="<->", color="#1E3A8A", lw=1.1, shrinkA=0, shrinkB=0),
    )
    bore_str = f"Ø {housing['nominal']:.2f}  {housing['upper_dev']:+.2f} / {housing['lower_dev']:+.2f}"
    texts.append(
        ax_h.annotate(
            bore_str,
            xy=(65, -r_bore),
            xytext=(65, -42),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            family="monospace",
            arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#FCD34D", lw=0.8),
        )
    )
    _draw_dim_vertical(ax_h, 10, -r_cb, r_cb, 1, f"Ø {housing['counterbore_diam']:.1f}", texts, side="left", fontsize=7.8)
    _draw_dim_vertical(ax_h, 94, -r_out, r_out, 103, f"Ø {housing['outer_diam']:.1f}", texts, side="right", fontsize=7.8)

    return texts


def _draw_isometric_grid(ax: plt.Axes, grid: np.ndarray, azim_deg: float = -45.0, elev_deg: float = 30.0) -> list[Any]:
    """Render 3D voxel solid in crisp shaded isometric CAD style with FRONT/RIGHT arrows."""
    faces = extract_boundary_faces(grid)
    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir = light_dir / np.linalg.norm(light_dir)

    projected_faces = []
    all_sx: list[float] = []
    all_sy: list[float] = []

    for face in faces:
        pts_2d = []
        depths = []
        for vx, vy, vz in face.vertices:
            sx, sy, d = isometric_project_point(vx, vy, vz, azim_deg=azim_deg, elev_deg=elev_deg)
            pts_2d.append((sx, sy))
            depths.append(d)
            all_sx.append(sx)
            all_sy.append(sy)
        # Compute centroid depth for painter's sort
        _, _, c_depth = isometric_project_point(*face.centroid, azim_deg=azim_deg, elev_deg=elev_deg)
        nx, ny, nz = face.normal
        # Check front-facing relative to camera
        dot_cam = (
            nx * np.cos(np.radians(elev_deg)) * np.cos(np.radians(azim_deg))
            + ny * np.cos(np.radians(elev_deg)) * np.sin(np.radians(azim_deg))
            + nz * np.sin(np.radians(elev_deg))
        )
        if dot_cam <= 0.01:
            continue
        # CAD face shading by normal
        if nz == 1:
            color = "#EFF6FF"  # Top face brightest
        elif ny == -1:
            color = "#BFDBFE"  # Front face medium
        elif nx == 1:
            color = "#93C5FD"  # Right face darker
        else:
            color = "#CBD5E1"
        projected_faces.append((c_depth, pts_2d, color))

    projected_faces.sort(key=lambda item: item[0])
    for _, pts_2d, color in projected_faces:
        ax.add_patch(Polygon(pts_2d, closed=True, facecolor=color, edgecolor="#0F172A", lw=1.5, joinstyle="round"))

    # Add FRONT and RIGHT viewing direction arrows so view orientation is 100% explicit
    nx_g, ny_g, _ = grid.shape
    texts: list[Any] = []

    # FRONT arrow pointing toward -Y face (located in front of y=0 face)
    f_start = isometric_project_point(nx_g * 0.5, -1.25, 0.0, azim_deg, elev_deg)[:2]
    f_end = isometric_project_point(nx_g * 0.5, -0.25, 0.0, azim_deg, elev_deg)[:2]
    ax.annotate("", xy=f_end, xytext=f_start, arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=2.0))
    texts.append(
        ax.text(
            f_start[0],
            f_start[1] - 0.15,
            "FRONT",
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#DC2626",
        )
    )

    # RIGHT arrow pointing toward +X face (located to the +X side)
    r_start = isometric_project_point(nx_g + 1.25, ny_g * 0.5, 0.0, azim_deg, elev_deg)[:2]
    r_end = isometric_project_point(nx_g + 0.25, ny_g * 0.5, 0.0, azim_deg, elev_deg)[:2]
    ax.annotate("", xy=r_end, xytext=r_start, arrowprops=dict(arrowstyle="-|>", color="#2563EB", lw=2.0))
    texts.append(
        ax.text(
            r_start[0] + 0.1,
            r_start[1] - 0.15,
            "RIGHT",
            ha="left",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#2563EB",
        )
    )

    pad = 1.6
    ax.set_xlim(min(all_sx) - pad, max(all_sx) + pad)
    ax.set_ylim(min(all_sy) - pad, max(all_sy) + pad * 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    return texts


def _render_ortho_projection(fig: plt.Figure, task: TaskPackage) -> list[Any]:
    spec = task.part_spec
    grid = np.array(spec["grid"], dtype=bool)
    texts: list[Any] = []

    ax_iso = fig.add_axes([0.04, 0.16, 0.42, 0.74])
    texts.extend(_draw_isometric_grid(ax_iso, grid))
    texts.append(
        fig.text(
            0.25,
            0.91,
            "3D ISOMETRIC PART",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    )

    texts.append(
        fig.text(
            0.72,
            0.91,
            f"CANDIDATE {spec['target_view'].upper()} PROJECTIONS",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    )

    # 2x2 candidate grid on the right half
    positions = [
        [0.51, 0.54, 0.20, 0.31],  # A
        [0.75, 0.54, 0.20, 0.31],  # B
        [0.51, 0.16, 0.20, 0.31],  # C
        [0.75, 0.16, 0.20, 0.31],  # D
    ]

    for pos, opt in zip(positions, spec["options"]):
        ax = fig.add_axes(pos)
        w, h = opt["width"], opt["height"]
        ax.set_xlim(-0.5, w + 0.5)
        ax.set_ylim(-0.6, h + 0.8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.1)

        # Draw hidden edges first (dashed), then solid edges
        for (x1, y1), (x2, y2) in opt["hidden_edges"]:
            ax.plot([x1, x2], [y1, y2], linestyle=(0, (4, 3)), color="#475569", lw=1.4, zorder=2)
        for (x1, y1), (x2, y2) in opt["solid_edges"]:
            ax.plot([x1, x2], [y1, y2], color="#0F172A", lw=2.2, solid_capstyle="round", zorder=3)

        texts.append(
            ax.text(
                w / 2.0,
                h + 0.35,
                f"Option {opt['label']}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F1F5F9", edgecolor="#94A3B8", lw=0.8),
            )
        )

    return texts


def _render_cross_view_holes(fig: plt.Figure, task: TaskPackage) -> list[Any]:
    spec = task.part_spec
    L = spec["plate_length"]
    W = spec["plate_width"]
    T = spec["plate_thickness"]
    holes = spec["holes"]
    texts: list[Any] = []

    # Top panel: Top View
    ax_top = fig.add_axes([0.08, 0.50, 0.84, 0.40])
    ax_top.set_xlim(-18, L + 18)
    ax_top.set_ylim(-14, W + 16)
    ax_top.set_aspect("equal")
    ax_top.axis("off")

    texts.append(ax_top.text(L / 2.0, W + 10, "TOP VIEW", ha="center", fontsize=11, fontweight="bold", color="#0F172A"))
    ax_top.add_patch(Rectangle((0, 0), L, W, facecolor="#F8FAFC", edgecolor="#0F172A", lw=2.0))

    # Section A-A cutting plane line through y = W / 2
    ax_top.plot([-10, L + 10], [W / 2.0, W / 2.0], linestyle="-.", color="#DC2626", lw=1.3, zorder=2)
    for sx in [-10, L + 10]:
        ax_top.annotate("", xy=(sx, W / 2.0 - 7), xytext=(sx, W / 2.0), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.6))
    texts.append(ax_top.text(-11, W / 2.0 + 3, "A", fontsize=10, fontweight="bold", color="#DC2626", ha="right"))
    texts.append(ax_top.text(L + 11, W / 2.0 + 3, "A", fontsize=10, fontweight="bold", color="#DC2626", ha="left"))

    for idx, h in enumerate(holes):
        r = h["diameter"] / 2.0
        ax_top.add_patch(Circle((h["x"], h["y"]), r, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.6, zorder=4))
        if h["counterbore_diam"]:
            ax_top.add_patch(Circle((h["x"], h["y"]), h["counterbore_diam"] / 2.0, fill=False, edgecolor="#334155", lw=1.1, zorder=3))
        label_y = W + 2.5 if idx % 2 == 0 else -7.5
        ax_top.plot([h["x"], h["x"]], [h["y"] + (r if idx % 2 == 0 else -r), label_y], color="#64748B", lw=0.7, linestyle=":")
        texts.append(
            ax_top.text(
                h["x"],
                label_y,
                h["id"],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
            )
        )

    # Bottom panel: Section View A-A
    ax_sec = fig.add_axes([0.08, 0.12, 0.84, 0.34])
    ax_sec.set_xlim(-18, L + 18)
    ax_sec.set_ylim(-14, T + 18)
    ax_sec.set_aspect("equal")
    ax_sec.axis("off")

    texts.append(ax_sec.text(L / 2.0, T + 12, "SECTION VIEW A-A", ha="center", fontsize=11, fontweight="bold", color="#0F172A"))

    # Draw solid hatched plate first, then carve out white hole cavities cleanly
    ax_sec.add_patch(Rectangle((0, 0), L, T, facecolor="#E2E8F0", edgecolor="#0F172A", lw=2.0, hatch="///", zorder=1))

    for h in holes:
        r = h["diameter"] / 2.0
        x0, x1 = h["x"] - r, h["x"] + r
        y_bot = 0.0 if h["type"] == "through" else round(T - h["depth"], 2)
        # Clear cavity
        ax_sec.add_patch(Rectangle((x0, y_bot), 2 * r, T - y_bot, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.6, zorder=2))
        if h["counterbore_diam"]:
            rcb = h["counterbore_diam"] / 2.0
            cb_d = h["counterbore_depth"]
            ax_sec.add_patch(Rectangle((h["x"] - rcb, T - cb_d), 2 * rcb, cb_d, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.5, zorder=2))
        # Centerline
        ax_sec.plot([h["x"], h["x"]], [-2.5, T + 2.5], linestyle="-.", color="#DC2626", lw=0.8, zorder=3)
        texts.append(
            ax_sec.text(
                h["x"],
                -6.5,
                h["id"],
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )
        )

    _draw_dim_vertical(ax_sec, L, 0, T, L + 7, f"{T:.0f} mm", texts, side="right", fontsize=8.0)
    return texts


def _render_wall_clearance(fig: plt.Figure, task: TaskPackage) -> list[Any]:
    spec = task.part_spec
    W = spec["bracket_width"]
    D = spec["bracket_depth"]
    t_wall = spec["wall_thickness"]
    holes = spec["holes"]
    dim_mode = spec["dimension_mode"]
    texts: list[Any] = []

    ax = fig.add_axes([0.07, 0.15, 0.86, 0.77])
    ax.set_xlim(-22, W + 24)
    ax.set_ylim(-14, D + 14)
    ax.set_aspect("equal")
    ax.axis("off")

    texts.append(
        ax.text(W / 2.0, D + 8, "TOP VIEW: L-BRACKET MOUNTING FLANGE", ha="center", fontsize=11.5, fontweight="bold", color="#0F172A")
    )

    # Base flange
    ax.add_patch(Rectangle((0, 0), W, D, facecolor="#F8FAFC", edgecolor="#0F172A", lw=2.0))
    # Vertical wall strip along bottom (y = 0 .. t_wall)
    ax.add_patch(Rectangle((0, 0), W, t_wall, facecolor="#CBD5E1", edgecolor="#0F172A", lw=2.0, hatch="\\\\\\"))
    texts.append(
        ax.text(
            W / 2.0,
            t_wall / 2.0,
            "VERTICAL WALL",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="#64748B", lw=0.6),
        )
    )

    # Wall thickness callout on the left
    _draw_dim_vertical(ax, 0, 0, t_wall, -10, f"Wall t = {t_wall:.1f}", texts, side="left", fontsize=8.0)

    # Spec note box top-right
    extra = spec["extra_clearance"]
    rule = (
        f"Socket ØW = {spec['wrench_diameter']:.1f} mm\nMin inner-wall clearance = W/2"
        if extra == 0.0
        else f"Socket ØW = {spec['wrench_diameter']:.1f} mm\nMin inner-wall clearance = W/2 + {extra:.1f} mm"
    )
    texts.append(
        ax.text(
            W - 2,
            D - 3,
            rule,
            ha="right",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#991B1B",
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#EF4444", lw=1.0),
        )
    )

    # Draw 4 holes + dimensions
    for idx, h in enumerate(holes):
        cx, cy = h["x"], h["y"]
        r = h["diameter"] / 2.0
        ax.add_patch(Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.8, zorder=4))
        ax.plot([cx - r - 2, cx + r + 2], [cy, cy], color="#DC2626", lw=0.7, linestyle="-.")
        ax.plot([cx, cx], [cy - r - 2, cy + r + 2], color="#DC2626", lw=0.7, linestyle="-.")
        texts.append(
            ax.text(
                cx,
                cy + r + 4.5,
                h["id"],
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#1D4ED8",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#EFF6FF", edgecolor="#3B82F6", lw=0.7),
            )
        )

        # Stagger dimension line X positions cleanly to avoid overlap
        x_dim = cx + 6.5
        if dim_mode == "direct_from_inner_wall":
            y_start = t_wall
            val = h["center_to_inner_wall"]
        else:
            y_start = 0.0
            val = h["center_to_outer_edge"]
        _draw_dim_vertical(ax, cx, y_start, cy, x_dim, f"{val:.1f}", texts, side="right", fontsize=8.0)

    return texts


def render_task_image(task: TaskPackage, output_path: str | Path, dpi: int = 160) -> RenderMetadata:
    """Render TaskPackage to PNG and extract exact pixel bounding boxes of all text labels."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10.5, 6.2), dpi=dpi)
    try:
        texts = _draw_sheet_frame(fig, task)
        if task.family == TaskFamily.TOLERANCE_FIT:
            texts.extend(_render_tolerance_fit(fig, task))
        elif task.family == TaskFamily.ORTHO_PROJECTION:
            texts.extend(_render_ortho_projection(fig, task))
        elif task.family == TaskFamily.CROSS_VIEW_HOLES:
            texts.extend(_render_cross_view_holes(fig, task))
        elif task.family == TaskFamily.WALL_CLEARANCE:
            texts.extend(_render_wall_clearance(fig, task))
        else:
            raise ValueError(f"Unsupported task family: {task.family}")

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        width_px, height_px = fig.canvas.get_width_height()

        bboxes: list[tuple[str, BBox]] = []
        for t in texts:
            if hasattr(t, "get_window_extent"):
                bb = t.get_window_extent(renderer=renderer)
                label_str = t.get_text().replace("\n", " ")[:40]
                bboxes.append((label_str, (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1))))

        fig.savefig(output_path, dpi=dpi)
        return RenderMetadata(
            image_width_px=int(width_px),
            image_height_px=int(height_px),
            label_bboxes=bboxes,
        )
    finally:
        plt.close(fig)
