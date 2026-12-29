"""
Exporters for verified Le Klint 375 lampshades:
  - FOLD v1.1 JSON (flat crease pattern & 3D folded form, OrigamiSimulator-native)
  - 1:1 physical-inch SVG (cutter/plotter/laser + OrigamiSimulator SVG compatible)
  - 1:1 Letter-tiled printable PDF (pure Python, zero external dependencies)
  - Compact web JSON bundle for docs/index.html interactive smooth 3D viewer
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from lamp.klint import KlintShade


def write_fold(fold_data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fold_data, f, separators=(",", ":"))


def _extract_crease_segments(shade: KlintShade) -> tuple[list[tuple[float, float, float, float, str, float]], float, float]:
    """
    Return all 2D crease segments in physical inches with bottom-left at (0, 0),
    excluding internal triangulation 'F' edges (which are smooth uncreased facets!).
    Each entry: (x1, y1, x2, y2, assignment 'B'|'M'|'V', abs_angle_deg).
    """
    fold = shade.fold_flat
    coords = fold["vertices_coords"]
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    segs: list[tuple[float, float, float, float, str, float]] = []
    for (a, b), assign, ang in zip(
        fold["edges_vertices"], fold["edges_assignment"], fold["edges_foldAngle"]
    ):
        if assign == "F":
            continue
        x1 = coords[a][0] - min_x
        y1 = coords[a][1] - min_y
        x2 = coords[b][0] - min_x
        y2 = coords[b][1] - min_y
        segs.append((x1, y1, x2, y2, assign, abs(float(ang))))

    return segs, (max_x - min_x), (max_y - min_y)


def write_svg(shade: KlintShade, path: Path, origami_simulator_mode: bool = False) -> None:
    """
    Write an exact 1:1 physical-inch SVG crease pattern.

    When origami_simulator_mode=True, outputs the pure sheet with OrigamiSimulator
    color/opacity conventions (#000000 border, #FF0000 mountain, #0000FF valley,
    stroke-opacity = |angle|/180) and no text/glue tab.
    When origami_simulator_mode=False (default, for printing/plotting/scoring),
    adds a seam glue tab, crisp dashed M / dotted V styles, a 1:1 top retainer
    ring template, and a compact spec header.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    segs, strip_w, strip_h = _extract_crease_segments(shade)

    if origami_simulator_mode:
        margin = 0.25
        svg_w = strip_w + 2 * margin
        svg_h = strip_h + 2 * margin
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w:.4f}in" height="{svg_h:.4f}in" '
            f'viewBox="0 0 {svg_w:.4f} {svg_h:.4f}">',
        ]
        for x1, y1, x2, y2, assign, ang in segs:
            sx1, sy1 = x1 + margin, svg_h - (y1 + margin)
            sx2, sy2 = x2 + margin, svg_h - (y2 + margin)
            if assign == "B":
                stroke, op = "#000000", 1.0
            elif assign == "M":
                stroke, op = "#FF0000", max(0.05, min(1.0, ang / 180.0))
            else:
                stroke, op = "#0000FF", max(0.05, min(1.0, ang / 180.0))
            lines.append(
                f'  <line x1="{sx1:.4f}" y1="{sy1:.4f}" x2="{sx2:.4f}" y2="{sy2:.4f}" '
                f'stroke="{stroke}" stroke-width="0.015" stroke-opacity="{op:.4f}" fill="none"/>'
            )
        lines.append("</svg>")
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    tab_w = 0.65 * shade.half_pleat_width
    margin = 0.6
    header_h = 0.9
    ring_d = shade.top_opening_diameter
    # Place 1:1 top retainer ring template to the right of the strip
    ring_area_w = ring_d + 1.0
    svg_w = margin + tab_w + strip_w + 0.8 + ring_area_w + margin
    svg_h = margin + max(strip_h, ring_d + 0.8) + header_h + margin

    ox = margin + tab_w
    oy_bot = margin  # y-up coordinate of bottom cut line

    def to_svg(x_in: float, y_in: float) -> tuple[float, float]:
        return (ox + x_in, svg_h - (oy_bot + y_in))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w:.4f}in" height="{svg_h:.4f}in" '
        f'viewBox="0 0 {svg_w:.4f} {svg_h:.4f}">',
        "  <style>",
        "    .cut { stroke: #111111; stroke-width: 0.018; fill: none; }",
        "    .mountain { stroke: #C62828; stroke-width: 0.012; stroke-dasharray: 0.14 0.07; fill: none; }",
        "    .valley { stroke: #1565C0; stroke-width: 0.012; stroke-dasharray: 0.04 0.05; fill: none; }",
        "    .tab { stroke: #444444; stroke-width: 0.014; fill: #F5F5F5; }",
        "    .label { font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 0.18px; fill: #222222; }",
        "    .sub { font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 0.13px; fill: #555555; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{svg_w:.4f}" height="{svg_h:.4f}" fill="#FFFFFF"/>',
    ]

    # Seam glue tab along the left edge (x = -tab_w..0, tapered slightly at top & bottom)
    taper = min(0.35, 0.1 * strip_h)
    p1 = to_svg(0.0, 0.0)
    p2 = to_svg(-tab_w, taper)
    p3 = to_svg(-tab_w, strip_h - taper)
    p4 = to_svg(0.0, strip_h)
    lines.append(
        f'  <polygon class="tab" points="{p1[0]:.4f},{p1[1]:.4f} {p2[0]:.4f},{p2[1]:.4f} '
        f'{p3[0]:.4f},{p3[1]:.4f} {p4[0]:.4f},{p4[1]:.4f}"/>'
    )

    # All pattern edges (skip left border x=0 as cut since glue tab attaches there; mark it as valley/mountain crease)
    for x1, y1, x2, y2, assign, _ in segs:
        sx1, sy1 = to_svg(x1, y1)
        sx2, sy2 = to_svg(x2, y2)
        if assign == "B":
            # Left seam edge (x1 == 0 and x2 == 0) is a fold crease for the glue tab
            cls = "mountain" if (abs(x1) < 1e-4 and abs(x2) < 1e-4) else "cut"
        elif assign == "M":
            cls = "mountain"
        else:
            cls = "valley"
        lines.append(
            f'  <line class="{cls}" x1="{sx1:.4f}" y1="{sy1:.4f}" x2="{sx2:.4f}" y2="{sy2:.4f}"/>'
        )

    # 1:1 top retainer ring template (keeps the top opening locked to exact diameter)
    rcx = ox + strip_w + 0.8 + ring_d / 2.0 + 0.3
    rcy = svg_h - (oy_bot + strip_h / 2.0)
    r_out = ring_d / 2.0
    r_in = max(0.3, r_out - 0.35)
    lines.append(f'  <circle class="cut" cx="{rcx:.4f}" cy="{rcy:.4f}" r="{r_out:.4f}"/>')
    lines.append(f'  <circle class="valley" cx="{rcx:.4f}" cy="{rcy:.4f}" r="{r_in:.4f}"/>')
    lines.append(
        f'  <text class="sub" x="{rcx:.4f}" y="{rcy - 0.05:.4f}" text-anchor="middle">'
        f'Top Ring {ring_d:.2f}" OD</text>'
    )
    lines.append(
        f'  <text class="sub" x="{rcx:.4f}" y="{rcy + 0.16:.4f}" text-anchor="middle">'
        f'(cut 1:1 from cardstock/wire)</text>'
    )

    # Spec header
    rep = shade.physics_report
    hy = margin + 0.25
    lines.append(
        f'  <text class="label" x="{margin:.4f}" y="{hy:.4f}">'
        f'Le Klint 375 — {shade.base.label}  |  '
        f'Sheet {strip_w:.2f}" × {strip_h:.2f}" (+ {tab_w:.2f}" glue tab)  |  '
        f'{shade.spec.n_pleats} pleats ({shade.half_pleat_width:.3f}" half-pleat)</text>'
    )
    lines.append(
        f'  <text class="sub" x="{margin:.4f}" y="{hy + 0.28:.4f}">'
        f'Folded: {shade.shade_max_diameter:.2f}" max diam × {shade.shade_height:.2f}" tall  |  '
        f'Base fit: {shade.base.inner_diameter:.3f}" lip  |  Top ring: {ring_d:.2f}"  |  '
        f'Verified max strain: {rep["max_axial_strain"]*100:.2f}%  |  '
        f'Red dashed = Mountain, Blue dotted = Valley, Black = Cut</text>'
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_tiled_pdf(
    shade: KlintShade,
    path: Path,
    page_w_in: float = 8.5,
    page_h_in: float = 11.0,
    margin_in: float = 0.5,
    overlap_in: float = 0.4,
) -> tuple[int, int]:
    """
    Write a zero-dependency exact 1:1 tiled PDF (default US Letter 8.5x11")
    with alignment crosshairs and page labels so the pattern prints at 100% scale
    on any home printer. Returns (n_cols, n_rows).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    segs, strip_w, strip_h = _extract_crease_segments(shade)

    pt = 72.0
    pw, ph = page_w_in * pt, page_h_in * pt
    m = margin_in * pt
    view_w = pw - 2 * m
    view_h = ph - 2 * m
    step_x = (page_w_in - 2 * margin_in - overlap_in)
    step_y = (page_h_in - 2 * margin_in - overlap_in)
    n_cols = max(1, math.ceil(strip_w / step_x))
    n_rows = max(1, math.ceil(strip_h / step_y))

    def pdf_esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    page_streams: list[bytes] = []
    for row in range(n_rows):
        for col in range(n_cols):
            x_off = col * step_x
            y_off = row * step_y
            cmds: list[str] = []

            # Clip to printable viewport
            cmds.append("q")
            cmds.append(f"{m:.2f} {m:.2f} {view_w:.2f} {view_h:.2f} re W n")

            for x1, y1, x2, y2, assign, _ in segs:
                lx1 = (x1 - x_off) * pt + m
                ly1 = (y1 - y_off) * pt + m
                lx2 = (x2 - x_off) * pt + m
                ly2 = (y2 - y_off) * pt + m
                if (
                    max(lx1, lx2) < m - 5
                    or min(lx1, lx2) > m + view_w + 5
                    or max(ly1, ly2) < m - 5
                    or min(ly1, ly2) > m + view_h + 5
                ):
                    continue
                if assign == "B":
                    cmds.append("0 0 0 RG 1.0 w [] 0 d")
                elif assign == "M":
                    cmds.append("0.78 0.16 0.16 RG 0.6 w [6 3] 0 d")
                else:
                    cmds.append("0.08 0.40 0.75 RG 0.6 w [2 2] 0 d")
                cmds.append(f"{lx1:.2f} {ly1:.2f} m {lx2:.2f} {ly2:.2f} l S")
            cmds.append("Q")

            # Registration crosshairs on tile edges
            cmds.append("0.2 0.2 0.2 RG 0.5 w [] 0 d")
            r = 8.0
            cx, cy = pw / 2.0, ph / 2.0
            if col > 0:
                cmds.append(f"{m-r:.2f} {cy:.2f} m {m+r:.2f} {cy:.2f} l {m:.2f} {cy-r:.2f} m {m:.2f} {cy+r:.2f} l S")
            if col < n_cols - 1:
                rx = m + view_w
                cmds.append(f"{rx-r:.2f} {cy:.2f} m {rx+r:.2f} {cy:.2f} l {rx:.2f} {cy-r:.2f} m {rx:.2f} {cy+r:.2f} l S")
            if row > 0:
                cmds.append(f"{cx-r:.2f} {m:.2f} m {cx+r:.2f} {m:.2f} l {cx:.2f} {m-r:.2f} m {cx:.2f} {m+r:.2f} l S")
            if row < n_rows - 1:
                ty = m + view_h
                cmds.append(f"{cx-r:.2f} {ty:.2f} m {cx+r:.2f} {ty:.2f} l {cx:.2f} {ty-r:.2f} m {cx:.2f} {ty+r:.2f} l S")

            # Header label
            pnum = row * n_cols + col + 1
            total = n_cols * n_rows
            label = (
                f"Le Klint 375 ({shade.base.name} {shade.base.inner_diameter:.3f}in) | "
                f"Tile {pnum}/{total} (C{col+1}/R{row+1}) | Print 100% | "
                f"Red dash=Mountain  Blue dot=Valley  Black=Cut"
            )
            cmds.append(f"BT /F1 8 Tf 0.3 0.3 0.3 rg {m:.2f} {ph - m + 10:.2f} Td ({pdf_esc(label)}) Tj ET")
            page_streams.append(("\n".join(cmds) + "\n").encode("latin-1"))

    # Assemble minimal valid PDF 1.4
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for stream in page_streams:
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream"
        )
        pid = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 {pw:.2f} {ph:.2f}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))
    return n_cols, n_rows


def build_web_bundle(shades: dict[str, KlintShade], path: Path) -> None:
    """
    Export compact JSON bundle consumed by docs/index.html for smooth 3D
    inspection, real-time fold-to-bulb physics visualization, strain heatmap,
    and 2D pattern preview across BOTH wooden bases.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"bases": {}}
    for name, sh in shades.items():
        rep = sh.physics_report
        payload["bases"][name] = {
            "name": sh.base.name,
            "label": sh.base.label,
            "base": {
                "inner_diameter": sh.base.inner_diameter,
                "wood_height": sh.base.wood_height,
                "lip_depth": sh.base.lip_depth,
            },
            "dimensions": {
                "shade_max_diameter": round(sh.shade_max_diameter, 3),
                "shade_height": round(sh.shade_height, 3),
                "top_opening_diameter": round(sh.top_opening_diameter, 3),
                "half_pleat_width": round(sh.half_pleat_width, 4),
                "strip_width": round(sh.strip_width, 3),
                "strip_height": round(sh.strip_height, 3),
                "n_pleats": sh.spec.n_pleats,
                "n_bands": len(sh.spec.band_weights),
                "opening_fraction": sh.spec.opening_fraction,
            },
            "unit": {
                "u_flat": [round(float(x), 5) for x in sh.u_flat],
                "v_flat": [round(float(x), 5) for x in sh.v_flat],
                "r0_3d": [round(float(x), 5) for x in sh.r0_3d],
                "z0_3d": [round(float(x), 5) for x in sh.z0_3d],
                "r1_3d": [round(float(x), 5) for x in sh.r1_3d],
                "z1_3d": [round(float(x), 5) for x in sh.z1_3d],
                "eq_r0": [round(float(x), 5) for x in rep["eq_r0"]],
                "eq_z0": [round(float(x), 5) for x in rep["eq_z0"]],
                "eq_r1": [round(float(x), 5) for x in rep["eq_r1"]],
                "eq_z1": [round(float(x), 5) for x in rep["eq_z1"]],
                "col1_is_mountain": list(sh.col1_is_mountain),
                "diag_type": list(sh.diag_type),
            },
            "verification": {
                "max_edge_error": sh.max_edge_error,
                "max_facet_flex_deg": round(sh.max_facet_flex_deg, 2),
                "mean_facet_flex_deg": round(sh.mean_facet_flex_deg, 2),
                "max_axial_strain_pct": round(rep["max_axial_strain"] * 100.0, 3),
                "mean_axial_strain_pct": round(rep["mean_axial_strain"] * 100.0, 3),
                "eq_max_diameter_in": round(rep["eq_max_diameter_in"], 2),
                "eq_height_in": round(rep["eq_height_in"], 2),
                "eq_bottom_diameter_in": round(rep["eq_bottom_diameter_in"], 2),
                "free_bottom_diameter_in": round(rep["free_bottom_diameter_in"], 2),
                "outward_lip_spring_in": round(rep["outward_lip_spring_in"], 2),
                "eq_bulb_ratio": round(rep["eq_bulb_ratio"], 2),
            },
            "files": {
                "fold_flat": f"downloads/klint_{name}_flat.fold",
                "fold_folded": f"downloads/klint_{name}_folded.fold",
                "svg_print": f"downloads/klint_{name}_pattern.svg",
                "svg_origami_sim": f"downloads/klint_{name}_origamisim.svg",
                "pdf_tiled": f"downloads/klint_{name}_tiled_letter.pdf",
            },
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
