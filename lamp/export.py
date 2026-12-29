"""
Exporters for verified Le Klint 375 lampshades:
  - FOLD v1.1 JSON (flat crease pattern & 3D folded form, OrigamiSimulator-native)
  - 1:1 physical-inch SVG (cutter/plotter/laser + OrigamiSimulator SVG compatible)
  - 1:1 full-bleed large-format print-shop PDF (pure Python, zero margins, 2 pages:
      Page 1: full-bleed edge-to-edge crease pattern sheet + left glue tab
      Page 2: full-bleed 1:1 top retainer ring)
  - Compact web JSON bundle for docs/index.html interactive smooth 3D viewer
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from lamp.klint import KlintShade

GLUE_TAB_FACTOR = 0.65


def write_fold(fold_data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fold_data, f, separators=(",", ":"))


def _extract_crease_segments(shade: KlintShade) -> tuple[list[tuple[float, float, float, float, str, float]], float, float]:
    """
    Return all 2D crease segments in physical inches with bottom-left at (0, 0),
    excluding internal triangulation 'F' edges (which are smooth uncreased facets).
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


def _seam_band_is_mountain(shade: KlintShade, y_mid: float) -> bool:
    """Return True if the left seam vertical edge (col 0) is a Mountain crease at height y_mid."""
    u = shade.u_flat
    for b in range(shade.spec.n_bands):
        if u[b] - 1e-4 <= y_mid <= u[b + 1] + 1e-4:
            return not shade.col1_is_mountain[b]
    return True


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

    tab_w = GLUE_TAB_FACTOR * shade.half_pleat_width
    margin = 0.6
    header_h = 0.9
    ring_d = shade.top_opening_diameter
    ring_area_w = ring_d + 1.0
    svg_w = margin + tab_w + strip_w + 0.8 + ring_area_w + margin
    svg_h = margin + max(strip_h, ring_d + 0.8) + header_h + margin

    ox = margin + tab_w
    oy_bot = margin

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

    taper = min(0.35, 0.1 * strip_h)
    p1 = to_svg(0.0, 0.0)
    p2 = to_svg(-tab_w, taper)
    p3 = to_svg(-tab_w, strip_h - taper)
    p4 = to_svg(0.0, strip_h)
    lines.append(
        f'  <polygon class="tab" points="{p1[0]:.4f},{p1[1]:.4f} {p2[0]:.4f},{p2[1]:.4f} '
        f'{p3[0]:.4f},{p3[1]:.4f} {p4[0]:.4f},{p4[1]:.4f}"/>'
    )

    for x1, y1, x2, y2, assign, _ in segs:
        sx1, sy1 = to_svg(x1, y1)
        sx2, sy2 = to_svg(x2, y2)
        if assign == "B":
            if abs(x1) < 1e-4 and abs(x2) < 1e-4:
                cls = "mountain" if _seam_band_is_mountain(shade, 0.5 * (y1 + y2)) else "valley"
            else:
                cls = "cut"
        elif assign == "M":
            cls = "mountain"
        else:
            cls = "valley"
        lines.append(
            f'  <line class="{cls}" x1="{sx1:.4f}" y1="{sy1:.4f}" x2="{sx2:.4f}" y2="{sy2:.4f}"/>'
        )

    rcx = ox + strip_w + 0.8 + ring_d / 2.0 + 0.3
    rcy = svg_h - (oy_bot + strip_h / 2.0)
    r_out = ring_d / 2.0
    r_in = max(0.3, r_out - 0.35)
    lines.append(f'  <circle class="cut" cx="{rcx:.4f}" cy="{rcy:.4f}" r="{r_out:.4f}"/>')
    lines.append(f'  <circle class="cut" stroke-dasharray="0.10 0.06" cx="{rcx:.4f}" cy="{rcy:.4f}" r="{r_in:.4f}"/>')
    lines.append(
        f'  <text class="sub" x="{rcx:.4f}" y="{rcy - 0.05:.4f}" text-anchor="middle">'
        f'Top Ring {ring_d:.2f}" OD</text>'
    )
    lines.append(
        f'  <text class="sub" x="{rcx:.4f}" y="{rcy + 0.16:.4f}" text-anchor="middle">'
        f'(cut 1:1 from cardstock/wire)</text>'
    )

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
        f'Folded: {shade.shade_max_diameter:.2f}" max diam × {shade.visible_height:.2f}" above rim  |  '
        f'Base fit: {shade.base.inner_diameter:.3f}" lip  |  Top ring: {ring_d:.2f}"  |  '
        f'Verified max strain: {rep["max_axial_strain"]*100:.2f}%  |  '
        f'Red dashed = Mountain, Blue dotted = Valley, Black = Cut</text>'
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _pdf_esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_circle_path(cx: float, cy: float, r: float) -> str:
    """Exact 4-segment cubic Bezier circle path in PDF points."""
    k = 0.5522847498307936 * r
    return (
        f"{cx + r:.3f} {cy:.3f} m "
        f"{cx + r:.3f} {cy + k:.3f} {cx + k:.3f} {cy + r:.3f} {cx:.3f} {cy + r:.3f} c "
        f"{cx - k:.3f} {cy + r:.3f} {cx - r:.3f} {cy + k:.3f} {cx - r:.3f} {cy:.3f} c "
        f"{cx - r:.3f} {cy - k:.3f} {cx - k:.3f} {cy - r:.3f} {cx:.3f} {cy - r:.3f} c "
        f"{cx + k:.3f} {cy - r:.3f} {cx + r:.3f} {cy - k:.3f} {cx + r:.3f} {cy:.3f} c h S"
    )


def _assemble_pdf(pages: list[tuple[float, float, bytes]]) -> bytes:
    """Assemble a minimal valid PDF 1.4 from [(width_pt, height_pt, stream_bytes), ...]."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for pw, ph, stream in pages:
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream"
        )
        box = f"[0 0 {pw:.3f} {ph:.3f}]"
        pid = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox {box} /TrimBox {box} /BleedBox {box} "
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
    return bytes(out)


def write_printshop_pdf(shade: KlintShade, path: Path) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Write a true 1:1 full-bleed large-format print-shop PDF (zero white margins,
    72 pt/in exact physical scale, valid standard PDF 1.4):

      - Page 1: Full-bleed edge-to-edge crease pattern sheet with left glue tab.
                MediaBox = [0, 0, (tab_w + strip_w) * 72, strip_h * 72].
                Top, bottom, and right page edges ARE the cut edges; left edge is
                the glue tab cut edge. Only the hidden glue tab carries a small
                identification string so 100% of the visible lampshade stays spotless.
      - Page 2: Full-bleed 1:1 Top Retainer Ring template.
                MediaBox = [0, 0, ring_d * 72, ring_d * 72].
                Centered exact OD and ID cut circles with label inside discarded center.

    Returns ((page1_w_in, page1_h_in), (page2_w_in, page2_h_in)).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    segs, strip_w, strip_h = _extract_crease_segments(shade)

    pt = 72.0
    tab_w = GLUE_TAB_FACTOR * shade.half_pleat_width
    page1_w_in = tab_w + strip_w
    page1_h_in = strip_h
    pw1 = page1_w_in * pt
    ph1 = page1_h_in * pt

    cmds1: list[str] = []
    # Subtle light-gray tint on the hidden glue tab area (x = 0..tab_w)
    taper = min(0.35, 0.1 * strip_h)
    cmds1.append("0.96 0.96 0.96 rg")
    cmds1.append(
        f"{tab_w * pt:.3f} 0.000 m "
        f"0.000 {taper * pt:.3f} l "
        f"0.000 {(strip_h - taper) * pt:.3f} l "
        f"{tab_w * pt:.3f} {ph1:.3f} l h f"
    )
    # Tapered corner cut lines on the glue tab (top & bottom left corners)
    cmds1.append("0.20 0.20 0.20 RG 0.50 w [] 0 d")
    cmds1.append(f"{tab_w * pt:.3f} 0.000 m 0.000 {taper * pt:.3f} l S")
    cmds1.append(f"0.000 {(strip_h - taper) * pt:.3f} m {tab_w * pt:.3f} {ph1:.3f} l S")

    # Crease lines edge-to-edge (shifted right by tab_w)
    cmds1.append("1 J")  # round caps for crisp dashes/dots
    for x1, y1, x2, y2, assign, _ in segs:
        px1 = (tab_w + x1) * pt
        py1 = y1 * pt
        px2 = (tab_w + x2) * pt
        py2 = y2 * pt

        if assign == "B":
            # Left seam (x == 0) is a fold crease for the glue tab; top, bottom, and right
            # outer edges coincide with the full-bleed page boundary (no extra border needed).
            if abs(x1) < 1e-4 and abs(x2) < 1e-4:
                is_m = _seam_band_is_mountain(shade, 0.5 * (y1 + y2))
                if is_m:
                    cmds1.append("0.78 0.16 0.16 RG 0.55 w [5 3] 0 d")
                else:
                    cmds1.append("0.08 0.40 0.75 RG 0.55 w [1.8 2.4] 0 d")
                cmds1.append(f"{px1:.3f} {py1:.3f} m {px2:.3f} {py2:.3f} l S")
            continue
        elif assign == "M":
            cmds1.append("0.78 0.16 0.16 RG 0.55 w [5 3] 0 d")
        else:
            cmds1.append("0.08 0.40 0.75 RG 0.55 w [1.8 2.4] 0 d")
        cmds1.append(f"{px1:.3f} {py1:.3f} m {px2:.3f} {py2:.3f} l S")

    # Small rotated identification string ONLY inside the hidden glue tab
    tab_label = (
        f"GLUE TAB (HIDDEN) | Le Klint 375 {shade.base.name} ({shade.base.inner_diameter:.3f}in base) | "
        f"1:1 Full Bleed {page1_w_in:.2f} x {page1_h_in:.2f} in | Red dash = Mountain, Blue dot = Valley"
    )
    tx = (tab_w * 0.62) * pt
    ty = (strip_h * 0.22) * pt
    cmds1.append(f"BT /F1 5.5 Tf 0.45 0.45 0.45 rg 0 1 -1 0 {tx:.3f} {ty:.3f} Tm ({_pdf_esc(tab_label)}) Tj ET")
    stream1 = ("\n".join(cmds1) + "\n").encode("latin-1")

    # Page 2: Exact 1:1 full-bleed Top Retainer Ring
    ring_d = shade.top_opening_diameter
    pw2 = ring_d * pt
    ph2 = ring_d * pt
    cx = pw2 * 0.5
    cy = ph2 * 0.5
    r_out_pt = (ring_d * 0.5) * pt
    r_in_pt = max(0.3, ring_d * 0.5 - 0.35) * pt

    ring_title = f"Top Retainer Ring {ring_d:.2f} in OD"
    ring_sub = f"Le Klint 375 ({shade.base.name}) - 1:1 Full Bleed"
    title_x = cx - len(ring_title) * 9.0 * 0.255
    sub_x = cx - len(ring_sub) * 7.5 * 0.255
    cmds2: list[str] = [
        "0 0 0 RG 0.75 w [] 0 d",
        _pdf_circle_path(cx, cy, r_out_pt - 0.375),
        "0.25 0.25 0.25 RG 0.55 w [4 3] 0 d",
        _pdf_circle_path(cx, cy, r_in_pt),
        f"BT /F1 9 Tf 0.25 0.25 0.25 rg {title_x:.3f} {cy + 6:.3f} Td ({_pdf_esc(ring_title)}) Tj ET",
        f"BT /F1 7.5 Tf 0.45 0.45 0.45 rg {sub_x:.3f} {cy - 7:.3f} Td ({_pdf_esc(ring_sub)}) Tj ET",
    ]
    stream2 = ("\n".join(cmds2) + "\n").encode("latin-1")

    pdf_bytes = _assemble_pdf([(pw1, ph1, stream1), (pw2, ph2, stream2)])
    path.write_bytes(pdf_bytes)
    return (page1_w_in, page1_h_in), (ring_d, ring_d)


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
        tab_w = GLUE_TAB_FACTOR * sh.half_pleat_width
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
                "visible_height": round(sh.visible_height, 3),
                "top_opening_diameter": round(sh.top_opening_diameter, 3),
                "top_crown_diameter": round(sh.top_crown_diameter, 3),
                "half_pleat_width": round(sh.half_pleat_width, 4),
                "strip_width": round(sh.strip_width, 3),
                "strip_height": round(sh.strip_height, 3),
                "print_width": round(sh.strip_width + tab_w, 3),
                "n_pleats": sh.spec.n_pleats,
                "n_bands": sh.spec.n_bands,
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
                "exact_lip_max_radius_in": round(sh.exact_lip_max_radius, 3),
                "silhouette_rmse": round(sh.silhouette_rmse, 4),
                "max_axial_strain_pct": round(rep["max_axial_strain"] * 100.0, 3),
                "mean_axial_strain_pct": round(rep["mean_axial_strain"] * 100.0, 3),
                "eq_max_diameter_in": round(rep["eq_max_diameter_in"], 2),
                "eq_height_in": round(rep["eq_height_in"], 2),
                "eq_visible_height_in": round(rep["eq_visible_height_in"], 2),
                "eq_lip_diameter_in": round(rep["eq_lip_diameter_in"], 2),
                "eq_lip_max_radius_in": round(rep["eq_lip_max_radius_in"], 3),
                "free_lip_diameter_in": round(rep["free_lip_diameter_in"], 2),
                "outward_lip_spring_in": round(rep["outward_lip_spring_in"], 2),
                "eq_bulb_ratio": round(rep["eq_bulb_ratio"], 2),
                "eq_silhouette_rmse": round(rep["eq_silhouette_rmse"], 4),
            },
            "files": {
                "fold_flat": f"downloads/klint_{name}_flat.fold",
                "fold_folded": f"downloads/klint_{name}_folded.fold",
                "svg_print": f"downloads/klint_{name}_pattern.svg",
                "svg_origami_sim": f"downloads/klint_{name}_origamisim.svg",
                "pdf_printshop": f"downloads/klint_{name}_printshop.pdf",
            },
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
