"""
Geometric, topological, silhouette, lip-fit, PDF print-shop, and elastic-physics
verification tests for the Le Klint 375 lampshade generator across BOTH wooden
bases (small 4.75" and large 6.375").
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lamp.export import GLUE_TAB_FACTOR, write_printshop_pdf
from lamp.klint import (
    build_fold_meshes,
    design_klint_shade,
    load_config,
    max_outer_radius_in_z_range,
    solve_klint_unit_strip,
)


class TestKlintLampshade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bases, cls.klint_spec, cls.phys_spec = load_config()
        cls.shades = {
            name: design_klint_shade(base, cls.klint_spec, cls.phys_spec)
            for name, base in cls.bases.items()
        }

    def test_both_bases_present(self):
        self.assertIn("small", self.shades)
        self.assertIn("large", self.shades)

    def test_seven_band_18gon_silhouette_matches_reference(self):
        """Visible silhouette above the wooden lip must closely match reference/klint_side.png."""
        self.assertEqual(self.klint_spec.n_bands, 7)
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                self.assertLess(
                    shade.silhouette_rmse,
                    0.035,
                    f"{name}: exact silhouette RMSE {shade.silhouette_rmse:.4f} too high vs klint_side.png",
                )
                rep = shade.physics_report
                self.assertLess(
                    rep["eq_silhouette_rmse"],
                    0.045,
                    f"{name}: equilibrium silhouette RMSE {rep['eq_silhouette_rmse']:.4f} too high",
                )
                hd = shade.visible_height / shade.shade_max_diameter
                self.assertGreater(hd, 0.90, f"{name}: visible H/D {hd:.3f} too squat")
                self.assertLess(hd, 1.02, f"{name}: visible H/D {hd:.3f} too tall")

    def test_fits_strictly_within_wooden_base_lip(self):
        """At EVERY height z in [0, lip_depth], outer shade radius must stay <= inner_diameter / 2."""
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                r_limit = shade.base.inner_diameter / 2.0
                lip = shade.base.lip_depth

                exact_max_r = max_outer_radius_in_z_range(
                    shade.r0_3d, shade.z0_3d, shade.r1_3d, shade.z1_3d, 0.0, lip
                )
                self.assertLessEqual(
                    exact_max_r,
                    r_limit,
                    f"{name}: exact shade outer r={exact_max_r:.4f}\" exceeds lip inner r={r_limit:.4f}\" inside [0, {lip}\"]",
                )

                rep = shade.physics_report
                eq_max_r = max_outer_radius_in_z_range(
                    np.array(rep["eq_r0"]),
                    np.array(rep["eq_z0"]),
                    np.array(rep["eq_r1"]),
                    np.array(rep["eq_z1"]),
                    0.0,
                    lip,
                )
                self.assertLessEqual(
                    eq_max_r,
                    r_limit,
                    f"{name}: equilibrium shade outer r={eq_max_r:.4f}\" exceeds lip inner r={r_limit:.4f}\" inside [0, {lip}\"]",
                )

                # Inner bottom rim must also clear the E26 lamp socket (~0.78" radius)
                bot_inner_r = min(float(shade.r0_3d[0]), float(shade.r1_3d[0]))
                self.assertGreater(
                    bot_inner_r,
                    0.85,
                    f"{name}: bottom inner radius {bot_inner_r:.3f}\" too tight around E26 socket",
                )

    def test_exact_isometry_to_flat_sheet(self):
        """Every edge of the 3D folded shade must match the flat 2D sheet to < 0.01%."""
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                self.assertLess(
                    shade.max_edge_error,
                    1e-4,
                    f"{name}: flat-to-3D edge length error {shade.max_edge_error:.6f} too high",
                )

    def test_fold_v11_edge_lengths_match_between_2d_and_3d(self):
        """Check ALL edges across the entire 44-pleat FOLD mesh match between 2D and 3D."""
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                v2 = np.array(shade.fold_flat["vertices_coords"], dtype=float)
                v3 = np.array(shade.fold_folded["vertices_coords"], dtype=float)
                edges = shade.fold_flat["edges_vertices"]
                max_rel = 0.0
                for a, b in edges:
                    l2 = float(np.linalg.norm(v2[b] - v2[a]))
                    l3 = float(np.linalg.norm(v3[b] - v3[a]))
                    max_rel = max(max_rel, abs(l3 - l2) / l2)
                self.assertLess(max_rel, 1e-3, f"{name}: FOLD mesh 2D/3D mismatch {max_rel:.6f}")

    def test_elastic_equilibrium_low_strain_and_bulbous(self):
        """Independent Schenk-Guest elastic equilibrium must stay low-strain and truly bulbous."""
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                rep = shade.physics_report
                self.assertLess(
                    rep["max_axial_strain"],
                    self.phys_spec.max_allowed_strain,
                    f"{name}: max axial strain {rep['max_axial_strain']:.4%} exceeds limit",
                )
                self.assertGreater(
                    rep["eq_bulb_ratio"],
                    2.5,
                    f"{name}: shade collapsed, bulb ratio {rep['eq_bulb_ratio']:.2f}",
                )

    def test_parity_alternation_matches_le_klint(self):
        """Vertical creases must strictly swap Mountain/Valley parity at every chevron knee."""
        for name, base in self.bases.items():
            with self.subTest(base=name):
                unit = solve_klint_unit_strip(base, self.klint_spec)
                _, _, stats = build_fold_meshes(unit, base, self.klint_spec, closed_seam=True)
                v_ang = stats["vertical_angles"]
                n_bands = self.klint_spec.n_bands
                for b in range(n_bands):
                    a0 = v_ang[(0, b)]
                    a1 = v_ang[(1, b)]
                    self.assertLess(
                        a0 * a1,
                        0.0,
                        f"{name} band {b}: col0={a0:.1f} deg, col1={a1:.1f} deg must have opposite M/V parity",
                    )
                    if unit["col1_is_mountain"][b]:
                        self.assertLess(a1, 0.0, f"{name} band {b}: outer col1 must be Mountain (<0), got {a1:.1f}")
                        self.assertGreater(a0, 0.0, f"{name} band {b}: inner col0 must be Valley (>0), got {a0:.1f}")
                    else:
                        self.assertLess(a0, 0.0, f"{name} band {b}: outer col0 must be Mountain (<0), got {a0:.1f}")
                        self.assertGreater(a1, 0.0, f"{name} band {b}: inner col1 must be Valley (>0), got {a1:.1f}")
                for b in range(n_bands - 1):
                    self.assertLess(
                        v_ang[(0, b)] * v_ang[(0, b + 1)],
                        0.0,
                        f"{name} col0 knee {b}->{b+1}: failed to flip M/V parity "
                        f"({v_ang[(0, b)]:.1f} -> {v_ang[(0, b + 1)]:.1f})",
                    )

    def test_visible_globe_scale_invariance_between_bases(self):
        """Visible 18-gon globes above the wooden lip scale proportionally with seated lip radius."""
        s = self.shades["small"]
        l = self.shades["large"]
        r_lip_s = s.base.inner_diameter / 2.0 - self.klint_spec.lip_clearance
        r_lip_l = l.base.inner_diameter / 2.0 - self.klint_spec.lip_clearance
        ratio = r_lip_l / r_lip_s
        self.assertAlmostEqual(l.shade_max_diameter / s.shade_max_diameter, ratio, places=2)
        self.assertAlmostEqual(l.visible_height / s.visible_height, ratio, places=2)
        self.assertAlmostEqual(l.strip_width / s.strip_width, ratio, places=2)

    def test_printshop_full_bleed_pdf_exact_dimensions(self):
        """Print-shop PDF must be 2 pages, exact 1:1 full-bleed (72 pt/in), valid PDF 1.4."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, shade in self.shades.items():
                with self.subTest(base=name):
                    pdf_path = Path(tmp) / f"klint_{name}_printshop.pdf"
                    (p1_w, p1_h), (p2_w, p2_h) = write_printshop_pdf(shade, pdf_path)
                    raw = pdf_path.read_bytes()
                    self.assertTrue(raw.startswith(b"%PDF-1.4\n"))
                    self.assertIn(b"%%EOF", raw)

                    boxes = re.findall(
                        rb"/MediaBox \[0 0 ([0-9.]+) ([0-9.]+)\]", raw
                    )
                    self.assertEqual(len(boxes), 2, f"{name}: expected 2 PDF pages, found {len(boxes)}")

                    tab_w = GLUE_TAB_FACTOR * shade.half_pleat_width
                    expected_p1_w = tab_w + shade.strip_width
                    expected_p1_h = shade.strip_height
                    expected_p2 = shade.top_opening_diameter

                    w1_in = float(boxes[0][0]) / 72.0
                    h1_in = float(boxes[0][1]) / 72.0
                    w2_in = float(boxes[1][0]) / 72.0
                    h2_in = float(boxes[1][1]) / 72.0

                    self.assertAlmostEqual(w1_in, expected_p1_w, places=3)
                    self.assertAlmostEqual(h1_in, expected_p1_h, places=3)
                    self.assertAlmostEqual(p1_w, expected_p1_w, places=3)
                    self.assertAlmostEqual(p1_h, expected_p1_h, places=3)
                    self.assertAlmostEqual(w2_in, expected_p2, places=3)
                    self.assertAlmostEqual(h2_in, expected_p2, places=3)
                    self.assertAlmostEqual(p2_w, expected_p2, places=3)
                    self.assertAlmostEqual(p2_h, expected_p2, places=3)

                    # Full-bleed TrimBox and BleedBox must equal MediaBox
                    trim_boxes = re.findall(rb"/TrimBox \[0 0 ([0-9.]+) ([0-9.]+)\]", raw)
                    bleed_boxes = re.findall(rb"/BleedBox \[0 0 ([0-9.]+) ([0-9.]+)\]", raw)
                    self.assertEqual(trim_boxes, boxes)
                    self.assertEqual(bleed_boxes, boxes)

                    # Valid PDF 1.4 (< 200") and fits standard 24"/36" print-shop roll height
                    self.assertLess(w1_in, 200.0)
                    self.assertLess(h1_in, 36.0)
                    # Contains Mountain (red) and Valley (blue) vector crease strokes
                    self.assertIn(b"0.78 0.16 0.16 RG", raw)
                    self.assertIn(b"0.08 0.40 0.75 RG", raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
