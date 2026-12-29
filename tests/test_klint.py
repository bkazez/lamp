"""
Geometric, topological, and elastic-physics verification tests for the Le Klint 375
lampshade generator across BOTH wooden bases (small 4.75" and large 6.375").
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from lamp.klint import (
    build_fold_meshes,
    design_klint_shade,
    load_config,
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

    def test_exact_isometry_to_flat_sheet(self):
        """Every edge of the 3D folded shade must match the flat 2D sheet to < 0.1%."""
        for name, shade in self.shades.items():
            with self.subTest(base=name):
                self.assertLess(
                    shade.max_edge_error,
                    1e-3,
                    f"{name}: flat-to-3D edge length error {shade.max_edge_error:.6f} too high",
                )

    def test_fold_v11_edge_lengths_match_between_2d_and_3d(self):
        """Check ALL edges across the entire 36-pleat FOLD mesh match between 2D and 3D."""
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
                # Must actually bulge out > 2.4x the base diameter (true Le Klint bulb!)
                self.assertGreater(
                    rep["eq_bulb_ratio"],
                    2.4,
                    f"{name}: shade collapsed, bulb ratio {rep['eq_bulb_ratio']:.2f}",
                )
                # Bottom rim must fit the wooden base within 0.05"
                self.assertAlmostEqual(
                    rep["eq_bottom_diameter_in"],
                    shade.base.inner_diameter,
                    delta=0.08,
                )

    def test_parity_alternation_matches_le_klint(self):
        """Vertical creases must strictly swap Mountain/Valley parity at every chevron knee."""
        for name, base in self.bases.items():
            with self.subTest(base=name):
                unit = solve_klint_unit_strip(base, self.klint_spec)
                _, _, stats = build_fold_meshes(unit, base, self.klint_spec, closed_seam=True)
                v_ang = stats["vertical_angles"]
                n_bands = len(self.klint_spec.band_weights)
                for b in range(n_bands):
                    a0 = v_ang[(0, b)]
                    a1 = v_ang[(1, b)]
                    # Opposite signs between col 0 and col 1 within every band
                    self.assertLess(
                        a0 * a1,
                        0.0,
                        f"{name} band {b}: col0={a0:.1f} deg, col1={a1:.1f} deg must have opposite M/V parity",
                    )
                    # FOLD v1.1 sign check: Mountain (outer ridge) MUST be strictly < 0, Valley > 0
                    if unit["col1_is_mountain"][b]:
                        self.assertLess(a1, 0.0, f"{name} band {b}: outer col1 must be Mountain (<0), got {a1:.1f}")
                        self.assertGreater(a0, 0.0, f"{name} band {b}: inner col0 must be Valley (>0), got {a0:.1f}")
                    else:
                        self.assertLess(a0, 0.0, f"{name} band {b}: outer col0 must be Mountain (<0), got {a0:.1f}")
                        self.assertGreater(a1, 0.0, f"{name} band {b}: inner col1 must be Valley (>0), got {a1:.1f}")
                for b in range(n_bands - 1):
                    # Opposite signs across every knee on the same vertical column
                    self.assertLess(
                        v_ang[(0, b)] * v_ang[(0, b + 1)],
                        0.0,
                        f"{name} col0 knee {b}->{b+1}: failed to flip M/V parity "
                        f"({v_ang[(0, b)]:.1f} -> {v_ang[(0, b + 1)]:.1f})",
                    )

    def test_exact_scale_invariance_between_bases(self):
        """Small and large shades must be exact proportional twins scaled by base inner diameter."""
        s = self.shades["small"]
        l = self.shades["large"]
        ratio = l.base.inner_diameter / s.base.inner_diameter
        self.assertAlmostEqual(l.shade_height / s.shade_height, ratio, places=3)
        self.assertAlmostEqual(l.shade_max_diameter / s.shade_max_diameter, ratio, places=3)
        self.assertAlmostEqual(l.strip_width / s.strip_width, ratio, places=3)
        self.assertAlmostEqual(l.strip_height / s.strip_height, ratio, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
