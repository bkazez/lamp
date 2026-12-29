"""CLI entry point: `python3 -m lamp build` generates verified patterns & viewer assets for all bases."""

from __future__ import annotations

import argparse
from pathlib import Path

from lamp.export import build_web_bundle, write_fold, write_printshop_pdf, write_svg
from lamp.klint import ROOT_DIR, design_klint_shade, load_config


def cmd_build(config_path: Path) -> None:
    bases, klint_spec, phys_spec = load_config(config_path)
    docs_downloads = ROOT_DIR / "docs" / "downloads"
    shades = {}

    for name, base in bases.items():
        sh = design_klint_shade(base, klint_spec, phys_spec)
        shades[name] = sh

        write_fold(sh.fold_flat, docs_downloads / f"klint_{name}_flat.fold")
        write_fold(sh.fold_folded, docs_downloads / f"klint_{name}_folded.fold")
        write_svg(sh, docs_downloads / f"klint_{name}_pattern.svg", origami_simulator_mode=False)
        write_svg(sh, docs_downloads / f"klint_{name}_origamisim.svg", origami_simulator_mode=True)
        (p1_w, p1_h), (p2_w, p2_h) = write_printshop_pdf(sh, docs_downloads / f"klint_{name}_printshop.pdf")

        rep = sh.physics_report
        r_lip_lim = base.inner_diameter / 2.0
        print(f"=== {base.label} ===")
        print(
            f"  Folded bulb: {sh.shade_max_diameter:.2f}\" max diam x {sh.visible_height:.2f}\" above lip "
            f"({sh.shade_height:.2f}\" total, top ring {sh.top_opening_diameter:.2f}\")"
        )
        print(
            f"  Flat sheet:  {sh.strip_width:.2f}\" wide x {sh.strip_height:.2f}\" tall "
            f"({sh.spec.n_pleats} pleats, w={sh.half_pleat_width:.3f}\")"
        )
        print(
            f"  Lip fit:     exact max r in [0,{base.lip_depth:.2f}\"] = {sh.exact_lip_max_radius:.3f}\", "
            f"eq = {rep['eq_lip_max_radius_in']:.3f}\" (base inner r = {r_lip_lim:.3f}\")"
        )
        print(
            f"  Silhouette:  RMSE vs klint_side.png = {sh.silhouette_rmse:.4f} (eq {rep['eq_silhouette_rmse']:.4f}), "
            f"H_vis/D = {sh.visible_height / sh.shade_max_diameter:.3f}"
        )
        print(f"  Isometry:    max 2D->3D edge error = {sh.max_edge_error:.2e}")
        print(
            f"  Physics eq:  max strain = {rep['max_axial_strain']*100:.2f}%, mean = {rep['mean_axial_strain']*100:.2f}%, "
            f"bulb = {rep['eq_bulb_ratio']:.2f}x, lip spring = {rep['outward_lip_spring_in']:+.2f}\""
        )
        print(
            f"  Print PDF:   Full-bleed 1:1 — Page 1 {p1_w:.2f}\" x {p1_h:.2f}\", "
            f"Page 2 ring {p2_w:.2f}\" x {p2_h:.2f}\""
        )

    build_web_bundle(shades, ROOT_DIR / "docs" / "data" / "shades.json")
    print(f"\nWrote viewer data & downloadable patterns for {len(shades)} bases into docs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Le Klint 375 lampshade geometry, physics & pattern generator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="Generate verified .fold, .svg, full-bleed .pdf, and 3D viewer bundle")
    p_build.add_argument("--config", type=Path, default=ROOT_DIR / "config.toml")
    args = parser.parse_args()

    if args.cmd == "build":
        cmd_build(args.config)


if __name__ == "__main__":
    main()
