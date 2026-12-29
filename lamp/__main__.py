"""CLI entry point: `python3 -m lamp build` generates verified patterns & viewer assets for all bases."""

from __future__ import annotations

import argparse
from pathlib import Path

from lamp.export import build_web_bundle, write_fold, write_svg, write_tiled_pdf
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
        n_cols, n_rows = write_tiled_pdf(sh, docs_downloads / f"klint_{name}_tiled_letter.pdf")

        rep = sh.physics_report
        print(f"=== {base.label} ===")
        print(f"  Folded bulb: {sh.shade_max_diameter:.2f}\" max diam x {sh.shade_height:.2f}\" tall (top ring {sh.top_opening_diameter:.2f}\")")
        print(f"  Flat sheet:  {sh.strip_width:.2f}\" wide x {sh.strip_height:.2f}\" tall ({sh.spec.n_pleats} pleats, w={sh.half_pleat_width:.3f}\")")
        print(f"  Isometry:    max 2D->3D edge error = {sh.max_edge_error:.2e}")
        print(f"  Physics eq:  max strain = {rep['max_axial_strain']*100:.2f}%, mean = {rep['mean_axial_strain']*100:.2f}%, bulb = {rep['eq_bulb_ratio']:.2f}x, lip spring = {rep['outward_lip_spring_in']:+.2f}\"")
        print(f"  Tiled PDF:   {n_cols * n_rows} Letter pages ({n_cols} cols x {n_rows} rows)")

    build_web_bundle(shades, ROOT_DIR / "docs" / "data" / "shades.json")
    print(f"\nWrote viewer data & downloadable patterns for {len(shades)} bases into docs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Le Klint 375 lampshade geometry, physics & pattern generator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="Generate verified .fold, .svg, tiled .pdf, and 3D viewer bundle for all bases")
    p_build.add_argument("--config", type=Path, default=ROOT_DIR / "config.toml")
    args = parser.parse_args()

    if args.cmd == "build":
        cmd_build(args.config)


if __name__ == "__main__":
    main()
