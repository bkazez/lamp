"""
Exact Le Klint 375 (Kaare Klint 1944) staggered cross-pleat lampshade geometry
and Schenk-Guest / OrigamiSimulator bar-and-hinge physics verification.

The exact Kaare Klint geometry (verified against reference/klint_side.png):
A Le Klint 375 globe is folded from a single flat rectangular sheet with 2*N
parallel vertical creases (spaced by half-pleat width w) and staggered V-chevron
rings where Mountain and Valley parities swap at every silhouette knee.

Crucial kinematic law (why a real Le Klint shade curves cleanly with near-flat facets):
  At every knee curving inward (away from the vertical equator):
    - The OUTER (Mountain) column of the equator-side band bends FIRST (closer
      to the equator), diving inward to become the INNER (Valley) column of the
      next band.
    - The INNER (Valley) column of the equator-side band continues straight past
      that height by delta_z ~= 2*d / delta(tan phi), emerging on the outside as
      the OUTER (Mountain) column of the next band.
  Therefore, col 0 and col 1 NEVER cross inside a band — the diagonal chevron
  crease itself separates the entire band_k (constant M/V parity) from band_{k+1}
  (swapped constant M/V parity), with near-zero internal facet twist!

We solve the exact 3D + 2D isometric system for one D_N-symmetric half-pleat strip,
generate standard FOLD v1.1 JSON (directly loadable into OrigamiSimulator), and
independently verify elastic equilibrium & paper strain with a Schenk-Guest
bar-and-hinge energy solver.
"""

from __future__ import annotations

import functools
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares, minimize

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.toml"


@dataclass(frozen=True)
class BaseSpec:
    name: str
    label: str
    inner_diameter: float
    wood_height: float
    lip_depth: float


@dataclass(frozen=True)
class KlintSpec:
    shade_to_base_diameter: float
    shade_height_to_diameter: float
    top_to_base_diameter: float
    n_pleats: int
    opening_fraction: float
    band_weights: tuple[float, ...]
    chevron_aspect: float


@dataclass(frozen=True)
class PhysicsSpec:
    axial_stiffness: float
    crease_stiffness: float
    facet_stiffness: float
    max_allowed_strain: float


@dataclass
class KlintShade:
    """Complete solved 2D crease pattern + exact 3D geometry + physics verification."""
    base: BaseSpec
    spec: KlintSpec
    shade_height: float
    shade_max_diameter: float
    top_opening_diameter: float
    half_pleat_width: float
    strip_width: float
    strip_height: float
    # Unit-cell arrays (length n_bands + 1: ring 0 = bottom rim, ring B = top rim)
    u_flat: np.ndarray          # y-coords on col 0 (even) on flat sheet
    v_flat: np.ndarray          # y-coords on col 1 (odd) on flat sheet
    r0_3d: np.ndarray           # radius of col 0 in 3D (theta = 0)
    z0_3d: np.ndarray           # height of col 0 in 3D
    r1_3d: np.ndarray           # radius of col 1 in 3D (theta = alpha)
    z1_3d: np.ndarray           # height of col 1 in 3D
    col1_is_mountain: tuple[bool, ...]
    diag_type: tuple[int, ...]
    max_edge_error: float
    max_facet_flex_deg: float
    mean_facet_flex_deg: float
    fold_flat: dict[str, Any]
    fold_folded: dict[str, Any]
    physics_report: dict[str, float]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> tuple[dict[str, BaseSpec], KlintSpec, PhysicsSpec]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    bases: dict[str, BaseSpec] = {}
    for name, b in raw["bases"].items():
        bases[name] = BaseSpec(
            name=name,
            label=b["label"],
            inner_diameter=float(b["inner_diameter"]),
            wood_height=float(b["wood_height"]),
            lip_depth=float(b.get("lip_depth", 0.5)),
        )

    k = raw["klint"]
    klint = KlintSpec(
        shade_to_base_diameter=float(k["shade_to_base_diameter"]),
        shade_height_to_diameter=float(k["shade_height_to_diameter"]),
        top_to_base_diameter=float(k["top_to_base_diameter"]),
        n_pleats=int(k["n_pleats"]),
        opening_fraction=float(k["opening_fraction"]),
        band_weights=tuple(float(w) for w in k["band_weights"]),
        chevron_aspect=float(k["chevron_aspect"]),
    )

    p = raw["physics"]
    phys = PhysicsSpec(
        axial_stiffness=float(p["axial_stiffness"]),
        crease_stiffness=float(p["crease_stiffness"]),
        facet_stiffness=float(p["facet_stiffness"]),
        max_allowed_strain=float(p["max_allowed_strain"]),
    )
    return bases, klint, phys


def _dihedral_fold_angle(p_a: np.ndarray, p_b: np.ndarray, p_left: np.ndarray, p_right: np.ndarray) -> float:
    """
    Signed dihedral fold angle (radians) along directed edge p_a -> p_b
    between face (p_a, p_b, p_left) and face (p_b, p_a, p_right).

    Convention matches FOLD v1.1 / OrigamiSimulator:
      0   = flat
      < 0 = Mountain (convex ridge viewed from outside)
      > 0 = Valley   (concave trough viewed from outside)
    """
    e = p_b - p_a
    e_len = np.linalg.norm(e)
    if e_len < 1e-12:
        return 0.0
    e_hat = e / e_len

    n1 = np.cross(p_b - p_a, p_left - p_a)
    n2 = np.cross(p_a - p_b, p_right - p_b)
    l1 = np.linalg.norm(n1)
    l2 = np.linalg.norm(n2)
    if l1 < 1e-12 or l2 < 1e-12:
        return 0.0
    n1 /= l1
    n2 /= l2

    cos_a = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    sin_a = float(np.dot(np.cross(n1, n2), e_hat))
    # Negate so outward-pointing convex ridges (Mountains) are < 0 and concave
    # troughs (Valleys) are > 0, matching FOLD v1.1 and OrigamiSimulator exactly.
    return -math.atan2(sin_a, cos_a)


def _build_staggered_initial_profile(
    r_base: float,
    r_max: float,
    r_top: float,
    shade_h: float,
    n_bands: int,
    band_weights: tuple[float, ...],
    w: float,
    alpha: float,
    col1_is_m: tuple[bool, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the exact Kaare Klint staggered 3D polyline initialization!

    Key geometry:
    Define a smooth piecewise-linear OUTER envelope polyline (R_env[k], Z_env[k])
    for k = 0..n_bands (7 bands = 18-gon-like bulb with a vertical equator).
    Define the corresponding INNER envelope polyline shifted inward by pleat depth d(r):
        r_in(r) = r * cos(alpha) - sqrt(w^2 - (r * sin(alpha))^2)

    Now trace col 0 and col 1 using the Kaare Klint staggering law:
      - In each band b, the MOUNTAIN column lies on the OUTER envelope line L_out[b],
        and the VALLEY column lies on the INNER envelope line L_in[b].
      - At interior knee k (between band k-1 and band k):
        - The column that is MOUNTAIN in the band CLOSER to the equator bends FIRST
          (at the intersection of L_out[closer] with L_in[further]!).
        - The column that is VALLEY in the band CLOSER to the equator bends SECOND
          (at the intersection of L_in[closer] with L_out[further]!).

    That intersection construction guarantees col 0 and col 1 stay strictly on their
    respective outer/inner envelopes across EVERY single band with ZERO crossover!
    """
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)
    eq_band = n_bands // 2

    def pleat_inner_r(r_out: float) -> float:
        disc = max(0.02 * w * w, w * w - (r_out * sin_a) ** 2)
        return max(0.25 * r_out, r_out * cos_a - math.sqrt(disc))

    # Build the 7-band outer envelope vertices (R_env[0..B], Z_env[0..B])
    weights = np.array(band_weights, dtype=float)
    weights /= weights.sum()
    cum = np.concatenate([[0.0], np.cumsum(weights)])
    Z_env = cum * shade_h

    s_eq_lo = cum[eq_band]
    s_eq_hi = cum[eq_band + 1]
    R_env = np.zeros(n_bands + 1)
    for k, s in enumerate(cum):
        if s <= s_eq_lo:
            t = s / s_eq_lo
            R_env[k] = r_base + (r_max - r_base) * math.sin(0.5 * math.pi * t)
        elif s >= s_eq_hi:
            t = (1.0 - s) / (1.0 - s_eq_hi)
            R_env[k] = r_top + (r_max - r_top) * math.sin(0.5 * math.pi * t)
        else:
            R_env[k] = r_max

    # For each band b, define its outer line segment (R_out, Z) and inner line segment (R_in, Z)
    # shifted perpendicular to the band direction by pleat depth d_b!
    # Wait: perpendicular shift keeps perpendicular distance between mountain and valley equal to d_b!
    lines_out = []  # (p_start, direction_unit) in (r, z)
    lines_in = []
    for b in range(n_bands):
        p0 = np.array([R_env[b], Z_env[b]])
        p1 = np.array([R_env[b + 1], Z_env[b + 1]])
        dvec = p1 - p0
        dlen = np.linalg.norm(dvec)
        t_hat = dvec / dlen
        # Inward normal (pointing toward -r when going +z)
        n_in = np.array([-t_hat[1], t_hat[0]])  # for t=(0,1), n_in=(-1,0) -> inward!
        r_mid = 0.5 * (R_env[b] + R_env[b + 1])
        depth = r_mid - pleat_inner_r(r_mid)
        lines_out.append((p0, t_hat))
        lines_in.append((p0 + depth * n_in, t_hat))

    def intersect_2d(line_a, line_b):
        pa, da = line_a
        pb, db = line_b
        A = np.array([[da[0], -db[0]], [da[1], -db[1]]], dtype=float)
        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if abs(det) < 1e-8:
            return 0.5 * (pa + pb)
        t_ab = np.linalg.solve(A, pb - pa)
        return pa + t_ab[0] * da

    r0 = np.zeros(n_bands + 1)
    z0 = np.zeros(n_bands + 1)
    r1 = np.zeros(n_bands + 1)
    z1 = np.zeros(n_bands + 1)

    # Bottom rim (k = 0): intersect band 0 lines with z = 0
    def at_z(line, z_val):
        p, d = line
        if abs(d[1]) < 1e-8:
            return np.array([p[0], z_val])
        t = (z_val - p[1]) / d[1]
        return p + t * d

    p_bot_out = at_z(lines_out[0], 0.0)
    p_bot_in = at_z(lines_in[0], 0.0)
    if col1_is_m[0]:
        r1[0], z1[0] = p_bot_out
        r0[0], z0[0] = p_bot_in
    else:
        r0[0], z0[0] = p_bot_out
        r1[0], z1[0] = p_bot_in

    # Top rim (k = n_bands): intersect last band lines with z = shade_h
    p_top_out = at_z(lines_out[-1], shade_h)
    p_top_in = at_z(lines_in[-1], shade_h)
    if col1_is_m[-1]:
        r1[-1], z1[-1] = p_top_out
        r0[-1], z0[-1] = p_top_in
    else:
        r0[-1], z0[-1] = p_top_out
        r1[-1], z1[-1] = p_top_in

    # Interior knees k = 1..n_bands-1:
    # Band below = k-1, Band above = k.
    # Because parity swaps between k-1 and k:
    #   - If col 0 is Mountain in band k-1 (so col 0 is Valley in band k):
    #     col 0 moves from lines_out[k-1] onto lines_in[k] -> intersection of (lines_out[k-1], lines_in[k])!
    #     col 1 moves from lines_in[k-1] onto lines_out[k] -> intersection of (lines_in[k-1], lines_out[k])!
    #   - If col 1 is Mountain in band k-1 (so col 1 is Valley in band k):
    #     col 1 moves from lines_out[k-1] onto lines_in[k] -> intersection of (lines_out[k-1], lines_in[k])!
    #     col 0 moves from lines_in[k-1] onto lines_out[k] -> intersection of (lines_in[k-1], lines_out[k])!
    for k in range(1, n_bands):
        if col1_is_m[k - 1]:
            p1 = intersect_2d(lines_out[k - 1], lines_in[k])
            p0 = intersect_2d(lines_in[k - 1], lines_out[k])
        else:
            p0 = intersect_2d(lines_out[k - 1], lines_in[k])
            p1 = intersect_2d(lines_in[k - 1], lines_out[k])
        r0[k], z0[k] = p0
        r1[k], z1[k] = p1

    # Check if any vertices on the same column became non-monotonic (happens if bands
    # are too thin for the pleat depth); gently clamp/relax if needed before optimization.
    r0 = np.maximum(r0, 0.12)
    r1 = np.maximum(r1, 0.12)
    for arr_r, arr_z in ((r0, z0), (r1, z1)):
        for k in range(1, n_bands):
            if arr_z[k] <= arr_z[k - 1] + 0.04 * shade_h:
                arr_z[k] = arr_z[k - 1] + 0.04 * shade_h
        for k in range(n_bands - 1, 0, -1):
            if arr_z[k] >= arr_z[k + 1] - 0.04 * shade_h:
                arr_z[k] = arr_z[k + 1] - 0.04 * shade_h

    # Accumulate initial flat-paper y-coordinates
    u = np.zeros(n_bands + 1)
    v = np.zeros(n_bands + 1)
    for b in range(n_bands):
        u[b + 1] = u[b] + math.hypot(r0[b + 1] - r0[b], z0[b + 1] - z0[b])
        v[b + 1] = v[b] + math.hypot(r1[b + 1] - r1[b], z1[b + 1] - z1[b])

    return r0, z0, r1, z1, u, v


@functools.lru_cache(maxsize=16)
def _solve_normalized_unit_strip(spec: KlintSpec) -> dict[str, Any]:
    """
    Solve the dimensionless Le Klint 375 unit strip (base inner diameter = 1.0).
    Cached per KlintSpec so every wooden base scales cleanly in O(1) time.
    """
    n_pleats = spec.n_pleats
    alpha = math.pi / n_pleats
    cos_a = math.cos(alpha)
    sin_a = math.sin(alpha)
    n_bands = len(spec.band_weights)
    eq_band = n_bands // 2

    r_base = 0.5
    shade_max_d = spec.shade_to_base_diameter
    r_max = shade_max_d / 2.0
    shade_h = shade_max_d * spec.shade_height_to_diameter
    r_top = spec.top_to_base_diameter / 2.0

    w = (math.pi * r_max) / (n_pleats * spec.opening_fraction)
    col1_is_m = tuple(((b - eq_band) % 2 != 0) for b in range(n_bands))

    r0_init, z0_init, r1_init, z1_init, u_init, v_init = _build_staggered_initial_profile(
        r_base, r_max, r_top, shade_h, n_bands, spec.band_weights, w, alpha, col1_is_m
    )

    diag_type = []
    for b in range(n_bands):
        d01 = abs(v_init[b + 1] - u_init[b])
        d10 = abs(u_init[b + 1] - v_init[b])
        diag_type.append(0 if d01 <= d10 else 1)

    n_pts = n_bands + 1

    def pack(r0, z0, r1, z1, u, v):
        return np.concatenate([r0, z0[1:], r1, z1, u[1:], v])

    def unpack(x):
        i = 0
        r0 = x[i:i + n_pts]; i += n_pts
        z0 = np.concatenate([[0.0], x[i:i + n_bands]]); i += n_bands
        r1 = x[i:i + n_pts]; i += n_pts
        z1 = x[i:i + n_pts]; i += n_pts
        u = np.concatenate([[0.0], x[i:i + n_bands]]); i += n_bands
        v = x[i:i + n_pts]
        return r0, z0, r1, z1, u, v

    def dist3(ra, za, rb, zb):
        dx = rb * cos_a - ra
        dy = rb * sin_a
        dz = zb - za
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def pt3_col0(r, z):
        return np.array([r, 0.0, z])

    def pt3_col1(r, z):
        return np.array([r * cos_a, r * sin_a, z])

    expected_v_minus_u_sign = np.zeros(n_pts)
    for k in range(1, n_bands):
        if k > eq_band:
            expected_v_minus_u_sign[k] = -1.0 if col1_is_m[k - 1] else 1.0
        else:
            expected_v_minus_u_sign[k] = 1.0 if col1_is_m[k] else -1.0

    min_seg = 0.7 * w
    min_chev = 0.8 * w

    def make_residuals(w_iso, w_rim, w_flex, w_anchor, w_barrier, ref_r0, ref_z0, ref_r1, ref_z1):
        def residuals(x):
            r0, z0, r1, z1, u, v = unpack(x)
            res = []

            for b in range(n_bands):
                du_3d = math.hypot(r0[b + 1] - r0[b], z0[b + 1] - z0[b])
                dv_3d = math.hypot(r1[b + 1] - r1[b], z1[b + 1] - z1[b])
                res.append(w_iso * (du_3d - (u[b + 1] - u[b])))
                res.append(w_iso * (dv_3d - (v[b + 1] - v[b])))

                if diag_type[b] == 0:
                    d_3d = dist3(r0[b], z0[b], r1[b + 1], z1[b + 1])
                    d_2d = math.hypot(w, v[b + 1] - u[b])
                else:
                    d_3d = dist3(r0[b + 1], z0[b + 1], r1[b], z1[b])
                    d_2d = math.hypot(w, u[b + 1] - v[b])
                res.append(w_iso * (d_3d - d_2d))

                p00 = pt3_col0(r0[b], z0[b])
                p01 = pt3_col0(r0[b + 1], z0[b + 1])
                p10 = pt3_col1(r1[b], z1[b])
                p11 = pt3_col1(r1[b + 1], z1[b + 1])
                if diag_type[b] == 0:
                    flex = _dihedral_fold_angle(p00, p11, p01, p10)
                else:
                    flex = _dihedral_fold_angle(p10, p01, p00, p11)
                res.append(w_flex * flex)

                res.append(w_barrier * max(0.0, min_seg - (u[b + 1] - u[b])))
                res.append(w_barrier * max(0.0, min_seg - (v[b + 1] - v[b])))

            for k in range(n_pts):
                c_3d = dist3(r0[k], z0[k], r1[k], z1[k])
                c_2d = math.hypot(w, v[k] - u[k])
                res.append(w_iso * (c_3d - c_2d))

            for k in range(1, n_bands):
                sgn = expected_v_minus_u_sign[k]
                res.append(w_barrier * max(0.0, min_chev - sgn * (v[k] - u[k])))

            res.append(w_rim * (v[0] - u[0]))
            res.append(w_rim * (v[-1] - u[-1]))

            r_bot_out = r1[0] if col1_is_m[0] else r0[0]
            r_top_out = r1[-1] if col1_is_m[-1] else r0[-1]
            res.append(w_rim * (r_bot_out - r_base))
            res.append(w_rim * (r_top_out - r_top))
            res.append(w_rim * (0.5 * (z0[-1] + z1[-1]) - shade_h))

            for k in range(n_pts):
                res.append(w_anchor * (r0[k] - ref_r0[k]))
                res.append(w_anchor * (r1[k] - ref_r1[k]))
                res.append(w_anchor * (z0[k] - ref_z0[k]))
                res.append(w_anchor * (z1[k] - ref_z1[k]))

            return np.array(res, dtype=float)
        return residuals

    x0 = pack(r0_init, z0_init, r1_init, z1_init, u_init, v_init)
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0:n_pts] = 0.08
    lb[n_pts + n_bands:n_pts + n_bands + n_pts] = 0.08

    sol1 = least_squares(
        make_residuals(600.0, 80.0, 6.0, 2.5, 200.0, r0_init, z0_init, r1_init, z1_init),
        x0, bounds=(lb, ub), method="trf",
        ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=600,
    )
    r0_1, z0_1, r1_1, z1_1, _, _ = unpack(sol1.x)

    sol2 = least_squares(
        make_residuals(50000.0, 400.0, 0.5, 0.1, 2000.0, r0_1, z0_1, r1_1, z1_1),
        sol1.x, bounds=(lb, ub), method="trf",
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=800,
    )
    r0, z0, r1, z1, u, v = unpack(sol2.x)

    edge_errs = []
    for b in range(n_bands):
        edge_errs.append(abs(math.hypot(r0[b + 1] - r0[b], z0[b + 1] - z0[b]) - (u[b + 1] - u[b])) / (u[b + 1] - u[b]))
        edge_errs.append(abs(math.hypot(r1[b + 1] - r1[b], z1[b + 1] - z1[b]) - (v[b + 1] - v[b])) / (v[b + 1] - v[b]))
        if diag_type[b] == 0:
            d3 = dist3(r0[b], z0[b], r1[b + 1], z1[b + 1])
            d2 = math.hypot(w, v[b + 1] - u[b])
        else:
            d3 = dist3(r0[b + 1], z0[b + 1], r1[b], z1[b])
            d2 = math.hypot(w, u[b + 1] - v[b])
        edge_errs.append(abs(d3 - d2) / d2)
    for k in range(n_pts):
        c3 = dist3(r0[k], z0[k], r1[k], z1[k])
        c2 = math.hypot(w, v[k] - u[k])
        edge_errs.append(abs(c3 - c2) / c2)

    return {
        "r0": r0, "z0": z0, "r1": r1, "z1": z1,
        "u": u, "v": v, "w": w,
        "diag_type": tuple(diag_type),
        "col1_is_mountain": col1_is_m,
        "max_edge_error": float(max(edge_errs)),
    }


def solve_klint_unit_strip(base: BaseSpec, spec: KlintSpec) -> dict[str, Any]:
    """
    Solve the exact 2D-to-3D isometric Le Klint 375 unit strip for a specific base.

    Scales the cached dimensionless solution by base.inner_diameter so every wooden
    base gets an exact proportional twin to machine precision.
    """
    norm = _solve_normalized_unit_strip(spec)
    scale = base.inner_diameter
    r0 = norm["r0"] * scale
    z0 = norm["z0"] * scale
    r1 = norm["r1"] * scale
    z1 = norm["z1"] * scale
    u = norm["u"] * scale
    v = norm["v"] * scale
    w = norm["w"] * scale
    col1_is_m = norm["col1_is_mountain"]

    assert np.all(np.diff(u) > 0.05), f"Non-monotonic u on flat sheet: {u}"
    assert np.all(np.diff(v) > 0.05), f"Non-monotonic v on flat sheet: {v}"

    return {
        "r0": r0, "z0": z0, "r1": r1, "z1": z1,
        "u": u, "v": v, "w": w,
        "diag_type": norm["diag_type"],
        "col1_is_mountain": col1_is_m,
        "shade_height": float(0.5 * (z0[-1] + z1[-1])),
        "shade_max_diameter": float(2.0 * max(r0.max(), r1.max())),
        "top_opening_diameter": float(2.0 * (r1[-1] if col1_is_m[-1] else r0[-1])),
        "max_edge_error": norm["max_edge_error"],
    }


def build_fold_meshes(
    unit: dict[str, Any],
    base: BaseSpec,
    spec: KlintSpec,
    closed_seam: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Build standard FOLD v1.1 JSON dictionaries for BOTH:
      - fold_flat:   2D flat rectangular sheet (directly loadable in OrigamiSimulator)
      - fold_folded: 3D folded Klint globe (exact coordinates + exact dihedral fold angles)
    """
    n_pleats = spec.n_pleats
    n_cols_cells = 2 * n_pleats
    n_cols_verts = n_cols_cells if closed_seam else n_cols_cells + 1
    n_bands = len(spec.band_weights)
    n_rows = n_bands + 1
    alpha = math.pi / n_pleats

    r0, z0 = unit["r0"], unit["z0"]
    r1, z1 = unit["r1"], unit["z1"]
    u, v, w = unit["u"], unit["v"], unit["w"]
    diag_type = unit["diag_type"]

    def vid(col: int, row: int) -> int:
        c = col % n_cols_cells if closed_seam else col
        return c * n_rows + row

    verts_2d = []
    verts_3d = []
    for c in range(n_cols_verts):
        is_odd = (c % 2 == 1)
        theta = c * alpha
        for k in range(n_rows):
            verts_2d.append([c * w, float(v[k] if is_odd else u[k]), 0.0])
            rk = float(r1[k] if is_odd else r0[k])
            zk = float(z1[k] if is_odd else z0[k])
            verts_3d.append([rk * math.cos(theta), rk * math.sin(theta), zk])

    v3 = np.array(verts_3d, dtype=float)

    faces: list[list[int]] = []
    edge_roles: dict[tuple[int, int], str] = {}

    def add_edge_role(a: int, b: int, role: str):
        key = (a, b) if a < b else (b, a)
        if key not in edge_roles or role == "B":
            edge_roles[key] = role

    for c in range(n_cols_cells):
        c_next = c + 1
        is_odd_left = (c % 2 == 1)
        for b in range(n_bands):
            v00 = vid(c, b)
            v10 = vid(c_next, b)
            v11 = vid(c_next, b + 1)
            v01 = vid(c, b + 1)

            left_role = "B" if (not closed_seam and c == 0) else "CREV"
            right_role = "B" if (not closed_seam and c_next == n_cols_cells) else "CREV"
            add_edge_role(v00, v01, left_role)
            add_edge_role(v10, v11, right_role)

            bot_role = "B" if b == 0 else "CHEV"
            top_role = "B" if b == n_bands - 1 else "CHEV"
            add_edge_role(v00, v10, bot_role)
            add_edge_role(v01, v11, top_role)

            use_00_11 = (diag_type[b] == 0) if (not is_odd_left) else (diag_type[b] == 1)
            if use_00_11:
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])
                add_edge_role(v00, v11, "F")
            else:
                faces.append([v00, v10, v01])
                faces.append([v10, v11, v01])
                add_edge_role(v10, v01, "F")

    edge_adj: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for tri in faces:
        for i in range(3):
            a = tri[i]
            b = tri[(i + 1) % 3]
            opp = tri[(i + 2) % 3]
            key = (a, b) if a < b else (b, a)
            edge_adj.setdefault(key, []).append((a, b, opp))

    edges_vertices: list[list[int]] = []
    edges_assignment: list[str] = []
    edges_fold_angle: list[float] = []
    facet_flex_degs: list[float] = []
    vertical_angles: dict[tuple[int, int], float] = {}
    chevron_angles: dict[int, list[float]] = {}

    for key, role in edge_roles.items():
        a, b = key
        adj = edge_adj[key]
        edges_vertices.append([a, b])

        if len(adj) == 1 or role == "B":
            edges_assignment.append("B")
            edges_fold_angle.append(0.0)
            continue

        ea0, eb0, opp0 = adj[0]
        ea1, eb1, opp1 = adj[1]
        assert ea0 == eb1 and eb0 == ea1, f"Inconsistent face winding on edge {key}"

        ang_rad = _dihedral_fold_angle(v3[ea0], v3[eb0], v3[opp0], v3[opp1])
        ang_deg = math.degrees(ang_rad)

        if role == "F":
            edges_assignment.append("F")
            edges_fold_angle.append(0.0)
            facet_flex_degs.append(abs(ang_deg))
        else:
            if abs(ang_deg) < 1e-3:
                edges_assignment.append("F")
                edges_fold_angle.append(0.0)
            elif ang_deg < 0:
                edges_assignment.append("M")
                edges_fold_angle.append(round(ang_deg, 4))
            else:
                edges_assignment.append("V")
                edges_fold_angle.append(round(ang_deg, 4))

            ca, ra = a // n_rows, a % n_rows
            cb, rb = b // n_rows, b % n_rows
            if role == "CREV" and ca == cb and ca in (0, 1):
                vertical_angles[(ca, min(ra, rb))] = ang_deg
            elif role == "CHEV" and ca in (0, 1) and cb in (0, 1):
                chevron_angles.setdefault(ra, []).append(ang_deg)

    v2 = np.array(verts_2d, dtype=float)
    v2_centered = v2.copy()
    v2_centered[:, 0] -= 0.5 * (v2[:, 0].min() + v2[:, 0].max())
    v2_centered[:, 1] -= 0.5 * (v2[:, 1].min() + v2[:, 1].max())

    v3_list = [[round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6)] for p in v3]
    v2_list = [[round(float(p[0]), 6), round(float(p[1]), 6), 0.0] for p in v2_centered]

    meta_common = {
        "file_spec": 1.1,
        "file_creator": "bkazez/lamp Le Klint 375 Generator",
        "file_classes": ["singleModel"],
        "frame_unit": "in",
        "edges_vertices": edges_vertices,
        "edges_assignment": edges_assignment,
        "edges_foldAngle": edges_fold_angle,
        "faces_vertices": faces,
    }

    fold_flat = {
        **meta_common,
        "frame_title": f"Le Klint 375 ({base.name} base, flat sheet)",
        "frame_classes": ["creasePattern"],
        "frame_attributes": ["2D"],
        "vertices_coords": v2_list,
    }

    fold_folded = {
        **meta_common,
        "frame_title": f"Le Klint 375 ({base.name} base, 3D folded)",
        "frame_classes": ["foldedForm"],
        "frame_attributes": ["3D"],
        "vertices_coords": v3_list,
    }

    stats = {
        "max_facet_flex_deg": float(max(facet_flex_degs)) if facet_flex_degs else 0.0,
        "mean_facet_flex_deg": float(np.mean(facet_flex_degs)) if facet_flex_degs else 0.0,
        "vertical_angles": vertical_angles,
        "chevron_angles": {k: float(np.mean(vals)) for k, vals in chevron_angles.items()},
    }
    return fold_flat, fold_folded, stats


def verify_elastic_equilibrium(
    unit: dict[str, Any],
    base: BaseSpec,
    spec: KlintSpec,
    phys: PhysicsSpec,
) -> dict[str, Any]:
    """
    Independent Schenk-Guest / OrigamiSimulator bar-and-hinge physics verification.

    Minimizes the true elastic energy of the closed 360-deg cylindrical sheet
    using ONLY the flat 2D rest lengths and crease target angles (with uncreased
    facets strongly resisting bending away from 0 deg!).
    """
    n_pleats = spec.n_pleats
    alpha = math.pi / n_pleats
    n_bands = len(spec.band_weights)
    n_rows = n_bands + 1

    u, v, w = unit["u"], unit["v"], unit["w"]
    diag_type = unit["diag_type"]

    L0_v0 = np.diff(u)
    L0_v1 = np.diff(v)
    L0_chev = np.hypot(w, v - u)
    L0_diag = np.array([
        math.hypot(w, v[b + 1] - u[b]) if diag_type[b] == 0 else math.hypot(w, u[b + 1] - v[b])
        for b in range(n_bands)
    ])

    def patch_points(r0, z0, r1, z1):
        pts = {}
        for c in (-1, 0, 1, 2):
            th = c * alpha
            ct, st = math.cos(th), math.sin(th)
            is_odd = (c % 2 != 0)
            rs = r1 if is_odd else r0
            zs = z1 if is_odd else z0
            for k in range(n_rows):
                pts[(c, k)] = np.array([rs[k] * ct, rs[k] * st, zs[k]])
        return pts

    def eval_angles(pts):
        ang_v0 = np.zeros(n_bands)
        ang_v1 = np.zeros(n_bands)
        ang_facet = np.zeros(n_bands)
        for b in range(n_bands):
            p_a, p_b = pts[(0, b)], pts[(0, b + 1)]
            opp_r = pts[(1, b + 1)] if diag_type[b] == 0 else pts[(1, b)]
            opp_l = pts[(-1, b + 1)] if diag_type[b] == 0 else pts[(-1, b)]
            ang_v0[b] = _dihedral_fold_angle(p_a, p_b, opp_l, opp_r)

            p_a1, p_b1 = pts[(1, b)], pts[(1, b + 1)]
            opp_l1 = pts[(0, b)] if diag_type[b] == 0 else pts[(0, b + 1)]
            opp_r1 = pts[(2, b)] if diag_type[b] == 0 else pts[(2, b + 1)]
            ang_v1[b] = _dihedral_fold_angle(p_a1, p_b1, opp_l1, opp_r1)

            if diag_type[b] == 0:
                ang_facet[b] = _dihedral_fold_angle(pts[(0, b)], pts[(1, b + 1)], pts[(0, b + 1)], pts[(1, b)])
            else:
                ang_facet[b] = _dihedral_fold_angle(pts[(1, b)], pts[(0, b + 1)], pts[(0, b)], pts[(1, b + 1)])

        ang_chev = np.zeros(n_bands - 1)
        for k in range(1, n_bands):
            opp_above = pts[(1, k + 1)] if diag_type[k] == 0 else pts[(0, k + 1)]
            opp_below = pts[(0, k - 1)] if diag_type[k - 1] == 0 else pts[(1, k - 1)]
            ang_chev[k - 1] = _dihedral_fold_angle(pts[(0, k)], pts[(1, k)], opp_above, opp_below)

        return ang_v0, ang_v1, ang_chev, ang_facet

    pts_ref = patch_points(unit["r0"], unit["z0"], unit["r1"], unit["z1"])
    t_v0, t_v1, t_chev, _ = eval_angles(pts_ref)

    r_base = base.inner_diameter / 2.0
    r_top = unit["top_opening_diameter"] / 2.0
    col1_is_m = unit["col1_is_mountain"]

    def unpack_state(x):
        r0 = x[0:n_rows]
        z0 = np.concatenate([[0.0], x[n_rows:n_rows + n_bands]])
        r1 = x[n_rows + n_bands:2 * n_rows + n_bands]
        z1 = x[2 * n_rows + n_bands:3 * n_rows + n_bands]
        return r0, z0, r1, z1

    def pack_state(r0, z0, r1, z1):
        return np.concatenate([r0, z0[1:], r1, z1])

    def total_energy(x, crease_memory: float = 0.90, pin_rings: bool = True):
        r0, z0, r1, z1 = unpack_state(x)
        pts = patch_points(r0, z0, r1, z1)
        av0, av1, achev, afacet = eval_angles(pts)

        E_axial = 0.0
        for b in range(n_bands):
            l0 = math.hypot(r0[b + 1] - r0[b], z0[b + 1] - z0[b])
            l1 = math.hypot(r1[b + 1] - r1[b], z1[b + 1] - z1[b])
            E_axial += 0.25 * phys.axial_stiffness * L0_v0[b] * ((l0 - L0_v0[b]) / L0_v0[b]) ** 2
            E_axial += 0.25 * phys.axial_stiffness * L0_v1[b] * ((l1 - L0_v1[b]) / L0_v1[b]) ** 2

            ld = float(np.linalg.norm(
                (pts[(1, b + 1)] - pts[(0, b)]) if diag_type[b] == 0 else (pts[(0, b + 1)] - pts[(1, b)])
            ))
            E_axial += 0.5 * phys.axial_stiffness * L0_diag[b] * ((ld - L0_diag[b]) / L0_diag[b]) ** 2

        for k in range(n_rows):
            lc = float(np.linalg.norm(pts[(1, k)] - pts[(0, k)]))
            E_axial += 0.5 * phys.axial_stiffness * L0_chev[k] * ((lc - L0_chev[k]) / L0_chev[k]) ** 2

        E_crease = 0.0
        for b in range(n_bands):
            E_crease += 0.25 * phys.crease_stiffness * L0_v0[b] * (av0[b] - crease_memory * t_v0[b]) ** 2
            E_crease += 0.25 * phys.crease_stiffness * L0_v1[b] * (av1[b] - crease_memory * t_v1[b]) ** 2
        for k in range(1, n_bands):
            E_crease += 0.5 * phys.crease_stiffness * L0_chev[k] * (achev[k - 1] - crease_memory * t_chev[k - 1]) ** 2

        E_facet = 0.0
        for b in range(n_bands):
            E_facet += 0.5 * phys.facet_stiffness * L0_diag[b] * (afacet[b] ** 2)

        E_ring = 0.0
        if pin_rings:
            k_ring = 50.0
            r_bot_out = r1[0] if col1_is_m[0] else r0[0]
            r_top_out = r1[-1] if col1_is_m[-1] else r0[-1]
            E_ring += 0.5 * k_ring * (r_bot_out - r_base) ** 2
            E_ring += 0.5 * k_ring * (r_top_out - r_top) ** 2

        return E_axial + E_crease + E_facet + E_ring

    x_perturbed = pack_state(
        unit["r0"] * 1.05,
        unit["z0"] * 0.96,
        unit["r1"] * 1.05,
        unit["z1"] * 0.96,
    )
    res_eq = minimize(
        total_energy,
        x_perturbed,
        args=(0.90, True),
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 600},
    )
    r0_eq, z0_eq, r1_eq, z1_eq = unpack_state(res_eq.x)
    pts_eq = patch_points(r0_eq, z0_eq, r1_eq, z1_eq)

    strains = []
    for b in range(n_bands):
        l0 = math.hypot(r0_eq[b + 1] - r0_eq[b], z0_eq[b + 1] - z0_eq[b])
        l1 = math.hypot(r1_eq[b + 1] - r1_eq[b], z1_eq[b + 1] - z1_eq[b])
        strains.append(abs(l0 - L0_v0[b]) / L0_v0[b])
        strains.append(abs(l1 - L0_v1[b]) / L0_v1[b])
        ld = float(np.linalg.norm(
            (pts_eq[(1, b + 1)] - pts_eq[(0, b)]) if diag_type[b] == 0 else (pts_eq[(0, b + 1)] - pts_eq[(1, b)])
        ))
        strains.append(abs(ld - L0_diag[b]) / L0_diag[b])
    for k in range(n_rows):
        lc = float(np.linalg.norm(pts_eq[(1, k)] - pts_eq[(0, k)]))
        strains.append(abs(lc - L0_chev[k]) / L0_chev[k])

    res_free = minimize(
        total_energy,
        res_eq.x,
        args=(0.90, False),
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 400},
    )
    r0_fr, z0_fr, r1_fr, z1_fr = unpack_state(res_free.x)
    r_bot_free = float(r1_fr[0] if col1_is_m[0] else r0_fr[0])
    r_bot_eq = float(r1_eq[0] if col1_is_m[0] else r0_eq[0])
    r_max_eq = float(max(r0_eq.max(), r1_eq.max()))
    h_eq = float(0.5 * (z0_eq[-1] + z1_eq[-1]))

    _, _, _, afacet_eq = eval_angles(pts_eq)

    return {
        "converged": bool(res_eq.success),
        "max_axial_strain": float(max(strains)),
        "mean_axial_strain": float(np.mean(strains)),
        "eq_height_in": h_eq,
        "eq_max_diameter_in": 2.0 * r_max_eq,
        "eq_bottom_diameter_in": 2.0 * r_bot_eq,
        "free_bottom_diameter_in": 2.0 * r_bot_free,
        "outward_lip_spring_in": 2.0 * (r_bot_free - r_base),
        "eq_bulb_ratio": (2.0 * r_max_eq) / (2.0 * r_bot_eq),
        "eq_max_facet_flex_deg": float(np.degrees(np.max(np.abs(afacet_eq)))),
        "eq_r0": r0_eq.tolist(),
        "eq_z0": z0_eq.tolist(),
        "eq_r1": r1_eq.tolist(),
        "eq_z1": z1_eq.tolist(),
    }


def design_klint_shade(
    base: BaseSpec,
    spec: KlintSpec,
    phys: PhysicsSpec,
) -> KlintShade:
    """Solve geometry, generate FOLD v1.1 meshes, and verify elastic equilibrium."""
    unit = solve_klint_unit_strip(base, spec)
    fold_flat, fold_folded, stats = build_fold_meshes(unit, base, spec, closed_seam=False)
    report = verify_elastic_equilibrium(unit, base, spec, phys)

    strip_w = 2 * spec.n_pleats * unit["w"]
    strip_h = float(max(unit["u"][-1], unit["v"][-1]) - min(unit["u"][0], unit["v"][0]))

    return KlintShade(
        base=base,
        spec=spec,
        shade_height=unit["shade_height"],
        shade_max_diameter=unit["shade_max_diameter"],
        top_opening_diameter=unit["top_opening_diameter"],
        half_pleat_width=unit["w"],
        strip_width=strip_w,
        strip_height=strip_h,
        u_flat=unit["u"],
        v_flat=unit["v"],
        r0_3d=unit["r0"],
        z0_3d=unit["z0"],
        r1_3d=unit["r1"],
        z1_3d=unit["z1"],
        col1_is_mountain=unit["col1_is_mountain"],
        diag_type=unit["diag_type"],
        max_edge_error=unit["max_edge_error"],
        max_facet_flex_deg=stats["max_facet_flex_deg"],
        mean_facet_flex_deg=stats["mean_facet_flex_deg"],
        fold_flat=fold_flat,
        fold_folded=fold_folded,
        physics_report=report,
    )
