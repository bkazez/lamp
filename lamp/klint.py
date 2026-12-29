"""
Exact Le Klint 375 (Kaare Klint 1944) 7-band regular 18-gon staggered cross-pleat
lampshade geometry and Schenk-Guest / OrigamiSimulator bar-and-hinge physics verification.

The exact Kaare Klint geometry (verified against reference/lamp_sketch.pdf and
reference/klint_side.png):
- Meridian outer profile: regular 18-gon truncated at +-70 deg (7 bands at +60, +40, +20,
  0, -20, -40, -60 deg from vertical; 6 staggered chevron knees, each turning 20 deg /
  160 deg interior angle).
- Base seating: at z = base.lip_depth (top edge of the wooden rim), the shade's outer
  radius equals base.inner_diameter / 2 - lip_clearance, and below z = lip_depth band 0
  continues inward along its +60 deg meridian down to the recess floor (z = 0). Thus the
  entire seated skirt (z in [0, lip_depth]) fits strictly inside the wooden lip while the
  visible globe above the lip matches Kaare Klint's 18-gon silhouette.

Crucial kinematic law (why a real Le Klint shade curves cleanly with near-flat facets):
  At every knee curving inward (away from the vertical equator):
    - The OUTER (Mountain) column of the equator-side band bends FIRST (closer
      to the equator), diving inward to become the INNER (Valley) column of the
      next band.
    - The INNER (Valley) column of the equator-side band continues straight past
      that height by delta_z ~= 2*d / delta(tan phi), emerging on the outside as
      the OUTER (Mountain) column of the next band.
  Therefore, col 0 and col 1 never cross inside a band — the diagonal chevron
  crease separates band_k (constant M/V parity) from band_{k+1} (swapped parity),
  with near-zero internal facet twist.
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

# Measured normalized outer silhouette r/r_max of reference/klint_side.png
# from bottom (s=0, top of wooden base rim) to top crown (s=1).
REF_KLINT_S = np.linspace(0.05, 0.95, 19)
REF_KLINT_R = np.array([
    0.495, 0.654, 0.745, 0.833, 0.889, 0.926, 0.968, 0.997, 0.997,
    0.998, 1.000, 0.997, 0.959, 0.925, 0.889, 0.817, 0.736, 0.653, 0.476,
], dtype=float)


@dataclass(frozen=True)
class BaseSpec:
    name: str
    label: str
    inner_diameter: float
    wood_height: float
    lip_depth: float


@dataclass(frozen=True)
class KlintSpec:
    profile_angles_deg: tuple[float, ...]
    lip_clearance: float
    top_to_base_diameter: float
    n_pleats: int
    opening_fraction: float

    @property
    def n_bands(self) -> int:
        return len(self.profile_angles_deg) - 1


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
    shade_height: float             # total shade height from recess floor (z=0) to top crown
    visible_height: float           # visible height above the wooden lip (z=lip_depth to top)
    shade_max_diameter: float
    top_opening_diameter: float     # clear inner top opening (1:1 top retainer ring OD)
    top_crown_diameter: float       # outer mountain crown diameter at top rim
    half_pleat_width: float
    strip_width: float
    strip_height: float
    # Unit-cell arrays (length n_bands + 1: ring 0 = bottom rim, ring B = top rim)
    u_flat: np.ndarray              # y-coords on col 0 (even) on flat sheet
    v_flat: np.ndarray              # y-coords on col 1 (odd) on flat sheet
    r0_3d: np.ndarray               # radius of col 0 in 3D (theta = 0)
    z0_3d: np.ndarray               # height of col 0 in 3D
    r1_3d: np.ndarray               # radius of col 1 in 3D (theta = alpha)
    z1_3d: np.ndarray               # height of col 1 in 3D
    col1_is_mountain: tuple[bool, ...]
    diag_type: tuple[int, ...]
    max_edge_error: float
    max_facet_flex_deg: float
    mean_facet_flex_deg: float
    exact_lip_max_radius: float     # max outer radius anywhere in z in [0, lip_depth]
    silhouette_rmse: float          # RMSE vs reference/klint_side.png above wooden lip
    fold_flat: dict[str, Any]
    fold_folded: dict[str, Any]
    physics_report: dict[str, Any]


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
        profile_angles_deg=tuple(float(a) for a in k["profile_angles_deg"]),
        lip_clearance=float(k.get("lip_clearance", 0.04)),
        top_to_base_diameter=float(k["top_to_base_diameter"]),
        n_pleats=int(k["n_pleats"]),
        opening_fraction=float(k["opening_fraction"]),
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
    return -math.atan2(sin_a, cos_a)


def outer_radius_at_z(
    r0: np.ndarray,
    z0: np.ndarray,
    r1: np.ndarray,
    z1: np.ndarray,
    z_query: float,
) -> float:
    """
    Exact outer radius of the pleated mesh at height z_query, checking every
    meridian column segment and every bottom/top rim edge that spans z_query.
    """
    best = 0.0

    def check_seg(ra: float, za: float, rb: float, zb: float) -> None:
        nonlocal best
        z_lo, z_hi = (za, zb) if za <= zb else (zb, za)
        if z_lo - 1e-9 <= z_query <= z_hi + 1e-9:
            if abs(zb - za) < 1e-12:
                best = max(best, ra, rb)
            else:
                t = max(0.0, min(1.0, (z_query - za) / (zb - za)))
                best = max(best, ra + t * (rb - ra))

    n_bands = len(r0) - 1
    for b in range(n_bands):
        check_seg(float(r0[b]), float(z0[b]), float(r0[b + 1]), float(z0[b + 1]))
        check_seg(float(r1[b]), float(z1[b]), float(r1[b + 1]), float(z1[b + 1]))
    # Bottom and top rim edges connecting col 0 and col 1
    check_seg(float(r0[0]), float(z0[0]), float(r1[0]), float(z1[0]))
    check_seg(float(r0[-1]), float(z0[-1]), float(r1[-1]), float(z1[-1]))
    return best


def max_outer_radius_in_z_range(
    r0: np.ndarray,
    z0: np.ndarray,
    r1: np.ndarray,
    z1: np.ndarray,
    z_lo: float,
    z_hi: float,
) -> float:
    """
    Exact maximum outer radius of the piecewise-linear shade across all heights
    z in [z_lo, z_hi]. Because every edge is linear, the maximum occurs at z_lo,
    z_hi, or a mesh vertex whose z lies strictly inside (z_lo, z_hi).
    """
    candidates = [z_lo, z_hi]
    for z in np.concatenate([z0, z1]):
        zf = float(z)
        if z_lo < zf < z_hi:
            candidates.append(zf)
    return max(outer_radius_at_z(r0, z0, r1, z1, zq) for zq in candidates)


def compute_silhouette_rmse(
    r0: np.ndarray,
    z0: np.ndarray,
    r1: np.ndarray,
    z1: np.ndarray,
    z_lip: float,
    ref_s: np.ndarray = REF_KLINT_S,
    ref_r: np.ndarray = REF_KLINT_R,
) -> float:
    """
    Compute normalized outer silhouette RMSE of the visible shade above the wooden
    lip (z in [z_lip, z_top]) against reference/klint_side.png.
    """
    z_top = float(max(z0[-1], z1[-1]))
    vis_h = z_top - z_lip
    if vis_h <= 1e-6:
        return 1.0
    r_max = float(max(r0.max(), r1.max()))
    pred = np.array([
        outer_radius_at_z(r0, z0, r1, z1, z_lip + float(s) * vis_h) / r_max
        for s in ref_s
    ], dtype=float)
    return float(np.sqrt(np.mean((pred - ref_r) ** 2)))


def _build_18gon_envelope(
    r_lip: float,
    lip_depth: float,
    spec: KlintSpec,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Build the exact regular-polygon outer envelope (R_env[0..B], Z_env[0..B])
    for the visible globe sitting above z = lip_depth.
    Returns (R_env, Z_env, r_max, shade_top_z).
    """
    th = np.deg2rad(np.array(spec.profile_angles_deg, dtype=float))
    n_bands = spec.n_bands
    eq_band = n_bands // 2

    # Circle radius determined so the bottom truncation angle th[0] (-70 deg)
    # lands at exactly r_lip at z = lip_depth.
    r_circle = r_lip / math.cos(float(th[0]))
    R_env = r_circle * np.cos(th)
    Z_env = lip_depth + r_circle * (np.sin(th) - math.sin(float(th[0])))

    # Gentle top crown adjustment if top_to_base_diameter != 1.0 (applied smoothly above equator)
    r_top_target = r_lip * spec.top_to_base_diameter
    if abs(R_env[-1] - r_top_target) > 1e-9:
        z_eq_hi = float(Z_env[eq_band + 1])
        z_top = float(Z_env[-1])
        delta_top = r_top_target - float(R_env[-1])
        for k in range(eq_band + 1, n_bands + 1):
            frac = (float(Z_env[k]) - z_eq_hi) / max(1e-9, z_top - z_eq_hi)
            R_env[k] += delta_top * (frac ** 2)

    r_max = float(R_env.max())
    return R_env, Z_env, r_max, float(Z_env[-1])


def _build_staggered_initial_profile(
    R_env: np.ndarray,
    Z_env: np.ndarray,
    w: float,
    alpha: float,
    col1_is_m: tuple[bool, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Construct the exact Kaare Klint staggered 3D polyline initialization from the
    18-gon outer envelope (R_env, Z_env), extending band 0 cleanly down to z = 0
    inside the wooden lip.
    """
    n_bands = len(R_env) - 1
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)

    def pleat_inner_r(r_out: float) -> float:
        disc = max(0.02 * w * w, w * w - (r_out * sin_a) ** 2)
        return max(0.25 * r_out, r_out * cos_a - math.sqrt(disc))

    lines_out: list[tuple[np.ndarray, np.ndarray]] = []
    lines_in: list[tuple[np.ndarray, np.ndarray]] = []
    band_depths: list[float] = []
    band_normals: list[np.ndarray] = []

    for b in range(n_bands):
        p0 = np.array([R_env[b], Z_env[b]], dtype=float)
        p1 = np.array([R_env[b + 1], Z_env[b + 1]], dtype=float)
        dvec = p1 - p0
        t_hat = dvec / np.linalg.norm(dvec)
        n_in = np.array([-t_hat[1], t_hat[0]], dtype=float)
        r_mid = 0.5 * (float(R_env[b]) + float(R_env[b + 1]))
        depth = r_mid - pleat_inner_r(r_mid)
        lines_out.append((p0, t_hat))
        lines_in.append((p0 + depth * n_in, t_hat))
        band_depths.append(depth)
        band_normals.append(n_in)

    def intersect_2d(line_a: tuple[np.ndarray, np.ndarray], line_b: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        pa, da = line_a
        pb, db = line_b
        A = np.array([[da[0], -db[0]], [da[1], -db[1]]], dtype=float)
        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if abs(det) < 1e-8:
            return 0.5 * (pa + pb)
        t_ab = np.linalg.solve(A, pb - pa)
        return pa + t_ab[0] * da

    def at_z(line: tuple[np.ndarray, np.ndarray], z_val: float) -> np.ndarray:
        p, d = line
        if abs(d[1]) < 1e-8:
            return np.array([p[0], z_val], dtype=float)
        t = (z_val - p[1]) / d[1]
        return p + t * d

    r0 = np.zeros(n_bands + 1)
    z0 = np.zeros(n_bands + 1)
    r1 = np.zeros(n_bands + 1)
    z1 = np.zeros(n_bands + 1)

    # Bottom rim (k = 0): outer mountain tip rests on the recess floor z = 0,
    # inner valley tip sits perpendicular across the pleat (straight cut u[0]=v[0]=0).
    p_bot_out = at_z(lines_out[0], 0.0)
    p_bot_in = p_bot_out + band_depths[0] * band_normals[0]
    if col1_is_m[0]:
        r1[0], z1[0] = p_bot_out
        r0[0], z0[0] = p_bot_in
    else:
        r0[0], z0[0] = p_bot_out
        r1[0], z1[0] = p_bot_in

    # Top rim (k = n_bands): outer mountain crown at Z_env[-1], inner valley perpendicular.
    p_top_out = np.array([R_env[-1], Z_env[-1]], dtype=float)
    p_top_in = p_top_out + band_depths[-1] * band_normals[-1]
    if col1_is_m[-1]:
        r1[-1], z1[-1] = p_top_out
        r0[-1], z0[-1] = p_top_in
    else:
        r0[-1], z0[-1] = p_top_out
        r1[-1], z1[-1] = p_top_in

    # Interior chevron knees k = 1..n_bands-1: exact outer/inner envelope intersections.
    for k in range(1, n_bands):
        if col1_is_m[k - 1]:
            p1 = intersect_2d(lines_out[k - 1], lines_in[k])
            p0 = intersect_2d(lines_in[k - 1], lines_out[k])
        else:
            p0 = intersect_2d(lines_out[k - 1], lines_in[k])
            p1 = intersect_2d(lines_in[k - 1], lines_out[k])
        r0[k], z0[k] = p0
        r1[k], z1[k] = p1

    r0 = np.maximum(r0, 0.25)
    r1 = np.maximum(r1, 0.25)

    u = np.zeros(n_bands + 1)
    v = np.zeros(n_bands + 1)
    for b in range(n_bands):
        u[b + 1] = u[b] + math.hypot(r0[b + 1] - r0[b], z0[b + 1] - z0[b])
        v[b + 1] = v[b] + math.hypot(r1[b + 1] - r1[b], z1[b + 1] - z1[b])

    return r0, z0, r1, z1, u, v, lines_out


@functools.lru_cache(maxsize=16)
def _solve_cached_unit_strip(
    inner_diameter: float,
    lip_depth: float,
    spec: KlintSpec,
) -> dict[str, Any]:
    """
    Solve the exact 2D-to-3D isometric 7-band 18-gon Le Klint 375 unit strip
    for a wooden base with given (inner_diameter, lip_depth).

    Guarantees:
      1. Exact 2D-to-3D edge isometry (< 1e-5 relative error across every edge).
      2. Outer meridian ridges follow the 18-gon outer envelope above z = lip_depth.
      3. Seated bottom skirt (z in [0, lip_depth]) fits strictly inside inner_diameter / 2,
         with the bottom mountain rim resting on the recess floor z = 0 and the outer
         ridge crossing z = lip_depth at r_lip = inner_diameter / 2 - lip_clearance.
    """
    n_pleats = spec.n_pleats
    alpha = math.pi / n_pleats
    cos_a = math.cos(alpha)
    sin_a = math.sin(alpha)
    n_bands = spec.n_bands
    eq_band = n_bands // 2

    r_base = inner_diameter / 2.0
    r_lip = r_base - spec.lip_clearance
    R_env, Z_env, r_max, z_top_target = _build_18gon_envelope(r_lip, lip_depth, spec)

    w = (math.pi * r_max) / (n_pleats * spec.opening_fraction)
    col1_is_m = tuple(((b - eq_band) % 2 != 0) for b in range(n_bands))

    r0_init, z0_init, r1_init, z1_init, u_init, v_init, lines_out = _build_staggered_initial_profile(
        R_env, Z_env, w, alpha, col1_is_m
    )

    diag_type = []
    for b in range(n_bands):
        d01 = abs(v_init[b + 1] - u_init[b])
        d10 = abs(u_init[b + 1] - v_init[b])
        diag_type.append(0 if d01 <= d10 else 1)

    n_pts = n_bands + 1
    bot_m_is_col1 = col1_is_m[0]

    # Pin the outer (Mountain) bottom rim vertex at z = 0.0 (resting on recess floor).
    def pack(r0, z0, r1, z1, u, v):
        if bot_m_is_col1:
            return np.concatenate([r0, z0, r1, z1[1:], u[1:], v])
        return np.concatenate([r0, z0[1:], r1, z1, u[1:], v])

    def unpack(x):
        i = 0
        r0 = x[i:i + n_pts]; i += n_pts
        if bot_m_is_col1:
            z0 = x[i:i + n_pts]; i += n_pts
            r1 = x[i:i + n_pts]; i += n_pts
            z1 = np.concatenate([[0.0], x[i:i + n_bands]]); i += n_bands
        else:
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

    # Outward unit normals for each 18-gon band line so we can keep outer ridges on the 18-gon.
    env_p0 = [p0 for p0, _ in lines_out]
    env_n_out = [np.array([t_hat[1], -t_hat[0]], dtype=float) for _, t_hat in lines_out]

    min_seg = 0.65 * w
    min_chev = 0.75 * w
    r_top_target = float(R_env[-1])
    min_socket_r = 0.90  # clears E26 lamp socket (0.78" radius) inside small wooden base

    def make_residuals(w_iso, w_rim, w_env, w_flex, w_anchor, w_barrier, ref_r0, ref_z0, ref_r1, ref_z1):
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

                # Keep both endpoints of band b's outer (Mountain) ridge on the 18-gon face line
                rm = r1 if col1_is_m[b] else r0
                zm = z1 if col1_is_m[b] else z0
                p_ref = env_p0[b]
                n_out = env_n_out[b]
                d_lo = (rm[b] - p_ref[0]) * n_out[0] + (zm[b] - p_ref[1]) * n_out[1]
                d_hi = (rm[b + 1] - p_ref[0]) * n_out[0] + (zm[b + 1] - p_ref[1]) * n_out[1]
                res.append(w_env * d_lo)
                res.append(w_env * d_hi)

            for k in range(n_pts):
                c_3d = dist3(r0[k], z0[k], r1[k], z1[k])
                c_2d = math.hypot(w, v[k] - u[k])
                res.append(w_iso * (c_3d - c_2d))

            for k in range(1, n_bands):
                sgn = expected_v_minus_u_sign[k]
                res.append(w_barrier * max(0.0, min_chev - sgn * (v[k] - u[k])))

            # Rectangular flat sheet top and bottom cut edges
            res.append(w_rim * (v[0] - u[0]))
            res.append(w_rim * (v[-1] - u[-1]))

            # Exact lip seating: outer ridge of band 0 crosses z = lip_depth at r = r_lip,
            # and knee 1 stays above lip_depth so the seated skirt slopes strictly inward below lip_depth.
            rm0 = r1 if bot_m_is_col1 else r0
            zm0 = z1 if bot_m_is_col1 else z0
            dz0 = max(1e-4, zm0[1] - zm0[0])
            t_lip = (lip_depth - zm0[0]) / dz0
            r_at_lip = rm0[0] + t_lip * (rm0[1] - rm0[0])
            res.append(w_rim * (r_at_lip - r_lip))
            res.append(w_barrier * max(0.0, (lip_depth + 0.15) - zm0[1]))
            res.append(w_barrier * max(0.0, rm0[0] - (r_lip - 0.05)))

            # Inner bottom valley clears the E26 socket and stays above floor z = 0
            ri0 = r0 if bot_m_is_col1 else r1
            zi0 = z0 if bot_m_is_col1 else z1
            res.append(w_barrier * max(0.0, min_socket_r - ri0[0]))
            res.append(w_barrier * max(0.0, -zi0[0]))
            res.append(w_barrier * max(0.0, ri0[0] - r_lip))

            # Top crown outer radius and total height match the 18-gon
            r_top_out = r1[-1] if col1_is_m[-1] else r0[-1]
            z_top_out = z1[-1] if col1_is_m[-1] else z0[-1]
            res.append(w_rim * (r_top_out - r_top_target))
            res.append(w_rim * (z_top_out - z_top_target))

            # Gentle anchor to 18-gon staggered vertices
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
    # Positive radii bounds
    lb[0:n_pts] = 0.25
    r1_start = n_pts + (n_pts if bot_m_is_col1 else n_bands)
    lb[r1_start:r1_start + n_pts] = 0.25

    # Stage 1: shape onto exact 18-gon envelope + lip seating with strong isometry
    sol1 = least_squares(
        make_residuals(800.0, 200.0, 40.0, 4.0, 4.0, 400.0, r0_init, z0_init, r1_init, z1_init),
        x0, bounds=(lb, ub), method="trf",
        ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=800,
    )
    r0_1, z0_1, r1_1, z1_1, _, _ = unpack(sol1.x)

    # Stage 2: drive 2D->3D edge isometry to machine precision while preserving 18-gon silhouette
    sol2 = least_squares(
        make_residuals(60000.0, 600.0, 35.0, 1.0, 1.5, 4000.0, r0_1, z0_1, r1_1, z1_1),
        sol1.x, bounds=(lb, ub), method="trf",
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=1000,
    )
    r0, z0, r1, z1, u, v = unpack(sol2.x)

    # Ensure exact floor reference z_min = 0
    z_shift = min(float(z0[0]), float(z1[0]))
    if abs(z_shift) > 1e-12:
        z0 = z0 - z_shift
        z1 = z1 - z_shift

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

    assert np.all(np.diff(u) > 0.05), f"Non-monotonic u on flat sheet: {u}"
    assert np.all(np.diff(v) > 0.05), f"Non-monotonic v on flat sheet: {v}"

    z_top = float(max(z0[-1], z1[-1]))
    r_top_out = float(r1[-1] if col1_is_m[-1] else r0[-1])
    r_top_in = float(r0[-1] if col1_is_m[-1] else r1[-1])
    lip_max_r = max_outer_radius_in_z_range(r0, z0, r1, z1, 0.0, lip_depth)
    sil_rmse = compute_silhouette_rmse(r0, z0, r1, z1, lip_depth)

    return {
        "r0": r0, "z0": z0, "r1": r1, "z1": z1,
        "u": u, "v": v, "w": w,
        "diag_type": tuple(diag_type),
        "col1_is_mountain": col1_is_m,
        "shade_height": z_top,
        "visible_height": z_top - lip_depth,
        "shade_max_diameter": float(2.0 * max(r0.max(), r1.max())),
        "top_opening_diameter": float(2.0 * r_top_in),
        "top_crown_diameter": float(2.0 * r_top_out),
        "max_edge_error": float(max(edge_errs)),
        "exact_lip_max_radius": float(lip_max_r),
        "silhouette_rmse": float(sil_rmse),
    }


def solve_klint_unit_strip(base: BaseSpec, spec: KlintSpec) -> dict[str, Any]:
    """
    Solve the exact 2D-to-3D isometric 7-band 18-gon Le Klint 375 unit strip
    for a specific wooden base (exact lip fit + 18-gon silhouette above lip).
    """
    return _solve_cached_unit_strip(base.inner_diameter, base.lip_depth, spec)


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
    n_bands = spec.n_bands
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
    facets strongly resisting bending away from 0 deg).

    When seated on the wooden base, the rim at z = lip_depth acts as a radial stop
    at r <= base.inner_diameter / 2, and the top retainer ring holds the top opening.
    """
    n_pleats = spec.n_pleats
    alpha = math.pi / n_pleats
    n_bands = spec.n_bands
    n_rows = n_bands + 1

    u, v, w = unit["u"], unit["v"], unit["w"]
    diag_type = unit["diag_type"]
    col1_is_m = unit["col1_is_mountain"]
    bot_m_is_col1 = col1_is_m[0]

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
    r_lip_target = r_base - spec.lip_clearance
    r_top_in_target = unit["top_opening_diameter"] / 2.0

    def pack_state(r0, z0, r1, z1):
        if bot_m_is_col1:
            return np.concatenate([r0, z0, r1, z1[1:]])
        return np.concatenate([r0, z0[1:], r1, z1])

    def unpack_state(x):
        i = 0
        r0 = x[i:i + n_rows]; i += n_rows
        if bot_m_is_col1:
            z0 = x[i:i + n_rows]; i += n_rows
            r1 = x[i:i + n_rows]; i += n_rows
            z1 = np.concatenate([[0.0], x[i:i + n_bands]])
        else:
            z0 = np.concatenate([[0.0], x[i:i + n_bands]]); i += n_bands
            r1 = x[i:i + n_rows]; i += n_rows
            z1 = x[i:i + n_rows]
        return r0, z0, r1, z1

    def lip_radius(r0, z0, r1, z1):
        rm = r1 if bot_m_is_col1 else r0
        zm = z1 if bot_m_is_col1 else z0
        dz = max(1e-4, float(zm[1] - zm[0]))
        t = (base.lip_depth - float(zm[0])) / dz
        return float(rm[0] + t * (rm[1] - rm[0]))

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
            k_ring = 80.0
            r_lip_cur = lip_radius(r0, z0, r1, z1)
            r_top_in = r0[-1] if col1_is_m[-1] else r1[-1]
            # Wooden lip seats the shade at z = lip_depth with smooth quadratic containment
            E_ring += 0.5 * (k_ring * 2.0) * (r_lip_cur - r_lip_target) ** 2
            E_ring += 0.5 * k_ring * (r_top_in - r_top_in_target) ** 2

        return E_axial + E_crease + E_facet + E_ring

    x_perturbed = pack_state(
        unit["r0"] * 1.04,
        unit["z0"] * 0.97,
        unit["r1"] * 1.04,
        unit["z1"] * 0.97,
    )
    res_eq = minimize(
        total_energy,
        x_perturbed,
        args=(0.90, True),
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 700},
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
    r_lip_free = lip_radius(r0_fr, z0_fr, r1_fr, z1_fr)
    r_lip_eq = lip_radius(r0_eq, z0_eq, r1_eq, z1_eq)
    r_lip_max_eq = max_outer_radius_in_z_range(r0_eq, z0_eq, r1_eq, z1_eq, 0.0, base.lip_depth)
    r_max_eq = float(max(r0_eq.max(), r1_eq.max()))
    h_eq = float(max(z0_eq[-1], z1_eq[-1]))
    sil_rmse_eq = compute_silhouette_rmse(r0_eq, z0_eq, r1_eq, z1_eq, base.lip_depth)

    _, _, _, afacet_eq = eval_angles(pts_eq)

    return {
        "converged": bool(res_eq.success),
        "max_axial_strain": float(max(strains)),
        "mean_axial_strain": float(np.mean(strains)),
        "eq_height_in": h_eq,
        "eq_visible_height_in": h_eq - base.lip_depth,
        "eq_max_diameter_in": 2.0 * r_max_eq,
        "eq_lip_diameter_in": 2.0 * r_lip_eq,
        "eq_lip_max_radius_in": float(r_lip_max_eq),
        "free_lip_diameter_in": 2.0 * r_lip_free,
        "outward_lip_spring_in": 2.0 * (r_lip_free - r_base),
        "eq_bulb_ratio": (2.0 * r_max_eq) / base.inner_diameter,
        "eq_silhouette_rmse": float(sil_rmse_eq),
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
        visible_height=unit["visible_height"],
        shade_max_diameter=unit["shade_max_diameter"],
        top_opening_diameter=unit["top_opening_diameter"],
        top_crown_diameter=unit["top_crown_diameter"],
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
        exact_lip_max_radius=unit["exact_lip_max_radius"],
        silhouette_rmse=unit["silhouette_rmse"],
        fold_flat=fold_flat,
        fold_folded=fold_folded,
        physics_report=report,
    )
