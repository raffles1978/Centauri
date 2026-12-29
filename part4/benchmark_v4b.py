"""
benchmark_v4b.py - Part 4b benchmarks: real JPL DE440 ephemerides + DE440 lunar PA libration with the
Part 4a body-fixed GRAIL 50x50 stretched spherical lunar sub-grid.

Outputs benchmark_v4b_results.json and plot_data_v4b.npz (series for make_plot_v4b.py).

Sections
  0. Kernel / ephemeris / orientation verification (Earth-Moon distance over an anomalistic month,
     PA rotation orthonormality, sub-Earth libration, PA vs ME, GRGM1200A frame statement).
  1. Force-model magnitudes (Earth tide, Sun tide, Earth J2, SRP, GRAIL residual, Venus, Jupiter) and
     why a static CR3BP rotating-frame cislunar grid breaks under DE440.
  A. 24 h, 100 km polar LLO at lunar perigee (24 Dec 2026) and apogee (7 Jan 2027): real-ephemeris
     effects (DE440+PA vs libration-locked Moon vs frozen PA vs circular Earth-Moon) and fixed-RK4
     (4,000 steps) accuracy of the unchanged Part 4a shells vs the direct GRAIL 50x50 DOP853 reference.
  B. Real-DE440 lunar flyby, ~175 km perilune, 30,000 km -> perilune -> 30,000 km, fixed RK4 8,000 steps.
  C. Part 3 L2 southern halo mapped into DE440 (instantaneous pulsating-rotating transform), 14.70 d.
  D. End-to-end swarm runtime in DE440 (ms per 100 RK4 steps, M = 1, 200, 1000), with breakdown.

Run:  PYTHONPATH=. .venv/bin/python benchmark_v4b.py
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from multiprocessing import get_context

import numpy as np
import spiceypy as sp
from scipy.optimize import minimize_scalar

import pilot_field_v3 as v3
import pilot_field_v4a as v4a
import pilot_field_v4b as b

HERE = os.path.dirname(os.path.abspath(__file__))
MU = v3.MU
NSAMP_LLO = 401
T24 = 86400.0

SHELLS = {
    "sph32_tri_f64": dict(dims=(32, 91, 180), order=1, dtype="float64"),
    "sph32_cub_f64": dict(dims=(32, 91, 180), order=3, dtype="float64"),
    "sph32_tri_f32": dict(dims=(32, 91, 180), order=1, dtype="float32"),
    "sph32_cub_f32": dict(dims=(32, 91, 180), order=3, dtype="float32"),
    "sph48_cub_f32": dict(dims=(48, 121, 240), order=3, dtype="float32"),
}


def label_of(key):
    if key == "direct":
        return "Direct GRAIL 50x50 (RK4 floor)"
    s = SHELLS[key]
    o = "trilinear" if s["order"] == 1 else "tricubic"
    return "Nested spherical (%d, %d, %d) %s%s" % (*s["dims"], o, " float32" if s["dtype"] == "float32" else "")


# ------------------------------------------------------------------ epochs
def em_distance(et):
    return float(np.linalg.norm(b.EPH.moon_state_wrt_earth(et)[0]))


def find_apsides(utc_lo, utc_hi, n=4000):
    lo, hi = sp.str2et(utc_lo), sp.str2et(utc_hi)
    ts = np.linspace(lo, hi, n)
    d = np.array([em_distance(t) for t in ts])
    out = {"perigee": [], "apogee": []}
    for i in range(1, n - 1):
        if d[i] < d[i - 1] and d[i] < d[i + 1]:
            r = minimize_scalar(em_distance, bracket=(ts[i - 1], ts[i]), method="brent",
                                options={"xtol": 1e-6})
            out["perigee"].append((float(r.x), float(r.fun)))
        if d[i] > d[i - 1] and d[i] > d[i + 1]:
            r = minimize_scalar(lambda t: -em_distance(t), bracket=(ts[i - 1], ts[i]),
                                method="brent", options={"xtol": 1e-6})
            out["apogee"].append((float(r.x), float(-r.fun)))
    return ts, d, out


# ------------------------------------------------------------------ initial conditions
def llo_ic(et, alt_km=100.0):
    """Circular 100 km polar orbit in the Moon PA frame (start on the PA x-axis, velocity toward +z_PA),
    converted to Moon-centred ICRF position/velocity with the DE440 PA state transformation."""
    r = b.R_REF_KM + alt_km
    r_pa = np.array([r, 0.0, 0.0])
    v_pa = np.array([0.0, 0.0, np.sqrt(b.GM_MOON / r)])
    rp, vp = b.pa_to_icrf_state(et, r_pa, v_pa)
    return np.concatenate([rp, vp])


def flyby_ic(et, rp_km, ra_km=30000.0, inc_deg=60.0, raan_deg=30.0):
    """Moon-centred ellipse defined in the PA frame at epoch, apoapsis 30,000 km, perilune on the Earth side."""
    rp, ra = rp_km, ra_km
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    i, O = np.radians([inc_deg, raan_deg])
    w = np.pi
    P = np.array([np.cos(O) * np.cos(w) - np.sin(O) * np.sin(w) * np.cos(i),
                  np.sin(O) * np.cos(w) + np.cos(O) * np.sin(w) * np.cos(i), np.sin(w) * np.sin(i)])
    Q = np.array([-np.cos(O) * np.sin(w) - np.sin(O) * np.cos(w) * np.cos(i),
                  -np.sin(O) * np.sin(w) + np.cos(O) * np.cos(w) * np.cos(i), np.cos(w) * np.sin(i)])
    pos = -ra * P
    vv = np.sqrt(b.GM_MOON / a)
    vel = -vv * (e + np.cos(np.pi)) * Q / np.sqrt(1 - e * e)
    rp_, vp_ = b.pa_to_icrf_state(et, pos, vel)
    Tp = 2 * np.pi * np.sqrt(a ** 3 / b.GM_MOON)
    return np.concatenate([rp_, vp_]), Tp


HALO = np.array([1.1769545000945436, 0.0, -0.06, 0.0, -0.1737283241978403, 0.0])
HALO_T_TU = 3.3855427265563938
F_MOON = b.GM_MOON / (b.GM_EARTH + b.GM_MOON)


def halo_ic(et, scale="instantaneous"):
    """Map the CR3BP barycentric rotating-frame halo state into Moon-centred ICRF with the instantaneous
    geometric Earth-Moon rotating frame. 'instantaneous': pulsating (lengths x D/LU, rotating-frame
    velocities x D/LU, plus the pulsation term q * dD/dt); 'mean': lengths x 1 LU (no pulsation).
    Frame rotation uses the instantaneous angular velocity r x v / D^2."""
    rm, vm = b.EPH.moon_state_wrt_earth(et)
    D = np.linalg.norm(rm)
    x = rm / D
    hv = np.cross(rm, vm)
    z = hv / np.linalg.norm(hv)
    y = np.cross(z, x)
    C = np.stack([x, y, z], axis=1)
    DD = D if scale == "instantaneous" else b.LU_KM
    rb = C @ (HALO[:3] * DD)
    vb = C @ (HALO[3:] * DD / b.TU_S) + np.cross(hv / D ** 2, rb)
    if scale == "instantaneous":
        vb = vb + np.dot(rm, vm) / D * (C @ HALO[:3])
    r = rb - (1.0 - F_MOON) * rm
    v = vb - (1.0 - F_MOON) * vm
    return np.concatenate([r, v])


def circular_em(et, radius=b.LU_KM):
    """Circular Earth-Moon model: Earth circles the Moon at 'radius' in the instantaneous orbital plane,
    starting in the real Earth direction at epoch, at the CR3BP mean motion."""
    G, D = b.geo_frame(et)
    n = math.sqrt((b.GM_EARTH + b.GM_MOON) / b.LU_KM ** 3)
    return dict(u=-G[0], w=-G[1], n=n, radius=radius)


# ------------------------------------------------------------------ helpers
def stats_m(Y, ref):
    d = np.linalg.norm(Y[:, :3] - ref[:, :3], axis=1) * 1000.0
    return {"end_m": float(d[-1]), "rms_m": float(np.sqrt(np.mean(d ** 2))), "max_m": float(d.max())}, d


def moon_radius(Y):
    return np.linalg.norm(Y[:, :3], axis=1)


def geo_coords(et0, ts, Y):
    """Position in the instantaneous geometric Earth-Moon rotating frame, nondimensionalised by the
    instantaneous Earth-Moon distance (pulsating coordinates), barycentric."""
    out = np.empty((len(ts), 3))
    for k, t in enumerate(ts):
        et = et0 + t
        G, D = b.geo_frame(et)
        rm = b.EPH.moon_state_wrt_earth(et)[0]
        rb = Y[k, :3] + (1.0 - F_MOON) * rm
        out[k] = (G @ rb) / D
    return out


# ------------------------------------------------------------------ parallel jobs
G = {}


def worker(job):
    kind = job["kind"]
    traj = job["traj"]
    T = G[traj]
    t0 = time.perf_counter()
    if kind == "ref":
        dyn = b.DE440Dynamics(None, b.Options(**job.get("opt", {})), T["et0"], circular=T.get("circular"),
                              frozen_R=T.get("frozen_R"))
        Y, nfev = b.dop853(dyn, T["s0"], T["T"], T["ts"], rtol=job.get("rtol", 1e-12), atol=job.get("atol", 1e-9))
        return {**job, "Y": Y, "nfev": int(nfev), "wall_s": time.perf_counter() - t0}
    if kind == "rk4":
        key = job["model"]
        lunar = None if key == "direct" else G["shells"][key]
        dyn = b.DE440Dynamics(lunar, b.Options(**job.get("opt", {})), T["et0"], circular=T.get("circular"),
                              frozen_R=T.get("frozen_R"))
        Y = b.rk4_propagate(dyn, T["s0"], T["T"], job["steps"], len(T["ts"]))
        return {**job, "Y": Y[:, :, 0], "wall_s": time.perf_counter() - t0}
    raise ValueError(kind)


# ------------------------------------------------------------------ main
def main():
    t_start = time.perf_counter()
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "platform": platform.platform(),
           "numpy": np.__version__, "spiceypy": sp.__version__}
    plot = {}

    # ============================================================ 0. verification
    kern = {k: {"file": "data/" + fn, "url": url, "bytes": os.path.getsize(os.path.join(b.DATA, fn))}
            for k, (fn, url) in b.KERNELS.items()}
    ts, d, aps = find_apsides("2026-12-01T00:00:00", "2027-01-25T00:00:00")
    per = aps["perigee"][0]
    apo = [a for a in aps["apogee"] if a[0] > per[0]][0]
    apo_before = [a for a in aps["apogee"] if a[0] < per[0]][-1]
    month = (ts >= apo_before[0]) & (ts <= aps["perigee"][1][0])
    dmin, dmax = float(d[month].min()), float(d[month].max())
    # orientation checks
    orth = 0.0
    dets = []
    lon, lat, sep = [], [], []
    for e in ts[month]:
        R = b.EPH.get(e)[2]
        orth = max(orth, float(np.abs(R.T @ R - np.eye(3)).max()))
        dets.append(float(np.linalg.det(R)))
        lo_, la_ = b.sub_earth_lonlat(e)
        lon.append(lo_)
        lat.append(la_)
        RE = b.EPH.get(e)[0]
        p = R @ RE
        sep.append(math.degrees(math.acos(np.clip(p[0] / np.linalg.norm(p), -1, 1))))
    lon, lat, sep = np.array(lon), np.array(lat), np.array(sep)
    Rpame = np.array(sp.pxform("MOON_PA", "MOON_ME", per[0]))
    pa_me = math.degrees(math.acos(np.clip((np.trace(Rpame) - 1) / 2, -1, 1)))
    lbl = open(os.path.join(b.DATA, "gggrx_1200a_sha.lbl")).read()
    fk = open(os.path.join(b.DATA, b.KERNELS["fk"][0])).read()
    ver = {
        "kernels": kern,
        "earth_moon_distance": {
            "window": "2026-12-01 to 2027-01-25 (TDB)",
            "perigees": [{"utc_tdb": sp.et2utc(t, "ISOC", 0), "km": x} for t, x in aps["perigee"]],
            "apogees": [{"utc_tdb": sp.et2utc(t, "ISOC", 0), "km": x} for t, x in aps["apogee"]],
            "anomalistic_month_days": (aps["perigee"][1][0] - per[0]) / 86400.0,
            "min_km_over_month": dmin, "max_km_over_month": dmax,
            "peak_to_peak_pct_of_min": (dmax - dmin) / dmin * 100.0,
            "peak_to_peak_pct_of_mean_LU": (dmax - dmin) / b.LU_KM * 100.0,
            "range_over_LU": [dmin / b.LU_KM, dmax / b.LU_KM],
        },
        "orientation": {
            "frame": "MOON_PA (alias of MOON_PA_DE440, from moon_pa_de440_200625.bpc)",
            "fk_defines_MOON_PA_alias": "MOON_PA                     MOON_PA_DE440        FIXED  31000" in fk,
            "max_orthonormality_error": orth,
            "det_range": [min(dets), max(dets)],
            "sub_earth_longitude_deg": [float(lon.min()), float(lon.max())],
            "sub_earth_latitude_deg": [float(lat.min()), float(lat.max())],
            "angle_between_plus_x_PA_and_sub_earth_direction_deg": [float(sep.min()), float(sep.max())],
            "pa_vs_me_rotation_deg": pa_me,
        },
        "grail_frame": {
            "label_statement": "The planetary ephemeris used is de430 and defines the lunar body-fixed "
                               "coordinate system in the principal axes frame.",
            "label_says_principal_axes": "principal axes frame" in lbl,
            "note": "GRGM1200A is referenced to the DE430 PA frame; DE440 PA differs from DE430 PA only at "
                    "the sub-arcsecond level, negligible next to grid interpolation errors of metres.",
        },
        "constants": {"GM_earth_km3_s2": b.GM_EARTH, "GM_moon_km3_s2": b.GM_MOON, "GM_sun_km3_s2": b.GM_SUN,
                      "LU_km": b.LU_KM, "TU_s": b.TU_S},
    }
    out["verification"] = ver
    tt = (ts[month] - ts[month][0]) / 86400.0
    plot.update(month_t_days=tt, month_dist_km=d[month], month_lon=lon, month_lat=lat,
                month_t0_et=ts[month][0], perigee_et=per[0], apogee_et=apo[0])
    print("verification done", json.dumps(ver["earth_moon_distance"]["perigees"]), flush=True)

    ET_P, ET_A = per[0], apo[0]

    # ============================================================ 1. magnitudes + CR3BP grid breakdown
    mag = {}
    for name, et in (("perigee", ET_P), ("apogee", ET_A)):
        R = b.EPH.get(et)[2]
        r_pa = np.array([[b.R_REF_KM + 100.0, 0.0, 0.0]])
        r = r_pa @ R
        RE, RS, _, pole = b.EPH.get(et)
        lunar = b.LunarSH(50, 2)
        lp = np.stack(lunar.accel_pa(r_pa[:, 0], r_pa[:, 1], r_pa[:, 2]), axis=1)
        m = {
            "earth_monopole_tide_m_s2": float(np.linalg.norm(b.tidal(r, RE, b.GM_EARTH)) * 1e3),
            "sun_monopole_tide_m_s2": float(np.linalg.norm(b.tidal(r, RS, b.GM_SUN)) * 1e3),
            "earth_J2_differential_m_s2": float(np.linalg.norm(b.j2_accel(r - RE, pole) - b.j2_accel(-RE[None], pole)) * 1e3),
            "srp_m_s2": float(P0 := b.P0_SRP * b.CR_A_M * 1e-3 * 1e3),
            "grail_n>=2_m_s2": float(np.linalg.norm(lp) * 1e3),
            "moon_monopole_m_s2": float(b.GM_MOON / (b.R_REF_KM + 100.0) ** 2 * 1e3),
        }
        for body, gm in (("VENUS", b.GM_VENUS), ("JUPITER BARYCENTER", b.GM_JUPITER), ("MARS BARYCENTER", b.GM_MARS_SYS)):
            m[body.split()[0].lower() + "_tide_m_s2"] = float(np.linalg.norm(b.tidal(r, b.EPH.extra(et, body), gm)) * 1e3)
        mag[name] = m
    # Earth J2 pole tilt
    pole_e = b.EPH.get(ET_P)[3]
    mag["earth_pole_icrf"] = pole_e.tolist()
    mag["earth_pole_tilt_from_icrf_z_deg"] = math.degrees(math.acos(pole_e[2]))
    out["force_magnitudes_100km_LLO"] = mag

    # CR3BP static rotating-frame grid breakdown
    xl2 = v3.lagrange_l2()
    l2_moon = xl2 - (1.0 - MU)
    dp, da = per[1], apo[1]
    breakdown = {
        "L2_distance_from_moon_LU": l2_moon,
        "L2_distance_from_moon_km_at_perigee": l2_moon * dp,
        "L2_distance_from_moon_km_at_apogee": l2_moon * da,
        "L2_shift_perigee_to_apogee_km": l2_moon * (da - dp),
        "earth_position_offset_vs_CR3BP_LU_at_perigee_km": b.LU_KM - dp,
        "earth_position_offset_vs_CR3BP_LU_at_apogee_km": da - b.LU_KM,
    }
    # acceleration error of a static rotating-frame cislunar grid: compare the real Earth+centrifugal
    # environment in mean-scaled rotating coordinates with the CR3BP field.
    og = b.OuterCislunarRotatingGrid(64)
    errs = {}
    for name, et in (("perigee", ET_P), ("apogee", ET_A)):
        Gf, D = b.geo_frame(et)
        # sample points on the L2 halo region: CR3BP coords around L2
        pts_rot = np.array([[xl2, 0, 0], [xl2, 0.1, 0], [1.05, 0, 0.05], [0.5, 0.3, 0.1], [1.1, -0.2, -0.06]])
        rm = b.EPH.moon_state_wrt_earth(et)[0]
        rows = {}
        for mode in ("mean", "scaled"):
            s = b.LU_KM if mode == "mean" else D
            rb = (pts_rot - np.array([1 - F_MOON, 0, 0])) * s          # barycentric -> Moon-relative rot coords
            r_i = rb @ Gf                                               # ICRF Moon-relative
            # real Earth tidal + nothing else; compare Earth position
            RE = b.EPH.get(et)[0]
            a_real = b.tidal(r_i, RE, b.GM_EARTH)
            # CR3BP: Earth at (-mu,0,0) barycentric, i.e. Moon-relative rotating (-1, 0, 0)*scale
            RE_cr = (np.array([-1.0, 0, 0]) * s) @ Gf
            a_cr = b.tidal(r_i, RE_cr, b.GM_EARTH)
            if mode == "scaled":
                # pulsating normalisation: accelerations in nondim units scale; compare physical accel of
                # Earth gravity as seen by a point at the same pulsating coordinate
                pass
            err = np.linalg.norm(a_real - a_cr, axis=1) * 1e3
            rows[mode] = {"earth_gravity_error_m_s2": err.tolist(),
                          "earth_gravity_error_over_lunar_residual_at_L2": None}
        errs[name] = rows
        # lunar residual magnitude near L2
        rl2 = ((np.array([[xl2, 0, 0]]) - np.array([1 - F_MOON, 0, 0])) * D) @ Gf
        R = b.EPH.get(et)[2]
        rp = rl2 @ R.T
        lp = np.stack(b.LunarSH(50, 2).accel_pa(rp[:, 0], rp[:, 1], rp[:, 2]), axis=1)
        errs[name]["grail_residual_at_L2_m_s2"] = float(np.linalg.norm(lp) * 1e3)
    breakdown["static_rotating_grid_earth_term"] = errs
    breakdown["explanation"] = (
        "A CR3BP rotating-frame grid is built for a fixed Earth-Moon distance LU = 384400 km and a Moon fixed "
        "in the rotating frame. Under DE440 the Earth-Moon distance breathes between %.0f and %.0f km, so in "
        "mean-scaled rotating coordinates the Earth sits %.0f km inside / %.0f km outside its CR3BP position, "
        "and L2 moves by %.0f km between perigee and apogee. The lunar PA frame also librates by up to ~8 deg "
        "relative to the Earth-Moon line, so the lunar field is not static in the rotating frame either. The "
        "body-fixed lunar shell stores the field in PA coordinates, where it is exactly static (apart from "
        "solid-body tides, neglected here as in Part 4a); breathing and libration enter only through the "
        "analytical Earth/Sun terms and the exact rotation R(t)."
        % (dp, da, b.LU_KM - dp, da - b.LU_KM, l2_moon * (da - dp)))
    out["cr3bp_rotating_grid_breakdown"] = breakdown
    print("magnitudes done", flush=True)

    # ============================================================ trajectories setup
    s_p = llo_ic(ET_P)
    s_a = llo_ic(ET_A)
    tsL = np.linspace(0, T24, NSAMP_LLO)
    G["A1"] = dict(et0=ET_P, s0=s_p, T=T24, ts=tsL, frozen_R=b.EPH.get(ET_P)[2], circular=circular_em(ET_P))
    G["A2"] = dict(et0=ET_A, s0=s_a, T=T24, ts=tsL, frozen_R=b.EPH.get(ET_A)[2], circular=circular_em(ET_A))
    G["A1c"] = dict(G["A1"], circular=circular_em(ET_P, em_distance(ET_P)))
    G["A2c"] = dict(G["A2"], circular=circular_em(ET_A, em_distance(ET_A)))

    # flyby: tune design perilune to get ~175 km altitude
    dyn_ref_cache = {}

    def flyby_alt(rp):
        s0, Tp = flyby_ic(ET_P, rp)
        dyn = b.DE440Dynamics(None, b.Options(), ET_P)
        Y, _ = b.dop853(dyn, s0, Tp, np.linspace(0, Tp, 1001), rtol=1e-11, atol=1e-8)
        return float(moon_radius(Y).min() - b.R_REF_KM), s0, Tp
    lo_, hi_ = 2600.0, 2800.0
    for _ in range(12):
        mid = 0.5 * (lo_ + hi_)
        alt, s_b, TB = flyby_alt(mid)
        if alt < 175.0:
            lo_ = mid
        else:
            hi_ = mid
    alt_b, s_b, TB = flyby_alt(mid)
    tsB = np.linspace(0, TB, 801)
    G["B"] = dict(et0=ET_P, s0=s_b, T=TB, ts=tsB, frozen_R=b.EPH.get(ET_P)[2])
    print("flyby design rp %.1f km, perilune alt %.2f km, duration %.2f h" % (mid, alt_b, TB / 3600), flush=True)

    TH = HALO_T_TU * b.TU_S
    tsC = np.linspace(0, TH, 601)
    G["C1"] = dict(et0=ET_P, s0=halo_ic(ET_P, "instantaneous"), T=TH, ts=tsC, frozen_R=b.EPH.get(ET_P)[2],
                   circular=circular_em(ET_P))
    G["C2"] = dict(et0=ET_A, s0=halo_ic(ET_A, "instantaneous"), T=TH, ts=tsC, frozen_R=b.EPH.get(ET_A)[2],
                   circular=circular_em(ET_A))
    G["C1m"] = dict(G["C1"], s0=halo_ic(ET_P, "mean"))
    G["C2m"] = dict(G["C2"], s0=halo_ic(ET_A, "mean"))

    # shells (built once in the parent; workers inherit via fork)
    shells = {}
    shell_info = {}
    for k, spec in SHELLS.items():
        shells[k] = b.BodyFixedShell(**spec)
        shell_info[k] = {"label": label_of(k), **spec, "dims": list(spec["dims"]),
                         "build_s": float(shells[k].build_s),
                         "memory_MB_float64": float(shells[k].memory_MB(8)),
                         "memory_MB_float32": float(shells[k].memory_MB(4))}
    G["shells"] = shells
    out["shells"] = shell_info
    print("shells built", flush=True)

    jobs = []
    phys = {"full": {}, "locked": {"libration": "locked"}, "frozen_pa": {"libration": "frozen"},
            "circular_LU": {"em_model": "circular", "libration": "locked"},
            "circular_LU_pa": {"em_model": "circular"}}
    for tr in ("A1", "A2"):
        jobs.append(dict(kind="ref", traj=tr, tag="ref"))
        for pk, po in phys.items():
            jobs.append(dict(kind="ref", traj=tr, tag="phys_" + pk, opt=po))
            jobs.append(dict(kind="rk4", traj=tr, tag="physrk4_" + pk, opt=po, model="direct", steps=4000))
        for tr2, pk in ((tr + "c", "circular_instant_radius"),):
            jobs.append(dict(kind="ref", traj=tr2, tag="phys_" + pk, opt={"em_model": "circular", "libration": "locked"}))
        for key in ["direct"] + list(SHELLS):
            jobs.append(dict(kind="rk4", traj=tr, tag="acc_" + key, model=key, steps=4000))
    jobs.append(dict(kind="ref", traj="B", tag="ref"))
    for key in ["direct"] + list(SHELLS):
        jobs.append(dict(kind="rk4", traj="B", tag="acc_" + key, model=key, steps=8000))
    for tr in ("C1", "C2", "C1m", "C2m"):
        jobs.append(dict(kind="ref", traj=tr, tag="ref"))
    for tr in ("C1", "C2"):
        jobs.append(dict(kind="ref", traj=tr, tag="phys_circular_LU", opt={"em_model": "circular", "libration": "locked"}))
        for key in ("direct", "sph32_tri_f32", "sph32_cub_f32", "sph48_cub_f32"):
            jobs.append(dict(kind="rk4", traj=tr, tag="acc_" + key, model=key, steps=3000))

    ctx = get_context("fork")
    results = {}
    with ctx.Pool(7) as pool:
        for res in pool.imap_unordered(worker, jobs):
            results[(res["traj"], res["tag"])] = res
            print("done", res["traj"], res["tag"], "%.1f s" % res["wall_s"], flush=True)

    def Y_(tr, tag):
        return results[(tr, tag)]["Y"]

    # ============================================================ A
    trajA = {}
    for tr, name, et in (("A1", "perigee", ET_P), ("A2", "apogee", ET_A)):
        ref = Y_(tr, "ref")
        rr = moon_radius(ref)
        # revolutions
        info = {"epoch_utc_tdb": sp.et2utc(et, "ISOC", 0), "earth_moon_distance_km": em_distance(et),
                "state0_moon_centred_icrf_km_kms": G[tr]["s0"].tolist(),
                "moon_radius_range_km": [float(rr.min()), float(rr.max())],
                "altitude_range_km": [float(rr.min() - b.R_REF_KM), float(rr.max() - b.R_REF_KM)],
                "reference": "direct GRAIL 50x50 + DE440 + PA, DOP853 rtol 1e-12 atol 1e-9, nfev %d"
                             % results[(tr, "ref")]["nfev"]}
        ph = {}
        base = Y_(tr, "phys_full")
        for pk in list(phys) + ["circular_instant_radius"]:
            tr2 = tr + "c" if pk == "circular_instant_radius" else tr
            Yp = Y_(tr2, "phys_" + pk)
            st, dd = stats_m(Yp, base)
            skr, _ = stats_m(Y_(tr2, "physrk4_" + pk), Yp) if (tr2, "physrk4_" + pk) in results else ({}, None)
            ph[pk] = {"vs_full_de440_pa": st, "rk4_4000_vs_own_dop853": skr}
            plot["%s_phys_%s" % (tr, pk)] = dd
        info["real_ephemeris_effects"] = ph
        rows = []
        for key in ["direct"] + list(SHELLS):
            Yk = Y_(tr, "acc_" + key)
            st, dd = stats_m(Yk, ref)
            row = {"label": label_of(key), "model": key, **st, "rk4_steps": 4000,
                   "propagate_s": results[(tr, "acc_" + key)]["wall_s"]}
            if key != "direct":
                row.update({k2: shell_info[key][k2] for k2 in ("memory_MB_float32", "memory_MB_float64", "build_s")})
            rows.append(row)
            plot["%s_err_%s" % (tr, key)] = dd
        info["accuracy_rk4_4000"] = rows
        trajA[name] = info
        plot["%s_t_h" % tr] = tsL / 3600.0
        plot["%s_alt_km" % tr] = rr - b.R_REF_KM
    out["trajectory_A"] = {
        "description": "24 h, 100 km polar LLO (orbit plane contains the PA pole, start on the PA +x axis), "
                       "defined in the Moon PA frame at epoch and mapped to Moon-centred ICRF with sxform.",
        **trajA}

    # ============================================================ B
    refB = Y_("B", "ref")
    rrB = moon_radius(refB)
    cross = np.where(np.diff(np.sign(rrB - b.R_MAX_KM)))[0]
    infoB = {"description": "Real-DE440 lunar flyby starting at 30,000 km (apoapsis of a PA-frame ellipse, "
                            "inclination 60 deg, RAAN 30 deg, Earth-side perilune), epoch = lunar perigee",
             "design_perilune_radius_km": mid, "state0": s_b.tolist(), "duration_h": TB / 3600.0,
             "perilune_altitude_km": float(rrB.min() - b.R_REF_KM),
             "perilune_time_h": float(tsB[rrB.argmin()] / 3600.0),
             "start_moon_distance_km": float(rrB[0]), "end_moon_distance_km": float(rrB[-1]),
             "r_max_crossing_times_h": [float(tsB[c] / 3600.0) for c in cross]}
    rows = []
    for key in ["direct"] + list(SHELLS):
        st, dd = stats_m(Y_("B", "acc_" + key), refB)
        rows.append({"label": label_of(key), "model": key, **st, "rk4_steps": 8000})
        plot["B_err_" + key] = dd
    infoB["accuracy_rk4_8000"] = rows
    out["trajectory_B"] = infoB
    plot["B_t_h"] = tsB / 3600.0
    plot["B_alt_km"] = rrB - b.R_REF_KM

    # ============================================================ C
    infoC = {"description": "Part 3 L2 southern halo mapped into real DE440 Moon-centred ICRF with the "
                            "instantaneous pulsating-rotating transform; propagated one halo period (%.3f d)"
                            % (TH / 86400.0), "period_days": TH / 86400.0}
    # CR3BP halo reference in pulsating rotating coordinates
    fcr = v3.direct_accel(v3.PURE)

    def rhs_cr(t, s):
        ax, ay, az = fcr(np.array([s[0]]), np.array([s[1]]), np.array([s[2]]), t)
        return [s[3], s[4], s[5], ax[0] + 2 * s[4], ay[0] - 2 * s[3], az[0]]
    from scipy.integrate import solve_ivp
    sol = solve_ivp(rhs_cr, (0, HALO_T_TU), HALO, method="DOP853", rtol=1e-12, atol=1e-13,
                    t_eval=np.linspace(0, HALO_T_TU, 601))
    Ycr = sol.y.T
    plot["C_cr3bp_rot"] = Ycr[:, :3]
    for tr, name in (("C1", "start_at_perigee"), ("C2", "start_at_apogee"),
                     ("C1m", "start_at_perigee_mean_scale_mapping"), ("C2m", "start_at_apogee_mean_scale_mapping")):
        ref = Y_(tr, "ref")
        et0 = G[tr]["et0"]
        rr = moon_radius(ref)
        q = geo_coords(et0, tsC, ref)
        dev = np.linalg.norm(q - Ycr[:, :3], axis=1) * 1.0
        dist_dev_km = np.array([dev[k] * b.geo_frame(et0 + t)[1] for k, t in enumerate(tsC)])
        c = {"epoch_utc_tdb": sp.et2utc(et0, "ISOC", 0), "state0": G[tr]["s0"].tolist(),
             "moon_distance_range_km": [float(rr.min()), float(rr.max())],
             "deviation_from_cr3bp_halo_in_pulsating_rotating_frame": {
                 "rms_km": float(np.sqrt(np.mean(dist_dev_km ** 2))), "max_km": float(dist_dev_km.max()),
                 "end_km": float(dist_dev_km[-1])},
             "z_range_km_icrf": [float(ref[:, 2].min()), float(ref[:, 2].max())]}
        if (tr, "phys_circular_LU") in results:
            Yc = Y_(tr, "phys_circular_LU")
            st, dd = stats_m(Yc, ref)
            c["circular_LU_earth_moon_locked_vs_de440"] = st
            qc = geo_coords_circular(et0, tsC, Yc, G[tr]["circular"])
            devc = np.linalg.norm(qc - Ycr[:, :3], axis=1) * b.LU_KM
            c["circular_model_deviation_from_cr3bp_halo"] = {"rms_km": float(np.sqrt(np.mean(devc ** 2))),
                                                             "max_km": float(devc.max())}
            rc = moon_radius(Yc)
            c["circular_model_moon_distance_range_km"] = [float(rc.min()), float(rc.max())]
            plot[tr + "_circ_moon_km"] = rc
            plot[tr + "_circ_q"] = qc
        rows = []
        for key in ("direct", "sph32_tri_f32", "sph32_cub_f32", "sph48_cub_f32"):
            if (tr, "acc_" + key) in results:
                st, dd = stats_m(Y_(tr, "acc_" + key), ref)
                rows.append({"label": label_of(key), "model": key, **st, "rk4_steps": 3000})
                plot["%s_err_%s" % (tr, key)] = dd
        if rows:
            c["accuracy_rk4_3000"] = rows
        # fraction of time inside shell
        c["min_moon_distance_km"] = float(rr.min())
        infoC[name] = c
        plot[tr + "_moon_km"] = rr
        plot[tr + "_q"] = q
        plot[tr + "_dev_km"] = dist_dev_km
    plot["C_t_days"] = tsC / 86400.0
    out["trajectory_C"] = infoC

    # ============================================================ D runtime
    out["runtime"] = runtime_scaling(ET_P, shells)
    out["total_seconds"] = time.perf_counter() - t_start
    with open(os.path.join(HERE, "benchmark_v4b_results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    np.savez(os.path.join(HERE, "plot_data_v4b.npz"), **plot)
    print("total %.1f s" % out["total_seconds"], flush=True)


def geo_coords_circular(et0, ts, Y, c):
    """Pulsating-rotating coordinates for the circular model (constant distance = c['radius'])."""
    out = np.empty((len(ts), 3))
    for k, t in enumerate(ts):
        a = c["n"] * t
        # Earth relative to Moon
        RE = c["radius"] * (math.cos(a) * c["u"] + math.sin(a) * c["w"])
        x = -RE / np.linalg.norm(RE)
        z = np.cross(c["u"], c["w"])
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        Gf = np.stack([x, y, z])
        rb = Y[k, :3] - (1.0 - F_MOON) * RE
        out[k] = (Gf @ rb) / c["radius"]
    return out


def runtime_scaling(et, shells):
    rng = np.random.default_rng(7)
    Ms = (1, 200, 1000)

    def swarm(M):
        cols = []
        for k in range(M):
            cols.append(llo_ic_rand(et, rng))
        return np.array(cols).T.copy()

    models = {"direct_grail_L%d" % L: b.DE440Dynamics(None, b.Options(moon_L=L), et) for L in (20, 30, 50)}
    models["nested_spherical_trilinear_f32"] = b.DE440Dynamics(shells["sph32_tri_f32"], b.Options(), et)
    models["nested_spherical_tricubic_f32"] = b.DE440Dynamics(shells["sph32_cub_f32"], b.Options(), et)
    eph = b.EPH

    def eph_only(t, M):
        RE, RS, R, pole = eph._raw(et + t)
        X = np.array(sp.sxform("MOON_PA", "J2000", et + t))
        return R

    rows = {k: [] for k in models}
    over = []
    for M in Ms:
        S0 = swarm(M)
        # overhead: ephemeris + PA rotation + Earth pole per RHS call (4 calls per RK4 step)
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            for i in range(100):
                for frac in (0.0, 0.5, 0.5, 1.0):
                    eph_only(i * 20.0 + frac * 20.0, M)
            best = min(best, (time.perf_counter() - t0) * 1000)
        over.append({"M": M, "ms_per_100_rk4_steps": best})
        for name, dyn in models.items():
            S = S0.copy()
            for i in range(3):
                S = b.rk4_step(dyn, S, i * 20.0, 20.0)
            nsteps = 25 if (M < 1000 or not name.startswith("direct")) else 10
            best = float("inf")
            for _ in range(3):
                S = S0.copy()
                t0 = time.perf_counter()
                for i in range(nsteps):
                    S = b.rk4_step(dyn, S, i * 20.0, 20.0)
                best = min(best, (time.perf_counter() - t0) / nsteps * 100 * 1000)
            # single RHS timing
            t0 = time.perf_counter()
            for i in range(10):
                dyn.accel(S0[:3].T, 100.0 + i)
            rhs_ms = (time.perf_counter() - t0) / 10 * 1000
            rows[name].append({"M": M, "ms_per_100_rk4_steps": best, "ms_per_rhs": rhs_ms})
            print("runtime", name, M, "%.2f ms" % best, flush=True)
    speed = {}
    for i, M in enumerate(Ms):
        for gk in ("nested_spherical_trilinear_f32", "nested_spherical_tricubic_f32"):
            for L in (20, 30, 50):
                dk = "direct_grail_L%d" % L
                speed.setdefault("%s_vs_%s" % (gk, dk), []).append(
                    {"M": M, "speedup": rows[dk][i]["ms_per_100_rk4_steps"] / rows[gk][i]["ms_per_100_rk4_steps"]})
    # breakdown: lunar-only cost = total - overhead (approx)
    for name in rows:
        for i in range(len(Ms)):
            rows[name][i]["ephemeris_rotation_overhead_ms"] = over[i]["ms_per_100_rk4_steps"]
            rows[name][i]["overhead_fraction"] = over[i]["ms_per_100_rk4_steps"] / rows[name][i]["ms_per_100_rk4_steps"]
    return {"units": "ms per 100 RK4 steps (best of 3 after warm-up), vectorised NumPy over M spacecraft in ~100 km "
                     "LLO, including DE440 lookups (Earth, Sun), MOON_PA rotation and Earth pole once per RHS call",
            "rows": rows, "ephemeris_rotation_overhead": over, "speedups": speed}


def llo_ic_rand(et, rng):
    r = b.R_REF_KM + 100.0 + 20.0 * rng.random()
    O = rng.uniform(0, 2 * np.pi)
    u = rng.uniform(0, 2 * np.pi)
    inc = np.radians(90.0)
    P = np.array([np.cos(O), np.sin(O), 0.0])
    Q = np.array([-np.sin(O) * np.cos(inc), np.cos(O) * np.cos(inc), np.sin(inc)])
    pos = r * (np.cos(u) * P + np.sin(u) * Q)
    vel = np.sqrt(b.GM_MOON / r) * (-np.sin(u) * P + np.cos(u) * Q)
    rp, vp = b.pa_to_icrf_state(et, pos, vel)
    return np.concatenate([rp, vp])


if __name__ == "__main__":
    main()
