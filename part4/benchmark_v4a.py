"""
benchmark_v4a.py - Part 4a benchmarks: real GRAIL lunar gravity + nested lunar sub-grids.

Outputs benchmark_v4a_results.json (and plot_data_v4a.npz with the series used by make_plot_v4a.py).

Sections
  0. GRAIL model verification (coefficients, unnormalised J2 / C22, finite-difference gradient check).
  A. 24 h, 100 km polar low lunar orbit (LLO): perturbation size (point mass / Moon J2 vs GRAIL 50x50)
     and field accuracy of fixed-step RK4 (4,000 steps) propagations against the high-precision
     direct-GRAIL reference: direct GRAIL (integrator floor), outer cislunar L=64 residual grid,
     nested Cartesian cubes (32/64/96, order 1/3), nested stretched spherical grids
     ((16,45,90), (32,91,180), (48,121,240), order 1/3), float32 storage on the best spherical grids.
  B. Low lunar flyby (~175 km perilune) from 30,000 km, through the r_max = 10,000 km handoff and back:
     residual magnitude at the handoff radius, handoff continuity, trajectory error.
  C. Part 3 L2 southern halo continuity check (GRAIL vs Part 3 Moon-J2 model, nested field vs direct).
  D. Swarm runtime scaling (ms per 100 RK4 steps, M = 1, 200, 1000).

Run:  .venv/bin/python benchmark_v4a.py
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

import pilot_field_v3 as v3
import pilot_field_v4a as v

HERE = os.path.dirname(os.path.abspath(__file__))
LU = v.LU_KM
M_TO_LU = 1.0 / (LU * 1000.0)
ACC_TO_MGAL = LU * 1e3 / v.TU_S ** 2 * 1e5          # LU/TU^2 -> mGal

# ---------------------------------------------------------------- initial conditions
def llo_ic(alt_km=100.0, inc_deg=90.0, raan_deg=0.0, u_deg=0.0):
    """Circular orbit about the Moon in the selenographic frame, converted to rotating-frame velocity."""
    r = (v.R_REF_KM + alt_km) / LU
    i, O, u = np.radians([inc_deg, raan_deg, u_deg])
    P = np.array([np.cos(O), np.sin(O), 0.0])
    Q = np.array([-np.sin(O) * np.cos(i), np.cos(O) * np.cos(i), np.sin(i)])
    pos = r * (np.cos(u) * P + np.sin(u) * Q)
    vel = np.sqrt(v.MU / r) * (-np.sin(u) * P + np.cos(u) * Q)
    vrot = vel - np.array([-pos[1], pos[0], 0.0])
    return np.concatenate([pos + v.MOON, vrot])


FLYBY_RP_DESIGN_KM = 2240.0     # two-body design perilune radius; the CR3BP flyby reaches ~1913 km (175 km alt)


def flyby_ic(rp_km=FLYBY_RP_DESIGN_KM, ra_km=30000.0, inc_deg=60.0, raan_deg=30.0, earth_side=True):
    """Moon-centred ellipse started at apoapsis (ra_km), perilune on the Earth side."""
    rp, ra = rp_km / LU, ra_km / LU
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    i, O = np.radians([inc_deg, raan_deg])
    w = np.pi if earth_side else 0.0
    P = np.array([np.cos(O) * np.cos(w) - np.sin(O) * np.sin(w) * np.cos(i),
                  np.sin(O) * np.cos(w) + np.cos(O) * np.sin(w) * np.cos(i), np.sin(w) * np.sin(i)])
    Q = np.array([-np.cos(O) * np.sin(w) - np.sin(O) * np.cos(w) * np.cos(i),
                  -np.sin(O) * np.sin(w) + np.cos(O) * np.cos(w) * np.cos(i), np.cos(w) * np.sin(i)])
    nu = np.pi
    pos = ra * (np.cos(nu) * P + np.sin(nu) * Q)
    vv = np.sqrt(v.MU / a)
    vel = vv * (-np.sin(nu) * P + (e + np.cos(nu)) * Q) / np.sqrt(1 - e * e)
    vrot = vel - np.array([-pos[1], pos[0], 0.0])
    Tp = 2 * np.pi * np.sqrt(a ** 3 / v.MU)
    return np.concatenate([pos + v.MOON, vrot]), Tp


HALO_IC = np.array([1.1769545000945436, 0.0, -0.06, 0.0, -0.1737283241978403, 0.0])   # Part 3 L2 southern halo
HALO_T = 3.3855427265563938
HALO_RK4_STEPS = 1078


# ---------------------------------------------------------------- propagators
def rhs(fn):
    return lambda t, s: v3.deriv(fn, s.reshape(6, 1), t)[:, 0]


def dop853(fn, s0, T, ts, rtol=1e-12, atol=1e-14):
    sol = solve_ivp(rhs(fn), (0.0, T), s0, t_eval=ts, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    assert sol.success, sol.message
    return sol


def rk4_fixed(fn, s0, T, nsteps, nsamp):
    """Fixed-step RK4; returns states (6, nsamp) at nsamp equally spaced times (nsteps % (nsamp-1) == 0)."""
    stride = nsteps // (nsamp - 1)
    assert stride * (nsamp - 1) == nsteps
    s = np.array(s0, float).reshape(6, 1)
    h = T / nsteps
    out = np.empty((6, nsamp))
    out[:, 0] = s[:, 0]
    j = 1
    for i in range(nsteps):
        s = v3.rk4_step(fn, s, i * h, h)
        if (i + 1) % stride == 0:
            out[:, j] = s[:, 0]
            j += 1
    return out


def pos_err_m(Y, ref):
    return np.linalg.norm(Y[:3] - ref[:3], axis=0) * LU * 1000.0


def err_stats_m(Y, ref):
    d = pos_err_m(Y, ref)
    return {"end_m": float(d[-1]), "rms_m": float(np.sqrt(np.mean(d ** 2))), "max_m": float(d.max())}


def selenographic(Y):
    rel = Y[:3].T - v.MOON
    r = np.linalg.norm(rel, axis=1)
    xs, ys = -rel[:, 0], -rel[:, 1]
    lat = np.degrees(np.arcsin(rel[:, 2] / r))
    lon = np.degrees(np.arctan2(ys, xs))
    return r * LU, lat, lon


# ---------------------------------------------------------------- grid factory (built in worker processes)
def build_grid(spec):
    kind = spec["kind"]
    grav = v.LunarGravity(50, 2)
    if kind == "outer":
        return v.OuterCislunarGrid(64, v.DEFAULT, grav, dtype=spec.get("dtype", "float64"))
    if kind == "cart":
        return v.CartesianLunarGrid(spec["N"], 4000.0, grav, spec["order"], dtype=spec.get("dtype", "float64"))
    if kind == "sph":
        return v.SphericalLunarGrid(*spec["dims"], 10000.0, grav, spec["order"], dtype=spec.get("dtype", "float64"))
    raise ValueError(kind)


def accel_for(spec, grid):
    if spec["kind"] == "outer":
        return v.field_accel(grid)
    if spec["kind"] == "direct":
        return v.direct_accel(v.DEFAULT)
    coord = "cube" if spec["kind"] == "cart" else "r"
    return v.field_accel(v.NestedLunarField(grid, v.DEFAULT, coord=coord, L_outer=8))


def grid_info(spec, grid):
    if grid is None:
        return {}
    info = {"build_s": float(grid.build_s),
            "memory_MB_float64": float(grid.memory_MB(8)),
            "memory_MB_float32": float(grid.memory_MB(4)),
            "stored_dtype": "float32" if spec.get("dtype") == "float32" else "float64",
            "nodes": int(grid.P.shape[0])}
    if spec["kind"] == "cart":
        info.update(nodes_inside_moon=grid.nodes_inside_moon, half_width_km=4000.0,
                    spacing_km=float(grid.h * LU))
    if spec["kind"] == "sph":
        r_nodes = v.R_REF_KM / grid.xi
        info.update(r_max_km=10000.0, radial_spacing_surface_km=float(r_nodes[1] - r_nodes[0]) * -1,
                    radial_spacing_outer_km=float(r_nodes[-2] - r_nodes[-1]),
                    lat_spacing_deg=float(np.degrees(grid.lat[1] - grid.lat[0])),
                    lon_spacing_deg=float(360.0 / grid.n_lon))
    if spec["kind"] == "outer":
        info.update(spacing_km=[float(h * LU) for h in grid.h])
    return info


# ---------------------------------------------------------------- parallel accuracy jobs
_REF = {}


def _init_worker(refs):
    _REF.update(refs)


def accuracy_job(job):
    """job: dict(traj='A'|'B', spec=..., label=...). Builds the grid (if any) and runs fixed RK4."""
    spec, traj = job["spec"], job["traj"]
    t0 = time.perf_counter()
    grid = None if spec["kind"] == "direct" else build_grid(spec)
    t_build = time.perf_counter() - t0
    fn = accel_for(spec, grid)
    s0, T, nsteps, nsamp = _REF[traj]["setup"]
    t1 = time.perf_counter()
    Y = rk4_fixed(fn, s0, T, nsteps, nsamp)
    t_prop = time.perf_counter() - t1
    ref = _REF[traj]["ref"]
    res = {"label": job["label"], "traj": traj, "spec": spec, **err_stats_m(Y, ref),
           "rk4_steps": nsteps, "propagate_s": t_prop, "build_wall_s": t_build}
    res.update(grid_info(spec, grid))
    return res, Y[:3].astype(np.float64)


def spec_label(spec):
    if spec["kind"] == "direct":
        return "Direct GRAIL 50x50"
    if spec["kind"] == "outer":
        return "Outer cislunar residual grid L=64 (trilinear)"
    dt = " float32" if spec.get("dtype") == "float32" else ""
    o = "trilinear" if spec["order"] == 1 else "tricubic"
    if spec["kind"] == "cart":
        return f"Nested Cartesian {spec['N']}^3 {o}{dt}"
    return "Nested spherical (%d, %d, %d) %s%s" % (*spec["dims"], o, dt)


# ---------------------------------------------------------------- main
def main():
    t_start = time.perf_counter()
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "platform": platform.platform(),
           "numpy": np.__version__,
           "constants": {"mu": v.MU, "LU_km": LU, "TU_s": v.TU_S, "R_ref_km": v.R_REF_KM,
                         "force_model": v.DEFAULT.label()}}
    plot = {}

    # ============================================================ 0. GRAIL verification
    coef = v.verify_coefficients(50)
    lbl = open(os.path.join(HERE, "data", "gggrx_1200a_sha.lbl")).read()
    coef["pds_label"] = {
        "file": "data/gggrx_1200a_sha.lbl",
        "data_set_id": "GRAIL-L-LGRS-5-RDR-V1.0",
        "original_product_id": "GRGM1200A",
        "product_id": "GGGRX_1200A_SHA.TAB",
        "product_release_date": "2016-04-01",
        "reference": "Lemoine et al. 2014, Geophys. Res. Lett., doi:10.1002/2014GL060027",
        "label_states_fully_normalised_4pi": "fully normalized (geodesy 4pi" in lbl,
        "label_GM_km3_s2": 4902.80011526323,
        "label_reference_radius_km": 1738.0,
        "frame": "principal axes, DE430 lunar body-fixed frame (per label)",
    }
    coef["scaling_note"] = ("coefficients are used as published; the field is scaled by the CR3BP lunar GM (mu) so the "
                            "degree-0 term equals the CR3BP Moon point mass. GRAIL GM 4902.8001 km^3/s^2 vs CR3BP "
                            "lunar GM mu*LU^3/TU^2.")
    gm_cr3bp = v.MU * LU ** 3 / v.TU_S ** 2
    coef["GM_CR3BP_moon_km3_s2"] = gm_cr3bp
    grad = v.verify_gradient(50)
    out["grail_verification"] = {"coefficients": coef, "gradient_check": grad}
    print("GRAIL J2 %.10e C22 %.10e" % (coef["J2_unnormalised"], coef["C22_unnormalised"]), flush=True)

    # ============================================================ A. LLO
    s0A = llo_ic()
    TA = 86400.0 / v.TU_S
    tsA = np.linspace(0, TA, 2001)
    refA_file = "/tmp/llo_ref.npy"
    refA = np.load(refA_file)
    assert np.allclose(refA[:, 0], s0A), "saved LLO reference IC mismatch"
    # independent check of the saved reference (saved by dbg15.py: solve_ivp default RK45, rtol 1e-11, atol 1e-13)
    chk = dop853(v.direct_accel(v.DEFAULT), s0A, TA, tsA, rtol=1e-12, atol=1e-14).y
    dchk = pos_err_m(refA, chk)
    refcheck = {"saved_file": refA_file, "saved_by": "/tmp/dbg15.py (solve_ivp default RK45, rtol=1e-11, atol=1e-13)",
                "ic_matches": True, "vs_fresh_DOP853_rtol1e-12_end_m": float(dchk[-1]),
                "vs_fresh_DOP853_rtol1e-12_rms_m": float(np.sqrt(np.mean(dchk ** 2)))}
    print("LLO ref check", refcheck, flush=True)

    # perturbation size: point mass and J2-only vs GRAIL
    pert = {}
    trajA = {"grail": refA}
    for name, fm in (("point_mass_moon", v.ForceModel(moon="none")), ("moon_j2_only", v.ForceModel(moon="j2"))):
        Y = dop853(v.direct_accel(fm), s0A, TA, tsA, rtol=1e-11, atol=1e-13).y
        trajA[name] = Y
        d = pos_err_m(Y, refA) / 1000.0
        pert[name + "_vs_grail50"] = {"end_km": float(d[-1]), "rms_km": float(np.sqrt(np.mean(d ** 2))),
                                      "max_km": float(d.max())}
    rA, latA, lonA = selenographic(refA)
    relA = refA[:3].T - v.MOON
    dots = np.sum(relA[1:] * relA[:-1], axis=1)
    cross = np.linalg.norm(np.cross(relA[1:], relA[:-1]), axis=1)
    n_orbits = float(np.sum(np.arctan2(cross, dots)) / (2 * np.pi))
    out["trajectory_A"] = {
        "description": "24 h, 100 km altitude polar low lunar orbit (inclination 90 deg, RAAN 0, start over the "
                       "selenographic anti-meridian at the equator), CR3BP rotating frame",
        "state0": s0A.tolist(), "duration_TU": TA, "duration_h": 24.0,
        "moon_radius_range_km": [float(rA.min()), float(rA.max())],
        "altitude_range_km": [float(rA.min() - v.R_REF_KM), float(rA.max() - v.R_REF_KM)],
        "revolutions_approx": n_orbits,
        "reference": "direct GRAIL 50x50 (+ Sun, Earth J2, SRP), " + refcheck["saved_by"],
        "reference_check": refcheck,
        "perturbation_size": pert,
    }
    print("perturbation", pert, "revs", n_orbits, flush=True)

    # ============================================================ B. flyby reference
    s0B, TB = flyby_ic()
    tsB = np.linspace(0, TB, 4001)
    solB = dop853(v.direct_accel(v.DEFAULT), s0B, TB, tsB)
    refB = solB.sol(tsB)
    rB = np.linalg.norm(refB[:3].T - v.MOON, axis=1) * LU
    jmin = int(np.argmin(rB))

    # ============================================================ parallel accuracy jobs
    setups = {"A": (s0A, TA, 4000, 2001), "B": (s0B, TB, 8000, 4001)}
    jobs = []
    specsA = [{"kind": "direct"}, {"kind": "outer"}]
    for order in (1, 3):
        for N in (32, 64, 96):
            specsA.append({"kind": "cart", "N": N, "order": order})
    for order in (1, 3):
        for dims in ((16, 45, 90), (32, 91, 180), (48, 121, 240)):
            specsA.append({"kind": "sph", "dims": dims, "order": order})
    for dims in ((32, 91, 180), (48, 121, 240)):
        for order in (1, 3):
            specsA.append({"kind": "sph", "dims": dims, "order": order, "dtype": "float32"})
    for sp in specsA:
        jobs.append({"traj": "A", "spec": sp, "label": spec_label(sp)})
    specsB = [{"kind": "direct"}]
    for order in (1, 3):
        for dims in ((16, 45, 90), (32, 91, 180), (48, 121, 240)):
            specsB.append({"kind": "sph", "dims": dims, "order": order})
    specsB.append({"kind": "outer"})
    for sp in specsB:
        jobs.append({"traj": "B", "spec": sp, "label": spec_label(sp)})

    # order jobs: slow builds first so they overlap with the long direct runs
    def cost(j):
        sp = j["spec"]
        if sp["kind"] == "direct":
            return 1e6
        if sp["kind"] == "sph":
            return sp["dims"][0] * 1000
        if sp["kind"] == "cart":
            return sp["N"] * 100
        return 0
    jobs.sort(key=cost, reverse=True)

    refs = {"A": {"setup": setups["A"], "ref": refA}, "B": {"setup": setups["B"], "ref": refB}}
    t0 = time.perf_counter()
    with Pool(6, initializer=_init_worker, initargs=(refs,)) as pool:
        results = pool.map(accuracy_job, jobs)
    print("parallel accuracy jobs done in %.1f s" % (time.perf_counter() - t0), flush=True)

    rowsA, rowsB = [], []
    for job, (res, Ypos) in zip(jobs, results):
        if job["traj"] == "A":
            rowsA.append(res)
        else:
            rowsB.append(res)
            plot["B_" + job["label"]] = Ypos
        print(job["traj"], job["label"], "end %.3f rms %.3f max %.3f m" % (res["end_m"], res["rms_m"], res["max_m"]),
              flush=True)
    order_index = {spec_label(sp): i for i, sp in enumerate(specsA)}
    rowsA.sort(key=lambda r: order_index[r["label"]])
    order_indexB = {spec_label(sp): i for i, sp in enumerate(specsB)}
    rowsB.sort(key=lambda r: order_indexB[r["label"]])
    out["trajectory_A"]["accuracy_rk4_4000"] = {
        "method": "fixed-step RK4, 4,000 steps over 24 h, compared with the high-precision direct GRAIL reference",
        "rows": rowsA}
    # RK4 step convergence of the direct model (integrator floor)
    conv = []
    for n in (2000, 8000):
        Y = rk4_fixed(v.direct_accel(v.DEFAULT), s0A, TA, n, 2001)
        conv.append({"steps": n, **err_stats_m(Y, refA)})
    d4 = [r for r in rowsA if r["spec"]["kind"] == "direct"][0]
    conv.insert(1, {"steps": 4000, "end_m": d4["end_m"], "rms_m": d4["rms_m"], "max_m": d4["max_m"]})
    out["trajectory_A"]["direct_rk4_step_convergence"] = conv
    print("direct convergence", conv, flush=True)

    # ============================================================ B. flyby analysis
    g50 = v.LunarGravity(50, 2)
    g2 = v.LunarGravity(2, 2)
    g3 = v.LunarGravity(3, 3)
    rng = np.random.default_rng(12)
    u = rng.normal(size=(3, 5000))
    u /= np.linalg.norm(u, axis=0)
    rmax = 10000.0 / LU
    xh, yh, zh = v.MOON[0] + u[0] * rmax, u[1] * rmax, u[2] * rmax
    a50 = np.array(g50.accel(xh, yh, zh))
    a2 = np.array(g2.accel(xh, yh, zh))
    amono = np.array(v.moon_point_mass_accel(xh, yh, zh))
    d3 = np.linalg.norm(a50 - a2, axis=0)
    handoff = {
        "r_max_km": 10000.0,
        "samples": 5000,
        "grail_n>=3_residual_rms_mGal": float(np.sqrt(np.mean(d3 ** 2)) * ACC_TO_MGAL),
        "grail_n>=3_residual_max_mGal": float(d3.max() * ACC_TO_MGAL),
        "grail_n>=2_residual_rms_mGal": float(np.sqrt(np.mean(np.sum(a50 ** 2, axis=0))) * ACC_TO_MGAL),
        "moon_point_mass_mGal": float(np.sqrt(np.mean(np.sum(amono ** 2, axis=0))) * ACC_TO_MGAL),
        "n>=3_over_point_mass_rms": float(np.sqrt(np.mean(d3 ** 2)) / np.sqrt(np.mean(np.sum(amono ** 2, axis=0)))),
        "note": "the nested field hands off to the analytical GRAIL field truncated at degree 8 outside r_max, "
                "so the residual left out at the handoff is the n > 8 part",
    }
    d8 = np.linalg.norm(a50 - np.array(v.LunarGravity(8, 2).accel(xh, yh, zh)), axis=0)
    handoff["grail_n>8_residual_rms_mGal"] = float(np.sqrt(np.mean(d8 ** 2)) * ACC_TO_MGAL)
    handoff["grail_n>8_residual_max_mGal"] = float(d8.max() * ACC_TO_MGAL)
    # continuity across the blend shell: nested field vs direct lunar residual along the flyby
    sg = v.SphericalLunarGrid(32, 91, 180, 10000.0, g50, 3)
    nf = v.NestedLunarField(sg, v.DEFAULT, coord="r", L_outer=8)
    lx, ly, lz = nf.lunar_residual(refB[0].copy(), refB[1].copy(), refB[2].copy())
    gx, gy, gz = g50.accel(refB[0], refB[1], refB[2])
    dres = np.sqrt((lx - gx) ** 2 + (ly - gy) ** 2 + (lz - gz) ** 2) * ACC_TO_MGAL
    blend = (rB > 9000.0) & (rB < 10000.0)
    handoff["nested_minus_direct_residual_along_flyby_max_mGal_in_blend_shell_9-10Mm"] = float(dres[blend].max())
    handoff["nested_minus_direct_residual_along_flyby_max_mGal_outside_10Mm"] = float(dres[rB >= 10000.0].max())
    inside = (rB > 1900.0) & (rB <= 9000.0)
    handoff["nested_minus_direct_residual_along_flyby_rms_mGal_inside_9Mm"] = float(np.sqrt(np.mean(dres[inside] ** 2)))
    crossings = []
    for k in range(len(rB) - 1):
        if (rB[k] - 10000.0) * (rB[k + 1] - 10000.0) < 0:
            crossings.append(float(tsB[k] * v.TU_S / 3600.0))
    out["trajectory_B"] = {
        "description": "low-altitude lunar flyby: Moon-centred ellipse started at 30,000 km apoapsis (Earth side "
                       "perilune), inclination 60 deg, RAAN 30 deg; propagated for one two-body period",
        "design_perilune_radius_km": FLYBY_RP_DESIGN_KM, "state0": s0B.tolist(),
        "duration_TU": TB, "duration_h": TB * v.TU_S / 3600.0,
        "perilune_radius_km": float(rB.min()), "perilune_altitude_km": float(rB.min() - v.R_REF_KM),
        "perilune_time_h": float(tsB[jmin] * v.TU_S / 3600.0),
        "start_moon_distance_km": float(rB[0]), "end_moon_distance_km": float(rB[-1]),
        "r_max_crossing_times_h": crossings,
        "time_inside_r_max_h": float(np.sum(rB < 10000.0) / (len(rB) - 1) * TB * v.TU_S / 3600.0),
        "reference": "direct GRAIL 50x50, scipy DOP853 rtol=1e-12 atol=1e-14",
        "handoff": handoff,
        "accuracy_rk4_8000": {"method": "fixed-step RK4, 8,000 steps over the pass, vs direct GRAIL DOP853 reference",
                              "rows": rowsB},
    }
    print("handoff", json.dumps(handoff, indent=1), flush=True)

    # ============================================================ C. halo continuity
    tsC = np.linspace(0, HALO_T, 401)
    fj2 = v.direct_accel(v.HALO_V3)
    fg = v.direct_accel(v.DEFAULT)
    refC_j2 = dop853(fj2, HALO_IC, HALO_T, tsC, rtol=1e-12, atol=1e-14).y
    refC_g = dop853(fg, HALO_IC, HALO_T, tsC, rtol=1e-12, atol=1e-14).y
    rC = np.linalg.norm(refC_g[:3].T - v.MOON, axis=1) * LU
    halo = {"description": "Part 3 Earth-Moon L2 southern halo, one period (%.3f d)" % (HALO_T * v.TU_S / 86400),
            "state0": HALO_IC.tolist(), "period_TU": HALO_T,
            "moon_distance_range_km": [float(rC.min()), float(rC.max())],
            "part3_moon_j2": v3.J2_M, "grail_moon_j2": coef["J2_unnormalised"]}
    dg = pos_err_m(refC_g, refC_j2)
    halo["grail50_vs_part3_moon_j2_model"] = {"end_km": float(dg[-1] / 1e3), "rms_km": float(np.sqrt(np.mean(dg ** 2)) / 1e3),
                                             "max_km": float(dg.max() / 1e3), "end_m": float(dg[-1]),
                                             "rms_m": float(np.sqrt(np.mean(dg ** 2)))}
    # Part 3 reproduction with the v4a code path (Moon J2 model): direct RK45 / RK4 and Part 3 L=64 winning split
    import benchmark_v3 as b3
    rows_c = []
    t_eval = tsC
    n_rk4 = HALO_RK4_STEPS
    ref_rk4_j2 = dop853(fj2, HALO_IC, HALO_T, np.linspace(0, HALO_T, n_rk4 + 1), rtol=1e-12, atol=1e-14).y

    def km(dct):
        return {k: float(dct[k]) for k in ("rms_pos_err_km",)}
    ev_direct = b3.evaluate(fj2, HALO_IC, HALO_T, t_eval, refC_j2, n_rk4, ref_rk4_j2)
    rows_c.append({"model": "v4a direct, Part 3 Moon-J2 model", "reference": "same model DOP853",
                   "rk45_rms_km": ev_direct["rk45"]["rms_pos_err_km"], "rk4_rms_km": ev_direct["rk4"]["rms_pos_err_km"]})
    p3 = v3.ResidualField3D(L=64, dyn=b3.PERT, j2_in_core=True)
    ev_p3 = b3.evaluate(p3, HALO_IC, HALO_T, t_eval, refC_j2, n_rk4, ref_rk4_j2)
    rows_c.append({"model": "Part 3 winning split, L=64 residual grid (J2 in core, analytic Sun/SRP)",
                   "reference": "Part 3 perturbed model DOP853",
                   "rk45_rms_km": ev_p3["rk45"]["rms_pos_err_km"], "rk4_rms_km": ev_p3["rk4"]["rms_pos_err_km"],
                   "memory_MB_float64": p3.memory_MB(8)})
    # v4a outer cislunar grid holding the GRAIL residual, compared with direct GRAIL
    og = v.OuterCislunarGrid(64, v.DEFAULT, g50)
    Y = rk4_fixed(v.field_accel(og), HALO_IC, HALO_T, n_rk4, n_rk4 + 1)
    ref_rk4_g = dop853(fg, HALO_IC, HALO_T, np.linspace(0, HALO_T, n_rk4 + 1), rtol=1e-12, atol=1e-14).y
    d = pos_err_m(Y, ref_rk4_g)
    sol = solve_ivp(rhs(v.field_accel(og)), (0, HALO_T), HALO_IC, t_eval=tsC, rtol=1e-7, atol=1e-9)
    d45 = pos_err_m(sol.y, refC_g)
    rows_c.append({"model": "v4a outer cislunar L=64 residual grid storing GRAIL n>=2 (+centrifugal)",
                   "reference": "direct GRAIL 50x50 DOP853",
                   "rk45_rms_km": float(np.sqrt(np.mean(d45 ** 2)) / 1e3), "rk4_rms_km": float(np.sqrt(np.mean(d ** 2)) / 1e3),
                   "rk4_end_km": float(d[-1] / 1e3), "memory_MB_float64": og.memory_MB(8)})
    # nested spherical field (outside r_max -> analytical GRAIL degree 8)
    for order in (1, 3):
        sgc = v.SphericalLunarGrid(32, 91, 180, 10000.0, g50, order)
        nfc = v.NestedLunarField(sgc, v.DEFAULT, coord="r", L_outer=8)
        Y = rk4_fixed(v.field_accel(nfc), HALO_IC, HALO_T, n_rk4, n_rk4 + 1)
        d = pos_err_m(Y, ref_rk4_g)
        sol = solve_ivp(rhs(v.field_accel(nfc)), (0, HALO_T), HALO_IC, t_eval=tsC, rtol=1e-7, atol=1e-9)
        d45 = pos_err_m(sol.y, refC_g)
        rows_c.append({"model": f"v4a nested spherical (32, 91, 180) {'trilinear' if order == 1 else 'tricubic'} + "
                                "analytical GRAIL degree 8 outside 10,000 km",
                       "reference": "direct GRAIL 50x50 DOP853",
                       "rk45_rms_km": float(np.sqrt(np.mean(d45 ** 2)) / 1e3),
                       "rk4_rms_km": float(np.sqrt(np.mean(d ** 2)) / 1e3), "rk4_end_km": float(d[-1] / 1e3)})
    Yd = rk4_fixed(fg, HALO_IC, HALO_T, n_rk4, n_rk4 + 1)
    d = pos_err_m(Yd, ref_rk4_g)
    halo["direct_grail_rk4_integrator_floor_rms_km"] = float(np.sqrt(np.mean(d ** 2)) / 1e3)
    halo["rk4_steps"] = n_rk4
    halo["rows"] = rows_c
    out["trajectory_C"] = halo
    for r in rows_c:
        print("C", r, flush=True)
    print("C grail vs j2", halo["grail50_vs_part3_moon_j2_model"], flush=True)

    # ============================================================ D. runtime
    rt = runtime_scaling(s0A)
    out["runtime"] = rt

    # ============================================================ plot data
    plot["A_ref"] = refA[:3]
    plot["A_point"] = trajA["point_mass_moon"][:3]
    plot["A_j2"] = trajA["moon_j2_only"][:3]
    plot["A_t"] = tsA
    plot["B_ref"] = refB[:3]
    plot["B_t"] = tsB
    plot["B_r"] = rB
    plot["B_dres_mGal"] = dres
    np.savez(os.path.join(HERE, "plot_data_v4a.npz"), **plot)

    out["total_seconds"] = time.perf_counter() - t_start
    with open(os.path.join(HERE, "benchmark_v4a_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("total %.1f s" % out["total_seconds"], flush=True)


def runtime_scaling(s_llo):
    Ms = [1, 200, 1000]
    g50 = v.LunarGravity(50, 2)
    rng = np.random.default_rng(7)
    models = {}
    for L in (20, 30, 50):
        models[f"direct_grail_L{L}"] = v.direct_accel(v.ForceModel(L=L), v.LunarGravity(L, 2))
    sph = {}
    for order in (1, 3):
        sph[order] = v.SphericalLunarGrid(32, 91, 180, 10000.0, g50, order)
        models[f"nested_spherical_order{order}"] = v.field_accel(
            v.NestedLunarField(sph[order], v.DEFAULT, coord="r", L_outer=8))
    cart = v.CartesianLunarGrid(64, 4000.0, g50, 1)
    models["nested_cartesian_N64_order1"] = v.field_accel(v.NestedLunarField(cart, v.DEFAULT, coord="cube", L_outer=8))

    def swarm(M):
        # spread spacecraft around the 100 km polar orbit so lookups hit many different cells
        cols = []
        for k in range(M):
            cols.append(llo_ic(alt_km=100.0 + 20.0 * rng.random(), inc_deg=90.0,
                               raan_deg=rng.uniform(0, 180), u_deg=rng.uniform(0, 360)))
        return np.array(cols).T.copy()

    rows = {k: [] for k in models}
    for M in Ms:
        S0 = swarm(M)
        for name, fn in models.items():
            S = S0.copy()
            for i in range(3):
                S = v3.rk4_step(fn, S, i * 1e-4, 1e-4)
            best = float("inf")
            reps = 3
            nsteps = 25 if M < 1000 or not name.startswith("direct") else 10
            for _ in range(reps):
                S = S0.copy()
                t0 = time.perf_counter()
                for i in range(nsteps):
                    S = v3.rk4_step(fn, S, i * 1e-4, 1e-4)
                best = min(best, (time.perf_counter() - t0) / nsteps * 100 * 1000)
            rows[name].append({"M": M, "ms_per_100_rk4_steps": best})
            print("runtime", name, M, "%.2f ms" % best, flush=True)
    speed = {}
    for M_i, M in enumerate(Ms):
        for gk in ("nested_spherical_order1", "nested_spherical_order3", "nested_cartesian_N64_order1"):
            for L in (20, 30, 50):
                dk = f"direct_grail_L{L}"
                speed.setdefault(f"{gk}_vs_{dk}", []).append(
                    {"M": M, "speedup": rows[dk][M_i]["ms_per_100_rk4_steps"] / rows[gk][M_i]["ms_per_100_rk4_steps"]})
    return {"units": "ms per 100 RK4 steps (best of 3 after warm-up), vectorised NumPy over M spacecraft in ~100 km LLO",
            "grid": "nested spherical (32, 91, 180), r_max 10,000 km; Cartesian 64^3",
            "rows": rows, "speedups": speed}


if __name__ == "__main__":
    main()
