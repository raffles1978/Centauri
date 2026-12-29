"""benchmark_v4c.py - Part 4c: compiled C (single-thread and OpenMP) benchmarks of direct GRAIL
spherical harmonics vs the stretched spherical lunar sub-grid, on the Part 4b DE440 dynamics.

Writes benchmark_v4c_results.json and plot_data_v4c.npz.
Run: .venv/bin/python benchmark_v4c.py
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import spiceypy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import pilot_field_v4a as a          # noqa: E402
import pilot_field_v4b as b          # noqa: E402
import pilot_field_v4c as c          # noqa: E402

BUILD = os.path.join(HERE, "v4c_build")
T0 = time.time()


def log(*x):
    print("[%7.1fs]" % (time.time() - T0), *x, flush=True)


ET_P = sp.utc2et("2026-12-24T08:28:48")
H = 86400.0 / 4000.0


def swarm(M, seed=5):
    """Random ~100-120 km polar LLOs defined in the PA frame at the perigee epoch (as Part 4b runtime)."""
    rng = np.random.default_rng(seed)
    S = np.zeros((M, 6))
    for i in range(M):
        r = b.R_REF_KM + 100.0 + 20.0 * rng.random()
        O = rng.uniform(0, 2 * np.pi)
        u = rng.uniform(0, 2 * np.pi)
        P = np.array([np.cos(O), np.sin(O), 0.0])
        Q = np.array([0.0, 0.0, 1.0])
        pos = r * (np.cos(u) * P + np.sin(u) * Q)
        vel = np.sqrt(b.GM_MOON / r) * (-np.sin(u) * P + np.cos(u) * Q)
        rp, vp = b.pa_to_icrf_state(ET_P, pos, vel)
        S[i, :3] = rp
        S[i, 3:] = vp
    return S


def best_time(fn, reps):
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def make_models(omp, threads):
    models = {}
    for L in (20, 30, 50, 100):
        d = c.Dynamics(L=L, omp=omp)
        models["direct_grail_L%d" % L] = d
    shells = {}
    for key, dims, order, fn in (("sph32_tri_f32", (32, 91, 180), 1, "shell32_f32"),
                                 ("sph32_cub_f32", (32, 91, 180), 3, "shell32_f32"),
                                 ("sph48_cub_f32", (48, 121, 240), 3, "shell48_f32"),
                                 ("sph32_cub_f64", (32, 91, 180), 3, "shell32_f64")):
        N = c.Nested(dims, order, fn.endswith("f32"), omp=omp)
        N.load_table(os.path.join(BUILD, fn + ".bin"))
        shells[key] = N
        models[key] = c.Dynamics(lunar=N, omp=omp)
    for d in models.values():
        if omp:
            d.set_threads(threads)
        else:
            d.flags(threads=1)
    return models, shells


def main():
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "platform": platform.platform()}
    cpu = ""
    for ln in open("/proc/cpuinfo"):
        if ln.startswith("model name"):
            cpu = ln.split(":", 1)[1].strip()
            break
    nth = c.omp_max_threads(True)
    res["hardware"] = {"cpu": cpu, "logical_cpus": os.cpu_count(), "omp_max_threads": nth,
                       "compiler": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
                       "flags_single": "gcc -O3 -march=native -ffp-contract=off -fPIC -shared",
                       "flags_openmp": "gcc -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared",
                       "note": "-ffp-contract=off keeps FMA contraction from changing rounding; IEEE-754 compliant, no -ffast-math"}
    log("hardware", res["hardware"])

    # ================================================================ verification
    ver = {}
    rng = np.random.default_rng(1)

    def sph_pts(lat, n, r):
        lat = np.radians(np.atleast_1d(lat) * np.ones(n))
        lon = rng.uniform(-np.pi, np.pi, n)
        return np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)], 1)

    lat = rng.uniform(-60, 60, 40)
    lon = rng.uniform(-180, 180, 40)
    rr = rng.uniform(1838, 10000, 40)
    la, lo = np.radians(lat), np.radians(lon)
    X = np.vstack([np.stack([rr * np.cos(la) * np.cos(lo), rr * np.cos(la) * np.sin(lo), rr * np.sin(la)], 1)]
                  + [sph_pts(v, 10, 1838.0) for v in (85, 89, -89, 90, -90, 89.9999)])
    orig = a.GrailModel.load
    a.GrailModel.load = staticmethod(lambda L=50, path=None: orig(L, path=os.path.join(HERE, "data", "gggrx_1200a_sha.tab")))
    vs = {}
    for L in (8, 20, 30, 50, 100):
        ac = c.SH(L).accel_pa(X)
        py = np.stack(b.LunarSH(L, 2).accel_pa(X[:, 0], X[:, 1], X[:, 2]), 1)
        rel = np.linalg.norm(ac - py, axis=1) / np.linalg.norm(py, axis=1)
        vs["L%d" % L] = {"n_points": len(X), "max_rel_err": float(rel.max()), "median_rel_err": float(np.median(rel))}
    a.GrailModel.load = orig
    ver["direct_grail_C_vs_python"] = {"description": "C direct GRAIL (n>=2, PA, km/s^2) vs pilot_field_v4b.LunarSH "
                                       "(= pilot_field_v4a.LunarGravity), 100 points incl. exact poles and 89.9999 deg",
                                       "coefficients": "data/gggrx_1200a_sha.tab (full degree 1200), identical to the "
                                       "Part 4a degree-60 truncation up to degree 50",
                                       "by_degree": vs}
    log("direct verification", vs)

    # shell lookup
    rng = np.random.default_rng(3)

    def sphere(n, rmin, rmax):
        u = rng.uniform(-1, 1, n)
        lon = rng.uniform(-np.pi, np.pi, n)
        r = rng.uniform(rmin, rmax, n)
        s = np.sqrt(1 - u * u)
        return np.stack([r * s * np.cos(lon), r * s * np.sin(lon), r * u], 1)

    Xs = np.vstack([sphere(300, 1738.5, 9000), sphere(100, 9000, 10000), sphere(50, 10000, 30000),
                    np.array([[0, 0, 1838.0], [0, 0, -1838.0], [1e-6, 0, 1900.0], [1838, 0, 0], [-5000, 0, 0]])])
    vsh = {}
    for key, dims, order, f32, fn in (("sph32_tri_f32", (32, 91, 180), 1, True, "shell32_f32"),
                                      ("sph32_cub_f32", (32, 91, 180), 3, True, "shell32_f32"),
                                      ("sph32_tri_f64", (32, 91, 180), 1, False, "shell32_f64"),
                                      ("sph32_cub_f64", (32, 91, 180), 3, False, "shell32_f64"),
                                      ("sph48_cub_f32", (48, 121, 240), 3, True, "shell48_f32"),
                                      ("sph48_tri_f32", (48, 121, 240), 1, True, "shell48_f32")):
        py = b.BodyFixedShell(dims, order, "float32" if f32 else "float64")
        ref = np.stack(py.residual_pa(Xs[:, 0], Xs[:, 1], Xs[:, 2]), 1)
        N = c.Nested(dims, order, f32)
        N.load_table(os.path.join(BUILD, fn + ".bin"))
        out = N.eval(Xs)
        rel = np.linalg.norm(out - ref, axis=1) / np.linalg.norm(ref, axis=1)
        vsh[key] = {"n_points": len(Xs), "max_rel_err": float(rel.max()), "memory_MB": N.memory_MB}
        del py
    ver["shell_C_vs_python"] = {"description": "C nested shell (incl. 9,000-10,000 km blend and degree-8 exterior) vs "
                                "pilot_field_v4b.BodyFixedShell loaded with the same Part 4a node tables; points from "
                                "the surface to 30,000 km, including exact poles", "by_shell": vsh}
    log("shell verification", vsh)

    # C-built shells
    Lc = c.lib(True)
    Lc.pf_nested_get_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    builds = {}
    G50 = c.SH(50, omp=True)
    for key, dims, f32, fn, py_s in (("sph32_f32", (32, 91, 180), True, "shell32_f32", 21.77),
                                     ("sph32_f64", (32, 91, 180), False, "shell32_f64", 21.95),
                                     ("sph48_f32", (48, 121, 240), True, "shell48_f32", 58.38)):
        ref = np.fromfile(os.path.join(BUILD, fn + ".bin"))
        row = {"python_build_s_part4b": py_s, "nodes": int(np.prod(dims))}
        for th in (1, nth):
            Lc.pf_omp_set_threads(th)
            N = c.Nested(dims, 3, f32, omp=True)
            best = float("inf")
            for _ in range(2):
                t0 = time.perf_counter()
                N.build(G50, th)
                best = min(best, time.perf_counter() - t0)
            out = np.empty_like(ref)
            Lc.pf_nested_get_table(N.h, c._p(out))
            d = np.abs(out - ref)
            row["C_%d_thread_build_s" % th] = best
            row["table_max_abs_diff_vs_python"] = float(d.max())
            row["table_n_differing"] = int((d > 0).sum())
            row["table_n_values"] = int(d.size)
        row["speedup_C_1T_vs_python"] = py_s / row["C_1_thread_build_s"]
        row["speedup_C_%dT_vs_python" % nth] = py_s / row["C_%d_thread_build_s" % nth]
        builds[key] = row
        log("build", key, row)
    res["shell_build"] = builds

    # ================================================================ 24 h LLO trajectory verification
    rb = json.load(open(os.path.join(HERE, "benchmark_v4b_results.json")))
    env24 = c.sample_env(ET_P, H, 4000)
    traj = {}
    for case, et in (("perigee", ET_P), ("apogee", sp.utc2et("2027-01-07T08:10:27"))):
        s0 = np.array(rb["trajectory_A"][case]["state0_moon_centred_icrf_km_kms"])
        env = c.sample_env(et, H, 4000)
        pd = b.DE440Dynamics(None, b.Options(), et)
        Yp = b.rk4_propagate(pd, s0, 86400.0, 4000, 4001)[:, :, 0]
        ref = b.dop853(pd, s0, 86400.0, np.linspace(0, 86400.0, 401))[0]
        rows = []
        dd = c.Dynamics(L=50)
        _, smp = dd.rk4(env, s0[None, :], H, 4000, 1)
        diff = np.linalg.norm(smp[:, 0, :3] - Yp[:, :3], axis=1) * 1000
        _, smp401 = dd.rk4(env, s0[None, :], H, 4000, 10)
        e = np.linalg.norm(smp401[:, 0, :3] - ref[:, :3], axis=1) * 1000
        rows.append({"model": "direct_grail_L50", "C_vs_python_rk4_max_diff_m": float(diff.max()),
                     "rms_vs_dop853_m": float(np.sqrt(np.mean(e * e))), "end_vs_dop853_m": float(e[-1])})
        for key, dims, order, f32, fn in (("sph32_tri_f32", (32, 91, 180), 1, True, "shell32_f32"),
                                          ("sph32_cub_f32", (32, 91, 180), 3, True, "shell32_f32"),
                                          ("sph32_cub_f64", (32, 91, 180), 3, False, "shell32_f64"),
                                          ("sph48_cub_f32", (48, 121, 240), 3, True, "shell48_f32")):
            N = c.Nested(dims, order, f32)
            N.load_table(os.path.join(BUILD, fn + ".bin"))
            d = c.Dynamics(lunar=N)
            _, sm = d.rk4(env, s0[None, :], H, 4000, 10)
            e = np.linalg.norm(sm[:, 0, :3] - ref[:, :3], axis=1) * 1000
            pyrow = [r for r in rb["trajectory_A"][case]["accuracy_rk4_4000"] if r["model"] == key][0]
            # C vs Python shell RK4
            pyl = b.BodyFixedShell(dims, order, "float32" if f32 else "float64")
            pdl = b.DE440Dynamics(pyl, b.Options(), et)
            Ypl = b.rk4_propagate(pdl, s0, 86400.0, 4000, 401)[:, :, 0]
            rows.append({"model": key, "rms_vs_dop853_m": float(np.sqrt(np.mean(e * e))), "end_vs_dop853_m": float(e[-1]),
                         "max_vs_dop853_m": float(e.max()),
                         "python_part4b_rms_vs_dop853_m": pyrow["rms_m"],
                         "C_vs_python_shell_rk4_max_diff_m": float(np.linalg.norm(sm[:, 0, :3] - Ypl[:, :3], axis=1).max() * 1000)})
            del pyl
        traj[case] = rows
        log("traj", case, rows)
    ver["trajectory_24h_LLO"] = {"description": "Part 4b trajectory A: 24 h, 100 km polar LLO, 4,000 RK4 steps, "
                                 "reference = Python direct GRAIL 50x50 DOP853 (rtol 1e-12)", "cases": traj}
    res["verification"] = ver

    # ================================================================ Jacobian verification
    rng = np.random.default_rng(21)
    lats = np.concatenate([rng.uniform(-85, 85, 84), rng.uniform(85, 89.8, 4), -rng.uniform(85, 89.8, 4),
                           rng.uniform(89.8, 89.99, 4), -rng.uniform(89.8, 89.99, 4)])
    lon = rng.uniform(-np.pi, np.pi, 100)
    rad = 1738.0 + rng.uniform(95, 105, 100)
    la = np.radians(lats)
    Xj = np.stack([rad * np.cos(la) * np.cos(lon), rad * np.cos(la) * np.sin(lon), rad * np.sin(la)], 1)

    def fd4(f, X, h):
        J = np.zeros((len(X), 3, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            J[:, :, k] = (-f(X + 2 * d) + 8 * f(X + d) - 8 * f(X - d) + f(X - 2 * d)) / (12 * h)
        return J

    def fd2(f, X, h):
        J = np.zeros((len(X), 3, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            J[:, :, k] = (f(X + d) - f(X - d)) / (2 * h)
        return J

    G50s = c.SH(50)
    jac = {"description": "Analytical 3x3 Jacobian d a / d r of the tricubic shell (derivatives of the Catmull-Rom "
           "basis + chain rule from (xi, lat, lon) to PA Cartesian), 100 points at 95-105 km altitude, 84 at "
           "|lat| < 85 deg, 8 at 85-89.8 deg, 8 at 89.8-89.99 deg. Reference: 4th-order central finite differences "
           "of the shell's own acceleration (best of h = 1e-2, 3e-3, 1e-3 km).", "shells": {}}
    GM = b.GM_MOON
    for key, dims, fn in (("sph32_cub_f32", (32, 91, 180), "shell32_f32"), ("sph48_cub_f32", (48, 121, 240), "shell48_f32")):
        N = c.Nested(dims, 3, True)
        N.load_table(os.path.join(BUILD, fn + ".bin"))
        A, J = N.eval(Xj, jacobian=True)
        best = np.full(100, np.inf)
        for h in (1e-2, 3e-3, 1e-3):
            Jf = fd4(lambda P: N.shell_only(P), Xj, h)
            best = np.minimum(best, np.linalg.norm(J - Jf, axis=(1, 2)) / np.linalg.norm(Jf, axis=(1, 2)))
        Jg = fd2(lambda P: G50s.accel_pa(P), Xj, 1e-2)
        relg = np.linalg.norm(J - Jg, axis=(1, 2)) / np.linalg.norm(Jg, axis=(1, 2))
        # full gradient including the monopole
        Jm = np.zeros((100, 3, 3))
        for i, p in enumerate(Xj):
            r_ = np.linalg.norm(p)
            Jm[i] = -GM * (np.eye(3) / r_ ** 3 - 3 * np.outer(p, p) / r_ ** 5)
        Jfull = fd2(lambda P: -GM * P / np.linalg.norm(P, axis=1)[:, None] ** 3 + G50s.accel_pa(P), Xj, 1e-2)
        relt = np.linalg.norm(J + Jm - Jfull, axis=(1, 2)) / np.linalg.norm(Jfull, axis=(1, 2))
        jac["shells"][key] = {
            "vs_fd_of_shell_max_rel": float(best.max()), "vs_fd_of_shell_median_rel": float(np.median(best)),
            "vs_fd_of_shell_max_rel_lat_below_85": float(best[np.abs(lats) < 85].max()),
            "vs_fd_of_shell_max_rel_near_poles": float(best[np.abs(lats) >= 85].max()),
            "residual_gradient_vs_direct_grail50_median_rel": float(np.median(relg)),
            "residual_gradient_vs_direct_grail50_max_rel": float(relg.max()),
            "total_gradient_incl_monopole_vs_direct_grail50_median_rel": float(np.median(relt)),
            "total_gradient_incl_monopole_vs_direct_grail50_max_rel": float(relt.max()),
        }
        log("jac", key, jac["shells"][key])
    # trajectory check: along the perigee LLO (PA latitudes up to ~89.84 deg)
    s0 = np.array(rb["trajectory_A"]["perigee"]["state0_moon_centred_icrf_km_kms"])
    N = c.Nested((32, 91, 180), 3, True)
    N.load_table(os.path.join(BUILD, "shell32_f32.bin"))
    d = c.Dynamics(lunar=N)
    _, smp = d.rk4(env24, s0[None, :], H, 4000, 4)
    P = smp[:, 0, :3]
    Rm = env24[::8][:len(P), 6:15].reshape(-1, 3, 3)
    Ppa = np.einsum("nij,nj->ni", Rm, P)
    lat_t = np.degrees(np.arcsin(Ppa[:, 2] / np.linalg.norm(Ppa, axis=1)))
    A, J = N.eval(Ppa, jacobian=True)
    best = np.full(len(Ppa), np.inf)
    for h in (1e-2, 3e-3, 1e-3, 3e-4):
        Jf = fd4(lambda Q: N.shell_only(Q), Ppa, h)
        best = np.minimum(best, np.linalg.norm(J - Jf, axis=(1, 2)) / np.linalg.norm(Jf, axis=(1, 2)))
    jac["along_perigee_LLO_sph32_cub_f32"] = {"n_samples": len(Ppa), "max_abs_pa_latitude_deg": float(np.abs(lat_t).max()),
                                              "vs_fd_of_shell_max_rel": float(best.max()),
                                              "vs_fd_of_shell_median_rel": float(np.median(best))}
    # ICRF rotation check: J_I = R^T J_PA R vs FD in ICRF of the rotated residual
    E0 = env24[0]
    Ai, Ji = d.lunar_icrf(E0, P[:50], jacobian=True)
    Jfi = fd4(lambda Q: d.lunar_icrf(E0, Q), P[:50], 1e-3)
    jac["icrf_rotation_check_max_rel"] = float((np.linalg.norm(Ji - Jfi, axis=(1, 2)) / np.linalg.norm(Jfi, axis=(1, 2))).max())
    jac["pole_note"] = ("The tensor-product spherical interpolant is continuous but not differentiable exactly on the "
                        "polar axis (one-sided Cartesian derivatives differ), so the analytical Jacobian is a "
                        "directional limit there; the sampled LLO passes within ~5 km of the axis (|lat| <= 89.84 deg) "
                        "where the agreement stays below 1e-6.")
    res["jacobian"] = jac
    log("jac traj", jac["along_perigee_LLO_sph32_cub_f32"], jac["icrf_rotation_check_max_rel"])

    # ================================================================ runtime
    env100 = env24[:201]
    Ms = (1, 200, 1000, 10000)
    SW = {M: swarm(M) for M in Ms}
    runtime = {"units": "ms per 100 RK4 steps of the full Part 4b DE440 dynamics (best of 5 after warm-up), "
                        "ephemeris pre-sampled at the RK4 stage epochs", "single_thread": {}, "openmp": {}}

    m1, sh1 = make_models(False, 1)
    for name, d in m1.items():
        rows = []
        for M in Ms:
            reps = 5
            dt = best_time(lambda: d.rk4(env100, SW[M], H, 100), reps)
            rows.append({"M": M, "ms_per_100_rk4_steps": dt * 1000,
                         "ns_per_spacecraft_rk4_step": dt / (100 * M) * 1e9})
            log("1T", name, M, "%.4f ms" % (dt * 1000))
        runtime["single_thread"][name] = rows

    # Jacobian marginal cost: acceleration + Jacobian for every craft at every RK4 stage
    def jac_loop(dyn, env, S, nsteps):
        M = len(S)
        A = np.empty((M, 3))
        Jc = np.empty((M, 9))
        for i in range(nsteps):
            for j in (2 * i, 2 * i + 1, 2 * i + 1, 2 * i + 2):
                dyn.lib.pf_dyn_accel(dyn.h, c._p(np.ascontiguousarray(env[j])), M, c._p(S), c._p(A), c._p(Jc))
        return Jc

    for name in ("sph32_cub_f32", "sph48_cub_f32", "direct_grail_L50"):
        d = m1[name]
        rows = []
        for M in Ms:
            dt = best_time(lambda: jac_loop(d, env100, SW[M], 100), 5)
            rows.append({"M": M, "ms_per_100_rk4_steps": dt * 1000, "ns_per_spacecraft_rk4_step": dt / (100 * M) * 1e9})
            log("1T jac", name, M, "%.4f ms" % (dt * 1000))
        runtime["single_thread"][name + "_with_jacobian"] = rows
    # lunar-residual-only evaluation cost (no third bodies), single thread
    lun = {}
    for name in ("direct_grail_L20", "direct_grail_L30", "direct_grail_L50", "direct_grail_L100",
                 "sph32_tri_f32", "sph32_cub_f32", "sph48_cub_f32"):
        d = m1[name]
        rows = []
        for M in Ms:
            X = SW[M][:, :3]
            dt = best_time(lambda: d.lunar_icrf(env100[0], X), 5)
            rows.append({"M": M, "ns_per_spacecraft_evaluation": dt / M * 1e9})
        lun[name] = rows
    d = m1["sph32_cub_f32"]
    rows = []
    for M in Ms:
        X = SW[M][:, :3]
        dt = best_time(lambda: d.lunar_icrf(env100[0], X, jacobian=True), 5)
        rows.append({"M": M, "ns_per_spacecraft_evaluation": dt / M * 1e9})
    lun["sph32_cub_f32_with_jacobian"] = rows
    d = m1["direct_grail_L50"]
    rows = []
    for M in Ms:
        X = SW[M][:, :3]
        dt = best_time(lambda: d.lunar_icrf(env100[0], X, jacobian=True), 5)
        rows.append({"M": M, "ns_per_spacecraft_evaluation": dt / M * 1e9})
    lun["direct_grail_L50_with_fd_jacobian"] = rows
    runtime["lunar_only_single_thread"] = lun
    log("lunar-only", {k: [round(r["ns_per_spacecraft_evaluation"], 1) for r in v] for k, v in lun.items()})

    # OpenMP
    mo, sho = make_models(True, nth)
    for name, d in mo.items():
        rows = []
        for M in Ms[1:]:
            dt = best_time(lambda: d.rk4(env100, SW[M], H, 100), 5)
            rows.append({"M": M, "ms_per_100_rk4_steps": dt * 1000, "ns_per_spacecraft_rk4_step": dt / (100 * M) * 1e9,
                         "craft_steps_per_s": 100 * M / dt})
            log("OMP", name, M, "%.4f ms" % (dt * 1000))
        runtime["openmp"][name] = rows
    for name in ("sph32_cub_f32", "direct_grail_L50"):
        d = mo[name]
        rows = []
        for M in Ms[1:]:
            dt = best_time(lambda: jac_loop(d, env100, SW[M], 100), 5)
            rows.append({"M": M, "ms_per_100_rk4_steps": dt * 1000, "ns_per_spacecraft_rk4_step": dt / (100 * M) * 1e9})
            log("OMP jac", name, M, "%.4f ms" % (dt * 1000))
        runtime["openmp"][name + "_with_jacobian"] = rows
    # thread scaling at M = 10,000
    scal = {}
    for name in ("direct_grail_L50", "sph32_cub_f32", "sph32_tri_f32"):
        d = mo[name]
        rows = []
        for th in (1, 2, 4, nth):
            d.set_threads(th)
            dt = best_time(lambda: d.rk4(env100, SW[10000], H, 100), 3)
            rows.append({"threads": th, "ms_per_100_rk4_steps": dt * 1000})
        d.set_threads(nth)
        scal[name] = rows
        log("scaling", name, rows)
    runtime["openmp_thread_scaling_M10000"] = scal

    # full 24 h (4,000 steps) wall clock
    env_all = env24
    full = {}
    for label, models in (("single_thread", m1), ("openmp", mo)):
        for name in ("direct_grail_L50", "sph32_tri_f32", "sph32_cub_f32", "sph48_cub_f32"):
            d = models[name]
            for M in (1000, 10000):
                t0 = time.perf_counter()
                d.rk4(env_all, SW[M], H, 4000)
                dt = time.perf_counter() - t0
                full["%s|%s|M%d" % (label, name, M)] = dt
                log("24h", label, name, M, "%.3f s" % dt)
    runtime["full_24h_wall_s"] = full
    runtime["ephemeris_presampling_s_24h"] = None
    t0 = time.perf_counter()
    c.sample_env(ET_P, H, 4000)
    runtime["ephemeris_presampling_s_24h"] = time.perf_counter() - t0
    res["runtime"] = runtime

    # ================================================================ NumPy comparison (Part 4b recorded + rerun)
    comp = {"part4b_recorded": {}}
    for k, v in rb["runtime"]["rows"].items():
        comp["part4b_recorded"][k] = {str(r["M"]): r["ms_per_100_rk4_steps"] for r in v}
    log("numpy rerun")
    npm = {}
    shells_np = {}
    for key, dims, order in (("nested_spherical_trilinear_f32", (32, 91, 180), 1),
                             ("nested_spherical_tricubic_f32", (32, 91, 180), 3),
                             ("nested_spherical_fine_tricubic_f32", (48, 121, 240), 3)):
        shells_np[key] = b.BodyFixedShell(dims, order, "float32")
    nmods = {"direct_grail_L%d" % L: b.DE440Dynamics(None, b.Options(moon_L=L), ET_P) for L in (20, 30, 50, 100)}
    for k, s in shells_np.items():
        nmods[k] = b.DE440Dynamics(s, b.Options(), ET_P)
    for name, dyn in nmods.items():
        rows = {}
        for M in Ms:
            S0 = SW[M].T.copy()
            S = S0.copy()
            for i in range(2):
                S = b.rk4_step(dyn, S, i * H, H)
            nsteps = 10 if (name.startswith("direct") and M >= 1000) else 25
            best = float("inf")
            for _ in range(3):
                S = S0.copy()
                t0 = time.perf_counter()
                for i in range(nsteps):
                    S = b.rk4_step(dyn, S, i * H, H)
                best = min(best, (time.perf_counter() - t0) / nsteps * 100 * 1000)
            rows[str(M)] = best
            log("numpy", name, M, "%.2f ms" % best)
        npm[name] = rows
    comp["numpy_rerun_today"] = npm
    res["numpy_comparison"] = comp

    # speedup tables
    st = runtime["single_thread"]
    omp = runtime["openmp"]

    def get(rows, M):
        for r in rows:
            if r["M"] == M:
                return r["ms_per_100_rk4_steps"]
        return None

    tables = {"C_speedup_over_direct": {}, "numpy_to_C_speedup": {}}
    for M in Ms:
        for shell_k, np_k in (("sph32_tri_f32", "nested_spherical_trilinear_f32"),
                              ("sph32_cub_f32", "nested_spherical_tricubic_f32"),
                              ("sph48_cub_f32", "nested_spherical_fine_tricubic_f32")):
            for L in (20, 30, 50, 100):
                dk = "direct_grail_L%d" % L
                e = {"M": M, "shell": shell_k, "direct": dk,
                     "C_1T": get(st[dk], M) / get(st[shell_k], M),
                     "numpy_rerun": npm[dk][str(M)] / npm[np_k][str(M)]}
                if M != 1:
                    e["C_openmp"] = get(omp[dk], M) / get(omp[shell_k], M)
                tables["C_speedup_over_direct"].setdefault("%s_vs_%s" % (shell_k, dk), []).append(e)
    for M in Ms:
        for k, np_k in (("direct_grail_L20", "direct_grail_L20"), ("direct_grail_L30", "direct_grail_L30"),
                        ("direct_grail_L50", "direct_grail_L50"), ("direct_grail_L100", "direct_grail_L100"),
                        ("sph32_tri_f32", "nested_spherical_trilinear_f32"),
                        ("sph32_cub_f32", "nested_spherical_tricubic_f32"),
                        ("sph48_cub_f32", "nested_spherical_fine_tricubic_f32")):
            e = {"M": M, "model": k, "numpy_rerun_ms": npm[np_k][str(M)], "C_1T_ms": get(st[k], M),
                 "numpy_to_C_1T": npm[np_k][str(M)] / get(st[k], M)}
            if np_k in comp["part4b_recorded"] and str(M) in comp["part4b_recorded"][np_k]:
                e["part4b_recorded_numpy_ms"] = comp["part4b_recorded"][np_k][str(M)]
            if M != 1:
                e["C_openmp_ms"] = get(omp[k], M)
                e["numpy_to_C_openmp"] = npm[np_k][str(M)] / get(omp[k], M)
            tables["numpy_to_C_speedup"].setdefault(k, []).append(e)
    res["speedup_tables"] = tables

    # Moon-wide accuracy note from the Part 4b diagnostic
    try:
        D = np.load(os.path.join(HERE, "diag_v4b", "sweep.npy"), allow_pickle=True).item()
        mw = {}
        for tag in ("4a", "4b"):
            for m in ("m_tri", "m_cub", "f_cub"):
                vals = []
                for O in (0, 45, 90, 135, 180, 225, 270, 315):
                    ref = D[repr(((tag, O), "direct"))]
                    dd = np.linalg.norm(D[repr(((tag, O), m))] - ref, axis=1) * 1000
                    vals.append(float(np.sqrt(np.mean(dd ** 2))))
                mw["%s_%s" % (tag, m)] = {"min_rms_m": min(vals), "max_rms_m": max(vals), "by_longitude": vals}
        res["moon_wide_accuracy_from_part4b_diagnostic"] = mw
    except Exception as ex:  # pragma: no cover
        res["moon_wide_accuracy_from_part4b_diagnostic"] = {"error": str(ex)}

    res["wasm"] = {"built": False,
                   "check": "rustc 1.85.1 present but only the x86_64-unknown-linux-gnu std is installed (no wasm32 target); "
                            "emcc, clang, wasm-ld and zig not installed. No WebAssembly build attempted beyond this check."}
    res["total_seconds"] = time.time() - T0
    with open(os.path.join(HERE, "benchmark_v4c_results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log("done")


if __name__ == "__main__":
    main()
