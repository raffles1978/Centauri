"""
benchmark_v3.py - benchmarks for the 3D cislunar pilot-field prototype (v3).

Reference: SciPy DOP853 (rtol=1e-11, atol=1e-13) on the exact direct dynamics.
Test trajectories (pure 3D CR3BP):
  * 3D L2 southern halo orbit, refined by single shooting (one full period),
  * 3D inclined close lunar flyby (~9,100 km perilune, ~79 deg Moon-relative inclination), 2 TU.
Comparisons: uniform 3D grid vs analytical core + trilinear residual grid vs direct evaluation,
for pure CR3BP and for the perturbed model (Sun + Earth/Moon J2 + SRP), including the effect of
putting J2 in the residual grid vs in the analytical core, and of the Sun-phase representation
(frozen snapshot, K phase slices, Fourier in the Sun angle, or exact analytical Sun/SRP with only
the static residual gridded).  Runtime: ms per 100 fixed RK4 steps, best of 3 after warm-up.
Writes benchmark_v3_results.json and plot_v3_3d_orbits_and_benchmarks.png.
Run: .venv/bin/python benchmark_v3.py
"""
import json, math, os, platform, time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import pilot_field_v3 as v3

MU, LU_KM = v3.MU, v3.LU_KM
LS = [32, 48, 64]
L_RT = 64
RK45 = dict(v3.RK45_DEFAULTS)
REF = dict(method="DOP853", rtol=1e-11, atol=1e-13)
STEPS_PER_2PI = 2000
N_SAMPLES = 401
MASC = v3.LunarMascons.fibonacci(50)
D = v3.Dynamics
PERT = v3.PERTURBED
HEAVY = D(sun=True, j2_earth=True, j2_moon=True, srp=True, mascons=MASC)
FLYBY_IC = [0.656, 0.024, 0.25, 0.75, 0.307, -0.457]
FLYBY_T = 2.0


def analytic_time(dyn):
    """Same dynamics, but Sun gravity + SRP evaluated analytically and only the static residual gridded."""
    return replace(dyn, grid_time_terms=False)


# ------------------------------------------------------------------ trajectories
def halo_ic():
    x0, vy0 = 1.17924604992773, -0.16448346350982776
    for z0 in np.arange(-0.045, -0.0601, -0.005):       # continuation along the southern family
        h = v3.correct_halo(x0, float(z0), vy0, fix="z0")
        x0, vy0 = h["x0"], h["vy0"]
    h = v3.correct_halo(x0, -0.06, vy0, fix="z0")
    p = v3.halo_properties(h["state0"], h["T"])
    th, se, _ = v3.halo_half_period_crossing(h["x0"], h["z0"], h["vy0"])
    info = {k: h[k] for k in ("x0", "z0", "vy0", "T", "half_period_residual", "iterations")}
    info.update({k: p[k] for k in p if k != "traj"})
    info["half_period_crossing_state"] = [float(q) for q in se]
    info["state0"] = [float(q) for q in h["state0"]]
    info["family"] = "Earth-Moon L2 southern halo (z < 0 at the far-side xz-plane crossing)"
    return h["state0"], h["T"], info


def flyby_info(ic, T):
    f = v3.direct_accel(v3.PURE)
    sol = solve_ivp(lambda t, s: v3.deriv(f, s.reshape(6, 1), t)[:, 0], (0, T), ic, **REF, dense_output=True)
    rm = lambda t: float(np.linalg.norm(sol.sol(t)[:3] - v3.MOON))
    ts = np.linspace(0, T, 20001)
    r = np.array([rm(t) for t in ts])
    i = int(np.argmin(r))
    res = minimize_scalar(rm, bracket=(ts[i - 2], ts[i], ts[i + 2]), method="brent", options={"xtol": 1e-14})
    tca = float(res.x)
    # Moon-relative inclination of the flyby plane around closest approach
    tt = np.linspace(tca - 0.02, tca + 0.02, 41)
    S = sol.sol(tt)
    rel = S[:3].T - v3.MOON
    hvec = np.cross(rel, S[3:].T)
    hn = hvec / np.linalg.norm(hvec, axis=1)[:, None]
    inc = float(np.degrees(np.arccos(np.clip(np.abs(hn[:, 2]).mean(), 0, 1))))
    Y = sol.sol(ts)
    return {"state0": [float(q) for q in ic], "duration_TU": T, "duration_days": T * v3.TU_S / 86400,
            "t_closest_approach_TU": tca, "perilune_LU": float(res.fun), "perilune_km": float(res.fun * LU_KM),
            "moon_relative_inclination_deg": inc,
            "C_J": float(v3.jacobi(np.array(ic).reshape(6, 1))[0]),
            "start_out_of_plane_km": ic[2] * LU_KM,
            "extent": {"x": [float(Y[0].min()), float(Y[0].max())], "y": [float(Y[1].min()), float(Y[1].max())],
                        "z": [float(Y[2].min()), float(Y[2].max())]}}


def reference(dyn, ic, T, t_eval):
    f = v3.direct_accel(dyn)
    sol = solve_ivp(lambda t, s: v3.deriv(f, s.reshape(6, 1), t)[:, 0], (0, T), ic, t_eval=t_eval, **REF)
    assert sol.success, sol.message
    return sol.y


def propagate(fn, ic, T, t_eval, integ, n_rk4):
    s0 = np.array(ic, dtype=float).reshape(6, 1)
    if integ == "rk4":
        smp = v3.rk4_propagate(fn, s0, T, n_rk4)[1]
        extra = {"steps": n_rk4}
    else:
        st = v3.RK45Stats()
        smp = v3.rk45_propagate(fn, s0, T, t_eval=t_eval, stats=st, **RK45)[1]
        extra = {"accepted": st.accepted, "rejected": st.rejected, "capped": st.capped}
    tr = np.array([s[:, 0] for s in smp]).T
    return tr, extra


def metrics(tr, ref):
    d = np.sqrt(np.sum((tr[:3] - ref[:3]) ** 2, axis=0))
    d = np.nan_to_num(d, nan=1e9, posinf=1e9)
    cj = v3.jacobi(tr)
    return {"rms_pos_err_LU": float(np.sqrt(np.mean(d ** 2))), "max_pos_err_LU": float(np.max(d)),
            "rms_pos_err_km": float(np.sqrt(np.mean(d ** 2)) * LU_KM),
            "max_jacobi_drift": float(np.nanmax(np.abs(cj - cj[0])))}


def evaluate(grid_or_fn, ic, T, t_eval, ref, n_rk4, ref_rk4=None):
    fn = grid_or_fn if callable(grid_or_fn) else v3.field_accel(grid_or_fn)
    out = {}
    for integ in ("rk45", "rk4"):
        tr, extra = propagate(fn, ic, T, t_eval, integ, n_rk4)
        rr = ref if integ == "rk45" else ref_rk4
        out[integ] = {**metrics(tr, rr), **extra}
    return out


def mem(g):
    return {"memory_MB_float64": g.memory_MB(8), "memory_MB_float32": g.memory_MB(4),
            "stored_grids": len(g.P)}


# ------------------------------------------------------------------ accuracy jobs
def accuracy_job(job):
    orb, bgname, ic, T = job
    dyn = {"pure": v3.PURE, "perturbed": PERT}[bgname]
    t_eval = np.linspace(0.0, T, N_SAMPLES)
    n_rk4 = int(round(STEPS_PER_2PI * T / (2 * math.pi)))
    ref = reference(dyn, ic, T, t_eval)
    ref_rk4 = reference(dyn, ic, T, np.linspace(0.0, T, n_rk4 + 1))
    res = {"direct": evaluate(v3.direct_accel(dyn), ic, T, t_eval, ref, n_rk4, ref_rk4), "by_L": []}
    for L in LS:
        row = {"L": L}
        rep = dict(sun_rep="static") if bgname == "pure" else dict(sun_rep="fourier", harmonics=4)
        gu = v3.ResidualField3D(L=L, dyn=dyn, uniform=True, **rep)
        row["uniform_3d"] = {**evaluate(gu, ic, T, t_eval, ref, n_rk4, ref_rk4), **mem(gu)}
        if bgname == "pure":
            gr = v3.ResidualField3D(L=L, dyn=dyn)
            row["core_residual"] = {**evaluate(gr, ic, T, t_eval, ref, n_rk4, ref_rk4), **mem(gr)}
        else:
            variants = {
                "fourier4_j2grid": (dyn, dict(sun_rep="fourier", harmonics=4), False),
                "fourier4_j2core": (dyn, dict(sun_rep="fourier", harmonics=4), True),
                "fourier2_j2grid": (dyn, dict(sun_rep="fourier", harmonics=2), False),
                "fourier2_j2core": (dyn, dict(sun_rep="fourier", harmonics=2), True),
                "phase16_j2grid": (dyn, dict(sun_rep="phase", n_phase=16), False),
                "phase16_j2core": (dyn, dict(sun_rep="phase", n_phase=16), True),
                "phase32_j2grid": (dyn, dict(sun_rep="phase", n_phase=32), False),
                "phase32_j2core": (dyn, dict(sun_rep="phase", n_phase=32), True),
                "frozen_j2grid": (dyn, dict(sun_rep="frozen"), False),
                "frozen_j2core": (dyn, dict(sun_rep="frozen"), True),
                "analytic_time_j2grid": (analytic_time(dyn), dict(), False),
                "analytic_time_j2core": (analytic_time(dyn), dict(), True),
            }
            for name, (dd, kw, jc) in variants.items():
                g = v3.ResidualField3D(L=L, dyn=dd, j2_in_core=jc, **kw)
                row[name] = {**evaluate(g, ic, T, t_eval, ref, n_rk4, ref_rk4), **mem(g)}
            row["core_residual"] = row["fourier4_j2grid"]   # headline residual: Sun in grid (Fourier order 4)
        res["by_L"].append(row)
    res["rk4_steps"] = n_rk4
    return job[:2], res


# ------------------------------------------------------------------ perturbation breakdown
def perturbation_breakdown(ic, T):
    t_eval = np.linspace(0.0, T, N_SAMPLES)
    base = reference(v3.PURE, ic, T, t_eval)
    cases = {"sun_gravity": D(sun=True), "earth_j2": D(j2_earth=True), "moon_j2": D(j2_moon=True),
             "srp": D(srp=True), "srp_with_shadow": D(srp=True, shadow=True),
             "all_combined": PERT, "all_combined_with_shadow": replace(PERT, shadow=True),
             "heavy_all_plus_50_mascons": HEAVY}
    out = {}
    series = {}
    for k, d in cases.items():
        Y = reference(d, ic, T, t_eval)
        dd = np.sqrt(np.sum((Y[:3] - base[:3]) ** 2, axis=0)) * LU_KM
        out[k] = {"rms_shift_km": float(np.sqrt(np.mean(dd ** 2))), "final_shift_km": float(dd[-1]),
                  "max_shift_km": float(dd.max())}
        series[k] = dd
    # shadow encounters: fraction of samples in umbra along the combined trajectory
    return out, series, t_eval


def shadow_fraction(dyn, ic, T):
    t_eval = np.linspace(0.0, T, 2001)
    Y = reference(dyn, ic, T, t_eval)
    sx, sy = v3.sun_position(t_eval, dyn.theta0)
    nu = np.ones_like(t_eval)
    for body, R in ((v3.EARTH, v3.R_E), (v3.MOON, v3.R_M)):
        bx, by, bz = Y[0] - body[0], Y[1] - body[1], Y[2] - body[2]
        sn = np.hypot(sx, sy)
        ux, uy = -sx / sn, -sy / sn
        along = bx * ux + by * uy
        px, py = bx - along * ux, by - along * uy
        nu = nu * np.where((along > 0) & (px * px + py * py + bz * bz < R * R), 0.0, 1.0)
    return float(np.mean(nu < 0.5))


# ------------------------------------------------------------------ runtime
def best_time(fn, reps=3):
    fn()
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def cloud(M):
    """M light test bodies spread across cislunar space (deterministic, as in v1/v2, plus z, vz)."""
    r = np.random.default_rng(1)
    return np.stack([r.uniform(-1.2, 1.3, M), r.uniform(-1.2, 1.2, M), r.uniform(-0.4, 0.4, M),
                     r.uniform(-0.5, 0.5, M), r.uniform(-0.5, 0.5, M), r.uniform(-0.2, 0.2, M)])


def run_runtime():
    N, dt = 100, 0.005
    out = {"L": L_RT, "steps": N, "dt": dt, "units": "ms per 100 RK4 steps (best of 3 after warm-up)",
           "backgrounds": {}}
    bgs = {"pure_3d_cr3bp": v3.PURE, "perturbed_sun_j2_srp": PERT, "heavy_perturbed_plus_50_mascons": HEAVY}
    for bname, dyn in bgs.items():
        methods = {}
        pre = {}
        t0 = time.perf_counter(); g = v3.ResidualField3D(L=L_RT, dyn=dyn, uniform=True,
                                                        **({} if not dyn.time_dependent else dict(sun_rep="fourier", harmonics=4)))
        pre["uniform_3d"] = time.perf_counter() - t0
        methods["uniform_3d"] = (v3.field_accel(g), g)
        if dyn.time_dependent:
            specs = {"core_residual_fourier4": (dyn, dict(sun_rep="fourier", harmonics=4)),
                     "core_residual_phase16": (dyn, dict(sun_rep="phase", n_phase=16)),
                     "core_residual_phase32": (dyn, dict(sun_rep="phase", n_phase=32)),
                     "core_residual_analytic_time": (analytic_time(dyn), dict()),
                     "core_residual_analytic_time_j2core": (analytic_time(dyn), dict(j2_in_core=True))}
        else:
            specs = {"core_residual": (dyn, dict())}
        for nm, (dd, kw) in specs.items():
            t0 = time.perf_counter(); g = v3.ResidualField3D(L=L_RT, dyn=dd, **kw)
            pre[nm] = time.perf_counter() - t0
            methods[nm] = (v3.field_accel(g), g)
        methods["direct"] = (v3.direct_accel(dyn), None)
        rows = []
        for M in (1, 200, 1000):
            s0 = cloud(M)
            row = {"M": M}
            for nm, (fn, _) in methods.items():
                row[nm + "_ms"] = round(1000 * best_time(
                    lambda fn=fn: v3.rk4_propagate(fn, s0, N * dt, N, record=False)), 3)
            rows.append(row)
        out["backgrounds"][bname] = {
            "label": dyn.label(),
            "precompute_s": {k: round(v, 3) for k, v in pre.items()},
            "memory_MB_float64": {k: g.memory_MB(8) for k, (_, g) in methods.items() if g is not None},
            "rows": rows}
    # extra: heavier static backgrounds, to locate the crossover vs background complexity
    extra = []
    for n in (50, 200, 500):
        d = D(sun=True, j2_earth=True, j2_moon=True, srp=True, mascons=v3.LunarMascons.fibonacci(n))
        fns = {"direct": v3.direct_accel(d),
               "core_residual_analytic_time": v3.field_accel(v3.ResidualField3D(L=L_RT, dyn=analytic_time(d))),
               "uniform_3d": v3.field_accel(v3.ResidualField3D(L=L_RT, dyn=d, uniform=True,
                                                            sun_rep="fourier", harmonics=4))}
        for M in (1, 200, 1000):
            s0 = cloud(M)
            row = {"n_mascons": n, "M": M}
            for nm, fn in fns.items():
                row[nm + "_ms"] = round(1000 * best_time(
                    lambda fn=fn: v3.rk4_propagate(fn, s0, N * dt, N, record=False)), 3)
            extra.append(row)
    out["mascon_count_scan"] = extra
    return out


# ------------------------------------------------------------------ plot
C = {"uniform_3d": "#d1495b", "core_residual": "#1f5fbf", "direct": "#2a9d8f",
     "pure": "#1f5fbf", "pert": "#e07a1f", "flyby": "#6a3d9a"}


def make_plot(res, path="plot_v3_3d_orbits_and_benchmarks.png"):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                         "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
    fig = plt.figure(figsize=(16.5, 13.2))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22, left=0.06, right=0.975, top=0.92, bottom=0.06)

    # ---- (a) 3D orbits
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    tr = res["trajectories"]
    hp, hq, fb = np.array(tr["halo_pure"]), np.array(tr["halo_perturbed"]), np.array(tr["flyby_pure"])
    fp = np.array(tr["flyby_perturbed"])
    ax.plot(hp[0], hp[1], hp[2], color=C["pure"], lw=2.2, label="L2 southern halo, pure CR3BP")
    ax.plot(hq[0], hq[1], hq[2], color=C["pert"], lw=1.8, ls="--", label="L2 halo, Sun + J2 + SRP")
    ax.plot(fb[0], fb[1], fb[2], color=C["flyby"], lw=2.0, label="Inclined close lunar flyby")
    ax.scatter([-MU], [0], [0], s=150, color="#2b6cb0", edgecolor="k", depthshade=False, label="Earth")
    ax.scatter([1 - MU], [0], [0], s=70, color="#9aa0a6", edgecolor="k", depthshade=False, label="Moon")
    ax.scatter([v3.L2_X], [0], [0], s=45, marker="x", color="k", depthshade=False, label="L2")
    ax.set_xlim(-0.2, 1.6); ax.set_ylim(-1.45, 0.35); ax.set_zlim(-0.35, 0.35)
    ax.set_box_aspect((1.8, 1.8, 0.7))
    ax.set_xlabel("x (LU)", labelpad=6); ax.set_ylabel("y (LU)", labelpad=6); ax.set_zlabel("z (LU)", labelpad=2)
    ax.view_init(elev=24, azim=-58)
    ax.set_title("(a) 3D orbits in the Earth–Moon rotating frame", pad=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 0.98), framealpha=0.9)

    # ---- (b) accuracy vs L
    ax = fig.add_subplot(gs[0, 1])
    acc = res["accuracy"]
    floor = 1e-13
    for orb, ls, mk, tag in (("halo", "-", "o", "halo"), ("flyby", "--", "s", "flyby")):
        info = acc["pure"][orb]
        for m, lab in (("uniform_3d", "Uniform 3D grid"), ("core_residual", "Core + residual 3D grid")):
            ys = [max(r[m]["rk45"]["rms_pos_err_LU"], floor) for r in info["by_L"]]
            ax.plot(LS, ys, ls=ls, marker=mk, color=C[m], lw=2, ms=6, label=f"{lab} – {tag}")
        dd = max(info["direct"]["rk45"]["rms_pos_err_LU"], floor)
        ax.axhline(dd, color=C["direct"], ls=ls, lw=1.2, alpha=0.8, label=f"Direct – {tag}")
    # memory annotations for the core+residual halo curve
    info = acc["pure"]["halo"]
    for i, r in enumerate(info["by_L"]):
        y = max(r["core_residual"]["rk45"]["rms_pos_err_LU"], floor)
        dy = -22 if i == 0 else 12
        last = i == len(info["by_L"]) - 1
        ax.annotate(f"{r['core_residual']['memory_MB_float64']:.2f} MB",
                    (r["L"], y), textcoords="offset points", xytext=(-10 if last else 14, dy),
                    ha="right" if last else "left", fontsize=8.5,
                    color=C["core_residual"],
                    arrowprops=dict(arrowstyle="-", color=C["core_residual"], lw=0.6) if i == 0 else None)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(LS); ax.set_xticklabels([f"{L}³" for L in LS]); ax.minorticks_off()
    ax.set_xlabel("3D grid size L × L × L")
    ax.set_ylabel("Position RMS error vs DOP853 reference (LU)")
    ax.set_title("(b) Accuracy, pure 3D CR3BP (adaptive RK45); labels = grid memory (float64)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), ncol=2)
    ax.set_ylim(1e-13, 1e2)

    # ---- (c) perturbation breakdown
    ax = fig.add_subplot(gs[1, 0])
    pb = res["perturbation_breakdown"]["halo"]
    keys = ["sun_gravity", "earth_j2", "moon_j2", "srp", "all_combined"]
    labels = ["Sun\ngravity", "Earth\nJ2", "Moon\nJ2", "SRP", "All\ncombined"]
    cols = ["#e07a1f", "#2b6cb0", "#9aa0a6", "#d4a017", "#7b2d8e"]
    x = np.arange(len(keys)); w = 0.38
    fin = [pb[k]["final_shift_km"] for k in keys]
    rms = [pb[k]["rms_shift_km"] for k in keys]
    b1 = ax.bar(x - w / 2, fin, w, color=cols, label="Shift at end of 1 halo period")
    b2 = ax.bar(x + w / 2, rms, w, color=cols, alpha=0.5, hatch="//", label="RMS shift over 1 halo period")
    for bars in (b1, b2):
        for bb in bars:
            v = bb.get_height()
            ax.text(bb.get_x() + bb.get_width() / 2, v * 1.25, f"{v:,.1f}" if v < 100 else f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(0.1, max(fin) * 30)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Position difference from pure-CR3BP halo (km)")
    ax.set_title("(c) Perturbation breakdown on the L2 southern halo (1 period ≈ %.2f d)"
                 % (res["orbits"]["halo"]["period_days"]))
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", which="both", alpha=0.3)

    # ---- (d) runtime
    ax = fig.add_subplot(gs[1, 1])
    rt = res["runtime"]["backgrounds"]
    Ms = [1, 200, 1000]
    xpos = np.arange(len(Ms))
    styles = {
        ("pure_3d_cr3bp", "direct"): ("#2a9d8f", ":", "o"),
        ("pure_3d_cr3bp", "core_residual"): ("#1f5fbf", ":", "o"),
        ("perturbed_sun_j2_srp", "direct"): ("#2a9d8f", "--", "s"),
        ("perturbed_sun_j2_srp", "core_residual_analytic_time"): ("#1f5fbf", "--", "s"),
        ("heavy_perturbed_plus_50_mascons", "direct"): ("#2a9d8f", "-", "D"),
        ("heavy_perturbed_plus_50_mascons", "core_residual_analytic_time"): ("#1f5fbf", "-", "D"),
    }
    nice = {"pure_3d_cr3bp": "pure", "perturbed_sun_j2_srp": "Sun+J2+SRP",
            "heavy_perturbed_plus_50_mascons": "+50 mascons"}
    for (bg, m), (col, ls, mk) in styles.items():
        ys = [r[m + "_ms"] for r in rt[bg]["rows"]]
        kind = "direct" if m == "direct" else "core + residual"
        ax.plot(xpos, ys, ls=ls, marker=mk, color=col, lw=2, ms=6, label=f"{kind} – {nice[bg]}")
    ax.set_yscale("log")
    ax.set_xticks(xpos); ax.set_xticklabels([str(m) for m in Ms])
    ax.set_xlabel("Number of bodies M")
    ax.set_ylabel("Runtime (ms per 100 RK4 steps)")
    ax.set_title(f"(d) Runtime scaling, L = {L_RT}³ (residual: exact Sun/SRP, static part gridded)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", ncol=2)

    fig.suptitle("Centauri 3D pilot-field v3: analytical Earth–Moon core + 3D residual grid, "
                 "with Sun, Earth/Moon J2 and solar radiation pressure", fontsize=14)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    s_halo, T_halo, hinfo = halo_ic()
    finfo = flyby_info(FLYBY_IC, FLYBY_T)
    orbits = {"halo": (list(map(float, s_halo)), T_halo), "flyby": (FLYBY_IC, FLYBY_T)}
    nproc = min(8, os.cpu_count() or 1)
    with Pool(nproc) as pool:
        jobs = [(o, b, orbits[o][0], orbits[o][1]) for b in ("pure", "perturbed") for o in orbits]
        results = pool.map(accuracy_job, jobs)
    # Runtime is timed on its own, after the accuracy jobs, so worker processes do not
    # contend for CPU and distort the "best of 3" timings.
    rt = run_runtime()
    acc = {"pure": {}, "perturbed": {}}
    for (o, b), r in results:
        acc[b][o] = r
    pb_h, series_h, t_h = perturbation_breakdown(orbits["halo"][0], T_halo)
    pb_f, series_f, t_f = perturbation_breakdown(FLYBY_IC, FLYBY_T)
    shadow = {"halo_all_combined": shadow_fraction(PERT, orbits["halo"][0], T_halo),
              "flyby_all_combined": shadow_fraction(PERT, FLYBY_IC, FLYBY_T)}
    # trajectories for the figure
    tt_h = np.linspace(0, T_halo, 1200)
    tt_f = np.linspace(0, FLYBY_T, 800)
    traj = {"halo_pure": reference(v3.PURE, orbits["halo"][0], T_halo, tt_h).tolist(),
            "halo_perturbed": reference(PERT, orbits["halo"][0], T_halo, tt_h).tolist(),
            "flyby_pure": reference(v3.PURE, FLYBY_IC, FLYBY_T, tt_f).tolist(),
            "flyby_perturbed": reference(PERT, FLYBY_IC, FLYBY_T, tt_f).tolist()}
    res = {
        "generated": time.strftime("%Y-%m-%d %H:%M"), "platform": platform.platform(),
        "numpy": np.__version__,
        "constants": {"mu": MU, "LU_km": LU_KM, "TU_s": v3.TU_S, "GM_earth_plus_moon": v3.GM_EARTH + v3.GM_MOON,
                      "mu_sun": v3.MU_SUN, "a_sun_LU": v3.A_SUN, "omega_sun": v3.OMEGA_SUN,
                      "J2_earth": v3.J2_E, "R_earth_LU": v3.R_E, "J2_moon": v3.J2_M, "R_moon_LU": v3.R_M,
                      "P0_srp_N_m2": v3.P0_SRP, "CR_A_over_m": v3.CR_A_M,
                      "srp_accel_LU_TU2": v3.P0_SRP * v3.CR_A_M * v3.TU_S**2 / (LU_KM * 1e3),
                      "L2_x": v3.L2_X, "sun_theta0": 0.0,
                      "grid_box": [[-1.6, 1.6], [-1.6, 1.6], [-0.6, 0.6]]},
        "reference": "scipy solve_ivp DOP853 rtol=1e-11 atol=1e-13 on the exact direct dynamics",
        "rk45": {"method": "Dormand-Prince 5(4), FSAL, shared step across bodies", **RK45},
        "rk4": {"steps_per_2pi": STEPS_PER_2PI},
        "jacobi_note": "C_J = 2U - v^2 is conserved only in the pure CR3BP; with perturbations |dC_J| includes "
                       "the physical change, so it is reported but is not an error measure there.",
        "orbits": {"halo": hinfo, "flyby": finfo},
        "accuracy": acc,
        "perturbation_breakdown": {
            "halo": pb_h, "flyby": pb_f, "shadow_fraction_of_samples": shadow,
            "halo_shift_series_km": {k: [round(float(q), 4) for q in v] for k, v in series_h.items()},
            "definition": "difference between the perturbed and pure-CR3BP trajectories from the same initial "
                          "state, sampled at equal times"},
        "runtime": rt,
        "trajectories": traj,
    }
    make_plot(res)
    res["total_seconds"] = round(time.perf_counter() - t_start, 2)
    with open("benchmark_v3_results.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print("done in", res["total_seconds"], "s")


if __name__ == "__main__":
    main()
