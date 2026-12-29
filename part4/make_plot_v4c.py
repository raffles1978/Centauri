"""make_plot_v4c.py - Part 4c figure: compiled C (single-thread and 8-thread OpenMP) benchmarks of
direct GRAIL spherical harmonics vs the stretched spherical lunar sub-grid, on the Part 4b DE440 dynamics.

Reads benchmark_v4c_results.json and draws plot_v4c_compiled_swarm.png in the light publication theme of
make_plot_v4a.py / make_plot_v4b.py.

Panels
  (a) Single-thread compiled C runtime, ms per 100 RK4 steps, vs swarm size M.
  (b) Speed-up of the spherical shells over direct GRAIL vs harmonic degree L_max at M = 1,000:
      Python/NumPy vs 1-thread C vs 8-thread OpenMP C.
  (c) Per-spacecraft lunar-gravity evaluation cost (ns per craft evaluation, single thread).
  (d) Full 24 h (4,000 RK4 steps) DE440 + GRAIL 50x50 swarm wall-clock time, 1,000 and 10,000 craft.

Run: .venv/bin/python make_plot_v4c.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))


def series(rows, key="ms_per_100_rk4_steps"):
    return [r["M"] for r in rows], [r[key] for r in rows]


def get(rows, M, key="ms_per_100_rk4_steps"):
    for r in rows:
        if r["M"] == M:
            return r[key]
    return None


def main():
    res = json.load(open(os.path.join(HERE, "benchmark_v4c_results.json")))
    rt = res["runtime"]
    st, omp = rt["single_thread"], rt["openmp"]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                         "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(16.5, 13.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30, left=0.06, right=0.96, top=0.885, bottom=0.07)

    # ------------------------------------------------------------------ (a) single-thread C runtime
    ax = fig.add_subplot(gs[0, 0])
    direct_style = {20: ("#9e9e9e", "v"), 30: ("#6e6e6e", "^"), 50: ("#333333", "s"), 100: ("#000000", "P")}
    for L, (col, mk) in direct_style.items():
        xs, ys = series(st["direct_grail_L%d" % L])
        ax.plot(xs, ys, color=col, ls="--", marker=mk, lw=1.6, ms=6.5,
                label="Direct GRAIL L$_{max}$ = %d" % L)
    ax.plot(*series(st["sph32_tri_f32"]), color="#1f5fbf", ls="-", marker="o", lw=1.9, ms=7,
            label="Spherical (32, 91, 180) trilinear, float32")
    ax.plot(*series(st["sph32_cub_f32"]), color="#1a9850", ls="-", marker="D", lw=1.9, ms=6.5,
            label="Spherical (32, 91, 180) tricubic, float32")
    ax.plot(*series(st["sph48_cub_f32"]), color="#7b2d8e", ls="-", marker="h", lw=1.6, ms=7,
            label="Spherical (48, 121, 240) tricubic, float32")
    ax.plot(*series(st["sph32_cub_f32_with_jacobian"]), color="#e07a1f", ls="-.", marker="D", lw=1.5, ms=6,
            mfc="white", label="(32, 91, 180) tricubic + analytical 3$\\times$3 $\\partial a/\\partial r$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 200, 1000, 10000]); ax.set_xticklabels(["1", "200", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlim(0.7, 15000)
    ax.set_ylim(0.03, 1.2e6)
    ax.set_xlabel("Number of spacecraft M")
    ax.set_ylabel("Runtime (ms per 100 RK4 steps)")
    ax.set_title("(a) Single-thread compiled C runtime (DE440 dynamics):\n"
                 "direct GRAIL spherical harmonics vs spherical lunar shells")
    ax.grid(True, which="both", alpha=0.3)
    sp50_tri = [get(st["direct_grail_L50"], M) / get(st["sph32_tri_f32"], M) for M in (1, 200, 1000, 10000)]
    sp50_cub = [get(st["direct_grail_L50"], M) / get(st["sph32_cub_f32"], M) for M in (1, 200, 1000, 10000)]
    txt = "Speed-up vs direct GRAIL L$_{max}$ = 50 (1 thread)\n" + "\n".join(
        "M = %s:  trilinear %.0f$\\times$,  tricubic %.0f$\\times$" % (f"{M:,}", a_, b_)
        for M, a_, b_ in zip((1, 200, 1000, 10000), sp50_tri, sp50_cub))
    ax.text(0.985, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb"))
    ax.legend(loc="upper left", framealpha=0.92, ncol=1)

    # ------------------------------------------------------------------ (b) speed-up vs degree at M=1000
    ax = fig.add_subplot(gs[0, 1])
    Ls = [20, 30, 50, 100]
    npm = res["numpy_comparison"]["numpy_rerun_today"]
    npk = {"sph32_tri_f32": "nested_spherical_trilinear_f32", "sph32_cub_f32": "nested_spherical_tricubic_f32"}
    xpos = np.arange(len(Ls))
    groups = [("sph32_tri_f32", "numpy", "#1f5fbf", "//", "Trilinear shell, Python/NumPy"),
              ("sph32_tri_f32", "1T", "#1f5fbf", "", "Trilinear shell, C 1 thread"),
              ("sph32_tri_f32", "8T", "#1f5fbf", "..", "Trilinear shell, C 8-thread OpenMP"),
              ("sph32_cub_f32", "numpy", "#1a9850", "//", "Tricubic shell, Python/NumPy"),
              ("sph32_cub_f32", "1T", "#1a9850", "", "Tricubic shell, C 1 thread"),
              ("sph32_cub_f32", "8T", "#1a9850", "..", "Tricubic shell, C 8-thread OpenMP")]
    w = 0.135
    for gi, (sh, kind, col, hatch, lab) in enumerate(groups):
        vals = []
        for L in Ls:
            dk = "direct_grail_L%d" % L
            if kind == "numpy":
                vals.append(npm[dk]["1000"] / npm[npk[sh]]["1000"])
            elif kind == "1T":
                vals.append(get(st[dk], 1000) / get(st[sh], 1000))
            else:
                vals.append(get(omp[dk], 1000) / get(omp[sh], 1000))
        xs = xpos + (gi - 2.5) * w
        alpha = {"numpy": 0.45, "1T": 0.95, "8T": 0.75}[kind]
        ax.bar(xs, vals, w * 0.92, color=col, alpha=alpha, hatch=hatch, edgecolor="k", lw=0.5, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v * 1.06, "%.0f" % v, ha="center", va="bottom", fontsize=7.2, rotation=90,
                    color="#222222")
    ax.set_yscale("log")
    ax.set_ylim(1, 1500)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "500", "1,000"])
    ax.set_xticks(xpos); ax.set_xticklabels(["%d" % L for L in Ls])
    ax.set_xlabel("Direct GRAIL harmonic degree L$_{max}$")
    ax.set_ylabel("Speed-up of shell over direct GRAIL (M = 1,000)")
    ax.set_title("(b) Speed-up over direct GRAIL vs degree at M = 1,000:\n"
                 "Python/NumPy vs compiled C (1 thread) vs C (8-thread OpenMP)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.92, ncol=2, fontsize=8.0)

    # ------------------------------------------------------------------ (c) per-spacecraft evaluation cost
    ax = fig.add_subplot(gs[1, 0])
    lun = rt["lunar_only_single_thread"]
    style = [("direct_grail_L50", "#333333", "--", "s", "Direct GRAIL L$_{max}$ = 50"),
             ("direct_grail_L50_with_fd_jacobian", "#b22222", "--", "s", "Direct GRAIL L$_{max}$ = 50 + finite-difference $\\partial a/\\partial r$"),
             ("direct_grail_L100", "#000000", ":", "P", "Direct GRAIL L$_{max}$ = 100"),
             ("sph32_tri_f32", "#1f5fbf", "-", "o", "Spherical (32, 91, 180) trilinear, float32"),
             ("sph32_cub_f32", "#1a9850", "-", "D", "Spherical (32, 91, 180) tricubic, float32"),
             ("sph32_cub_f32_with_jacobian", "#e07a1f", "-.", "D", "(32, 91, 180) tricubic + analytical 3$\\times$3 $\\partial a/\\partial r$")]
    for k, col, ls, mk, lab in style:
        xs = [r["M"] for r in lun[k]]
        ys = [r["ns_per_spacecraft_evaluation"] for r in lun[k]]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=1.8, ms=7, label=lab,
                mfc="white" if "jacobian" in k else col)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 200, 1000, 10000]); ax.set_xticklabels(["1", "200", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlim(0.7, 15000)
    ax.set_ylim(60, 2.5e5)
    ax.set_xlabel("Number of spacecraft M in one batched call")
    ax.set_ylabel("Cost (ns per spacecraft evaluation, 1 thread)")
    ax.set_title("(c) Per-spacecraft lunar-gravity evaluation cost in C (lunar term only):\n"
                 "acceleration, and acceleration + 3$\\times$3 gravity gradient")
    ax.grid(True, which="both", alpha=0.3)
    d50 = get(lun["direct_grail_L50"], 10000, "ns_per_spacecraft_evaluation")
    tri = get(lun["sph32_tri_f32"], 10000, "ns_per_spacecraft_evaluation")
    cub = get(lun["sph32_cub_f32"], 10000, "ns_per_spacecraft_evaluation")
    cj = get(lun["sph32_cub_f32_with_jacobian"], 10000, "ns_per_spacecraft_evaluation")
    dj = get(lun["direct_grail_L50_with_fd_jacobian"], 10000, "ns_per_spacecraft_evaluation")
    txt = ("At M = 10,000:\n"
           "trilinear %.0f ns, tricubic %.0f ns (%.0f$\\times$, %.0f$\\times$ vs direct L = 50)\n"
           "tricubic + $\\partial a/\\partial r$ %.0f ns: %.0f$\\times$ vs direct L = 50 + FD gradient"
           % (tri, cub, d50 / tri, d50 / cub, cj, dj / cj))
    ax.text(0.985, 0.56, txt, transform=ax.transAxes, ha="right", va="center", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb"))
    ax.text(0.015, 0.03, "M = 1 is dominated by per-call overhead (frame rotation, ctypes)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.2, color="#444444")
    ax.legend(loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------ (d) full 24 h wall clock
    ax = fig.add_subplot(gs[1, 1])
    full = rt["full_24h_wall_s"]
    cats = [("single_thread", 1000), ("openmp", 1000), ("single_thread", 10000), ("openmp", 10000)]
    models = [("direct_grail_L50", "#333333", "Direct GRAIL L$_{max}$ = 50"),
              ("sph32_cub_f32", "#1a9850", "Spherical (32, 91, 180) tricubic, float32"),
              ("sph48_cub_f32", "#7b2d8e", "Spherical (48, 121, 240) tricubic, float32"),
              ("sph32_tri_f32", "#1f5fbf", "Spherical (32, 91, 180) trilinear, float32")]
    w = 0.19
    xc = np.arange(len(cats))
    for mi, (mk, col, lab) in enumerate(models):
        vals = [full["%s|%s|%d" % (thr, mk, M)] for thr, M in cats]
        xs = xc + (mi - 1.5) * w
        ax.bar(xs, vals, w * 0.92, color=col, alpha=0.9, edgecolor="k", lw=0.5, label=lab)
        for x, v in zip(xs, vals):
            lab_v = "%.0f s" % v if v >= 100 else ("%.1f s" % v if v >= 10 else "%.2f s" % v)
            ax.text(x, v * 1.08, lab_v, ha="center", va="bottom", fontsize=7.6, rotation=90, color="#222222")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 3e4)
    ax.set_xticks(xc)
    ax.set_xticklabels(["1,000 craft\n1 thread", "1,000 craft\n8 threads", "10,000 craft\n1 thread",
                        "10,000 craft\n8 threads"])
    ax.set_ylabel("Wall-clock time for 24 h (4,000 RK4 steps)")
    ax.set_title("(d) Full 24 h DE440 swarm propagation in ~100 km LLO:\n"
                 "direct GRAIL 50$\\times$50 vs spherical lunar shells, compiled C")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    lines = []
    for thr, M in cats:
        d = full["%s|direct_grail_L50|%d" % (thr, M)]
        cu = full["%s|sph32_cub_f32|%d" % (thr, M)]
        tr = full["%s|sph32_tri_f32|%d" % (thr, M)]
        lines.append("%s, %s: tricubic %.0f$\\times$, trilinear %.0f$\\times$" % (
            f"{M:,}", "1T" if thr == "single_thread" else "8T", d / cu, d / tr))
    ax.text(0.985, 0.97, "Speed-up vs direct L = 50\n" + "\n".join(lines), transform=ax.transAxes,
            ha="right", va="top", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb"))
    ax.legend(loc="upper left", framealpha=0.92)

    fig.suptitle("Centauri pilot-field v4c: compiled C swarm engine for direct GRAIL gravity "
                 "vs the body-fixed spherical lunar shell (DE440 dynamics)", fontsize=14, y=0.962)
    out_path = os.path.join(HERE, "plot_v4c_compiled_swarm.png")
    fig.savefig(out_path, dpi=200)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
