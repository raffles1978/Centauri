"""make_plot_v4b.py - Part 4b figure: real JPL DE440 ephemerides + DE440 lunar PA libration with the
Part 4a body-fixed GRAIL 50x50 stretched spherical lunar sub-grid.

Reads benchmark_v4b_results.json and plot_data_v4b.npz (both written by benchmark_v4b.py) and draws
plot_v4b_de440.png in the light publication theme of make_plot_v4a.py. No propagation is done here.

Panels
  (a) DE440 Earth-Moon distance over one anomalistic month, with perigee/apogee epochs, and the
      sub-Earth longitude/latitude in the lunar Principal Axis frame (optical libration).
  (b) 24 h, 100 km polar LLO: RMS position error at lunar perigee vs apogee for the unchanged
      Part 4a shells, next to the size of the real-ephemeris effects (simplified models vs full
      DE440 + PA).
  (c) Real-DE440 lunar flyby (~179 km perilune): altitude across the 10,000 km handoff (left axis)
      and position error along the pass (right axis).
  (d) End-to-end DE440 swarm runtime: direct GRAIL (L_max = 20, 30, 50) vs nested spherical shell.

Run: .venv/bin/python make_plot_v4b.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
R_REF_KM = 1738.0


def rms(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


def main():
    res = json.load(open(os.path.join(HERE, "benchmark_v4b_results.json")))
    P = np.load(os.path.join(HERE, "plot_data_v4b.npz"))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                         "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(16.5, 13.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30, left=0.06, right=0.94, top=0.92, bottom=0.09)

    # ------------------------------------------------------------------ (a) distance + libration
    ax = fig.add_subplot(gs[0, 0])
    t = P["month_t_days"]
    d = P["month_dist_km"]
    t0 = float(P["month_t0_et"])
    tp = (float(P["perigee_et"]) - t0) / 86400.0
    ta = (float(P["apogee_et"]) - t0) / 86400.0
    em = res["verification"]["earth_moon_distance"]
    l1, = ax.plot(t, d / 1e3, color="#1f3b6e", lw=2.2, label="Earth\u2013Moon distance (DE440)")
    ax.axhline(384.4, color="#1f3b6e", lw=1.0, ls=":", alpha=0.7)
    ax.text(t[-1] - 0.3, 384.4 + 0.8, "CR3BP mean LU = 384,400 km", ha="right", va="bottom",
            fontsize=8.3, color="#1f3b6e")
    dp, da = em["perigees"][0]["km"], em["apogees"][1]["km"]
    ax.plot([tp], [dp / 1e3], marker="v", ms=9, color="#b22222", ls="none", zorder=5)
    ax.plot([ta], [da / 1e3], marker="^", ms=9, color="#b22222", ls="none", zorder=5)
    ax.annotate("Perigee 24 Dec 2026\n%.0f km (LLO + flyby epoch)" % dp, (tp, dp / 1e3),
                textcoords="offset points", xytext=(14, -12), ha="left", va="top", fontsize=8.6,
                color="#b22222")
    ax.annotate("Apogee 7 Jan 2027\n%.0f km  (LLO epoch)" % da, (ta, da / 1e3),
                textcoords="offset points", xytext=(-8, 6), ha="right", va="bottom", fontsize=8.6,
                color="#b22222")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(344, 412)
    ax.set_xlabel("Days from %s (TDB)" % em["window"].split(" to ")[0])
    ax.set_ylabel("Earth\u2013Moon distance (10$^3$ km)", color="#1f3b6e")
    ax.tick_params(axis="y", labelcolor="#1f3b6e")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l2, = ax2.plot(t, P["month_lon"], color="#1a9850", lw=1.5, label="Sub-Earth longitude (PA frame)")
    l3, = ax2.plot(t, P["month_lat"], color="#7b2d8e", lw=1.5, ls="--", label="Sub-Earth latitude (PA frame)")
    ax2.axhline(0, color="#888888", lw=0.7)
    ax2.set_ylim(-24, 12)
    ax2.set_ylabel("Sub-Earth libration angle (deg)", color="#333333")
    o = res["verification"]["orientation"]
    ax2.text(0.015, 0.03, "Libration range: lon %.1f\u00b0 to +%.1f\u00b0,  lat \u00b1%.1f\u00b0"
             % (o["sub_earth_longitude_deg"][0], o["sub_earth_longitude_deg"][1],
                max(abs(x) for x in o["sub_earth_latitude_deg"])),
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb"))
    ax.legend(handles=[l1, l2, l3], loc="upper left", framealpha=0.92)
    ax.set_title("(a) Real DE440 Earth\u2013Moon distance over one anomalistic month (%.2f d)\n"
                 "and lunar Principal Axis sub-Earth libration"
                 % em["anomalistic_month_days"])

    # ------------------------------------------------------------------ (b) LLO perigee vs apogee
    ax = fig.add_subplot(gs[0, 1])
    A = res["trajectory_A"]

    def acc(ep, model):
        return [r for r in A[ep]["accuracy_rk4_4000"] if r["model"] == model][0]["rms_m"]

    def phys(ep, key):
        return A[ep]["real_ephemeris_effects"][key]["vs_full_de440_pa"]["rms_m"]

    groups = [
        ("Direct GRAIL\n50$\\times$50\n(RK4 floor)", lambda ep: acc(ep, "direct"), "shell"),
        ("Spherical\n(32, 91, 180)\ntrilinear", lambda ep: acc(ep, "sph32_tri_f32"), "shell"),
        ("Spherical\n(32, 91, 180)\ntricubic", lambda ep: acc(ep, "sph32_cub_f32"), "shell"),
        ("Spherical\n(48, 121, 240)\ntricubic", lambda ep: acc(ep, "sph48_cub_f32"), "shell"),
        ("Circular E\u2013M\nat LU,\nlibration locked", lambda ep: phys(ep, "circular_LU"), "phys"),
        ("DE440 distance,\nlibration\nlocked", lambda ep: phys(ep, "locked"), "phys"),
        ("DE440 distance,\nPA orientation\nfrozen at epoch", lambda ep: phys(ep, "frozen_pa"), "phys"),
    ]
    x = np.arange(len(groups), dtype=float)
    w = 0.38
    cp, ca = "#1f5fbf", "#e07a1f"
    for j, (ep, col, lab) in enumerate((("perigee", cp, "Lunar perigee (356,650 km)"),
                                       ("apogee", ca, "Lunar apogee (406,607 km)"))):
        vals = [g[1](ep) for g in groups]
        xs = x + (j - 0.5) * w
        bars = ax.bar(xs, vals, w, color=col, alpha=0.88, edgecolor="k", lw=0.5,
                      hatch=["", "//"][j], label=lab)
        for xi, v_, g in zip(xs, vals, groups):
            txt = "%.2f" % v_ if v_ < 1 else ("%.1f" % v_ if v_ < 100 else "%.0f" % v_)
            ax.text(xi, v_ * 1.08, txt, ha="center", va="bottom", fontsize=7.8, rotation=0)
    ax.axvline(3.5, color="#777777", lw=1.0, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 3e4)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    ax.set_ylabel("RMS position difference over 24 h (m)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.text(1.5, 9000, "Unchanged Part 4a shells\nvs direct GRAIL + DE440 + PA reference",
            ha="center", va="center", fontsize=8.6, color="#222222")
    ax.text(5.0, 9000, "Simplified physics models (direct GRAIL)\nvs full DE440 + PA reference",
            ha="center", va="center", fontsize=8.6, color="#222222")
    ax.legend(loc="center left", bbox_to_anchor=(0.005, 0.62), framealpha=0.92)
    ax.set_title("(b) 24 h, 100 km polar LLO: shell error at lunar perigee vs apogee,\n"
                 "next to the size of the real-ephemeris effects")

    # ------------------------------------------------------------------ (c) flyby
    ax = fig.add_subplot(gs[1, 0])
    B = res["trajectory_B"]
    tB = P["B_t_h"]
    l1, = ax.plot(tB, P["B_alt_km"], color="#444444", lw=2.0, label="Altitude above lunar reference radius")
    ax.axhline(10000.0 - R_REF_KM, color="#b22222", lw=1.2, ls="--")
    ax.axhspan(9000.0 - R_REF_KM, 10000.0 - R_REF_KM, color="#b22222", alpha=0.08, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("Time from 30,000 km apoapsis (h)")
    ax.set_ylabel("Altitude above Moon (km)")
    ax.set_ylim(80, 6e4)
    ax.set_xlim(tB[0], tB[-1])
    ax2 = ax.twinx()
    curves = [
        ("B_err_sph48_cub_f32", "#1a9850", "-", "Nested spherical (48, 121, 240) tricubic"),
        ("B_err_sph32_cub_f32", "#1f5fbf", "-", "Nested spherical (32, 91, 180) tricubic"),
        ("B_err_sph32_tri_f32", "#1f5fbf", "--", "Nested spherical (32, 91, 180) trilinear"),
        ("B_err_direct", "k", ":", "Direct GRAIL 50$\\times$50 (RK4 floor)"),
    ]
    brow = {r["model"]: r for r in B["accuracy_rk4_8000"]}
    handles = [l1]
    for key, c, ls, lab in curves:
        e = P[key]
        m = key[len("B_err_"):]
        r_ = brow[m]["rms_m"]
        h, = ax2.plot(tB, np.maximum(e, 1e-3), color=c, ls=ls, lw=1.5,
                      label="%s: %.2f m RMS" % (lab, r_) if r_ < 1 else "%s: %.1f m RMS" % (lab, r_))
        handles.append(h)
    for tc in B["r_max_crossing_times_h"]:
        ax.axvline(tc, color="#b22222", lw=0.8, ls=":", alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_ylabel("Position error vs direct GRAIL + DE440 DOP853 reference (m)")
    ax2.set_ylim(1e-3, 3e5)
    hd = Line2D([], [], color="#b22222", lw=1.2, ls="--", label="r$_{max}$ = 10,000 km handoff (blend from 9,000 km)")
    handles.insert(1, hd)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
              framealpha=0.92, borderaxespad=0.0)
    ax.grid(True, which="major", alpha=0.3)
    ax.set_title("(c) Real-DE440 lunar flyby, %.0f km perilune (epoch at lunar perigee):\n"
                 "crossing the r$_{max}$ = 10,000 km sub-grid handoff" % B["perilune_altitude_km"])

    # ------------------------------------------------------------------ (d) runtime
    ax = fig.add_subplot(gs[1, 1])
    rt = res["runtime"]["rows"]
    style = {
        "direct_grail_L20": ("#444444", ":", "o", "Direct GRAIL L$_{max}$ = 20"),
        "direct_grail_L30": ("#444444", "--", "s", "Direct GRAIL L$_{max}$ = 30"),
        "direct_grail_L50": ("#000000", "-", "D", "Direct GRAIL L$_{max}$ = 50"),
        "nested_spherical_trilinear_f32": ("#1f5fbf", "-", "o", "Nested spherical (32, 91, 180), trilinear, float32"),
        "nested_spherical_tricubic_f32": ("#1a9850", "-", "D", "Nested spherical (32, 91, 180), tricubic, float32"),
    }
    for k, (c, ls, mk, lab) in style.items():
        xs = [p["M"] for p in rt[k]]
        ys = [p["ms_per_100_rk4_steps"] for p in rt[k]]
        ax.plot(xs, ys, color=c, ls=ls, marker=mk, lw=1.8, ms=7, label=lab)
    ov = res["runtime"]["ephemeris_rotation_overhead"]
    ax.plot([p["M"] for p in ov], [p["ms_per_100_rk4_steps"] for p in ov], color="#b22222", ls="-.",
            marker="x", ms=7, lw=1.4, label="DE440 lookups + PA rotation overhead (in every curve)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 200, 1000]); ax.set_xticklabels(["1", "200", "1000"]); ax.minorticks_off()
    ax.set_xlabel("Number of spacecraft M")
    ax.set_ylabel("Runtime (ms per 100 RK4 steps)")
    ax.set_title("(d) End-to-end DE440 swarm runtime in ~100 km LLO:\n"
                 "direct GRAIL vs nested body-fixed lunar shell")
    ax.grid(True, which="both", alpha=0.3)
    sp = res["runtime"]["speedups"]
    s1 = {p["M"]: p["speedup"] for p in sp["nested_spherical_trilinear_f32_vs_direct_grail_L50"]}
    s3 = {p["M"]: p["speedup"] for p in sp["nested_spherical_tricubic_f32_vs_direct_grail_L50"]}
    txt = "Speed-up vs direct GRAIL L$_{max}$ = 50\n" + "\n".join(
        "M = %s:  trilinear %.0f$\\times$,  tricubic %.1f$\\times$" % (f"{M:,}", s1[M], s3[M])
        for M in (1, 200, 1000))
    ax.text(0.97, 0.10, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb"))
    ax.legend(loc="upper left", framealpha=0.92)
    ax.set_ylim(5, 8e4)

    fig.suptitle("Centauri pilot-field v4b: the body-fixed GRAIL lunar shell under real JPL DE440 "
                 "ephemerides and lunar libration", fontsize=14, y=0.965)
    out_path = os.path.join(HERE, "plot_v4b_de440.png")
    fig.savefig(out_path, dpi=200)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
