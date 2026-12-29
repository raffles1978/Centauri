"""make_plot_v4a.py - Part 4a figure: real GRAIL lunar gravity + nested lunar sub-grids.

Reads benchmark_v4a_results.json and plot_data_v4a.npz (both written by benchmark_v4a.py) and draws
plot_v4a_grail_subgrid.png in the light publication theme of make_plot_v3.py / benchmark_v3.make_plot.

Panels
  (a) GRAIL GRGM1200A (L_max = 50) radial gravity disturbance at 100 km altitude, with the 24 h
      100 km polar LLO ground track overlaid.
  (b) 24 h 100 km LLO RMS position error vs sub-grid memory footprint.
  (c) ~175 km perilune lunar flyby: Moon distance across the r_max = 10,000 km handoff (left axis)
      and position error along the pass (right axis).
  (d) Swarm runtime scaling: direct GRAIL (L_max = 20, 30, 50) vs nested spherical sub-grid.

Run: .venv/bin/python make_plot_v4a.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import pilot_field_v4a as v

HERE = os.path.dirname(os.path.abspath(__file__))
LU = v.LU_KM


def radial_disturbance_map(nlon=721, nlat=361, alt_km=100.0, L=50):
    """Downward radial gravity disturbance (mGal) of GRAIL degrees 2..L at alt_km above R_ref."""
    m = v.GrailModel.load(L)
    ev = v.SHEvaluator(m, L, 2)
    gm, rr_km = 4902.8001224453, v.R_REF_KM
    to_mgal = gm / rr_km ** 2 * 1000.0 * 1e5
    lon = np.linspace(-180.0, 180.0, nlon)
    lat = np.linspace(-90.0, 90.0, nlat)
    LO, LA = np.meshgrid(np.radians(lon), np.radians(lat))
    rr = (rr_km + alt_km) / rr_km
    xs, ys, zs = rr * np.cos(LA) * np.cos(LO), rr * np.cos(LA) * np.sin(LO), rr * np.sin(LA)
    gx, gy, gz = ev.accel(xs, ys, zs)
    gr = (gx * xs + gy * ys + gz * zs) / rr          # outward radial perturbation
    return lon, lat, -gr * to_mgal                    # downward positive


def selenographic(P):
    rel = P.T - v.MOON
    r = np.linalg.norm(rel, axis=1)
    lat = np.degrees(np.arcsin(rel[:, 2] / r))
    lon = np.degrees(np.arctan2(-rel[:, 1], -rel[:, 0]))
    return r * LU, lat, lon


def split_wrap(lon, lat):
    """Insert NaNs where the track crosses the +/-180 deg meridian."""
    lon, lat = lon.copy(), lat.copy()
    jumps = np.where(np.abs(np.diff(lon)) > 90.0)[0]
    lon_o, lat_o = list(lon), list(lat)
    for k in reversed(jumps):
        lon_o.insert(k + 1, np.nan)
        lat_o.insert(k + 1, np.nan)
    return np.array(lon_o), np.array(lat_o)


def main():
    res = json.load(open(os.path.join(HERE, "benchmark_v4a_results.json")))
    P = np.load(os.path.join(HERE, "plot_data_v4a.npz"))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                         "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(16.5, 13.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.26, left=0.06, right=0.955, top=0.92, bottom=0.10)

    # ------------------------------------------------------------------ (a) GRAIL map
    ax = fig.add_subplot(gs[0, 0])
    lon, lat, dg = radial_disturbance_map()
    lim = 200.0
    pc = ax.pcolormesh(lon, lat, np.clip(dg, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim,
                       shading="auto", rasterized=True)
    cb = fig.colorbar(pc, ax=ax, pad=0.015, fraction=0.046, extend="both")
    cb.set_label("Radial gravity disturbance (mGal, downward +)")
    rA, latA, lonA = selenographic(P["A_ref"])
    gl, ga = split_wrap(lonA, latA)
    ax.plot(gl, ga, color="#111111", lw=0.6, alpha=0.55)
    ax.plot(lonA[0], latA[0], marker="o", ms=6, color="#f2c200", mec="k", mew=0.8, zorder=5)
    for name, la, lo, dx, dy, ha in (("Imbrium", 35, -17, -4, 6, "right"),
                                    ("Serenitatis", 27, 19, 4, 6, "left"),
                                    ("Crisium", 17, 59, 4, -9, "left"),
                                    ("Orientale", -19, -95, 0, -11, "center")):
        ax.annotate(name, (lo, la), xytext=(lo + dx, la + dy), ha=ha, va="center", fontsize=9,
                    color="k", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
    ax.set_xlabel("Selenographic longitude (deg)"); ax.set_ylabel("Selenographic latitude (deg)")
    ax.set_title("(a) GRAIL GRGM1200A (L$_{max}$ = 50) radial gravity at 100 km altitude\n"
                 "thin lines: 24 h, 100 km polar LLO ground track (%.1f revolutions)"
                 % res["trajectory_A"]["revolutions_approx"])
    ax.plot([], [], color="k", lw=0.9, label="LLO ground track")
    ax.plot([], [], marker="o", ms=6, color="#f2c200", mec="k", ls="none", label="LLO start")
    ax.legend(loc="lower left", framealpha=0.9)

    # ------------------------------------------------------------------ (b) accuracy vs memory
    ax = fig.add_subplot(gs[0, 1])
    rows = res["trajectory_A"]["accuracy_rk4_4000"]["rows"]

    def mem(r):
        return r["memory_MB_float32"] if r.get("stored_dtype") == "float32" else r["memory_MB_float64"]

    groups = {
        "cart1": dict(color="#e07a1f", marker="s", ls="-", label="Nested Cartesian cube, trilinear"),
        "cart3": dict(color="#e07a1f", marker="s", ls="--", label="Nested Cartesian cube, tricubic"),
        "sph1": dict(color="#1f5fbf", marker="o", ls="-", label="Nested stretched spherical, trilinear"),
        "sph3": dict(color="#1a9850", marker="D", ls="-", label="Nested stretched spherical, tricubic"),
    }
    sel = {
        "cart1": [r for r in rows if r["spec"]["kind"] == "cart" and r["spec"]["order"] == 1],
        "cart3": [r for r in rows if r["spec"]["kind"] == "cart" and r["spec"]["order"] == 3],
        "sph1": [r for r in rows if r["spec"]["kind"] == "sph" and r["spec"]["order"] == 1
                 and r.get("stored_dtype") != "float32"],
        "sph3": [r for r in rows if r["spec"]["kind"] == "sph" and r["spec"]["order"] == 3
                 and r.get("stored_dtype") != "float32"],
    }
    for k, g in groups.items():
        rr = sorted(sel[k], key=mem)
        ax.plot([mem(r) for r in rr], [r["rms_m"] for r in rr], color=g["color"], marker=g["marker"],
                ls=g["ls"], lw=1.8, ms=7, mfc=g["color"] if g["ls"] == "-" else "white", label=g["label"])
    f32 = [r for r in rows if r.get("stored_dtype") == "float32"]
    ax.plot([mem(r) for r in f32], [r["rms_m"] for r in f32], ls="none", marker="x", ms=9, mew=2.0,
            color="#7b2d8e", label="Same spherical grids stored in float32")
    out = [r for r in rows if r["spec"]["kind"] == "outer"][0]
    ax.plot([mem(out)], [out["rms_m"]], ls="none", marker="^", ms=10, color="#555555",
            label="Outer cislunar residual grid L = 64 (Part 3 style)")
    direct = [r for r in rows if r["spec"]["kind"] == "direct"][0]
    ax.axhline(direct["rms_m"], color="k", lw=1.2, ls=":")
    ax.text(43, direct["rms_m"] * 1.22, "Direct GRAIL 50$\\times$50, RK4 4,000 steps: %.2f m RMS (integrator floor)"
            % direct["rms_m"], fontsize=8.5, va="bottom", ha="right")
    # size labels for spherical grids
    for k, dy in (("sph1", 9), ("sph3", -15)):
        for r in sel[k]:
            dims = r["spec"]["dims"]
            ax.annotate("(%d, %d, %d)" % tuple(dims), (mem(r), r["rms_m"]), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=7.8, color=groups[k]["color"])
    for r in sel["cart1"] + sel["cart3"]:
        if r["spec"]["order"] == 3:
            ax.annotate("%d$^3$" % r["spec"]["N"], (mem(r), r["rms_m"]), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=7.8, color=groups["cart3"]["color"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Sub-grid memory footprint (MB)")
    ax.set_ylabel("RMS position error vs direct GRAIL reference (m)")
    ax.set_title("(b) 24 h, 100 km polar LLO: accuracy vs memory (fixed RK4, 4,000 steps)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(0.15, 1.2e5)
    ax.set_xlim(0.35, 45)
    ax.legend(loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------ (c) flyby handoff
    ax = fig.add_subplot(gs[1, 0])
    B = res["trajectory_B"]
    tB = P["B_t"] * v.TU_S / 3600.0
    rB = P["B_r"]
    l1, = ax.plot(tB, rB - v.R_REF_KM, color="#444444", lw=2.0, label="Altitude above lunar reference radius")
    ax.axhline(10000.0 - v.R_REF_KM, color="#b22222", lw=1.2, ls="--")
    ax.axhspan(9000.0 - v.R_REF_KM, 10000.0 - v.R_REF_KM, color="#b22222", alpha=0.08, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("Time from 30,000 km apoapsis (h)")
    ax.set_ylabel("Altitude above Moon (km)")
    ax.set_ylim(80, 6e4)
    ax2 = ax.twinx()
    ref = P["B_ref"]
    curves = [
        ("B_Nested spherical (48, 121, 240) tricubic", "#1a9850", "-", "Nested spherical (48, 121, 240) tricubic"),
        ("B_Nested spherical (32, 91, 180) tricubic", "#1f5fbf", "-", "Nested spherical (32, 91, 180) tricubic"),
        ("B_Nested spherical (32, 91, 180) trilinear", "#1f5fbf", "--", "Nested spherical (32, 91, 180) trilinear"),
        ("B_Outer cislunar residual grid L=64 (trilinear)", "#e07a1f", "-.", "Outer cislunar L = 64 grid"),
        ("B_Direct GRAIL 50x50", "k", ":", "Direct GRAIL 50$\\times$50 (RK4 floor)"),
    ]
    handles = [l1]
    brow = {r["label"]: r for r in B["accuracy_rk4_8000"]["rows"]}
    for key, c, ls, lab in curves:
        e = np.linalg.norm(P[key] - ref, axis=0) * LU * 1000.0
        lab_r = key[2:]
        h, = ax2.plot(tB, np.maximum(e, 1e-3), color=c, ls=ls, lw=1.5,
                      label="%s: end %.1f m" % (lab, brow[lab_r]["end_m"]) if brow[lab_r]["end_m"] >= 1
                      else "%s: end %.2f m" % (lab, brow[lab_r]["end_m"]))
        handles.append(h)
    for tc in B["r_max_crossing_times_h"]:
        ax.axvline(tc, color="#b22222", lw=0.8, ls=":", alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_ylabel("Position error vs direct GRAIL DOP853 reference (m)")
    ax2.set_ylim(1e-3, 3e5)
    ax.set_title("(c) Lunar flyby, %.0f km perilune: crossing the r$_{max}$ = 10,000 km sub-grid handoff"
                 % B["perilune_altitude_km"])
    hd = Line2D([], [], color="#b22222", lw=1.2, ls="--", label="r$_{max}$ = 10,000 km handoff (blend from 9,000 km)")
    handles.insert(1, hd)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              framealpha=0.92, borderaxespad=0.0)
    ax.grid(True, which="major", alpha=0.3)
    ax.set_xlim(tB[0], tB[-1])

    # ------------------------------------------------------------------ (d) runtime
    ax = fig.add_subplot(gs[1, 1])
    rt = res["runtime"]["rows"]
    style = {
        "direct_grail_L20": ("#444444", ":", "o", "Direct GRAIL L$_{max}$ = 20"),
        "direct_grail_L30": ("#444444", "--", "s", "Direct GRAIL L$_{max}$ = 30"),
        "direct_grail_L50": ("#000000", "-", "D", "Direct GRAIL L$_{max}$ = 50"),
        "nested_spherical_order1": ("#1f5fbf", "-", "o", "Nested spherical (32, 91, 180), trilinear"),
        "nested_spherical_order3": ("#1a9850", "-", "D", "Nested spherical (32, 91, 180), tricubic"),
        "nested_cartesian_N64_order1": ("#e07a1f", "--", "s", "Nested Cartesian 64$^3$, trilinear"),
    }
    for k, (c, ls, mk, lab) in style.items():
        xs = [p["M"] for p in rt[k]]
        ys = [p["ms_per_100_rk4_steps"] for p in rt[k]]
        ax.plot(xs, ys, color=c, ls=ls, marker=mk, lw=1.8, ms=7, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 200, 1000]); ax.set_xticklabels(["1", "200", "1000"]); ax.minorticks_off()
    ax.set_xlabel("Number of spacecraft M")
    ax.set_ylabel("Runtime (ms per 100 RK4 steps)")
    ax.set_title("(d) Swarm runtime in ~100 km LLO: direct GRAIL vs nested lunar sub-grid")
    ax.grid(True, which="both", alpha=0.3)
    sp = res["runtime"]["speedups"]
    s1 = {p["M"]: p["speedup"] for p in sp["nested_spherical_order1_vs_direct_grail_L50"]}
    s3 = {p["M"]: p["speedup"] for p in sp["nested_spherical_order3_vs_direct_grail_L50"]}
    txt = "Speed-up vs direct GRAIL L$_{max}$ = 50\n" + "\n".join(
        "M = %s:  trilinear %.0f$\\times$,  tricubic %.1f$\\times$" % (f"{M:,}", s1[M], s3[M]) for M in (1, 200, 1000))
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb"))
    ax.legend(loc="upper left", framealpha=0.92)
    ax.set_ylim(30, 8e4)

    fig.suptitle("Centauri pilot-field v4a: real NASA GRAIL lunar gravity with a nested lunar sub-grid",
                 fontsize=14, y=0.965)
    out_path = os.path.join(HERE, "plot_v4a_grail_subgrid.png")
    fig.savefig(out_path, dpi=200)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
