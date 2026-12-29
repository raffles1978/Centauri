# Centauri Part 4: real lunar gravity, real ephemerides and a compiled swarm engine

This folder contains the code, benchmark results and charts for [Cislunar Pilot-Field Prototype, Part 4](https://ilovezero.com/2026/12/29/cislunar-pilot-field-prototype-part-4-real-lunar-gravity-real-ephemerides-and-a-compiled-swarm-engine/). The earlier browser explorers are at the root of this repository.

## Overview

- **4a — GRAIL lunar gravity and a nested lunar sub-grid.** Uses the real NASA GRAIL GRGM1200A gravity field, truncated at degree and order 50. A nested stretched spherical lunar shell uses the radial coordinate `R/r`, latitude and longitude, giving the finest radial spacing near the lunar surface. It supports trilinear and tricubic interpolation and blends between 9,000 and 10,000 km from the Moon's centre into the analytical GRAIL field at degree 8. Part 4a uses the circular Earth–Moon rotating frame.
- **4b — JPL DE440 ephemerides and lunar libration.** Reuses the same Moon-fixed shell in a Moon-centred inertial frame. SpiceyPy loads JPL DE440 ephemerides and the `MOON_PA` lunar orientation kernel to account for libration, alongside Earth and Sun gravity, Earth J2 and solar radiation pressure.
- **4c — Compiled C/OpenMP swarm engine.** Translates the 4b dynamics to C, with single-threaded and OpenMP builds exposed to Python through `ctypes`. The tricubic shell also returns the analytical 3×3 gravity-gradient Jacobian from the same lookup.

`pilot_field_v3.py` and `benchmark_v3.py` are the Part 3 modules imported by this code, included unchanged. `v4c_build/verify_*.py` contains checks of the compiled engine, and `diag_v4b/` contains the diagnostic scripts that explain the difference between the initial 4a and 4b accuracy results.

## Headline results

- **Accuracy.** With DE440, the fine 16.73 MB float32 tricubic shell (48 × 121 × 240) gives about **10–65 m RMS** position error over 24 hours for a 100 km low lunar orbit, compared with direct degree-50 GRAIL. This comes from eight starting longitudes spaced 45° apart. The original 4a figures (12.1 m for the medium tricubic shell and 5.60 m for the fine shell) came from a single orbit that happened to start over the quietest longitude on the Moon. In the circular rotating frame, +x points away from the Earth, whereas in `MOON_PA` +x points towards the Earth: a 180° longitude flip. That convention difference, rather than a bug in 4b, explained the apparent discrepancy.
- **Speed.** In 4c, with 1,000 spacecraft on a single thread, the tricubic shell is about **50× faster** than direct degree-50 spherical harmonics (95 ms versus 4,729 ms per 100 RK4 steps).
- **Full 24-hour runs.** For 10,000 spacecraft (4,000 RK4 steps) on eight threads, direct degree 50 took **262 s**, compared with **5.3 s** for the fine tricubic shell.

Timings were measured on one 8-core machine. Tabulated or gridded gravity is not new in itself; this is a prototype comparing implementations. Lunar solid-body tides are not included. **There is no WebAssembly build yet.**

| 4a | 4b | 4c |
| --- | --- | --- |
| ![Part 4a](plot_v4a_grail_subgrid.png) | ![Part 4b](plot_v4b_de440.png) | ![Part 4c](plot_v4c_compiled_swarm.png) |

## Python requirements

The code uses NumPy, SciPy, SpiceyPy and Matplotlib. Matplotlib also provides `mpl_toolkits` for 3D plotting. The project was developed with Python 3.13.

All commands below are run from this `part4/` directory unless stated otherwise.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy spiceypy matplotlib
```

## Fetching the data

Gravity data and SPICE kernels are not included in the repository. Download them into `part4/data/`:

```bash
mkdir -p data
cd data

# NASA GRAIL GRGM1200A, PDS Geosciences Node
curl -fLO https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200a_sha.tab
curl -fLO https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200a_sha.lbl

# NAIF generic kernels
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de440_200625.bpc
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_de440_250416.tf
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls

cd ..
```

The full GRAIL file is about 88 MB and `de440s.bsp` about 33 MB. Importing `pilot_field_v4b.py` loads all five SPICE kernels.

The Python modules read a degree-60 subset by default, `data/grail_grgm1200a_deg60.tab`. The C engine reads the full file. Create the subset as follows:

```bash
python - << 'PY'
with open("data/gggrx_1200a_sha.tab", "rb") as src, open("data/grail_grgm1200a_deg60.tab", "wb") as dst:
    dst.write(src.readline())  # header
    for line in src:
        if line.strip() and int(line.split(b",")[0]) <= 60:
            dst.write(line)
PY
```

## Building the C library

Requires GCC with OpenMP support:

```bash
mkdir -p v4c_build

# Single-threaded
gcc -O3 -march=native -ffp-contract=off -fPIC -shared \
    pilot_field_v4c.c -o v4c_build/libpilot_field_v4c.so -lm

# OpenMP
gcc -O3 -march=native -ffp-contract=off -fPIC -shared -fopenmp \
    pilot_field_v4c.c -o v4c_build/libpilot_field_v4c_omp.so -lm
```

`pilot_field_v4c.py` loads these two files through `ctypes`. The 4c benchmark needs both. `-march=native` optimises for the machine doing the build; rebuild on another machine if it supports different instructions. `-ffp-contract=off` prevents fused multiply-add contraction from changing rounding.

## Generating the shell tables

The 4c benchmark and verification scripts load precomputed tables, which are not stored in the repository. Generate them with C:

```bash
python - << 'PY'
import ctypes
import numpy as np
import pilot_field_v4c as c

L = c.lib(True)
L.pf_nested_get_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
L.pf_nested_get_table.restype = None
threads = c.omp_max_threads(True)
gravity = c.SH(50, omp=True)
for name, dims, f32 in (
    ("shell32_f32", (32, 91, 180), True),
    ("shell32_f64", (32, 91, 180), False),
    ("shell48_f32", (48, 121, 240), True),
):
    shell = c.Nested(dims, 3, f32, omp=True)
    shell.build(gravity, threads)
    table = np.empty(int(np.prod(dims)) * 3, dtype=np.float64)
    L.pf_nested_get_table(shell.h, c._p(table))
    table.tofile("v4c_build/" + name + ".bin")
    print("wrote", name)
PY
```

The original tables were generated in Python. To recreate those instead, replace the loop body above with:

```python
import pilot_field_v4b as b
py = b.BodyFixedShell(dims, 3, "float32" if f32 else "float64")
np.asarray(py.grid.P, dtype=np.float64).tofile("v4c_build/" + name + ".bin")
```

All three files store float64 values, even when the shell itself uses float32 storage.

## Running the benchmarks

Run in the order 4a, 4b, 4c. Rerunning a benchmark overwrites its saved JSON results.

The 4a benchmark reads a reference trajectory from `/tmp/llo_ref.npy`, which is not included. Create it first (back up any existing file at that path):

```bash
python - << 'PY'
import numpy as np
from scipy.integrate import solve_ivp
import pilot_field_v4a as v
import pilot_field_v3 as v3
import benchmark_v4a as bm

sol = solve_ivp(
    lambda t, s: v3.deriv(v.direct_accel(v.DEFAULT), s.reshape(6, 1), t)[:, 0],
    (0, 86400 / v.TU_S), bm.llo_ic(),
    t_eval=np.linspace(0, 86400 / v.TU_S, 2001),
    dense_output=True, rtol=1e-11, atol=1e-13,
)
assert sol.success
np.save("/tmp/llo_ref.npy", sol.y)
PY

python benchmark_v4a.py
python make_plot_v4a.py

PYTHONPATH=. python benchmark_v4b.py
python make_plot_v4b.py
```

Plots 4a and 4b read `plot_data_v4a.npz` and `plot_data_v4b.npz`, which are generated by their benchmarks and are not included. The 4c plot reads only `benchmark_v4c_results.json`.

To reproduce the Moon-wide diagnostic:

```bash
PYTHONPATH=. python diag_v4b/sweep.py
PYTHONPATH=. python diag_v4b/analyze.py
```

The remaining scripts in `diag_v4b/` are working diagnostics, also run from `part4/` with `PYTHONPATH=.`. `pt2.py` creates `diag_v4b/shells.pkl`, which `geom.py` reads.

**Known issue:** the 4c benchmark completes its C verification and timing sections, then fails during the final NumPy comparison at degree 100, because the default Python coefficient file stops at degree 60. The included `benchmark_v4c_results.json` was recovered from `v4c_build/bench.log` and a rerun of the remaining sections; see its `recovery_note`. To avoid this, extend the default file to degree 100 before running 4c. The coefficients up to degree 60 are unchanged.

```bash
python - << 'PY'
with open("data/gggrx_1200a_sha.tab", "rb") as src, open("data/grail_grgm1200a_deg60.tab", "wb") as dst:
    dst.write(src.readline())
    for line in src:
        if line.strip() and int(line.split(b",")[0]) <= 100:
            dst.write(line)
PY
```

For 4c:

```bash
python benchmark_v4c.py
python make_plot_v4c.py

cd v4c_build
python verify_shell.py
python verify_jac.py
python verify_rk4.py
cd ..
```

If `diag_v4b/sweep.npy` is missing, the 4c benchmark still finishes but records an error in place of the Moon-wide accuracy section.

The degree-100 check in `verify_sh.py` also requires the extended default file described above. That script ends with a comparison that looks for `data/gggrx_1200a_sha.tab` relative to the current directory. Make a temporary link before running it and remove that link afterwards:

```bash
cd v4c_build
ln -s ../data data
python verify_sh.py
rm data
cd ..
```
