"""
pilot_field_v4a.py - Part 4a: real GRAIL lunar gravity + nested lunar sub-grids (Centauri Foundation).

Extends v3 (pilot_field_v3.py) with the real NASA GRAIL lunar gravity field (GRGM1200A, truncated at
degree/order L) instead of the toy 50-mascon background, and with nested high-resolution sub-grids
around the Moon so that the pilot-field idea can be tested in low lunar orbit (~100 km).

Force-model split (the winning Part 3 split, with the static lunar background made real):
    a = Earth + Moon point masses            (analytical core)
      + centrifugal (x, y, 0)                  (analytical)
      + Sun tidal gravity (BCR4BP)             (analytical)
      + Earth J2                               (analytical)
      + SRP (cannonball)                       (analytical)
      + lunar non-spherical gravity, GRAIL n >= 2   (exact, or read back from a grid)
The lunar n >= 2 field is static in the Earth-Moon rotating frame under the CR3BP tidal-lock
assumption, so it is exactly the kind of expensive static background a pilot field can tabulate.

Frames.  CR3BP rotating frame: Earth at (-mu, 0, 0), Moon at (1-mu, 0, 0).  The Moon is tidally
locked, so (neglecting librations, ~0.03 deg PA/ME offset) its body-fixed selenographic frame is
fixed in the rotating frame with +x_selenographic pointing to the mean Earth, i.e. along -x_CR3BP,
and +z along the lunar north pole (+z_CR3BP).  Hence for a Moon-relative vector
    (x_s, y_s, z_s) = (-(x - x_M), -y, z)        (rotation by 180 deg about z, its own inverse)
and accelerations transform with the same matrix.

GRAIL model.  GRGM1200A (NASA PDS Geosciences Node, GGGRX_1200A_SHA.TAB), fully normalised
(geodesy 4-pi) Stokes coefficients, R_ref = 1738.0 km, principal-axis frame.  The field is scaled
by the CR3BP lunar GM (mu) so that the n = 0 monopole is exactly the CR3BP Moon point mass.

Spherical harmonics are evaluated with a nonsingular Cartesian formulation: the fully normalised
derived Legendre functions D_nm(u) = Pbar_nm(u) / cos(phi)^m (u = sin phi) obey the same recurrence
as Pbar, and Pbar_nm (C cos m lon + S sin m lon) = D_nm (C Re + S Im)[(x_s + i y_s)/r]^m, so there is
no division by cos(phi) anywhere and the poles are evaluated exactly.

Grids:
  * OuterCislunarGrid  - Part 3's L^3 Cartesian residual grid over the cislunar box (trilinear),
                         here storing the GRAIL lunar residual (+ centrifugal), to show why the
                         coarse cislunar grid fails at 100 km altitude.
  * CartesianLunarGrid - nested Cartesian cube around the Moon (trilinear / tricubic).
  * SphericalLunarGrid - nested spherical shell grid in (xi = R_M/r, lat, lon), uniform in xi so the
                         radial spacing is finest near the surface; conforms to the lunar sphere and
                         puts no nodes inside the Moon (trilinear / tricubic, periodic in longitude).
  * NestedLunarField   - inner sub-grid blended (smoothstep) into an outer model at its boundary.

Conventions and units identical to v1-v3: mu = 0.0121505856, LU = 384400 km, TU = 375190.2619 s.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

import pilot_field_v3 as v3

MU, LU_KM, TU_S = v3.MU, v3.LU_KM, v3.TU_S
MOON = v3.MOON
HERE = os.path.dirname(os.path.abspath(__file__))
GRAIL_FILE = os.path.join(HERE, "data", "grail_grgm1200a_deg60.tab")
GRAIL_SOURCE = ("https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/"
                "gggrx_1200a_sha.tab")
R_REF_KM = 1738.0                      # GRAIL reference radius [km]
R_REF = R_REF_KM / LU_KM               # [LU]


# ====================================================================== GRAIL coefficients
@dataclass
class GrailModel:
    L: int
    C: np.ndarray          # fully normalised Cbar[n, m]
    S: np.ndarray          # fully normalised Sbar[n, m]
    R_ref_km: float
    gm_header: float
    norm_flag: int
    path: str = GRAIL_FILE

    @staticmethod
    def load(L: int = 50, path: str = GRAIL_FILE) -> "GrailModel":
        with open(path) as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        h = [p.strip() for p in lines[0].split(",")]
        R_ref, gm, norm = float(h[0]), float(h[1]), int(h[5])
        C = np.zeros((L + 1, L + 1))
        S = np.zeros((L + 1, L + 1))
        C[0, 0] = 1.0
        seen = 0
        for ln in lines[1:]:
            p = [q.strip() for q in ln.split(",")]
            n, m = int(p[0]), int(p[1])
            if n > L:
                continue
            C[n, m], S[n, m] = float(p[2]), float(p[3])
            seen += 1
        need = (L + 1) * (L + 2) // 2 - 1       # file starts at n = 1
        if seen != need:
            raise ValueError(f"expected {need} coefficients up to degree {L}, found {seen}")
        return GrailModel(L, C, S, R_ref, gm, norm, path)

    def unnormalised(self):
        """Convert 4-pi fully normalised coefficients to unnormalised C_nm, S_nm."""
        L = self.L
        C, S = np.zeros_like(self.C), np.zeros_like(self.S)
        for n in range(L + 1):
            for m in range(n + 1):
                f = math.sqrt((2 - (m == 0)) * (2 * n + 1) * math.factorial(n - m) / math.factorial(n + m))
                C[n, m], S[n, m] = f * self.C[n, m], f * self.S[n, m]
        return C, S


# ====================================================================== nonsingular spherical harmonics
class SHEvaluator:
    """Vectorised, nonsingular spherical-harmonic potential and acceleration (body-fixed frame).

    Units: lengths in units of the reference radius, GM = 1.  potential() returns U,
    accel() returns grad U (attractive gravity is -GM r / r^3 for the monopole... note U > 0)."""

    def __init__(self, model: GrailModel, L: int | None = None, n_min: int = 0):
        self.model = model
        self.L = model.L if L is None else min(L, model.L)
        self.n_min = n_min
        L_ = self.L
        # derived-Legendre recursion coefficients (identical to those of Pbar_nm)
        self.a = np.zeros((L_ + 2, L_ + 2))
        self.b = np.zeros((L_ + 2, L_ + 2))
        for m in range(L_ + 2):
            for n in range(m + 1, L_ + 2):
                self.a[n, m] = math.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
                if n >= m + 2:
                    self.b[n, m] = math.sqrt((2 * n + 1) * (n - m - 1) * (n + m - 1)
                                             / ((2 * n - 3) * (n - m) * (n + m)))
        # D_mm = Pbar_mm / cos^m(phi); the m = 1 step starts from Pbar_00 (no factor 2 in its norm)
        self.sectoral = [math.sqrt((2 * m + 1) / (2 * m) * (2.0 if m == 1 else 1.0))
                         for m in range(1, L_ + 2)]
        self.C = model.C
        self.S = model.S

    # ------------------------------------------------------------------ core recursion
    def _terms(self, xs, ys, zs):
        """Return r, s, t, u, X, Y, D, E with X, Y shaped (L+1, M) and D, E shaped (L+1, L+1, M)."""
        L = self.L
        shp = xs.shape
        xs, ys, zs = xs.ravel(), ys.ravel(), zs.ravel()
        M = xs.size
        r2 = xs * xs + ys * ys + zs * zs
        r = np.sqrt(r2)
        s, t, u = xs / r, ys / r, zs / r
        # (s + i t)^m
        X = np.empty((L + 1, M))
        Y = np.empty((L + 1, M))
        X[0] = 1.0
        Y[0] = 0.0
        for m in range(1, L + 1):
            Xp, Yp = X[m - 1], Y[m - 1]
            X[m] = s * Xp - t * Yp
            Y[m] = s * Yp + t * Xp
        # derived Legendre functions D[n][m] and dD/du
        D = np.zeros((L + 1, L + 1, M))
        E = np.zeros((L + 1, L + 1, M))
        D[0, 0] = 1.0
        for m in range(1, L + 1):
            D[m, m] = self.sectoral[m - 1] * D[m - 1, m - 1]
        for m in range(0, L + 1):
            if m + 1 <= L:
                D[m + 1, m] = math.sqrt(2 * m + 3) * u * D[m, m]
                E[m + 1, m] = math.sqrt(2 * m + 3) * D[m, m]
            for n in range(m + 2, L + 1):
                D[n, m] = self.a[n, m] * u * D[n - 1, m] - self.b[n, m] * D[n - 2, m]
                E[n, m] = self.a[n, m] * (D[n - 1, m] + u * E[n - 1, m]) - self.b[n, m] * E[n - 2, m]
        self._shape = shp
        return r, s, t, u, X, Y, D, E

    def potential(self, xs, ys, zs):
        xs, ys, zs = (np.asarray(q, dtype=float) for q in (xs, ys, zs))
        L = self.L
        r, s, t, u, X, Y, D, E = self._terms(xs, ys, zs)
        U = np.zeros_like(r)
        for n in range(self.n_min, L + 1):
            acc = np.zeros_like(r)
            for m in range(n + 1):
                acc += D[(n, m)] * (self.C[n, m] * X[m] + self.S[n, m] * Y[m])
            U += acc / r ** (n + 1)
        return U.reshape(self._shape)

    chunk: int = 20000          # max points per vectorised block (bounds memory for big grids)

    def accel(self, xs, ys, zs):
        """Gradient of the potential (body-fixed Cartesian), GM = 1, lengths in reference radii."""
        xs, ys, zs = np.broadcast_arrays(*(np.asarray(q, dtype=float) for q in (xs, ys, zs)))
        if xs.size > self.chunk:
            shape = xs.shape
            flat = [np.empty(xs.size) for _ in range(3)]
            cols = [q.ravel() for q in (xs, ys, zs)]
            for a in range(0, xs.size, self.chunk):
                sl = slice(a, a + self.chunk)
                res = self._accel(*[c[sl] for c in cols])
                for k in range(3):
                    flat[k][sl] = res[k]
            return tuple(f.reshape(shape) for f in flat)
        return tuple(a.reshape(xs.shape) for a in self._accel(xs, ys, zs))

    def _accel(self, xs, ys, zs):
        """Gradient, vectorised over points and over order m (Python loop over degree n only)."""
        L = self.L
        r, s_, t_, u, X, Y, D, E = self._terms(xs, ys, zs)
        one_mu2 = 1.0 - u * u
        gx = np.zeros_like(r)
        gy = np.zeros_like(r)
        gz = np.zeros_like(r)
        mm = np.arange(L + 1, dtype=float)
        for n in range(self.n_min, L + 1):
            ms = slice(0, n + 1)
            Dn = D[n, ms]
            En = E[n, ms]
            Cn = self.C[n, ms, None]
            Sn = self.S[n, ms, None]
            Xm = X[:n + 1]
            Ym = Y[:n + 1]
            F = Cn * Xm + Sn * Ym
            k = (n + 1) + mm[ms, None]
            rad = -(k * Dn + u * En) * F
            # order m-1 quantities: index j corresponds to m = j + 1
            m1 = mm[1:n + 1, None]
            dFx = np.zeros_like(F)
            dFy = np.zeros_like(F)
            if n >= 1:
                Xp = X[:n]
                Yp = Y[:n]
                dFx[1:] = m1 * (Cn[1:] * Xp + Sn[1:] * Yp)
                dFy[1:] = m1 * (Sn[1:] * Xp - Cn[1:] * Yp)
            tx = rad * s_ + Dn * dFx
            ty = rad * t_ + Dn * dFy
            tz = (-k * u * Dn + one_mu2 * En) * F
            rn = r ** (n + 2)
            gx += tx.sum(axis=0) / rn
            gy += ty.sum(axis=0) / rn
            gz += tz.sum(axis=0) / rn
        return gx, gy, gz

    def potential_gradient_reference(self, xs, ys, zs, method="dop853"):
        return None


# ====================================================================== lunar gravity in the CR3BP frame
class LunarGravity:
    """GRAIL lunar gravity expressed in the Earth-Moon rotating frame (nondimensional units).

    n_min = 0: full field including the point-mass monopole; n_min = 2: non-spherical residual only.
    Points inside the reference sphere are clamped to r = R_ref (only relevant for grid nodes of a
    Cartesian cube that fall inside the Moon)."""

    def __init__(self, L: int = 50, n_min: int = 2, model: GrailModel | None = None, clamp: bool = True):
        self.model = model or GrailModel.load(max(L, 2))
        self.L = L
        self.n_min = n_min
        self.sh = SHEvaluator(self.model, L, n_min)
        self.clamp = clamp
        self.R = self.model.R_ref_km / LU_KM

    def _selenographic(self, x, y, z):
        """Moon-relative CR3BP -> selenographic, in reference radii (with optional clamp)."""
        dx = -(np.asarray(x, dtype=float) - MOON[0])
        dy = -np.asarray(y, dtype=float)
        dz = np.asarray(z, dtype=float)
        xs, ys, zs = dx / self.R, dy / self.R, dz / self.R
        if self.clamp:
            rr = np.sqrt(xs * xs + ys * ys + zs * zs)
            f = np.where(rr < 1.0, 1.0 / np.maximum(rr, 1e-300), 1.0)
            xs, ys, zs = xs * f, ys * f, zs * f
        return xs, ys, zs

    def accel(self, x, y, z):
        """Acceleration in CR3BP rotating-frame components [LU/TU^2]."""
        x, y, z = (np.atleast_1d(np.asarray(q, dtype=float)) for q in (x, y, z))
        xs, ys, zs = self._selenographic(x, y, z)
        gx, gy, gz = self.sh.accel(xs, ys, zs)
        # a_nd = a_refunits * mu * R / R^3 = a_refunits * mu / R^2 ; frame rotation diag(-1, -1, 1)
        k = MU / self.R ** 2
        return -k * gx, -k * gy, k * gz

    def potential(self, x, y, z):
        xs, ys, zs = self._selenographic(x, y, z)
        return MU / self.R * self.sh.potential(xs, ys, zs)


def moon_point_mass_accel(x, y, z):
    dx, dy, dz = x - MOON[0], y - MOON[1], z - MOON[2]
    r3 = (dx * dx + dy * dy + dz * dz) ** 1.5
    return -MU * dx / r3, -MU * dy / r3, -MU * dz / r3


# ====================================================================== dynamics
@dataclass(frozen=True)
class ForceModel:
    """Part 4a force model: Part 3 analytical terms + lunar GRAIL field."""
    sun: bool = True
    j2_earth: bool = True
    srp: bool = True
    moon: str = "grail"        # 'grail' | 'j2' | 'none'   (non-spherical lunar gravity)
    L: int = 50
    theta0: float = 0.0

    def label(self):
        p = [n for n, on in (("Sun", self.sun), ("Earth J2", self.j2_earth), ("SRP", self.srp)) if on]
        p.append({"grail": f"GRAIL Moon {self.L}x{self.L}", "j2": "Moon J2", "none": "point-mass Moon"}[self.moon])
        return "CR3BP + " + " + ".join(p)


DEFAULT = ForceModel()
HALO_V3 = ForceModel(moon="j2")       # Part 3 perturbed model (Moon J2 = 2.027e-4)


def analytic_accel(fm: ForceModel, x, y, z, t=0.0):
    """All analytical terms: core + centrifugal + Sun + Earth J2 + SRP (+ Moon J2 if fm.moon == 'j2')."""
    cx, cy, cz = v3.core_accel(x, y, z)
    ax, ay, az = cx + x, cy + y, cz
    if fm.sun:
        gx, gy, gz = v3.sun_gravity_accel(x, y, z, t, fm.theta0)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if fm.j2_earth:
        gx, gy, gz = v3.j2_body_accel(x, y, z, v3.EARTH, 1 - MU, v3.J2_E, v3.R_E)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if fm.srp:
        gx, gy, gz = v3.srp_accel(x, y, z, t, fm.theta0, False, v3.CR_A_M)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if fm.moon == "j2":
        gx, gy, gz = v3.j2_body_accel(x, y, z, MOON, MU, v3.J2_M, v3.R_M)
        ax, ay, az = ax + gx, ay + gy, az + gz
    return ax, ay, az


def direct_accel(fm: ForceModel = DEFAULT, grav: LunarGravity | None = None):
    """Exact direct dynamics (vectorised over bodies)."""
    g = grav if grav is not None else (LunarGravity(fm.L, 2) if fm.moon == "grail" else None)

    def fn(x, y, z, t=0.0):
        ax, ay, az = analytic_accel(fm, x, y, z, t)
        if g is not None:
            lx, ly, lz = g.accel(x, y, z)
            ax, ay, az = ax + lx, ay + ly, az + lz
        return ax, ay, az
    return fn


# ====================================================================== interpolation helpers
def _lin_weights(i, t):
    return [(i, 1.0 - t), (i + 1, t)]


def _cr_weights(i, t):
    """Catmull-Rom cubic weights for nodes i-1, i, i+1, i+2 (t in [0, 1] within [i, i+1])."""
    t2 = t * t
    t3 = t2 * t
    return [(i - 1, 0.5 * (-t + 2 * t2 - t3)),
            (i, 0.5 * (2 - 5 * t2 + 3 * t3)),
            (i + 1, 0.5 * (t + 4 * t2 - 3 * t3)),
            (i + 2, 0.5 * (-t2 + t3))]


def _tensor_gather(P, axes):
    """P: flat node array (N, C); axes: list of [(index arrays, weights)] per dimension.
    Node layout is C-order over the dimensions. Returns (M, C)."""
    strides = []
    shape_after = 1
    # compute strides from the max index extents: pass shapes via axes stride list
    return None


class _InterpGrid:
    """Common tensor-product interpolation over a regular grid with arbitrary per-axis stencils."""
    dims: tuple
    periodic: tuple       # bool per axis

    def _axis_stencil(self, k, q_idx_float, order):
        n = self.dims[k]
        if self.periodic[k]:
            f = np.mod(q_idx_float, n)
        else:
            f = np.minimum(np.maximum(q_idx_float, 0.0), n - 1.0)
        i = np.minimum(np.floor(f).astype(np.int64), n - 2) if not self.periodic[k] else (np.floor(f).astype(np.int64) % n)
        if self.periodic[k]:
            # cell i -> i+1 (i+1 wraps)
            t = f - np.floor(f)
        else:
            t = f - i
        st = _lin_weights(i, t) if order == 1 else _cr_weights(i, t)
        out = []
        for j, w in st:
            if self.periodic[k]:
                jj = np.mod(j, n)
            else:
                jj = np.minimum(np.maximum(j, 0), n - 1)
            out.append((jj, w))
        return out

    def _interp(self, coords, order):
        """coords: fractional indices per axis (already scaled)."""
        st = [self._axis_stencil(k, coords[k], order[k] if isinstance(order, tuple) else order)
              for k in range(len(self.dims))]
        strides = [1] * len(self.dims)
        for k in range(len(self.dims) - 2, -1, -1):
            strides[k] = strides[k + 1] * self.dims[k + 1]
        out = None
        # iterate over tensor product of stencils
        import itertools
        for combo in itertools.product(*st):
            flat = combo[0][0] * strides[0]
            w = combo[0][1]
            for k in range(1, len(combo)):
                flat = flat + combo[k][0] * strides[k]
                w = w * combo[k][1]
            term = self.P[flat] * w[:, None]
            out = term if out is None else out + term
        return out

    @property
    def memory_bytes(self):
        return int(self.P.nbytes)

    def memory_MB(self, dtype_bytes=None):
        if dtype_bytes is None:
            return self.P.nbytes / 1e6
        return self.P.size * dtype_bytes / 1e6


# ====================================================================== outer cislunar grid (Part 3 geometry)
class OuterCislunarGrid(_InterpGrid):
    """Part 3 L x L x L residual grid on box ((-1.6,1.6),(-1.6,1.6),(-0.6,0.6)).
    Stores centrifugal + GRAIL lunar n>=2 residual (Part 3 stored centrifugal + Moon J2 + mascons).
    mode='residual': returns analytical core + Sun + Earth J2 + SRP + interpolated residual.
    mode='uniform' : the grid stores the whole field (v1-style), returned directly."""

    def __init__(self, L=64, fm: ForceModel = DEFAULT, grav: LunarGravity | None = None,
                 mode="residual", dtype="float64", box=((-1.6, 1.6), (-1.6, 1.6), (-0.6, 0.6))):
        t0 = time.perf_counter()
        self.L, self.fm, self.mode, self.box = L, fm, mode, box
        self.dims = (L, L, L)
        self.periodic = (False, False, False)
        self.gx = [np.linspace(lo, hi, L) for lo, hi in box]
        self.h = [g[1] - g[0] for g in self.gx]
        g = grav or LunarGravity(fm.L, 2)
        X, Y, Z = np.meshgrid(*self.gx, indexing="ij")
        lx, ly, lz = g.accel(X, Y, Z)
        if mode == "uniform":
            ax, ay, az = analytic_accel(fm, X, Y, Z, 0.0)
            vals = (ax + lx, ay + ly, az + lz)
        else:
            vals = (X + lx, Y + ly, lz)
        self.P = np.ascontiguousarray(np.stack([np.asarray(v, dtype=dtype).ravel() for v in vals], axis=1))
        if dtype != "float64":
            self.P = self.P.astype(np.float64)      # arithmetic in float64; storage size reported separately
            self.stored_dtype_bytes = np.dtype(dtype).itemsize
        else:
            self.stored_dtype_bytes = 8
        self.build_s = time.perf_counter() - t0

    def memory_MB(self, dtype_bytes=None):
        b = self.stored_dtype_bytes if dtype_bytes is None else dtype_bytes
        return self.P.size * b / 1e6

    def accel(self, x, y, z, t=0.0):
        x, y, z = (np.atleast_1d(np.asarray(q, dtype=float)) for q in (x, y, z))
        co = []
        for k, q in enumerate((x, y, z)):
            co.append((q - self.box[k][0]) / self.h[k])
        v = self._interp(co, 1)
        if self.mode == "uniform":
            return v[:, 0], v[:, 1], v[:, 2]
        ax, ay, az = analytic_accel(self.fm, x, y, z, t)
        # centrifugal is in the stored residual
        return ax - x + v[:, 0], ay - y + v[:, 1], az + v[:, 2]


# ====================================================================== nested Cartesian cube
class CartesianLunarGrid(_InterpGrid):
    """Nested Cartesian cube centred on the Moon, half-width R_box_km, N nodes per axis.
    Stores the rotating-frame components of the GRAIL n>=2 residual. Nodes with r < R_ref are
    evaluated at the surface (clamped), as the exterior harmonic expansion is not valid inside."""

    def __init__(self, N=64, R_box_km=4000.0, grav: LunarGravity | None = None, order=1,
                 dtype="float64"):
        t0 = time.perf_counter()
        self.N, self.order, self.R_box = N, order, R_box_km / LU_KM
        self.dims = (N, N, N)
        self.periodic = (False, False, False)
        gax = np.linspace(-self.R_box, self.R_box, N)
        self.h = gax[1] - gax[0]
        g = grav or LunarGravity(50, 2)
        X, Y, Z = np.meshgrid(gax + MOON[0], gax, gax, indexing="ij")
        rr = np.sqrt((X - MOON[0]) ** 2 + Y ** 2 + Z ** 2)
        self.nodes_inside_moon = int(np.sum(rr < g.R))
        self.nodes_total = int(rr.size)
        lx, ly, lz = g.accel(X, Y, Z)
        self.stored_dtype_bytes = np.dtype(dtype).itemsize
        self.P = np.ascontiguousarray(np.stack([np.asarray(v, dtype=np.float64).ravel() for v in (lx, ly, lz)],
                                               axis=1))
        if dtype != "float64":
            self.P = self.P.astype(dtype).astype(np.float64)
        self.build_s = time.perf_counter() - t0

    def memory_MB(self, dtype_bytes=None):
        b = self.stored_dtype_bytes if dtype_bytes is None else dtype_bytes
        return self.P.size * b / 1e6

    def residual(self, x, y, z):
        co = [(x - MOON[0] + self.R_box) / self.h, (y + self.R_box) / self.h, (z + self.R_box) / self.h]
        v = self._interp(co, self.order)
        return v[:, 0], v[:, 1], v[:, 2]

    def contains(self, x, y, z):
        dx = x - MOON[0]
        return (np.abs(dx) <= self.R_box) & (np.abs(y) <= self.R_box) & (np.abs(z) <= self.R_box)


# ====================================================================== nested spherical shell grid
class SphericalLunarGrid(_InterpGrid):
    """Nested spherical grid in (xi = R_ref/r, lat, lon), uniform in xi from xi = 1 (surface) to
    xi_min = R_ref / r_max.  Stores the GRAIL n>=2 residual in selenographic Cartesian components
    (smooth everywhere, including the poles); the lookup rotates them into the rotating frame."""

    def __init__(self, n_xi=32, n_lat=61, n_lon=120, r_max_km=10000.0, grav: LunarGravity | None = None,
                 order=1, dtype="float64", xi_uniform=True):
        t0 = time.perf_counter()
        self.n_xi, self.n_lat, self.n_lon, self.order = n_xi, n_lat, n_lon, order
        g = grav or LunarGravity(50, 2)
        self.R = g.R
        self.r_max = r_max_km / LU_KM
        self.xi_min = self.R / self.r_max
        self.dims = (n_xi, n_lat, n_lon)
        self.periodic = (False, False, True)
        self.xi = np.linspace(1.0, self.xi_min, n_xi) if xi_uniform else self.R / np.linspace(self.R, self.r_max, n_xi)
        self.xi_uniform = xi_uniform
        self.lat = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_lat)
        self.lon = -math.pi + 2 * math.pi * np.arange(n_lon) / n_lon
        XI, LA, LO = np.meshgrid(self.xi, self.lat, self.lon, indexing="ij")
        rr = self.R / XI
        xs, ys, zs = rr * np.cos(LA) * np.cos(LO), rr * np.cos(LA) * np.sin(LO), rr * np.sin(LA)
        # selenographic -> CR3BP positions
        X, Y, Z = MOON[0] - xs, -ys, zs
        lx, ly, lz = g.accel(X, Y, Z)
        # rotating-frame residual -> selenographic components (same rotation)
        sx, sy, sz = -lx, -ly, lz
        self.stored_dtype_bytes = np.dtype(dtype).itemsize
        self.P = np.ascontiguousarray(np.stack([np.asarray(v, dtype=np.float64).ravel() for v in (sx, sy, sz)],
                                               axis=1))
        if dtype != "float64":
            self.P = self.P.astype(dtype).astype(np.float64)
        self.build_s = time.perf_counter() - t0

    def memory_MB(self, dtype_bytes=None):
        b = self.stored_dtype_bytes if dtype_bytes is None else dtype_bytes
        return self.P.size * b / 1e6

    def residual(self, x, y, z):
        dxs = -(x - MOON[0])
        dys = -y
        dzs = z
        r = np.sqrt(dxs * dxs + dys * dys + dzs * dzs)
        xi = self.R / r
        lat = np.arcsin(np.clip(dzs / r, -1.0, 1.0))
        lon = np.arctan2(dys, dxs)
        if self.xi_uniform:
            c0 = (xi - 1.0) / (self.xi[1] - self.xi[0])
        else:
            # non-uniform (uniform in r) radial nodes: locate by search
            c0 = np.interp(r, self.R / self.xi, np.arange(self.n_xi))
        c1 = (lat + 0.5 * math.pi) / (self.lat[1] - self.lat[0])
        c2 = (lon + math.pi) / (self.lon[1] - self.lon[0])
        v = self._interp([c0, c1, c2], self.order)
        return -v[:, 0], -v[:, 1], v[:, 2]

    def contains(self, x, y, z):
        r = np.sqrt((x - MOON[0]) ** 2 + y ** 2 + z ** 2)
        return (r >= self.R * 0.999) & (r <= self.r_max)


# ====================================================================== nested field with handoff
def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@dataclass
class NestedLunarField:
    """Inner lunar sub-grid, blended into an outer model of the lunar residual across a shell.

    inner: CartesianLunarGrid or SphericalLunarGrid (provides residual(x, y, z)).
    coord: 'r' (blend on selenocentric radius, for spherical grids) or 'cube' (blend on the cube
           Chebyshev radius max(|dx|,|dy|,|dz|)).
    outer: callable(x, y, z) -> lunar residual; default = analytical GRAIL truncated at L_outer
           (L_outer = 2 is the Moon-J2-like outer model).  Use 'grid' to hand off to an outer
           cislunar grid instead.
    blend: (q_in, q_out) boundaries in km; default for spherical: (0.9 r_max, r_max)."""
    inner: object
    fm: ForceModel = DEFAULT
    outer: object = None
    L_outer: int = 8
    coord: str = "r"
    blend_km: tuple | None = None
    outer_grid: object = None

    def __post_init__(self):
        if self.outer is None and self.outer_grid is None:
            if self.L_outer >= 2:
                g = LunarGravity(self.L_outer, 2)
                self.outer = g.accel
            else:
                self.outer = lambda x, y, z: (np.zeros_like(x), np.zeros_like(x), np.zeros_like(x))
        if self.blend_km is None:
            if self.coord == "r":
                rm = self.inner.r_max * LU_KM
                self.blend_km = (0.9 * rm, rm)
            else:
                rb = self.inner.R_box * LU_KM
                self.blend_km = (0.85 * rb, rb)
        self.q_in, self.q_out = (b / LU_KM for b in self.blend_km)

    def _q(self, x, y, z):
        dx = x - MOON[0]
        if self.coord == "r":
            return np.sqrt(dx * dx + y * y + z * z)
        return np.maximum(np.abs(dx), np.maximum(np.abs(y), np.abs(z)))

    def lunar_residual(self, x, y, z, t=0.0):
        q = self._q(x, y, z)
        inside = q <= self.q_in
        outside = q >= self.q_out
        rx = np.empty_like(x)
        ry = np.empty_like(x)
        rz = np.empty_like(x)
        if np.any(~outside):
            m = ~outside
            ix, iy, iz = self.inner.residual(x[m], y[m], z[m])
            blend = (~inside) & (~outside)
            if np.any(blend):
                mb = blend[m]          # blend points within the non-outside subset
                if self.outer_grid is not None:
                    ox, oy, oz = self._outer_eval(x[blend], y[blend], z[blend], t)
                else:
                    ox, oy, oz = self.outer(x[blend], y[blend], z[blend])
                w = 1.0 - _smoothstep((q[blend] - self.q_in) / (self.q_out - self.q_in))
                ix, iy, iz = ix.copy(), iy.copy(), iz.copy()
                ix[mb] = w * ix[mb] + (1 - w) * ox
                iy[mb] = w * iy[mb] + (1 - w) * oy
                iz[mb] = w * iz[mb] + (1 - w) * oz
            rx[~outside], ry[~outside], rz[~outside] = ix, iy, iz
        if np.any(outside):
            ox, oy, oz = self._outer_eval(x[outside], y[outside], z[outside], t)
            rx[outside], ry[outside], rz[outside] = ox, oy, oz
        return rx, ry, rz

    def _outer_eval(self, x, y, z, t):
        if self.outer_grid is not None:
            # outer grid stores centrifugal + lunar residual
            co = [(q - self.outer_grid.box[k][0]) / self.outer_grid.h[k] for k, q in enumerate((x, y, z))]
            v = self.outer_grid._interp(co, 1)
            return v[:, 0] - x, v[:, 1] - y, v[:, 2]
        return self.outer(x, y, z)

    def accel(self, x, y, z, t=0.0):
        x, y, z = (np.atleast_1d(np.asarray(q, dtype=float)) for q in (x, y, z))
        ax, ay, az = analytic_accel(self.fm, x, y, z, t)
        lx, ly, lz = self.lunar_residual(x, y, z, t)
        return ax + lx, ay + ly, az + lz

    def memory_MB(self, dtype_bytes=None):
        m = self.inner.memory_MB(dtype_bytes)
        if self.outer_grid is not None:
            m += self.outer_grid.memory_MB(dtype_bytes)
        return m


def field_accel(f):
    return lambda x, y, z, t: f.accel(x, y, z, t)


# ====================================================================== verification utilities
def verify_coefficients(L=50):
    m = GrailModel.load(L)
    C, S = m.unnormalised()
    c20b = m.C[2, 0]
    c22b = m.C[2, 2]
    return {"model": "GRGM1200A (GGGRX_1200A_SHA.TAB)", "source_url": GRAIL_SOURCE,
            "truncated_file": os.path.relpath(m.path, HERE), "degree_truncation": L,
            "R_ref_km": m.R_ref_km, "GM_header_km3_s2": m.gm_header, "normalisation_flag": m.norm_flag,
            "normalisation": "fully normalised, geodesy 4-pi (flag 1)",
            "C20_bar": c20b, "J2_unnormalised": -math.sqrt(5) * c20b,
            "C22_bar": c22b, "S22_bar": m.S[2, 2],
            "C22_unnormalised": C[2, 2], "S22_unnormalised": S[2, 2],
            "C30_bar": m.C[3, 0], "C21_bar": m.C[2, 1], "S21_bar": m.S[2, 1],
            "v3_moon_J2_for_comparison": v3.J2_M}


def verify_gradient(L=50, seed=3):
    """Compare the analytical SH acceleration with central finite differences of the SH potential,
    in selenographic Cartesian coordinates, at mid-latitudes, high latitudes and the poles."""
    model = GrailModel.load(L)
    out = {"L": L, "step_reference_radii": None, "cases": {}}
    g_full = SHEvaluator(model, L, 0)
    g_res = SHEvaluator(model, L, 2)
    rng = np.random.default_rng(seed)

    def pts_lat(lat_deg, n, r_over_R):
        lat = np.radians(np.atleast_1d(lat_deg) * np.ones(n))
        lon = rng.uniform(-math.pi, math.pi, n)
        rr = r_over_R * np.ones(n)
        return rr * np.cos(lat) * np.cos(lon), rr * np.cos(lat) * np.sin(lon), rr * np.sin(lat)

    cases = {
        "mid_latitudes_random": None,
        "lat_85deg": 85.0, "lat_89deg": 89.0, "lat_-89deg": -89.0,
        "north_pole_exact": 90.0, "south_pole_exact": -90.0,
    }
    for name, latd in cases.items():
        if latd is None:
            lat = rng.uniform(-60, 60, 400)
            lon = rng.uniform(-180, 180, 400)
            rr = rng.uniform(1.0, 3.0, 400)
            la, lo = np.radians(lat), np.radians(lon)
            xs, ys, zs = rr * np.cos(la) * np.cos(lo), rr * np.cos(la) * np.sin(lo), rr * np.sin(la)
        else:
            xs, ys, zs = pts_lat(latd, 200, 1.0 + 100.0 / R_REF_KM)
        res = {}
        for tag, ev in (("full_n>=0", g_full), ("residual_n>=2", g_res)):
            best = None
            for h in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6):
                fd = []
                for k in range(3):
                    d = [np.zeros_like(xs) for _ in range(3)]
                    d[k] = h
                    fd.append((ev.potential(xs + d[0], ys + d[1], zs + d[2])
                               - ev.potential(xs - d[0], ys - d[1], zs - d[2])) / (2 * h))
                an = ev.accel(xs, ys, zs)
                num = np.sqrt(sum((fd[k] - an[k]) ** 2 for k in range(3)))
                den = np.sqrt(sum(a * a for a in an))
                rel_max = float(np.max(num / den))
                rel_rms = float(np.sqrt(np.mean((num / den) ** 2)))
                if best is None or rel_max < best["max_rel_err"]:
                    best = {"fd_step_reference_radii": h, "max_rel_err": rel_max, "rms_rel_err": rel_rms}
            res[tag] = best
        out["cases"][name] = res
    return out
