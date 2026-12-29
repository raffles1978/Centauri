"""
pilot_field_v3.py - 3D cislunar pilot-field prototype (Centauri Foundation).

Extends v2 (pilot_field_v2.py) from the planar CR3BP to the spatial (3D) CR3BP in the Earth-Moon
co-rotating frame, with real physical perturbations that can each be toggled independently:
  * Earth and Moon J2 oblateness (spin axes taken along +z, static in the Earth-Moon frame),
  * solar third-body tidal gravity (planar bicircular restricted four-body problem, BCR4BP),
  * solar radiation pressure (cannonball, optional cylindrical Earth/Moon umbra),
  * an optional static 3D lunar mascon background (N point-mass anomalies), a deliberately
    expensive static background.
Step 1 of v2 carries over: the singular Earth and Moon point-mass gravity is evaluated exactly
(analytical core) and only the smooth background R = centrifugal + perturbations is precomputed on a
compact L x L x L x 3 grid and read back by trilinear interpolation (analytical fallback outside the
box).  Because J2 ~ 1/r^5 is steep near the primaries, J2 can alternatively be moved into the core.
Time dependence: the Sun moves in the rotating frame, so the residual is either a frozen-epoch
snapshot, a ring of K phase slices (linear in the Sun angle), or a Fourier expansion in the Sun
angle (tide: harmonics 0, 2 + small 3, 4; SRP: harmonic 1).

Conventions (identical to v1/v2): mu = 0.0121505856, Earth at (-mu, 0, 0), Moon at (1-mu, 0, 0),
Earth-Moon distance LU = 384400 km, time unit TU = 1/n with n the Earth-Moon mean motion.
Only NumPy is required (SciPy only for the halo-orbit corrector / references).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

# ----------------------------------------------------------------- constants
MU = 0.0121505856                     # Moon mass fraction (v1/v2)
LU_KM = 384400.0                      # Earth-Moon distance [km]
GM_EARTH = 398600.435507              # [km^3/s^2]
GM_MOON = 4902.800066                 # [km^3/s^2]
TU_S = math.sqrt(LU_KM**3 / (GM_EARTH + GM_MOON))   # 375190.2619 s (task quotes 375190.258663 s)
VU_KMS = LU_KM / TU_S                 # velocity unit [km/s]

MU_SUN = 328900.56                    # Sun mass / (Earth + Moon)
A_SUN = 149597870.7 / LU_KM           # Sun-barycentre distance [LU] = 389.1724
OMEGA_SUN = -0.925195985              # Sun angular rate in the rotating frame [rad/TU] (clockwise)
T_SYNODIC = 2.0 * math.pi / abs(OMEGA_SUN)

J2_E, R_E = 1.08262668e-3, 6378.137 / LU_KM
J2_M, R_M = 2.027e-4, 1737.4 / LU_KM

P0_SRP = 4.56e-6                      # solar radiation pressure at 1 AU [N/m^2]
CR_A_M = 0.02                         # reflectivity x area / mass [m^2/kg]

EARTH = np.array([-MU, 0.0, 0.0])
MOON = np.array([1.0 - MU, 0.0, 0.0])


def lagrange_l2() -> float:
    def f(x):
        return x - (1 - MU) * (x + MU) / abs(x + MU) ** 3 - MU * (x - 1 + MU) / abs(x - 1 + MU) ** 3
    x = 1.16
    for _ in range(100):
        h = 1e-7
        xn = x - f(x) / ((f(x + h) - f(x - h)) / (2 * h))
        if abs(xn - x) < 1e-15:
            break
        x = xn
    return x


L2_X = lagrange_l2()


# ----------------------------------------------------------------- Sun geometry
def sun_phase(t, theta0=0.0):
    """Sun angle in the Earth-Moon rotating frame (from +x towards +y)."""
    return theta0 + OMEGA_SUN * t


def sun_position(t, theta0=0.0):
    th = sun_phase(t, theta0)
    return A_SUN * np.cos(th), A_SUN * np.sin(th)


# ----------------------------------------------------------------- accelerations (rotating frame, no Coriolis)
def core_accel(x, y, z):
    """Exact Earth + Moon point-mass gravity (the analytical core)."""
    dx1, dx2 = x + MU, x - 1.0 + MU
    r1 = np.sqrt(dx1 * dx1 + y * y + z * z)
    r2 = np.sqrt(dx2 * dx2 + y * y + z * z)
    with np.errstate(divide="ignore", invalid="ignore"):
        i1, i2 = (1 - MU) / r1**3, MU / r2**3
        return -i1 * dx1 - i2 * dx2, -(i1 + i2) * y, -(i1 + i2) * z


def j2_body_accel(x, y, z, centre, gm, j2, radius):
    """Exact 3D J2 acceleration of an oblate body with pole along +z (position relative to centre)."""
    dx, dy, dz = x - centre[0], y - centre[1], z - centre[2]
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = -1.5 * j2 * gm * radius * radius / (r2 * r2 * r)
        zr2 = dz * dz / r2
        return k * dx * (1.0 - 5.0 * zr2), k * dy * (1.0 - 5.0 * zr2), k * dz * (3.0 - 5.0 * zr2)


def j2_accel(x, y, z, earth=True, moon=True):
    ax = ay = az = 0.0
    if earth:
        ex, ey, ez = j2_body_accel(x, y, z, EARTH, 1 - MU, J2_E, R_E)
        ax, ay, az = ax + ex, ay + ey, az + ez
    if moon:
        mx, my, mz = j2_body_accel(x, y, z, MOON, MU, J2_M, R_M)
        ax, ay, az = ax + mx, ay + my, az + mz
    return ax, ay, az


def sun_gravity_accel(x, y, z, t=0.0, theta0=0.0):
    """Solar tidal gravity in the barycentric rotating frame (BCR4BP)."""
    sx, sy = sun_position(t, theta0)
    dx, dy = x - sx, y - sy
    r3 = (dx * dx + dy * dy + z * z) ** 1.5
    return -MU_SUN * (dx / r3 + sx / A_SUN**3), -MU_SUN * (dy / r3 + sy / A_SUN**3), -MU_SUN * z / r3


def _cylinder_shadow(x, y, z, body, radius, sx, sy):
    """1 in sunlight, 0 inside the cylindrical umbra of `body`."""
    bx, by, bz = x - body[0], y - body[1], z - body[2]
    sn = np.hypot(sx, sy)
    ux, uy = -sx / sn, -sy / sn                    # unit vector pointing away from the Sun
    along = bx * ux + by * uy
    px, py = bx - along * ux, by - along * uy
    perp2 = px * px + py * py + bz * bz
    return np.where((along > 0) & (perp2 < radius * radius), 0.0, 1.0)


def srp_accel(x, y, z, t=0.0, theta0=0.0, shadow=False, cr_a_m=CR_A_M):
    """Cannonball SRP directed away from the Sun; magnitude ~ 1/d_sun^2 (normalised at 1 AU)."""
    sx, sy = sun_position(t, theta0)
    dx, dy = x - sx, y - sy
    d2 = dx * dx + dy * dy + z * z
    d = np.sqrt(d2)
    k = P0_SRP * cr_a_m * TU_S**2 / (LU_KM * 1e3) * A_SUN**2 / (d2 * d)
    ax, ay, az = k * dx, k * dy, k * z
    if shadow:
        nu = (_cylinder_shadow(x, y, z, EARTH, R_E, sx, sy)
              * _cylinder_shadow(x, y, z, MOON, R_M, sx, sy))
        ax, ay, az = ax * nu, ay * nu, az * nu
    return ax, ay, az


@dataclass
class LunarMascons:
    """Static 3D lunar mascons: N point-mass anomalies on a Fibonacci sphere at fractional lunar
    radius frac_radius, GM alternating in sign (toy rich static background)."""
    pos: np.ndarray          # (N, 3)
    gm: np.ndarray           # (N,)
    softening: float = 0.0

    @staticmethod
    def fibonacci(n: int = 50, gm_each: float = 2.0e-7, frac_radius: float = 0.9,
                  seed: int = 11) -> "LunarMascons":
        rng = np.random.default_rng(seed)
        i = np.arange(n) + 0.5
        zc = 1.0 - 2.0 * i / n
        rc = np.sqrt(1.0 - zc * zc)
        phi = i * math.pi * (3.0 - math.sqrt(5.0))
        u = np.stack([rc * np.cos(phi), rc * np.sin(phi), zc], axis=1)
        pos = MOON + frac_radius * R_M * u
        gm = gm_each * (1.0 + 0.3 * rng.standard_normal(n)) * np.where(rng.random(n) < 0.5, -1.0, 1.0)
        return LunarMascons(pos, gm)

    def accel(self, x, y, z):
        x = np.asarray(x, dtype=float)[..., None]
        y = np.asarray(y, dtype=float)[..., None]
        z = np.asarray(z, dtype=float)[..., None]
        dx, dy, dz = self.pos[:, 0] - x, self.pos[:, 1] - y, self.pos[:, 2] - z
        d2 = dx * dx + dy * dy + dz * dz + self.softening**2
        inv3 = self.gm / d2**1.5
        return (np.sum(dx * inv3, axis=-1), np.sum(dy * inv3, axis=-1), np.sum(dz * inv3, axis=-1))


# ----------------------------------------------------------------- dynamics configuration
@dataclass(frozen=True)
class Dynamics:
    """Toggleable force model."""
    sun: bool = False
    j2_earth: bool = False
    j2_moon: bool = False
    srp: bool = False
    shadow: bool = False
    mascons: object = None
    theta0: float = 0.0
    cr_a_m: float = CR_A_M
    grid_time_terms: bool = True   # False: Sun gravity + SRP evaluated analytically at query time,
                                   # only the static residual (centrifugal, J2, mascons) is gridded

    @property
    def j2(self) -> bool:
        return self.j2_earth or self.j2_moon

    @property
    def time_dependent(self) -> bool:
        return (self.sun or self.srp) and self.grid_time_terms

    def static_part(self) -> "Dynamics":
        """Same model without the time-dependent Sun gravity / SRP (they are added analytically)."""
        return Dynamics(**{**self.__dict__, "sun": False, "srp": False})

    def time_part(self) -> "Dynamics":
        return Dynamics(sun=self.sun, srp=self.srp, shadow=self.shadow, theta0=self.theta0, cr_a_m=self.cr_a_m)

    def label(self) -> str:
        parts = [n for n, on in (("Sun", self.sun), ("Earth J2", self.j2_earth), ("Moon J2", self.j2_moon),
                                 ("SRP", self.srp)) if on]
        if self.mascons is not None:
            parts.append(f"{len(self.mascons.gm)} mascons")
        return " + ".join(parts) if parts else "pure CR3BP"


PURE = Dynamics()
PERTURBED = Dynamics(sun=True, j2_earth=True, j2_moon=True, srp=True)


def perturbation_accel(dyn: Dynamics, x, y, z, t=0.0, include_j2=True):
    ax = ay = az = 0.0
    if dyn.sun:
        gx, gy, gz = sun_gravity_accel(x, y, z, t, dyn.theta0)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if include_j2 and dyn.j2:
        gx, gy, gz = j2_accel(x, y, z, dyn.j2_earth, dyn.j2_moon)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if dyn.srp:
        gx, gy, gz = srp_accel(x, y, z, t, dyn.theta0, dyn.shadow, dyn.cr_a_m)
        ax, ay, az = ax + gx, ay + gy, az + gz
    if dyn.mascons is not None:
        gx, gy, gz = dyn.mascons.accel(x, y, z)
        ax, ay, az = ax + gx, ay + gy, az + gz
    return ax, ay, az


def residual_accel(dyn: Dynamics, x, y, z, t=0.0, j2_in_core=False):
    """Smooth background = centrifugal + perturbations (+ J2 unless J2 is in the core)."""
    x, y, z = (np.asarray(q, dtype=float) for q in (x, y, z))
    px, py, pz = perturbation_accel(dyn, x, y, z, t, include_j2=not j2_in_core)
    return x + px, y + py, np.zeros_like(z) + pz


def direct_accel(dyn: Dynamics = PURE):
    """Exact direct evaluation: core + centrifugal + perturbations."""
    def fn(x, y, z, t=0.0):
        cx, cy, cz = core_accel(x, y, z)
        rx, ry, rz = residual_accel(dyn, x, y, z, t)
        return cx + rx, cy + ry, cz + rz
    return fn


def potential(x, y, z):
    r1 = np.sqrt((x + MU) ** 2 + y * y + z * z)
    r2 = np.sqrt((x - 1 + MU) ** 2 + y * y + z * z)
    return 0.5 * (x * x + y * y) + (1 - MU) / r1 + MU / r2


def jacobi(s):
    """3D CR3BP Jacobi constant C_J = 2U - v^2 (s has shape (6, ...))."""
    return 2 * potential(s[0], s[1], s[2]) - (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)


def jacobi_drift(samples, c0=None):
    c0 = jacobi(samples[0]) if c0 is None else c0
    return float(max(np.nanmax(np.abs(jacobi(s) - c0)) for s in samples))


# ----------------------------------------------------------------- 3D grids
@dataclass
class Grid3D:
    """L x L x L nodes on box = ((xlo, xhi), (ylo, yhi), (zlo, zhi)); arrays indexed [ix, iy, iz]."""
    L: int
    box: tuple = ((-1.6, 1.6), (-1.6, 1.6), (-0.6, 0.6))
    dtype: str = "float64"
    gx: tuple = field(init=False)

    def __post_init__(self):
        self.gx = tuple(np.linspace(lo, hi, self.L) for lo, hi in self.box)
        self.h = tuple(float(g[1] - g[0]) for g in self.gx)
        self._build()

    def nodes(self):
        return np.meshgrid(*self.gx, indexing="ij")

    def arrays(self):
        return list(self.P)

    @property
    def memory_bytes(self) -> int:
        return int(sum(a.nbytes for a in self.arrays()))

    def memory_MB(self, dtype_bytes=8) -> float:
        return sum(a.size for a in self.arrays()) * dtype_bytes / 1e6

    def _locate(self, q, k):
        lo, hi = self.box[k]
        f = (np.minimum(np.maximum(q, lo), hi) - lo) / self.h[k]
        i = np.minimum(f.astype(np.int64), self.L - 2)
        return i, f - i

    def stencil(self, x, y, z):
        """Flat corner indices (8, M) and weights (8, M) of the trilinear stencil."""
        L = self.L
        ix, tx = self._locate(x, 0)
        iy, ty = self._locate(y, 1)
        iz, tz = self._locate(z, 2)
        b = (ix * L + iy) * L + iz
        cx, cy, cz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        idx = np.stack([b, b + L * L, b + L, b + L * L + L, b + 1, b + L * L + 1, b + L + 1, b + L * L + L + 1])
        w = np.stack([cx * cy * cz, tx * cy * cz, cx * ty * cz, tx * ty * cz,
                      cx * cy * tz, tx * cy * tz, cx * ty * tz, tx * ty * tz])
        return idx, w

    def gather(self, F, idx, w):
        """F: (L^3, C) packed node values -> (M, C) interpolant."""
        v = F[idx[0]] * w[0][:, None]
        for k in range(1, 8):
            v += F[idx[k]] * w[k][:, None]
        return v

    def inside(self, x, y, z):
        (xl, xh), (yl, yh), (zl, zh) = self.box
        return (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh) & (z >= zl) & (z <= zh)


class _SunRepresentations:
    """Mixin: evaluates a Sun-angle-dependent stack of grids.
    sun_rep: 'static' (no Sun), 'frozen' (snapshot at theta0), 'phase' (n_phase slices, linear in
    theta), 'fourier' (harmonics 0..harmonics in theta, least-squares fit)."""

    def _theta(self, t):
        return float(sun_phase(t, self.dyn.theta0))

    def _combine(self, stack_eval, t):
        if not self.dyn.time_dependent or self.sun_rep in ("static", "frozen"):
            return stack_eval(0)
        th = self._theta(t)
        if self.sun_rep == "phase":
            K = self.n_phase
            p = ((th % (2 * math.pi)) / (2 * math.pi)) * K
            fl = math.floor(p)
            k0, w = int(fl) % K, p - fl
            return (1 - w) * stack_eval(k0) + w * stack_eval((k0 + 1) % K)
        if self.sun_rep == "fourier":
            out = stack_eval(0)
            for m in range(1, self.harmonics + 1):
                out = out + math.cos(m * th) * stack_eval(2 * m - 1) + math.sin(m * th) * stack_eval(2 * m)
            return out
        raise ValueError(self.sun_rep)

    def n_stored(self):
        if not self.dyn.time_dependent or self.sun_rep in ("static", "frozen"):
            return 1
        return self.n_phase if self.sun_rep == "phase" else 2 * self.harmonics + 1

    def _fill(self, fn):
        """fn(theta) -> 3 arrays on the nodes; returns list over stored grids of 3 arrays."""
        X, Y, Z = self.nodes()
        K = self.n_stored()
        if K > 1 and self.sun_rep == "fourier":
            N = max(4 * self.harmonics + 4, 32)
            th = 2 * math.pi * np.arange(N) / N
            samples = [fn(t_) for t_ in th]
            cols = [np.ones(N)] + [f(m * th) for m in range(1, self.harmonics + 1) for f in (np.cos, np.sin)]
            A = np.stack(cols, axis=1)
            coefs = []
            for c in range(3):
                Yc = np.stack([s[c].ravel() for s in samples], axis=0)
                coefs.append(np.linalg.lstsq(A, Yc, rcond=None)[0].reshape((K,) + X.shape))
            return [[coefs[c][k] for c in range(3)] for k in range(K)]
        if K > 1 and self.sun_rep == "phase":
            return [list(fn(2 * math.pi * k / K)) for k in range(K)]
        if self.sun_rep == "frozen":
            return [list(fn(self.dyn.theta0))]
        return [list(fn(0.0))]


@dataclass
class ResidualField3D(Grid3D, _SunRepresentations):
    """Analytical core (+ J2 if j2_in_core) + trilinear residual grid.
    uniform=True: the grid stores the whole field including Earth/Moon gravity (v1-style uniform grid)."""
    dyn: Dynamics = PURE
    sun_rep: str = "static"
    n_phase: int = 16
    harmonics: int = 2
    j2_in_core: bool = False
    uniform: bool = False

    def _build(self):
        gd = self.dyn if self.dyn.grid_time_terms else self.dyn.static_part()

        X, Y, Z = self.nodes()
        split = gd.time_dependent and self.n_stored() > 1
        if split:
            # The static part (centrifugal, J2, mascons, core if uniform) does not depend on the Sun
            # angle, so evaluate it once instead of once per Sun-angle sample / phase slice.
            base = residual_accel(gd.static_part(), X, Y, Z, 0.0, j2_in_core=self.j2_in_core and not self.uniform)
            if self.uniform:
                c = core_accel(X, Y, Z)
                base = tuple(bi + ci for bi, ci in zip(base, c))

        def fn(theta):
            if split:
                tx_, ty_, tz_ = perturbation_accel(replace(gd.time_part(), theta0=theta), X, Y, Z, 0.0)
                return base[0] + tx_, base[1] + ty_, base[2] + tz_
            dyn = gd
            if dyn.time_dependent:
                dyn = Dynamics(**{**dyn.__dict__, "theta0": theta})   # Sun fixed at angle theta
            r = residual_accel(dyn, X, Y, Z, 0.0, j2_in_core=self.j2_in_core and not self.uniform)
            if self.uniform:
                c = core_accel(X, Y, Z)
                r = tuple(ri + ci for ri, ci in zip(r, c))
            return r
        grids = self._fill(fn)
        dt = np.dtype(self.dtype)
        # packed (L^3, 3) node values per stored grid
        self.P = [np.ascontiguousarray(np.stack([np.asarray(a, dtype=dt).reshape(-1) for a in comp], axis=1))
                  for comp in grids]
        self.grid_dyn = self.dyn if self.dyn.grid_time_terms else self.dyn.static_part()

    def _residual(self, x, y, z, t):
        idx, w = self.stencil(x, y, z)
        v = self._combine(lambda k: self.gather(self.P[k], idx, w), t)
        return v[:, 0], v[:, 1], v[:, 2]

    def accel(self, x, y, z, t=0.0):
        x, y, z = (np.atleast_1d(np.asarray(q, dtype=float)) for q in (x, y, z))
        rx, ry, rz = self._residual(x, y, z, t)
        inside = self.inside(x, y, z)
        if not np.all(inside):   # analytical fallback outside the box (only for the outside bodies)
            gd = self.dyn if self.dyn.grid_time_terms else self.dyn.static_part()
            ob = ~inside
            if self.uniform:
                ex, ey, ez = direct_accel(gd)(x[ob], y[ob], z[ob], t)
            else:
                ex, ey, ez = residual_accel(gd, x[ob], y[ob], z[ob], t, j2_in_core=self.j2_in_core)
            rx, ry, rz = rx.copy(), ry.copy(), rz.copy()
            rx[ob], ry[ob], rz[ob] = ex, ey, ez
        if not self.dyn.grid_time_terms and self.dyn.time_part().time_dependent:
            tx_, ty_, tz_ = perturbation_accel(self.dyn.time_part(), x, y, z, t)
            rx, ry, rz = rx + tx_, ry + ty_, rz + tz_
        if self.uniform:
            return rx, ry, rz
        cx, cy, cz = core_accel(x, y, z)
        if self.j2_in_core and self.dyn.j2:
            jx, jy, jz = j2_accel(x, y, z, self.dyn.j2_earth, self.dyn.j2_moon)
            cx, cy, cz = cx + jx, cy + jy, cz + jz
        return cx + rx, cy + ry, cz + rz


def field_accel(f):
    return lambda x, y, z, t: f.accel(x, y, z, t)


# ----------------------------------------------------------------- integrators; state s: (6, M)
def deriv(accel_fn, s, t):
    ax, ay, az = accel_fn(s[0], s[1], s[2], t)
    return np.stack((s[3], s[4], s[5], ax + 2 * s[4], ay - 2 * s[3], az))


def rk4_step(f, s, t, h):
    k1 = deriv(f, s, t)
    k2 = deriv(f, s + 0.5 * h * k1, t + 0.5 * h)
    k3 = deriv(f, s + 0.5 * h * k2, t + 0.5 * h)
    k4 = deriv(f, s + h * k3, t + h)
    return s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_propagate(f, s0, T, n, record=True, t0=0.0):
    s = np.array(s0, dtype=float).reshape(6, -1)
    h = T / n
    out = [s.copy()] if record else None
    for i in range(n):
        s = rk4_step(f, s, t0 + i * h, h)
        if record:
            out.append(s.copy())
    return s, out


_A = ((0.2,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
      (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
      (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
      (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_C = (0.2, 0.3, 0.8, 8 / 9, 1.0, 1.0)
_E = (35 / 384 - 5179 / 57600, 0, 500 / 1113 - 7571 / 16695, 125 / 192 - 393 / 640,
      -2187 / 6784 + 92097 / 339200, 11 / 84 - 187 / 2100, -1 / 40)


@dataclass
class RK45Stats:
    accepted: int = 0
    rejected: int = 0
    forced: int = 0
    h_last: float = math.nan
    h_min: float = math.inf
    h_max: float = 0.0
    capped: bool = False


def _dp_step(f, s, t, h, k1):
    k = [k1]
    for i, a in enumerate(_A):
        k.append(deriv(f, s + h * sum(ai * ki for ai, ki in zip(a, k)), t + _C[i] * h))
    s5 = s + h * sum(ai * ki for ai, ki in zip(_A[-1], k[:-1]))
    return s5, k[-1], h * sum(ei * ki for ei, ki in zip(_E, k))


def rk45_propagate(f, s0, T, rtol=1e-7, atol=1e-9, min_dt=1e-6, max_steps=20000,
                   t_eval=None, stats=None, record=True):
    """Adaptive Dormand-Prince RK5(4), FSAL, one shared step size for all M bodies."""
    s = np.array(s0, dtype=float).reshape(6, -1)
    st = stats if stats is not None else RK45Stats()
    targets = None if t_eval is None else np.asarray(t_eval, dtype=float)
    out = [s.copy()] if record else None
    t, j = 0.0, 0
    k1 = deriv(f, s, t)
    n0 = lambda v, sc: np.sqrt(np.mean((v / sc) ** 2))
    sc = atol + np.abs(s) * rtol
    d0, d1 = n0(s, sc), n0(k1, sc)
    h = min(max(0.01 * d0 / d1 if d0 >= 1e-5 and d1 >= 1e-5 else 1e-4, min_dt), T)
    if targets is not None:
        j = int(np.searchsorted(targets, 1e-15, side="right"))
    while t < T - 1e-13 * max(1.0, abs(T)):
        if st.accepted + st.rejected >= max_steps:
            st.capped = True
            break
        limit = T if targets is None or j >= targets.size else min(T, targets[j])
        h_use = min(h, limit - t)
        if h_use <= 0:
            j += 1
            continue
        s5, k7, err = _dp_step(f, s, t, h_use, k1)
        enorm = float(n0(err, atol + rtol * np.maximum(np.abs(s), np.abs(s5))))
        accepted = enorm <= 1.0 or h_use <= min_dt
        if accepted:
            st.forced += enorm > 1.0
            t, s, k1 = t + h_use, s5, k7
            st.accepted += 1
            st.h_last = h_use
            st.h_min, st.h_max = min(st.h_min, h_use), max(st.h_max, h_use)
            if record and targets is None:
                out.append(s.copy())
            elif record:
                while j < targets.size and targets[j] <= t + 1e-12:
                    out.append(s.copy())
                    j += 1
        else:
            st.rejected += 1
        fac = 5.0 if enorm == 0 else min(5.0, max(0.2, 0.9 * enorm ** -0.2))
        if not (h_use < h * (1 - 1e-12) and accepted and fac > 1.0):
            h = max(h_use * fac, min_dt)
    while record and targets is not None and j < targets.size:
        out.append(s.copy())
        j += 1
    return s, out, st


RK45_DEFAULTS = dict(rtol=1e-7, atol=1e-9, min_dt=1e-6, max_steps=20000)


# ----------------------------------------------------------------- halo-orbit differential corrector (pure CR3BP)
def _cr3bp_rhs_stm(t, Y):
    """State + 6x6 STM derivative for the pure 3D CR3BP (corrector only)."""
    x, y, z, vx, vy, vz = Y[:6]
    dx1, dx2 = x + MU, x - 1 + MU
    r1 = math.sqrt(dx1 * dx1 + y * y + z * z)
    r2 = math.sqrt(dx2 * dx2 + y * y + z * z)
    a, b = (1 - MU) / r1**3, MU / r2**3
    a5, b5 = 3 * (1 - MU) / r1**5, 3 * MU / r2**5
    Uxx = 1 - a - b + a5 * dx1 * dx1 + b5 * dx2 * dx2
    Uyy = 1 - a - b + (a5 + b5) * y * y
    Uzz = -a - b + (a5 + b5) * z * z
    Uxy = a5 * dx1 * y + b5 * dx2 * y
    Uxz = a5 * dx1 * z + b5 * dx2 * z
    Uyz = (a5 + b5) * y * z
    A = np.zeros((6, 6))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 0], A[3, 1], A[3, 2], A[3, 4] = Uxx, Uxy, Uxz, 2.0
    A[4, 0], A[4, 1], A[4, 2], A[4, 3] = Uxy, Uyy, Uyz, -2.0
    A[5, 0], A[5, 1], A[5, 2] = Uxz, Uyz, Uzz
    dY = np.empty_like(Y)
    dY[:6] = [vx, vy, vz, x - a * dx1 - b * dx2 + 2 * vy, y - (a + b) * y - 2 * vx, -(a + b) * z]
    dY[6:] = (A @ Y[6:].reshape(6, 6)).ravel()
    return dY


def halo_half_period_crossing(x0, z0, vy0):
    """Integrate from the xz-plane to the next xz-plane crossing; return (t_half, state, STM)."""
    from scipy.integrate import solve_ivp

    def ev(t, Y):
        return Y[1]
    ev.terminal = True
    ev.direction = 0.0
    Y0 = np.concatenate([[x0, 0.0, z0, 0.0, vy0, 0.0], np.eye(6).ravel()])
    pre = solve_ivp(_cr3bp_rhs_stm, (0.0, 0.3), Y0, method="DOP853", rtol=1e-13, atol=1e-13)
    sol = solve_ivp(_cr3bp_rhs_stm, (0.3, 8.0), pre.y[:, -1], method="DOP853", rtol=1e-13, atol=1e-13,
                    events=ev, dense_output=True)
    if len(sol.t_events[0]) == 0:
        raise RuntimeError("no xz-plane crossing found")
    te = float(sol.t_events[0][0])
    Ye = sol.sol(te)
    return te, Ye[:6], Ye[6:].reshape(6, 6)


def correct_halo(x0, z0, vy0, fix="z0", tol=1e-12, max_iter=30):
    """Single-shooting corrector for symmetric halo orbits.
    fix='z0': free (x0, vy0); fix='x0': free (z0, vy0).  Targets vx = vz = 0 at the next xz crossing."""
    hist = []
    for _ in range(max_iter):
        th, se, Phi = halo_half_period_crossing(x0, z0, vy0)
        vx, vz, vy = se[3], se[5], se[4]
        err = max(abs(vx), abs(vz))
        hist.append(err)
        if err < tol:
            break
        f = deriv(direct_accel(PURE), se.reshape(6, 1), th)[:, 0]
        cols = [0, 4] if fix == "z0" else [2, 4]
        M = np.zeros((2, 2))
        for j, c in enumerate(cols):   # crossing defined by y = 0: d/dparam = Phi - f (dy/dparam)/vy
            dtc = -Phi[1, c] / vy
            M[0, j] = Phi[3, c] + f[3] * dtc
            M[1, j] = Phi[5, c] + f[5] * dtc
        d = np.linalg.solve(M, [-vx, -vz])
        if fix == "z0":
            x0, vy0 = x0 + d[0], vy0 + d[1]
        else:
            z0, vy0 = z0 + d[0], vy0 + d[1]
    return {"x0": float(x0), "z0": float(z0), "vy0": float(vy0), "T": float(2 * th),
            "half_period_residual": float(hist[-1]), "iterations": len(hist),
            "state0": np.array([x0, 0.0, z0, 0.0, vy0, 0.0])}


def halo_properties(s0, T, n=4000):
    from scipy.integrate import solve_ivp
    f = direct_accel(PURE)
    sol = solve_ivp(lambda t, s: deriv(f, s.reshape(6, 1), t)[:, 0], (0, T), s0, method="DOP853",
                    rtol=1e-13, atol=1e-13, t_eval=np.linspace(0, T, n + 1))
    Y = sol.y
    rm = np.sqrt((Y[0] - 1 + MU) ** 2 + Y[1] ** 2 + Y[2] ** 2)
    re = np.sqrt((Y[0] + MU) ** 2 + Y[1] ** 2 + Y[2] ** 2)
    return {"C_J": float(jacobi(s0.reshape(6, 1))[0]),
            "closure_error": float(np.linalg.norm(Y[:, -1] - Y[:, 0])),
            "perilune_LU": float(rm.min()), "perilune_km": float(rm.min() * LU_KM),
            "apolune_LU": float(rm.max()),
            "min_earth_distance_km": float(re.min() * LU_KM),
            "z_min": float(Y[2].min()), "z_max": float(Y[2].max()),
            "Az_km": float(max(abs(Y[2].min()), abs(Y[2].max())) * LU_KM),
            "x_range": [float(Y[0].min()), float(Y[0].max())],
            "y_range": [float(Y[1].min()), float(Y[1].max())],
            "period_days": T * TU_S / 86400.0, "traj": Y}


# ----------------------------------------------------------------- verified test trajectories
# 3D L2 southern halo (filled in by benchmark_v3.py / verified below)
HALO_L2_SOUTH = None
FLYBY_3D = None
