"""
pilot_field_v4b.py - Part 4b: real NASA JPL DE440 ephemerides + DE440 lunar principal-axis (PA) libration,
applied to the Part 4a body-fixed GRAIL stretched spherical lunar sub-grid (Centauri Foundation).

Dynamics.  Moon-centred ICRF/J2000 inertial frame (km, s).  Moon-centred coordinates keep float64
cancellation of the ~384,000 km Earth-Moon vector out of low-lunar-orbit states.  For a spacecraft at
Moon-relative position r the equation of motion is

    r'' = -GM_M r / |r|^3                                   Moon monopole
        + a_GRAIL,n>=2(r, t)                                 GRAIL GRGM1200A degree 50, Moon PA frame
        + GM_E [ (R_E - r)/|R_E - r|^3 - R_E/|R_E|^3 ]       Earth monopole (third-body / tidal form)
        + a_J2E(r - R_E) - a_J2E(-R_E)                         Earth J2 on the spacecraft minus on the Moon
        + GM_S [ (R_S - r)/|R_S - r|^3 - R_S/|R_S|^3 ]       Sun monopole (tidal form)
        + a_SRP(r - R_S)                                     cannonball SRP (spacecraft only)

with R_E(t), R_S(t) the Moon-relative Earth and Sun positions from DE440 (de440s.bsp, via spiceypy).
Optional Venus / Jupiter point-mass tides use the same tidal form.  Earth J2 uses the Earth pole
direction of the IAU_EARTH frame from pck00011.tpc.

Lunar gravity.  GRGM1200A is defined in the Moon principal-axis (PA) frame (PDS label:
"defines the lunar body-fixed coordinate system in the principal axes frame").  The PA orientation is
taken from the official DE440 lunar orientation kernel moon_pa_de440_200625.bpc (frame MOON_PA):
    r_PA = R(t) r_ICRF,      a_ICRF = R(t)^T a_PA,      R(t) = pxform(J2000 -> MOON_PA).

Pilot-field split.  Every time-varying term (Moon monopole, Earth, Earth J2, Sun, SRP) is evaluated
analytically at epoch t from DE440.  Only the static Moon n >= 2 GRAIL field is tabulated, in the
*unchanged* Part 4a body-fixed stretched spherical shell (xi = R_ref / r, PA latitude, PA longitude;
r_max = 10,000 km; smoothstep blend over 9,000-10,000 km into analytical GRAIL degree 8).  Because the
shell is body-fixed, the Earth-Moon distance breathing and the lunar libration only enter through the
rotation R(t) and the analytical third-body terms; the table itself never changes.

Part 4a works in nondimensional CR3BP units (LU, TU); conversions are provided so the Part 4a grids
are reused bit-for-bit.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import spiceypy as sp

import pilot_field_v3 as v3
import pilot_field_v4a as v4a

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
KERNELS = {
    "lsk": ("naif0012.tls", "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls"),
    "spk": ("de440s.bsp", "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"),
    "bpc": ("moon_pa_de440_200625.bpc", "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de440_200625.bpc"),
    "fk": ("moon_de440_250416.tf", "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_de440_250416.tf"),
    "pck": ("pck00011.tpc", "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc"),
}

LU_KM, TU_S = v4a.LU_KM, v4a.TU_S
ACC_ND_TO_KMS2 = LU_KM / TU_S ** 2          # LU/TU^2 -> km/s^2
LEN_ND_TO_KM = LU_KM
R_REF_KM = v4a.R_REF_KM

# DE440 constants (from the de440s.bsp comment area; AU^3/day^2 -> km^3/s^2)
AU_KM = 149597870.7
_F = AU_KM ** 3 / 86400.0 ** 2
EMRAT = 81.300568221497215
GM_EMB = 8.9970113929473466e-10 * _F
GM_EARTH = GM_EMB * EMRAT / (EMRAT + 1.0)        # 398600.435507
GM_MOON = GM_EMB / (EMRAT + 1.0)                 # 4902.800118
GM_SUN = 2.9591220828411956e-04 * _F             # 1.32712440041e11
GM_VENUS = 7.2434523326441187e-10 * _F
GM_JUPITER = 2.8253458252257917e-07 * _F
GM_MARS_SYS = 9.5495488297258119e-11 * _F
GM_GRAIL = 4902.8001224453                       # GM in the truncated GRAIL file header (Part 4a scaling)

J2_E, R_E_KM = v3.J2_E, 6378.137
P0_SRP, CR_A_M = v3.P0_SRP, v3.CR_A_M
R_MAX_KM = 10000.0
BLEND_KM = (9000.0, 10000.0)


def load_kernels():
    for _, (fn, _) in KERNELS.items():
        sp.furnsh(os.path.join(DATA, fn))


load_kernels()


# ====================================================================== ephemeris / orientation
class Ephemeris:
    """DE440 positions (Moon-relative, ICRF, km) and Moon PA orientation, with an optional cache."""

    def __init__(self, cache=True):
        self.cache = {} if cache else None

    def _raw(self, et):
        e = sp.spkpos("EARTH", et, "J2000", "NONE", "MOON")[0]
        s = sp.spkpos("SUN", et, "J2000", "NONE", "MOON")[0]
        R = np.array(sp.pxform("J2000", "MOON_PA", et))
        pe = np.array(sp.pxform("J2000", "IAU_EARTH", et))[2]
        return np.asarray(e), np.asarray(s), R, pe

    def get(self, et):
        if self.cache is None:
            return self._raw(et)
        key = float(et)
        v = self.cache.get(key)
        if v is None:
            v = self._raw(et)
            self.cache[key] = v
        return v

    def extra(self, et, body):
        return np.asarray(sp.spkpos(body, et, "J2000", "NONE", "MOON")[0])

    def moon_state_wrt_earth(self, et):
        st = sp.spkezr("MOON", et, "J2000", "NONE", "EARTH")[0]
        return np.asarray(st[:3]), np.asarray(st[3:])

    def pa_state_transform(self, et):
        """6x6 state transformation MOON_PA -> J2000 (Moon-centred), includes the PA angular velocity."""
        return np.array(sp.sxform("MOON_PA", "J2000", et))


EPH = Ephemeris()


# ====================================================================== lunar GRAIL field in PA (km, s)
class LunarSH:
    """GRAIL n >= 2 acceleration in the Moon PA frame, physical units (km, km/s^2)."""

    def __init__(self, L=50, n_min=2):
        self.L = L
        self.g = v4a.LunarGravity(L, n_min)      # CR3BP-unit evaluator (rotating-frame components)
        self.scale = GM_MOON / GM_GRAIL

    def accel_pa(self, xp, yp, zp):
        # Part 4a evaluator expects Moon-relative CR3BP rotating-frame coordinates (LU):
        # (x_rot, y_rot, z_rot) = (-x_PA, -y_PA, z_PA); returns rotating-frame acceleration.
        k = 1.0 / LU_KM
        lx, ly, lz = self.g.accel(v4a.MOON[0] - np.asarray(xp) * k, -np.asarray(yp) * k, np.asarray(zp) * k)
        f = ACC_ND_TO_KMS2 * self.scale
        return -np.asarray(lx) * f, -np.asarray(ly) * f, np.asarray(lz) * f


class BodyFixedShell:
    """Part 4a nested stretched spherical lunar shell, queried in Moon PA coordinates (km in, km/s^2 out)."""

    def __init__(self, dims=(32, 91, 180), order=3, dtype="float64", L_outer=8, grav=None):
        g = grav or v4a.LunarGravity(50, 2)
        self.grid = v4a.SphericalLunarGrid(*dims, R_MAX_KM, g, order, dtype=dtype)
        self.nested = v4a.NestedLunarField(self.grid, v4a.DEFAULT, coord="r", L_outer=L_outer,
                                           blend_km=BLEND_KM)
        self.dims, self.order, self.dtype = tuple(dims), order, dtype
        self.scale = GM_MOON / GM_GRAIL

    def residual_pa(self, xp, yp, zp):
        k = 1.0 / LU_KM
        xp, yp, zp = np.atleast_1d(xp), np.atleast_1d(yp), np.atleast_1d(zp)
        lx, ly, lz = self.nested.lunar_residual(v4a.MOON[0] - xp * k, -yp * k, zp * k, 0.0)
        f = ACC_ND_TO_KMS2 * self.scale
        return -np.asarray(lx) * f, -np.asarray(ly) * f, np.asarray(lz) * f

    def memory_MB(self, b=None):
        return self.grid.memory_MB(b)

    @property
    def build_s(self):
        return self.grid.build_s


class OuterCislunarRotatingGrid:
    """Part 4a outer cislunar L=64 residual grid (stores centrifugal + lunar residual, CR3BP rotating frame).

    Used only to quantify how a *static rotating-frame* cislunar grid breaks under real DE440 geometry.
    mode: 'mean'   - evaluate at the CR3BP nondimensional coordinates (real km / 384400 km)
          'scaled' - evaluate at pulsating coordinates (real km / instantaneous Earth-Moon distance)
    The lunar part is rotated with the *instantaneous geometric* Earth-Moon frame (x toward Moon)."""

    def __init__(self, L=64, dtype="float64"):
        g = v4a.LunarGravity(50, 2)
        self.grid = v4a.OuterCislunarGrid(L, v4a.DEFAULT, g, dtype=dtype)

    def lunar_residual_geo(self, r_km, G, dist_km, mode="mean"):
        """r_km: Moon-relative ICRF positions (M,3); G: rows = geo rotating-frame axes in ICRF."""
        q = r_km @ G.T                                   # geo rotating-frame components (km)
        if mode == "mean":
            s = 1.0 / LU_KM
            fac = 1.0
        else:
            s = 1.0 / dist_km
            fac = (LU_KM / dist_km) ** 2                 # nondim accel scales as 1/D^2 for gravity
        # CR3BP coords: Moon at (1-mu, 0, 0)
        x = q[:, 0] * s + v4a.MOON[0]
        y = q[:, 1] * s
        z = q[:, 2] * s
        og = self.grid
        co = [(p - og.box[k][0]) / og.h[k] for k, p in enumerate((x, y, z))]
        val = og._interp(co, 1)
        # stored residual = centrifugal + lunar residual; subtract centrifugal (x, y, 0)
        lr = np.stack([val[:, 0] - x, val[:, 1] - y, val[:, 2]], axis=1) * fac * ACC_ND_TO_KMS2
        return lr @ G                                    # back to ICRF


# ====================================================================== force model
def j2_accel(d, pole, gm=GM_EARTH, j2=J2_E, radius=R_E_KM):
    """J2 acceleration at position d (...,3) relative to the body centre, symmetry axis 'pole' (3,)."""
    r2 = np.sum(d * d, axis=-1)
    r = np.sqrt(r2)
    u = d @ pole
    zr2 = u * u / r2
    k = -1.5 * j2 * gm * radius * radius / (r2 * r2 * r)
    return k[..., None] * (d * (1.0 - 5.0 * zr2)[..., None] + 2.0 * u[..., None] * pole)


def tidal(r, Rk, gm):
    d = Rk - r
    return gm * (d / np.sum(d * d, axis=-1)[..., None] ** 1.5 - Rk / np.dot(Rk, Rk) ** 1.5)


@dataclass
class Options:
    earth: bool = True
    j2_earth: bool = True
    sun: bool = True
    srp: bool = True
    planets: bool = False
    moon_L: int = 50            # direct GRAIL degree (ignored if shell given)
    libration: str = "pa"       # 'pa' (DE440 PA) | 'locked' (PA pole, +x_PA forced toward Earth) | 'frozen' (PA at epoch)
    em_model: str = "de440"     # 'de440' | 'circular'


class DE440Dynamics:
    """Vectorised Moon-centred ICRF dynamics. lunar: BodyFixedShell or None (direct GRAIL)."""

    def __init__(self, lunar=None, opt: Options | None = None, et0=0.0, eph: Ephemeris | None = None,
                 circular=None, frozen_R=None):
        self.lunar = lunar
        self.opt = opt or Options()
        self.et0 = et0
        self.eph = eph or EPH
        self.direct = None if lunar is not None else LunarSH(self.opt.moon_L, 2)
        self.circular = circular            # dict(u, w, n, radius) for circular Earth-Moon model
        self.frozen_R = frozen_R
        self.count_rhs = 0

    # -------------------------------------------------- epoch-dependent quantities (once per RHS call)
    def env(self, t):
        et = self.et0 + t
        RE, RS, R, pole = self.eph.get(et)
        if self.opt.em_model == "circular":
            c = self.circular
            a = c["n"] * t
            RE = c["radius"] * (math.cos(a) * c["u"] + math.sin(a) * c["w"])
        if self.opt.libration == "frozen":
            R = self.frozen_R
        elif self.opt.libration == "locked":
            pole_m = R[2]                                   # real lunar pole (PA z) in ICRF
            x = RE - pole_m * np.dot(pole_m, RE)
            x /= np.linalg.norm(x)
            y = np.cross(pole_m, x)
            R = np.stack([x, y, pole_m])
        return RE, RS, R, pole, et

    def lunar_residual(self, r, R):
        rp = r @ R.T
        if self.lunar is None:
            ap = self.direct.accel_pa(rp[:, 0], rp[:, 1], rp[:, 2])
        else:
            ap = self.lunar.residual_pa(rp[:, 0], rp[:, 1], rp[:, 2])
        ap = np.stack(ap, axis=1)
        return ap @ R

    def accel(self, r, t):
        """r: (M, 3) Moon-relative ICRF km; returns (M, 3) km/s^2."""
        r = np.atleast_2d(r)
        RE, RS, R, pole, et = self.env(t)
        r2 = np.sum(r * r, axis=1)
        a = -GM_MOON * r / (r2 * np.sqrt(r2))[:, None]
        a = a + self.lunar_residual(r, R)
        o = self.opt
        if o.earth:
            a = a + tidal(r, RE, GM_EARTH)
        if o.j2_earth:
            a = a + j2_accel(r - RE, pole) - j2_accel(-RE[None, :], pole)
        if o.sun:
            a = a + tidal(r, RS, GM_SUN)
        if o.srp:
            d = r - RS
            dn = np.sqrt(np.sum(d * d, axis=1))
            k = P0_SRP * CR_A_M * 1e-3 * AU_KM ** 2 / dn ** 3       # N/m^2 * m^2/kg = m/s^2 -> km/s^2
            a = a + k[:, None] * d
        if o.planets:
            a = a + tidal(r, self.eph.extra(et, "VENUS"), GM_VENUS)
            a = a + tidal(r, self.eph.extra(et, "JUPITER BARYCENTER"), GM_JUPITER)
        self.count_rhs += 1
        return a

    # -------------------------------------------------- integrators
    def rhs_flat(self, t, s):
        M = s.size // 6
        S = s.reshape(6, M)
        a = self.accel(S[:3].T, t)
        return np.concatenate([S[3:], a.T]).ravel()


def rk4_step(dyn, S, t, h):
    """S: (6, M)."""
    def f(S, t):
        a = dyn.accel(S[:3].T, t)
        return np.vstack([S[3:], a.T])
    k1 = f(S, t)
    k2 = f(S + 0.5 * h * k1, t + 0.5 * h)
    k3 = f(S + 0.5 * h * k2, t + 0.5 * h)
    k4 = f(S + h * k3, t + h)
    return S + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_propagate(dyn, S0, T, nsteps, nsamp):
    stride = nsteps // (nsamp - 1)
    assert stride * (nsamp - 1) == nsteps
    S = np.array(S0, float).reshape(6, -1)
    h = T / nsteps
    out = np.empty((nsamp, 6, S.shape[1]))
    out[0] = S
    j = 1
    for i in range(nsteps):
        S = rk4_step(dyn, S, i * h, h)
        if (i + 1) % stride == 0:
            out[j] = S
            j += 1
    return out


def dop853(dyn, s0, T, ts, rtol=1e-12, atol=1e-9):
    from scipy.integrate import solve_ivp
    sol = solve_ivp(dyn.rhs_flat, (0.0, T), np.asarray(s0, float).ravel(), t_eval=ts, method="DOP853",
                    rtol=rtol, atol=atol)
    assert sol.success, sol.message
    return sol.y.T, sol.nfev


# ====================================================================== frame helpers
def geo_frame(et, eph=EPH):
    """Instantaneous geometric Earth-Moon rotating frame: x from Earth to Moon, z along orbital angular
    momentum. Returns G (rows = axes in ICRF) and distance."""
    rm, vm = eph.moon_state_wrt_earth(et)
    x = rm / np.linalg.norm(rm)
    h = np.cross(rm, vm)
    z = h / np.linalg.norm(h)
    y = np.cross(z, x)
    return np.stack([x, y, z]), float(np.linalg.norm(rm))


def pa_to_icrf_state(et, r_pa, v_pa):
    X = np.array(sp.sxform("MOON_PA", "J2000", et))
    s = X @ np.concatenate([r_pa, v_pa])
    return s[:3], s[3:]


def sub_earth_lonlat(et, eph=EPH):
    RE = eph.get(et)[0]
    R = eph.get(et)[2]
    p = R @ RE
    lon = math.degrees(math.atan2(p[1], p[0]))
    lat = math.degrees(math.asin(p[2] / np.linalg.norm(p)))
    return lon, lat
