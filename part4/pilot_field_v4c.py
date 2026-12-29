"""pilot_field_v4c.py - ctypes wrapper around the compiled Part 4c C engine (pilot_field_v4c.c).

Loads libpilot_field_v4c.so (single-thread) or libpilot_field_v4c_omp.so (OpenMP).  Provides:
  SH          - direct GRAIL GRGM1200A spherical harmonics in the Moon PA frame (km, km/s^2)
  Nested      - stretched spherical lunar sub-grid + degree-8 handoff (PA frame)
  Dynamics    - Part 4b Moon-centred ICRF DE440 dynamics, RK4 entirely in C on a pre-sampled table
  sample_env  - pre-sample DE440 Earth/Sun positions, MOON_PA rotation and Earth pole at RK4 stages
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "v4c_build")
GRAIL_FULL = os.path.join(HERE, "data", "gggrx_1200a_sha.tab")

_libs = {}


def lib(omp: bool = False):
    key = bool(omp)
    if key not in _libs:
        name = "libpilot_field_v4c_omp.so" if omp else "libpilot_field_v4c.so"
        L = ctypes.CDLL(os.path.join(BUILD, name))
        P = ctypes.c_void_p
        D = ctypes.POINTER(ctypes.c_double)
        L.pf_sh_create.restype = P
        L.pf_sh_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.pf_sh_accel.argtypes = [P, ctypes.c_int, ctypes.c_long, D, D]
        L.pf_nested_create.restype = P
        L.pf_nested_create.argtypes = [ctypes.c_int] * 5 + [P, ctypes.c_int]
        L.pf_nested_set_table.argtypes = [P, D]
        L.pf_nested_build.restype = ctypes.c_double
        L.pf_nested_build.argtypes = [P, P, ctypes.c_int]
        L.pf_nested_eval.argtypes = [P, ctypes.c_long, D, D, D]
        L.pf_shell_only_eval.argtypes = [P, ctypes.c_long, D, D]
        L.pf_nested_memory_bytes.restype = ctypes.c_double
        L.pf_nested_memory_bytes.argtypes = [P]
        L.pf_dyn_create.restype = P
        L.pf_dyn_create.argtypes = [ctypes.c_int, ctypes.c_int, P, P]
        L.pf_dyn_flags.argtypes = [P] + [ctypes.c_int] * 5
        L.pf_dyn_accel.argtypes = [P, D, ctypes.c_long, D, D, D]
        L.pf_rk4.argtypes = [P, D, ctypes.c_long, D, ctypes.c_double, ctypes.c_int, D, D, ctypes.c_int]
        L.pf_lunar_eval_icrf.argtypes = [P, D, ctypes.c_long, D, D, D]
        L.pf_omp_max_threads.restype = ctypes.c_int
        L.pf_omp_set_threads.argtypes = [ctypes.c_int]
        _libs[key] = L
    return _libs[key]


def _d(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class SH:
    def __init__(self, L=50, path=GRAIL_FULL, omp=False):
        self.lib = lib(omp)
        st = ctypes.c_int(0)
        self.h = self.lib.pf_sh_create(path.encode(), L, ctypes.byref(st))
        if st.value != 0:
            raise RuntimeError("GRAIL load failed: status %d" % st.value)
        self.L = L

    def accel_pa(self, xyz, L=None):
        xyz = _d(np.atleast_2d(xyz))
        out = np.empty_like(xyz)
        self.lib.pf_sh_accel(self.h, self.L if L is None else L, len(xyz), _p(xyz), _p(out))
        return out


class Nested:
    def __init__(self, dims=(32, 91, 180), order=3, f32=True, outer: SH | None = None, L_outer=8, omp=False):
        self.lib = lib(omp)
        self.outer = outer or SH(max(L_outer, 8), omp=omp)
        self.h = self.lib.pf_nested_create(*dims, order, int(f32), self.outer.h, L_outer)
        self.dims, self.order, self.f32 = tuple(dims), order, f32

    def set_table(self, P):
        P = _d(P)
        return self.lib.pf_nested_set_table(self.h, _p(P))

    def load_table(self, path):
        P = np.fromfile(path, dtype=np.float64)
        return self.set_table(P)

    def build(self, grav: SH, threads=1):
        return self.lib.pf_nested_build(self.h, grav.h, threads)

    def eval(self, xyz, jacobian=False):
        xyz = _d(np.atleast_2d(xyz))
        out = np.empty_like(xyz)
        if jacobian:
            J = np.empty((len(xyz), 9))
            self.lib.pf_nested_eval(self.h, len(xyz), _p(xyz), _p(out), _p(J))
            return out, J.reshape(-1, 3, 3)
        self.lib.pf_nested_eval(self.h, len(xyz), _p(xyz), _p(out), None)
        return out

    def shell_only(self, xyz):
        xyz = _d(np.atleast_2d(xyz))
        out = np.empty_like(xyz)
        self.lib.pf_shell_only_eval(self.h, len(xyz), _p(xyz), _p(out))
        return out

    @property
    def memory_MB(self):
        return self.lib.pf_nested_memory_bytes(self.h) / 1e6


class Dynamics:
    """lunar: Nested -> shell; otherwise direct SH of degree L."""

    def __init__(self, lunar=None, L=50, grav: SH | None = None, omp=False, threads=1):
        self.lib = lib(omp)
        self.omp = omp
        if isinstance(lunar, Nested):
            self.h = self.lib.pf_dyn_create(1, L, None, lunar.h)
        else:
            self.grav = grav or SH(L, omp=omp)
            self.h = self.lib.pf_dyn_create(0, L, self.grav.h, None)
        self.threads = threads
        self.flags()

    def flags(self, earth=1, j2e=1, sun=1, srp=1, threads=None):
        if threads is not None:
            self.threads = threads
        self.lib.pf_dyn_flags(self.h, earth, j2e, sun, srp, self.threads)

    def set_threads(self, n):
        self.lib.pf_omp_set_threads(n)
        self.threads = n
        self.flags(threads=n)

    def accel(self, env_row, S, jacobian=False):
        S = _d(np.atleast_2d(S))
        env_row = _d(env_row).ravel()
        M = len(S)
        A = np.empty((M, 3))
        if jacobian:
            J = np.empty((M, 9))
            self.lib.pf_dyn_accel(self.h, _p(env_row), M, _p(S), _p(A), _p(J))
            return A, J.reshape(M, 3, 3)
        self.lib.pf_dyn_accel(self.h, _p(env_row), M, _p(S), _p(A), None)
        return A

    def lunar_icrf(self, env_row, xyz, jacobian=False):
        xyz = _d(np.atleast_2d(xyz))
        env_row = _d(env_row).ravel()
        M = len(xyz)
        A = np.empty((M, 3))
        if jacobian:
            J = np.empty((M, 9))
            self.lib.pf_lunar_eval_icrf(self.h, _p(env_row), M, _p(xyz), _p(A), _p(J))
            return A, J.reshape(M, 3, 3)
        self.lib.pf_lunar_eval_icrf(self.h, _p(env_row), M, _p(xyz), _p(A), None)
        return A

    def rk4(self, env_table, S0, h, nsteps, stride=0):
        S0 = _d(np.atleast_2d(S0))
        env_table = _d(env_table)
        M = len(S0)
        out = np.empty_like(S0)
        samples = None
        if stride:
            nsamp = nsteps // stride + 1
            samples = np.empty((nsamp, M, 6))
        self.lib.pf_rk4(self.h, _p(env_table), M, _p(S0), h, nsteps, _p(out),
                        _p(samples) if samples is not None else None, stride)
        return (out, samples) if stride else out


def sample_env(et0, h, nsteps, eph=None):
    """Pre-sample DE440 at the RK4 stage epochs t = j*h/2, j = 0..2*nsteps.  Returns (2*nsteps+1, 18)."""
    import pilot_field_v4b as b
    eph = eph or b.EPH
    n = 2 * nsteps + 1
    tab = np.empty((n, 18))
    for j in range(n):
        RE, RS, R, pole = eph.get(et0 + j * h / 2.0)
        tab[j, 0:3] = RE
        tab[j, 3:6] = RS
        tab[j, 6:15] = np.asarray(R).ravel()
        tab[j, 15:18] = pole
    return tab


def omp_max_threads(omp=True):
    return lib(omp).pf_omp_max_threads()
