/* pilot_field_v4c.c - Part 4c: compiled C engine for the Centauri cislunar pilot-field series.
 *
 * Ports of
 *   - direct NASA GRAIL GRGM1200A spherical harmonics (nonsingular derived-Legendre / Pines-type
 *     Cartesian formulation, identical recursion to pilot_field_v4a.SHEvaluator), arbitrary L_max;
 *   - the Part 4a/4b stretched spherical body-fixed lunar sub-grid (xi = R_ref/r, PA lat, PA lon),
 *     trilinear and tricubic (Catmull-Rom) interpolation, float32 / float64 storage, smoothstep
 *     handoff over 9,000-10,000 km to analytical GRAIL degree 8;
 *   - the Part 4b Moon-centred ICRF DE440 dynamics with a pre-sampled ephemeris / MOON_PA table,
 *     fixed-step RK4 swarm propagation entirely in C;
 *   - analytical gravity gradient (3x3 Jacobian d a / d r) of the tricubic shell.
 *
 * Units: km, s, km/s^2 (Part 4b convention).  Shell node values are stored exactly as in Part 4a
 * (selenographic = PA Cartesian components of the GRAIL n>=2 residual, nondimensional LU/TU^2) and
 * converted with the Part 4b factor ACC_ND_TO_KMS2 * GM_MOON / GM_GRAIL.
 *
 * Build (see pilot_field_v4c.py):
 *   gcc -O3 -march=native -ffp-contract=off -fPIC -shared -o libpilot_field_v4c.so pilot_field_v4c.c -lm
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared -o libpilot_field_v4c_omp.so pilot_field_v4c.c -lm
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define LMAX_CAP 120
#define PI_ 3.14159265358979323846

static const double LU_KM = 384400.0;
static const double TU_S = 375190.2619188345;       /* recomputed below from GM for exactness */
static const double MU_CR3BP = 0.0121505856;
static const double R_REF_KM = 1738.0;
static const double GM_GRAIL = 4902.8001224453;
static const double GM_MOON = 4902.80011845755;
static const double GM_EARTH = 398600.43550702266;
static const double GM_SUN = 132712440041.27942;
static const double J2_E = 1.08262668e-3;
static const double R_E_KM = 6378.137;
static const double P0_SRP = 4.56e-6;
static const double CR_A_M = 0.02;
static const double AU_KM = 149597870.7;
static const double R_MAX_KM = 10000.0;
static const double BLEND_IN_KM = 9000.0;

static double g_acc_scale = 0.0;   /* nondim LU/TU^2 (Part 4a) -> km/s^2 (Part 4b PA) */

static void init_scale(void) {
    if (g_acc_scale == 0.0) {
        double tu = sqrt(LU_KM * LU_KM * LU_KM / (398600.435507 + 4902.800066));
        /* TU_S of v3 is sqrt(LU^3/(GM_E+GM_M)) with v3 constants; use the exact v3 value */
        (void)tu;
        double acc = LU_KM / (TU_S * TU_S);
        g_acc_scale = acc * (GM_MOON / GM_GRAIL);
    }
}

/* ================================================================ GRAIL coefficients + recursion */
typedef struct {
    int L;
    double *C, *S;       /* (L+1)^2, fully normalised */
    double *a, *b;       /* (L+2)^2 recursion coefficients */
    double *sectoral;    /* L+1 */
    double k_nd;         /* MU / R_ref_LU^2 : grad(U) [1/Rref^2] -> nondim accel magnitude */
} SHModel;

static inline int IX(int n, int m, int L1) { return n * L1 + m; }

int sh_load(SHModel *M, const char *path, int L) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    if (L > LMAX_CAP) L = LMAX_CAP;
    M->L = L;
    int L1 = L + 1, L2 = L + 2;
    M->C = calloc((size_t)L1 * L1, sizeof(double));
    M->S = calloc((size_t)L1 * L1, sizeof(double));
    M->a = calloc((size_t)L2 * L2, sizeof(double));
    M->b = calloc((size_t)L2 * L2, sizeof(double));
    M->sectoral = calloc((size_t)L1 + 1, sizeof(double));
    char line[1024];
    if (!fgets(line, sizeof line, f)) { fclose(f); return -2; }
    M->C[0] = 1.0;
    long seen = 0;
    while (fgets(line, sizeof line, f)) {
        int n, m; double c, s;
        if (sscanf(line, " %d , %d , %lf , %lf", &n, &m, &c, &s) != 4) continue;
        if (n > L) continue;
        if (m > n) continue;
        M->C[IX(n, m, L1)] = c;
        M->S[IX(n, m, L1)] = s;
        seen++;
    }
    fclose(f);
    long need = (long)(L + 1) * (L + 2) / 2 - 1;
    for (int m = 0; m < L2; m++)
        for (int n = m + 1; n < L2; n++) {
            M->a[IX(n, m, L2)] = sqrt((2.0 * n - 1) * (2.0 * n + 1) / ((double)(n - m) * (n + m)));
            if (n >= m + 2)
                M->b[IX(n, m, L2)] = sqrt((2.0 * n + 1) * (n - m - 1) * (n + m - 1)
                                          / ((2.0 * n - 3) * (n - m) * (n + m)));
        }
    for (int m = 1; m < L2; m++)
        M->sectoral[m - 1] = sqrt((2.0 * m + 1) / (2.0 * m) * (m == 1 ? 2.0 : 1.0));
    double R = R_REF_KM / LU_KM;
    M->k_nd = MU_CR3BP / (R * R);
    init_scale();
    return seen == need ? 0 : -3;
}

void sh_free(SHModel *M) { free(M->C); free(M->S); free(M->a); free(M->b); free(M->sectoral); }

/* Evaluate the n >= 2 residual acceleration in the PA frame, km/s^2.  Input PA km. */
static void sh_accel_pa(const SHModel *M, int L, double x, double y, double z, double out[3]) {
    const int L1 = M->L + 1, L2 = M->L + 2;
    if (L > M->L) L = M->L;
    double R = R_REF_KM / LU_KM;
    double xs = x / R_REF_KM, ys = y / R_REF_KM, zs = z / R_REF_KM;
    double r2 = xs * xs + ys * ys + zs * zs;
    double r = sqrt(r2);
    if (r < 1.0) { double f = 1.0 / r; xs *= f; ys *= f; zs *= f; r = 1.0; }
    double s = xs / r, t = ys / r, u = zs / r;
    double X[LMAX_CAP + 2], Y[LMAX_CAP + 2];
    X[0] = 1.0; Y[0] = 0.0;
    for (int m = 1; m <= L; m++) {
        X[m] = s * X[m - 1] - t * Y[m - 1];
        Y[m] = s * Y[m - 1] + t * X[m - 1];
    }
    /* D, E indexed [m][n] (order-major) so that each order's recursion is contiguous */
    double D[(LMAX_CAP + 2) * (LMAX_CAP + 2)], E[(LMAX_CAP + 2) * (LMAX_CAP + 2)];
    #define DD(m, n) D[(m) * L2 + (n)]
    #define EE(m, n) E[(m) * L2 + (n)]
    DD(0, 0) = 1.0;
    for (int m = 0; m <= L; m++) EE(m, m) = 0.0;   /* sectorals are independent of u */
    for (int m = 1; m <= L; m++) DD(m, m) = M->sectoral[m - 1] * DD(m - 1, m - 1);
    for (int m = 0; m <= L; m++) {
        if (m + 1 <= L) {
            DD(m, m + 1) = sqrt(2.0 * m + 3) * u * DD(m, m);
            EE(m, m + 1) = sqrt(2.0 * m + 3) * DD(m, m);
        }
        for (int n = m + 2; n <= L; n++) {
            double a = M->a[IX(n, m, L2)], b = M->b[IX(n, m, L2)];
            DD(m, n) = a * u * DD(m, n - 1) - b * DD(m, n - 2);
            EE(m, n) = a * (DD(m, n - 1) + u * EE(m, n - 1)) - b * EE(m, n - 2);
        }
    }
    double one_mu2 = 1.0 - u * u;
    double gx = 0, gy = 0, gz = 0;
    double rinv = 1.0 / r;
    double rn = rinv * rinv;          /* 1 / r^(n+2) for n = 0 -> updated below */
    /* start rn at 1/r^(n_min+2) with n_min = 2: 1/r^4 */
    rn = rinv * rinv * rinv * rinv;
    for (int n = 2; n <= L; n++) {
        double sx = 0, sy = 0, sz = 0;
        for (int m = 0; m <= n; m++) {
            double Dn = DD(m, n), En = EE(m, n);
            double Cn = M->C[IX(n, m, L1)], Sn = M->S[IX(n, m, L1)];
            double F = Cn * X[m] + Sn * Y[m];
            double k = (double)(n + 1 + m);
            double rad = -(k * Dn + u * En) * F;
            double dFx = 0, dFy = 0;
            if (m >= 1) {
                dFx = m * (Cn * X[m - 1] + Sn * Y[m - 1]);
                dFy = m * (Sn * X[m - 1] - Cn * Y[m - 1]);
            }
            sx += rad * s + Dn * dFx;
            sy += rad * t + Dn * dFy;
            sz += (-k * u * Dn + one_mu2 * En) * F;
        }
        gx += sx * rn;
        gy += sy * rn;
        gz += sz * rn;
        rn *= rinv;
    }
    #undef DD
    #undef EE
    (void)R; (void)L1;
    /* grad U -> nondim accel: a_nd = k_nd * grad ; PA km/s^2 = a_nd * acc_scale */
    double f = M->k_nd * g_acc_scale;
    out[0] = f * gx;
    out[1] = f * gy;
    out[2] = f * gz;
}

/* ================================================================ spherical shell */
typedef struct {
    int n_xi, n_lat, n_lon, order, f32;
    double *P;        /* float64 storage (also used when built as f64) */
    float *Pf;        /* float32 storage */
    double xi0, dxi, lat0, dlat, lon0, dlon;
    double R_lu;
} Shell;

static inline double node(const Shell *S, long idx, int c) {
    return S->f32 ? (double)S->Pf[3 * idx + c] : S->P[3 * idx + c];
}

static void cr_w(double t, double w[4]) {
    double t2 = t * t, t3 = t2 * t;
    w[0] = 0.5 * (-t + 2 * t2 - t3);
    w[1] = 0.5 * (2 - 5 * t2 + 3 * t3);
    w[2] = 0.5 * (t + 4 * t2 - 3 * t3);
    w[3] = 0.5 * (-t2 + t3);
}
static void cr_dw(double t, double w[4]) {
    double t2 = t * t;
    w[0] = 0.5 * (-1 + 4 * t - 3 * t2);
    w[1] = 0.5 * (-10 * t + 9 * t2);
    w[2] = 0.5 * (1 + 8 * t - 9 * t2);
    w[3] = 0.5 * (-2 * t + 3 * t2);
}

/* axis stencil: fills indices and weights (and derivative weights if dw != NULL) */
static int axis_stencil(const Shell *S, int k, double q, int order, int *idx, double *w, double *dw) {
    int n = k == 0 ? S->n_xi : (k == 1 ? S->n_lat : S->n_lon);
    int periodic = (k == 2);
    double f, t;
    long i;
    if (periodic) {
        f = fmod(q, (double)n);
        if (f < 0) f += n;
        i = (long)floor(f);
        t = f - floor(f);
        i %= n;
    } else {
        f = q < 0.0 ? 0.0 : (q > n - 1.0 ? n - 1.0 : q);
        i = (long)floor(f);
        if (i > n - 2) i = n - 2;
        t = f - i;
    }
    int cnt;
    if (order == 1) {
        idx[0] = (int)i; idx[1] = (int)i + 1;
        w[0] = 1.0 - t; w[1] = t;
        if (dw) { dw[0] = -1.0; dw[1] = 1.0; }
        cnt = 2;
    } else {
        double ww[4], dd[4];
        cr_w(t, ww);
        if (dw) cr_dw(t, dd);
        for (int j = 0; j < 4; j++) { idx[j] = (int)i - 1 + j; w[j] = ww[j]; if (dw) dw[j] = dd[j]; }
        cnt = 4;
    }
    for (int j = 0; j < cnt; j++) {
        if (periodic) { int jj = idx[j] % n; if (jj < 0) jj += n; idx[j] = jj; }
        else idx[j] = idx[j] < 0 ? 0 : (idx[j] > n - 1 ? n - 1 : idx[j]);
    }
    return cnt;
}

/* Interpolate shell at PA position (km).  out = PA residual, nondimensional (Part 4a units).
 * If deriv: J[c*3+k] = d out_c / d q_k (nondim), q = (xi, lat, lon). */
static void shell_interp(const Shell *S, double x, double y, double z, double out[3], double *dq) {
    double r = sqrt(x * x + y * y + z * z);
    double rho = sqrt(x * x + y * y);
    double xi = S->R_lu * LU_KM / r;      /* R_ref / r */
    double lat = asin(z / r > 1.0 ? 1.0 : (z / r < -1.0 ? -1.0 : z / r));
    double lon = atan2(y, x);
    double c0 = (xi - S->xi0) / S->dxi;
    double c1 = (lat - S->lat0) / S->dlat;
    double c2 = (lon - S->lon0) / S->dlon;
    int i0[4], i1[4], i2[4];
    double w0[4], w1[4], w2[4], d0[4], d1[4], d2[4];
    int o = S->order;
    int n0 = axis_stencil(S, 0, c0, o, i0, w0, dq ? d0 : NULL);
    int n1 = axis_stencil(S, 1, c1, o, i1, w1, dq ? d1 : NULL);
    int n2 = axis_stencil(S, 2, c2, o, i2, w2, dq ? d2 : NULL);
    double v[3] = {0, 0, 0}, g0[3] = {0, 0, 0}, g1[3] = {0, 0, 0}, g2[3] = {0, 0, 0};
    for (int a = 0; a < n0; a++) {
        long ba = (long)i0[a] * S->n_lat;
        for (int b = 0; b < n1; b++) {
            long bb = (ba + i1[b]) * S->n_lon;
            double wab = w0[a] * w1[b];
            for (int c = 0; c < n2; c++) {
                long id = bb + i2[c];
                double p0, p1, p2;
                if (S->f32) { const float *p = S->Pf + 3 * id; p0 = p[0]; p1 = p[1]; p2 = p[2]; }
                else { const double *p = S->P + 3 * id; p0 = p[0]; p1 = p[1]; p2 = p[2]; }
                double w = wab * w2[c];
                v[0] += p0 * w; v[1] += p1 * w; v[2] += p2 * w;
                if (dq) {
                    double wa = d0[a] * w1[b] * w2[c];
                    double wb = w0[a] * d1[b] * w2[c];
                    double wc = wab * d2[c];
                    g0[0] += p0 * wa; g0[1] += p1 * wa; g0[2] += p2 * wa;
                    g1[0] += p0 * wb; g1[1] += p1 * wb; g1[2] += p2 * wb;
                    g2[0] += p0 * wc; g2[1] += p1 * wc; g2[2] += p2 * wc;
                }
            }
        }
    }
    out[0] = v[0]; out[1] = v[1]; out[2] = v[2];
    if (dq) {
        /* chain rule: d/dx = sum_k d/dc_k * dc_k/dq_coord * dq_coord/dx */
        double r2 = r * r, r3 = r2 * r;
        double dxi[3] = { -S->R_lu * LU_KM * x / r3, -S->R_lu * LU_KM * y / r3, -S->R_lu * LU_KM * z / r3 };
        double dlat[3], dlon[3];
        if (rho > 0.0) {
            dlat[0] = -z * x / (r2 * rho); dlat[1] = -z * y / (r2 * rho); dlat[2] = rho / r2;
            double rho2 = rho * rho;
            dlon[0] = -y / rho2; dlon[1] = x / rho2; dlon[2] = 0.0;
        } else {
            /* exactly on the polar axis: lon undefined; use lon = 0 convention */
            dlat[0] = 0; dlat[1] = 0; dlat[2] = 0;
            dlon[0] = 0; dlon[1] = 0; dlon[2] = 0;
        }
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < 3; k++)
                dq[c * 3 + k] = g0[c] / S->dxi * dxi[k] + g1[c] / S->dlat * dlat[k] + g2[c] / S->dlon * dlon[k];
    }
}

static double smoothstep(double t) {
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
}
static double dsmoothstep(double t) {
    if (t <= 0 || t >= 1) return 0.0;
    return 30.0 * t * t * (1.0 - 2.0 * t + t * t);
}

typedef struct {
    Shell sh;
    SHModel *outer;   /* degree-8 model (must hold L>=8) */
    int L_outer;
    int use_outer;
} Nested;

/* lunar n>=2 residual in PA, km/s^2, nested shell with handoff */
static void nested_residual_pa(const Nested *N, double x, double y, double z, double out[3], double *J) {
    double r = sqrt(x * x + y * y + z * z);
    double sc = g_acc_scale;
    if (r >= R_MAX_KM) {
        sh_accel_pa(N->outer, N->L_outer, x, y, z, out);
        if (J) { /* finite-difference outer Jacobian (only used outside the shell) */
            double h = 1e-3;
            for (int k = 0; k < 3; k++) {
                double pp[3], pm[3], xp[3] = {x, y, z}, xm[3] = {x, y, z};
                xp[k] += h; xm[k] -= h;
                sh_accel_pa(N->outer, N->L_outer, xp[0], xp[1], xp[2], pp);
                sh_accel_pa(N->outer, N->L_outer, xm[0], xm[1], xm[2], pm);
                for (int c = 0; c < 3; c++) J[c * 3 + k] = (pp[c] - pm[c]) / (2 * h);
            }
        }
        return;
    }
    double v[3], dq[9];
    shell_interp(&N->sh, x, y, z, v, J ? dq : NULL);
    if (r <= BLEND_IN_KM) {
        for (int c = 0; c < 3; c++) out[c] = v[c] * sc;
        if (J) for (int c = 0; c < 9; c++) J[c] = dq[c] * sc;
        return;
    }
    double tt = (r - BLEND_IN_KM) / (R_MAX_KM - BLEND_IN_KM);
    double w = 1.0 - smoothstep(tt);
    double ov[3];
    sh_accel_pa(N->outer, N->L_outer, x, y, z, ov);
    for (int c = 0; c < 3; c++) out[c] = w * v[c] * sc + (1.0 - w) * ov[c];
    if (J) {
        double Jo[9];
        double h = 1e-3;
        for (int k = 0; k < 3; k++) {
            double pp[3], pm[3], xp[3] = {x, y, z}, xm[3] = {x, y, z};
            xp[k] += h; xm[k] -= h;
            sh_accel_pa(N->outer, N->L_outer, xp[0], xp[1], xp[2], pp);
            sh_accel_pa(N->outer, N->L_outer, xm[0], xm[1], xm[2], pm);
            for (int c = 0; c < 3; c++) Jo[c * 3 + k] = (pp[c] - pm[c]) / (2 * h);
        }
        double dwdr = -dsmoothstep(tt) / (R_MAX_KM - BLEND_IN_KM);
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < 3; k++) {
                double qk = (k == 0 ? x : (k == 1 ? y : z)) / r;
                J[c * 3 + k] = w * dq[c * 3 + k] * sc + (1.0 - w) * Jo[c * 3 + k]
                               + dwdr * qk * (v[c] * sc - ov[c]);
            }
    }
}

/* ================================================================ exported helpers */
SHModel *pf_sh_create(const char *path, int L, int *status) {
    SHModel *M = calloc(1, sizeof(SHModel));
    int st = sh_load(M, path, L);
    if (status) *status = st;
    return M;
}

void pf_sh_accel(SHModel *M, int L, long n, const double *xyz, double *out) {
    for (long i = 0; i < n; i++) sh_accel_pa(M, L, xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], out + 3 * i);
}

/* gradient of the potential in reference units (GM=1), for comparison with SHEvaluator.accel */
void pf_sh_grad_ref(SHModel *M, int L, int n_min, long n, const double *xyz_km, double *out) {
    double f = M->k_nd * g_acc_scale;
    for (long i = 0; i < n; i++) {
        double o[3];
        sh_accel_pa(M, L, xyz_km[3 * i], xyz_km[3 * i + 1], xyz_km[3 * i + 2], o);
        for (int c = 0; c < 3; c++) out[3 * i + c] = o[c] / f;
    }
    (void)n_min;
}

static void shell_setup(Shell *S, int n_xi, int n_lat, int n_lon, int order, int f32) {
    S->n_xi = n_xi; S->n_lat = n_lat; S->n_lon = n_lon; S->order = order; S->f32 = f32;
    S->R_lu = R_REF_KM / LU_KM;
    double xi_min = R_REF_KM / R_MAX_KM;
    S->xi0 = 1.0;
    S->dxi = (xi_min - 1.0) / (n_xi - 1);
    S->lat0 = -0.5 * PI_;
    S->dlat = PI_ / (n_lat - 1);
    S->lon0 = -PI_;
    S->dlon = 2 * PI_ / n_lon;
    S->P = NULL; S->Pf = NULL;
}

Nested *pf_nested_create(int n_xi, int n_lat, int n_lon, int order, int f32, SHModel *outer, int L_outer) {
    Nested *N = calloc(1, sizeof(Nested));
    shell_setup(&N->sh, n_xi, n_lat, n_lon, order, f32);
    N->outer = outer; N->L_outer = L_outer; N->use_outer = 1;
    return N;
}

/* load node table given as float64 (N,3) in Part 4a stored units; cast to float32 if f32 */
int pf_nested_set_table(Nested *N, const double *P) {
    Shell *S = &N->sh;
    size_t n = (size_t)S->n_xi * S->n_lat * S->n_lon;
    if (S->f32) {
        free(S->Pf);
        S->Pf = malloc(n * 3 * sizeof(float));
        if (!S->Pf) return -1;
        for (size_t i = 0; i < 3 * n; i++) S->Pf[i] = (float)P[i];
    } else {
        free(S->P);
        S->P = malloc(n * 3 * sizeof(double));
        if (!S->P) return -1;
        memcpy(S->P, P, n * 3 * sizeof(double));
    }
    return 0;
}

/* Build the shell node table in C from GRAIL (degree = model L). Returns seconds. */
double pf_nested_build(Nested *N, SHModel *G, int threads) {
    Shell *S = &N->sh;
    size_t n = (size_t)S->n_xi * S->n_lat * S->n_lon;
    double *P = malloc(n * 3 * sizeof(double));
    double t0;
#ifdef _OPENMP
    t0 = omp_get_wtime();
#else
    t0 = 0;
#endif
    (void)threads;
    long total = (long)S->n_xi * S->n_lat;
    #pragma omp parallel for schedule(static) if(threads > 1)
    for (long ab = 0; ab < total; ab++) {
        int a = (int)(ab / S->n_lat), b = (int)(ab % S->n_lat);
        double xi = S->xi0 + S->dxi * a;
        double lat = S->lat0 + S->dlat * b;
        double rr = R_REF_KM / xi;
        double cl = cos(lat), sl = sin(lat);
        for (int c = 0; c < S->n_lon; c++) {
            double lon = S->lon0 + S->dlon * c;
            double x = rr * cl * cos(lon), y = rr * cl * sin(lon), z = rr * sl;
            double o[3];
            sh_accel_pa(G, G->L, x, y, z, o);
            long id = ((long)a * S->n_lat + b) * S->n_lon + c;
            for (int k = 0; k < 3; k++) P[3 * id + k] = o[k] / g_acc_scale;
        }
    }
    pf_nested_set_table(N, P);
    free(P);
#ifdef _OPENMP
    return omp_get_wtime() - t0;
#else
    return -1.0;
#endif
}

void pf_nested_eval(Nested *N, long n, const double *xyz, double *out, double *J) {
    for (long i = 0; i < n; i++)
        nested_residual_pa(N, xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], out + 3 * i, J ? J + 9 * i : NULL);
}

void pf_shell_only_eval(Nested *N, long n, const double *xyz, double *out) {
    for (long i = 0; i < n; i++) {
        double v[3];
        shell_interp(&N->sh, xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], v, NULL);
        for (int c = 0; c < 3; c++) out[3 * i + c] = v[c] * g_acc_scale;
    }
}

double pf_nested_memory_bytes(Nested *N) {
    double n = (double)N->sh.n_xi * N->sh.n_lat * N->sh.n_lon * 3;
    return n * (N->sh.f32 ? 4 : 8);
}

/* ================================================================ DE440 dynamics + RK4 */
typedef struct {
    int lunar_mode;     /* 0 direct SH, 1 nested shell */
    int L;
    SHModel *grav;
    Nested *nested;
    int earth, j2e, sun, srp;
    int threads;
} Dyn;

Dyn *pf_dyn_create(int lunar_mode, int L, SHModel *grav, Nested *nested) {
    Dyn *d = calloc(1, sizeof(Dyn));
    d->lunar_mode = lunar_mode; d->L = L; d->grav = grav; d->nested = nested;
    d->earth = d->j2e = d->sun = d->srp = 1;
    d->threads = 1;
    return d;
}
void pf_dyn_flags(Dyn *d, int earth, int j2e, int sun, int srp, int threads) {
    d->earth = earth; d->j2e = j2e; d->sun = sun; d->srp = srp; d->threads = threads;
}

static inline void j2_accel(const double d[3], const double pole[3], double out[3]) {
    double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    double r = sqrt(r2);
    double uu = d[0] * pole[0] + d[1] * pole[1] + d[2] * pole[2];
    double zr2 = uu * uu / r2;
    double k = -1.5 * J2_E * GM_EARTH * R_E_KM * R_E_KM / (r2 * r2 * r);
    for (int c = 0; c < 3; c++) out[c] = k * (d[c] * (1.0 - 5.0 * zr2) + 2.0 * uu * pole[c]);
}

/* env row: RE[3], RS[3], R[9] (row-major, r_PA = R r_ICRF), pole[3]  -> 18 doubles */
static void dyn_accel(const Dyn *D, const double *e, const double r[3], double a[3], double *J_icrf) {
    const double *RE = e, *RS = e + 3, *R = e + 6, *pole = e + 15;
    double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    double rr = sqrt(r2);
    double k = -GM_MOON / (r2 * rr);
    for (int c = 0; c < 3; c++) a[c] = k * r[c];
    double rp[3];
    for (int i = 0; i < 3; i++) rp[i] = R[3 * i] * r[0] + R[3 * i + 1] * r[1] + R[3 * i + 2] * r[2];
    double ap[3], Jp[9];
    if (D->lunar_mode == 0) {
        sh_accel_pa(D->grav, D->L, rp[0], rp[1], rp[2], ap);
        if (J_icrf) {
            double h = 1e-3;
            for (int kk = 0; kk < 3; kk++) {
                double pp[3], pm[3], xp[3] = {rp[0], rp[1], rp[2]}, xm[3] = {rp[0], rp[1], rp[2]};
                xp[kk] += h; xm[kk] -= h;
                sh_accel_pa(D->grav, D->L, xp[0], xp[1], xp[2], pp);
                sh_accel_pa(D->grav, D->L, xm[0], xm[1], xm[2], pm);
                for (int c = 0; c < 3; c++) Jp[c * 3 + kk] = (pp[c] - pm[c]) / (2 * h);
            }
        }
    } else {
        nested_residual_pa(D->nested, rp[0], rp[1], rp[2], ap, J_icrf ? Jp : NULL);
    }
    for (int i = 0; i < 3; i++) a[i] += R[i] * ap[0] + R[3 + i] * ap[1] + R[6 + i] * ap[2];
    if (J_icrf) {
        /* J_I = R^T J_P R */
        double T[9];
        for (int c = 0; c < 3; c++)
            for (int kk = 0; kk < 3; kk++) {
                double s = 0;
                for (int m = 0; m < 3; m++) s += Jp[c * 3 + m] * R[3 * m + kk];
                T[c * 3 + kk] = s;
            }
        for (int c = 0; c < 3; c++)
            for (int kk = 0; kk < 3; kk++) {
                double s = 0;
                for (int m = 0; m < 3; m++) s += R[3 * m + c] * T[m * 3 + kk];
                J_icrf[c * 3 + kk] = s;
            }
    }
    if (D->earth) {
        double d[3], dn2 = 0, Rn2 = 0;
        for (int c = 0; c < 3; c++) { d[c] = RE[c] - r[c]; dn2 += d[c] * d[c]; Rn2 += RE[c] * RE[c]; }
        double dn3 = dn2 * sqrt(dn2), Rn3 = Rn2 * sqrt(Rn2);
        for (int c = 0; c < 3; c++) a[c] += GM_EARTH * (d[c] / dn3 - RE[c] / Rn3);
    }
    if (D->j2e) {
        double d[3], mRE[3], j1[3], j0[3];
        for (int c = 0; c < 3; c++) { d[c] = r[c] - RE[c]; mRE[c] = -RE[c]; }
        j2_accel(d, pole, j1);
        j2_accel(mRE, pole, j0);
        for (int c = 0; c < 3; c++) a[c] += j1[c] - j0[c];
    }
    if (D->sun) {
        double d[3], dn2 = 0, Rn2 = 0;
        for (int c = 0; c < 3; c++) { d[c] = RS[c] - r[c]; dn2 += d[c] * d[c]; Rn2 += RS[c] * RS[c]; }
        double dn3 = dn2 * sqrt(dn2), Rn3 = Rn2 * sqrt(Rn2);
        for (int c = 0; c < 3; c++) a[c] += GM_SUN * (d[c] / dn3 - RS[c] / Rn3);
    }
    if (D->srp) {
        double d[3], dn2 = 0;
        for (int c = 0; c < 3; c++) { d[c] = r[c] - RS[c]; dn2 += d[c] * d[c]; }
        double dn = sqrt(dn2);
        double kk = P0_SRP * CR_A_M * 1e-3 * AU_KM * AU_KM / (dn2 * dn);
        for (int c = 0; c < 3; c++) a[c] += kk * d[c];
    }
}

void pf_dyn_accel(Dyn *D, const double *env, long M, const double *S, double *A, double *J) {
    #pragma omp parallel for schedule(static) if(D->threads > 1)
    for (long i = 0; i < M; i++)
        dyn_accel(D, env, S + 6 * i, A + 3 * i, J ? J + 9 * i : NULL);
}

/* Propagate M spacecraft (state layout (M,6)) for nsteps RK4 steps.
 * env_table: (2*nsteps+1, 18), row j corresponds to time j*h/2.
 * If out_samples != NULL and stride>0, store state every 'stride' steps (including step 0) into
 * out_samples[(nsteps/stride+1), M, 6]. */
void pf_rk4(Dyn *D, const double *env_table, long M, const double *S0, double h, int nsteps,
            double *Sout, double *samples, int stride) {
    double *S = malloc((size_t)M * 6 * sizeof(double));
    double *T = malloc((size_t)M * 6 * sizeof(double));
    double *K1 = malloc((size_t)M * 6 * sizeof(double));
    double *K2 = malloc((size_t)M * 6 * sizeof(double));
    double *K3 = malloc((size_t)M * 6 * sizeof(double));
    double *K4 = malloc((size_t)M * 6 * sizeof(double));
    memcpy(S, S0, (size_t)M * 6 * sizeof(double));
    int ns = 0;
    if (samples && stride > 0) { memcpy(samples, S, (size_t)M * 6 * sizeof(double)); ns = 1; }
    int nth = D->threads;
    for (int step = 0; step < nsteps; step++) {
        const double *e1 = env_table + 18 * (2 * step);
        const double *e2 = env_table + 18 * (2 * step + 1);
        const double *e4 = env_table + 18 * (2 * step + 2);
        #pragma omp parallel for schedule(static) if(nth > 1)
        for (long i = 0; i < M; i++) {
            const double *s = S + 6 * i;
            double *k1 = K1 + 6 * i, *k2 = K2 + 6 * i, *k3 = K3 + 6 * i, *k4 = K4 + 6 * i;
            double *t = T + 6 * i;
            double a[3], rr[3];
            dyn_accel(D, e1, s, a, NULL);
            for (int c = 0; c < 3; c++) { k1[c] = s[3 + c]; k1[3 + c] = a[c]; }
            for (int c = 0; c < 6; c++) t[c] = s[c] + 0.5 * h * k1[c];
            dyn_accel(D, e2, t, a, NULL);
            for (int c = 0; c < 3; c++) { k2[c] = t[3 + c]; k2[3 + c] = a[c]; }
            for (int c = 0; c < 6; c++) t[c] = s[c] + 0.5 * h * k2[c];
            dyn_accel(D, e2, t, a, NULL);
            for (int c = 0; c < 3; c++) { k3[c] = t[3 + c]; k3[3 + c] = a[c]; }
            for (int c = 0; c < 6; c++) t[c] = s[c] + h * k3[c];
            dyn_accel(D, e4, t, a, NULL);
            for (int c = 0; c < 3; c++) { k4[c] = t[3 + c]; k4[3 + c] = a[c]; }
        }
        #pragma omp parallel for schedule(static) if(nth > 1)
        for (long i = 0; i < M; i++)
            for (int c = 0; c < 6; c++)
                S[6 * i + c] += h / 6.0 * (K1[6 * i + c] + 2.0 * K2[6 * i + c] + 2.0 * K3[6 * i + c] + K4[6 * i + c]);
        if (samples && stride > 0 && (step + 1) % stride == 0) {
            memcpy(samples + (size_t)ns * M * 6, S, (size_t)M * 6 * sizeof(double));
            ns++;
        }
    }
    memcpy(Sout, S, (size_t)M * 6 * sizeof(double));
    free(S); free(T); free(K1); free(K2); free(K3); free(K4);
}

/* Lunar-residual-only evaluation throughput: mode as dyn. Also returns Jacobian if J != NULL. */
void pf_lunar_eval_icrf(Dyn *D, const double *env, long M, const double *xyz, double *out, double *J) {
    const double *R = env + 6;
    #pragma omp parallel for schedule(static) if(D->threads > 1)
    for (long i = 0; i < M; i++) {
        const double *r = xyz + 3 * i;
        double rp[3];
        for (int k = 0; k < 3; k++) rp[k] = R[3 * k] * r[0] + R[3 * k + 1] * r[1] + R[3 * k + 2] * r[2];
        double ap[3], Jp[9];
        if (D->lunar_mode == 0) sh_accel_pa(D->grav, D->L, rp[0], rp[1], rp[2], ap);
        else nested_residual_pa(D->nested, rp[0], rp[1], rp[2], ap, J ? Jp : NULL);
        for (int k = 0; k < 3; k++) out[3 * i + k] = R[k] * ap[0] + R[3 + k] * ap[1] + R[6 + k] * ap[2];
        if (J) {
            double T[9];
            for (int c = 0; c < 3; c++)
                for (int kk = 0; kk < 3; kk++) {
                    double s = 0;
                    for (int m = 0; m < 3; m++) s += Jp[c * 3 + m] * R[3 * m + kk];
                    T[c * 3 + kk] = s;
                }
            for (int c = 0; c < 3; c++)
                for (int kk = 0; kk < 3; kk++) {
                    double s = 0;
                    for (int m = 0; m < 3; m++) s += R[3 * m + c] * T[m * 3 + kk];
                    J[9 * i + c * 3 + kk] = s;
                }
        }
    }
}

int pf_omp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
void pf_omp_set_threads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}

/* copy the stored node table out as float64 (Part 4a stored units) */
void pf_nested_get_table(Nested *N, double *out) {
    size_t n = (size_t)N->sh.n_xi * N->sh.n_lat * N->sh.n_lon * 3;
    for (size_t i = 0; i < n; i++) out[i] = N->sh.f32 ? (double)N->sh.Pf[i] : N->sh.P[i];
}
