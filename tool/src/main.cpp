// CanopyML-GPU: maximum-likelihood phylogenetic tree inference with batched GPU likelihood kernels.
// Written from scratch for this benchmark; see NOTES.md for the algorithm description.
// Compiles with nvcc (-x cu) or, with -DNO_CUDA, with plain g++ (OpenMP fallback of the same kernels).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <omp.h>
#ifndef NO_CUDA
#include <cuda_runtime.h>
#define DEV __host__ __device__
#else
#define DEV
#endif
#include "lg.h"

void computeDist(const unsigned char* codes, int n, long L, int S, float* D, double alpha, double dcap);
void njTree(int n, float* D, std::vector<int>& ea, std::vector<int>& eb, std::vector<double>& el);

static bool g_gpu = false;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double T0;
#define LOG(...) do { fprintf(stderr, "[%8.1fs] ", now() - T0); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); } while (0)

#ifndef NO_CUDA
static void cuCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e)); exit(3); }
}
#endif
static bool g_allocFail = false;
static std::vector<void*> g_allocs;
static void* dalloc(size_t bytes) {
    if (bytes == 0) bytes = 8;
    void* p = nullptr;
#ifndef NO_CUDA
    if (g_gpu) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) { p = nullptr; g_allocFail = true; cudaGetLastError(); }
        else g_allocs.push_back(p);
        return p;
    }
#endif
    p = malloc(bytes);
    if (!p) g_allocFail = true; else g_allocs.push_back(p);
    return p;
}
static void dfreeAll() {
    for (void* p : g_allocs) {
#ifndef NO_CUDA
        if (g_gpu) { cudaFree(p); continue; }
#endif
        free(p);
    }
    g_allocs.clear(); g_allocFail = false;
}
static void h2d(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
#ifndef NO_CUDA
    if (g_gpu) { cuCheck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "h2d"); return; }
#endif
    memcpy(dst, src, bytes);
}
static void d2h(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
#ifndef NO_CUDA
    if (g_gpu) { cuCheck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "d2h"); return; }
#endif
    memcpy(dst, src, bytes);
}

#ifndef NO_CUDA
template <class F> __global__ void kern(F f, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}
#endif
template <class F> static void launch(const F& f, long n, int bs = 256) {
    if (n <= 0) return;
#ifndef NO_CUDA
    if (g_gpu) {
        long nb = (n + bs - 1) / bs;
        kern<F><<<(unsigned)nb, bs>>>(f, n);
        cuCheck(cudaGetLastError(), "launch");
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) f(i);
}

// ---------------------------------------------------------------- device structures / kernels
struct Op { int dst, a, pa, b, pb; };          // dst = (P[pa] a) * (P[pb] b)
struct EOp { int a, pa, b, pb, c, pc; };       // lnL = sum_s pi_s (P a)(P b)(P c); pc == -2: no third operand
struct DOp { int a, b, pm, pd; };              // branch derivative: a, b = partials at the two ends, pm = P index, pd = dP index

template <int S> struct DevCtx {
    float* clv; int* scl; const unsigned char* tip; const float* pmat; const float* freq;
    long B, Bc, p0, npat;
};

template <int S> DEV inline unsigned tipmask(int c) {
    if (c < S) return 1u << c;
    if (S == 4) return (unsigned)(c - 4);
    if (c == 21) return (1u << 2) | (1u << 3);
    if (c == 22) return (1u << 5) | (1u << 6);
    if (c == 23) return (1u << 9) | (1u << 10);
    return (1u << S) - 1u;
}

// Loads operand (optionally propagated through transition matrix pm) for pattern p, rate r. Returns scaling exponent.
template <int S> DEV inline int loadop(const DevCtx<S>& d, int src, int pm, long p, int r, float* out) {
    if (src >= 0) {
        size_t base = (size_t)src * d.B + p;
        const float* v = d.clv + base * (4 * S) + r * S;
        int e = d.scl[base * 4 + r];
        if (pm < 0) { for (int s = 0; s < S; s++) out[s] = v[s]; }
        else {
            const float* P = d.pmat + ((size_t)pm * 4 + r) * (S * S);
            float a[S];
            for (int s = 0; s < S; s++) a[s] = v[s];
            for (int s = 0; s < S; s++) {
                float acc = 0;
                for (int t = 0; t < S; t++) acc += P[s * S + t] * a[t];
                out[s] = acc;
            }
        }
        return e;
    } else {
        int c = d.tip[(size_t)(-(src + 1)) * d.npat + d.p0 + p];
        if (pm < 0) {
            unsigned m = tipmask<S>(c);
            for (int s = 0; s < S; s++) out[s] = ((m >> s) & 1u) ? 1.f : 0.f;
        } else {
            const float* P = d.pmat + ((size_t)pm * 4 + r) * (S * S);
            if (c < S) { for (int s = 0; s < S; s++) out[s] = P[s * S + c]; }
            else {
                unsigned m = tipmask<S>(c);
                if (m == (1u << S) - 1u) { for (int s = 0; s < S; s++) out[s] = 1.f; }
                else {
                    for (int s = 0; s < S; s++) {
                        float acc = 0;
                        for (int t = 0; t < S; t++) if ((m >> t) & 1u) acc += P[s * S + t];
                        out[s] = acc;
                    }
                }
            }
        }
        return 0;
    }
}

template <int S> struct CombineK {
    DevCtx<S> d; const Op* ops;
    DEV void operator()(long idx) const {
        long per = d.Bc * 4;
        long o = idx / per; long rem = idx - o * per; long p = rem >> 2; int r = (int)(rem & 3);
        Op op = ops[o];
        float x[S], y[S];
        int e = loadop<S>(d, op.a, op.pa, p, r, x) + loadop<S>(d, op.b, op.pb, p, r, y);
        float m = 0;
        for (int s = 0; s < S; s++) { x[s] *= y[s]; m = x[s] > m ? x[s] : m; }
        int ex = 0;
        if (m > 0) { frexpf(m, &ex); float sc = ldexpf(1.f, -ex); for (int s = 0; s < S; s++) x[s] *= sc; }
        size_t base = (size_t)op.dst * d.B + p;
        float* o_ = d.clv + base * (4 * S) + r * S;
        for (int s = 0; s < S; s++) o_[s] = x[s];
        d.scl[base * 4 + r] = e + ex;
    }
};

template <int S> struct EvalK {
    DevCtx<S> d; const EOp* ops; double* out; const double* w;
    DEV void operator()(long idx) const {
        long o = idx / d.Bc; long p = idx - o * d.Bc;
        EOp op = ops[o];
        float v[4]; int E[4]; int Emax = INT_MIN;
        for (int r = 0; r < 4; r++) {
            float x[S], y[S];
            int e = loadop<S>(d, op.a, op.pa, p, r, x) + loadop<S>(d, op.b, op.pb, p, r, y);
            if (op.pc != -2) {
                float z[S];
                e += loadop<S>(d, op.c, op.pc, p, r, z);
                for (int s = 0; s < S; s++) x[s] *= z[s];
            }
            float acc = 0;
            for (int s = 0; s < S; s++) acc += d.freq[s] * x[s] * y[s];
            v[r] = acc; E[r] = e;
            if (acc > 0 && e > Emax) Emax = e;
        }
        double tot = 0;
        for (int r = 0; r < 4; r++) if (v[r] > 0) tot += ldexp((double)v[r], E[r] - Emax);
        double site = tot > 0 ? log(tot * 0.25) + Emax * 0.6931471805599453 : -1.0e4;
        out[o * d.Bc + p] = site * w[d.p0 + p];
    }
};

// Two-stage deterministic reduction of the per-site buffer: segments of a row first, then the segment sums.
struct RowSumK1 {
    const double* buf; double* part; long Bc, seg, nseg;
    DEV void operator()(long idx) const {
        long row = idx / nseg, sg = idx - row * nseg;
        long p0 = sg * seg, p1 = p0 + seg < Bc ? p0 + seg : Bc;
        const double* b = buf + row * Bc;
        double s = 0;
        for (long p = p0; p < p1; p++) s += b[p];
        part[idx] = s;
    }
};
struct RowSumK2 {
    const double* part; double* acc; long nseg;
    DEV void operator()(long row) const {
        const double* b = part + row * nseg;
        double s = 0;
        for (long q = 0; q < nseg; q++) s += b[q];
        acc[row] = s;
    }
};

// lnL and its first/second derivative w.r.t. one branch length, per site:
// L = sum_s pi_s a_s (P b)_s, L' = sum_s pi_s a_s (P' b)_s, L'' likewise (P' = Q r P, P'' = (Q r)^2 P, float32).
template <int S> struct DerivK {
    DevCtx<S> d; const DOp* ops; const float* pd1; const float* pd2; const double* w; double* out; long cnt;
    DEV void operator()(long idx) const {
        long o = idx / d.Bc; long p = idx - o * d.Bc;
        DOp op = ops[o];
        float l0[4], l1[4], l2[4]; int E[4]; int Emax = INT_MIN;
        for (int r = 0; r < 4; r++) {
            float x[S], y[S];
            int e = loadop<S>(d, op.a, -1, p, r, x) + loadop<S>(d, op.b, -1, p, r, y);
            const float* P0 = d.pmat + ((size_t)op.pm * 4 + r) * (S * S);
            const float* P1 = pd1 + ((size_t)op.pd * 4 + r) * (S * S);
            const float* P2 = pd2 + ((size_t)op.pd * 4 + r) * (S * S);
            float a0 = 0, a1 = 0, a2 = 0;
            for (int s = 0; s < S; s++) {
                float px = d.freq[s] * x[s];
                if (px == 0.f) continue;
                float s0 = 0, s1 = 0, s2 = 0;
                for (int t = 0; t < S; t++) { float yt = y[t]; s0 += P0[s * S + t] * yt; s1 += P1[s * S + t] * yt; s2 += P2[s * S + t] * yt; }
                a0 += px * s0; a1 += px * s1; a2 += px * s2;
            }
            l0[r] = a0; l1[r] = a1; l2[r] = a2; E[r] = e;
            if (a0 > 0 && e > Emax) Emax = e;
        }
        double L = 0, L1 = 0, L2 = 0;
        for (int r = 0; r < 4; r++) if (l0[r] > 0) {
            int sh = E[r] - Emax;
            if (sh < -1000) continue;
            double f = ldexp(1.0, sh);
            L += (double)l0[r] * f; L1 += (double)l1[r] * f; L2 += (double)l2[r] * f;
        }
        double wp = w[d.p0 + p];
        double o0, o1, o2;
        if (L > 0) { double q = L1 / L; o0 = wp * (log(L * 0.25) + Emax * 0.6931471805599453); o1 = wp * q; o2 = wp * (L2 / L - q * q); }
        else { o0 = wp * -1.0e4; o1 = 0; o2 = 0; }
        out[(0 * cnt + o) * d.Bc + p] = o0;
        out[(1 * cnt + o) * d.Bc + p] = o1;
        out[(2 * cnt + o) * d.Bc + p] = o2;
    }
};

// Transition matrices P(t) (dmode 0) and their first/second time derivatives (dmode 1/2), computed in float64.
template <int S> struct PmatK {     // one thread per (matrix, rate category, row)
    const double *U, *Ui, *lam, *rates, *tl; float* pmat; int dmode;
    DEV void operator()(long idx) const {
        long q = idx / S; int i = (int)(idx - q * S);
        long pm = q >> 2; int r = (int)(q & 3);
        double ui[S];
        for (int k = 0; k < S; k++) {
            double g = lam[k] * rates[r]; double e = exp(g * tl[pm]);
            ui[k] = U[i * S + k] * (dmode == 0 ? e : (dmode == 1 ? g * e : g * g * e));
        }
        float* out = pmat + q * (S * S) + i * S;
        for (int j = 0; j < S; j++) {
            double a = 0;
            for (int k = 0; k < S; k++) a += ui[k] * Ui[k * S + j];
            out[j] = dmode == 0 ? (a > 0 ? (float)a : 0.f) : (float)a;
        }
    }
};

// ---------------------------------------------------------------- numerics
static double gammP(double a, double x) {
    if (x <= 0) return 0;
    double gln = lgamma(a);
    if (x < a + 1) {
        double ap = a, sum = 1 / a, del = sum;
        for (int i = 0; i < 2000; i++) { ap += 1; del *= x / ap; sum += del; if (fabs(del) < fabs(sum) * 1e-15) break; }
        return sum * exp(-x + a * log(x) - gln);
    }
    double b = x + 1 - a, c = 1 / 1e-300, dd = 1 / b, h = dd;
    for (int i = 1; i < 2000; i++) {
        double an = -i * (i - a); b += 2; dd = an * dd + b; if (fabs(dd) < 1e-300) dd = 1e-300;
        c = b + an / c; if (fabs(c) < 1e-300) c = 1e-300; dd = 1 / dd; double del = dd * c; h *= del;
        if (fabs(del - 1) < 1e-15) break;
    }
    return 1 - exp(-x + a * log(x) - gln) * h;
}
// Discrete gamma, 4 categories, category means (Yang 1994).
static void gammaRates(double alpha, double* r) {
    double y[5]; y[0] = 0;
    for (int i = 1; i < 4; i++) {
        double p = i / 4.0, lo = -700, hi = log(alpha * 50 + 200);
        for (int it = 0; it < 200; it++) { double mid = 0.5 * (lo + hi); if (gammP(alpha, exp(mid)) < p) lo = mid; else hi = mid; }
        y[i] = exp(0.5 * (lo + hi));
    }
    double prev = 0, sum = 0;
    for (int i = 0; i < 4; i++) {
        double cur = i == 3 ? 1.0 : gammP(alpha + 1, y[i + 1]);
        r[i] = (cur - prev) * 4; prev = cur;
        if (r[i] < 1e-8) r[i] = 1e-8;
        sum += r[i];
    }
    for (int i = 0; i < 4; i++) r[i] *= 4.0 / sum;
}
static void jacobiEig(int n, std::vector<double>& A, std::vector<double>& V, std::vector<double>& ev) {
    V.assign(n * n, 0); for (int i = 0; i < n; i++) V[i * n + i] = 1;
    for (int sweep = 0; sweep < 200; sweep++) {
        double off = 0;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) off += A[i * n + j] * A[i * n + j];
        if (off < 1e-26) break;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            double apq = A[p * n + q];
            if (fabs(apq) < 1e-300) continue;
            double theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
            double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1));
            double c = 1 / sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < n; k++) { double akp = A[k * n + p], akq = A[k * n + q]; A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq; }
            for (int k = 0; k < n; k++) { double apk = A[p * n + k], aqk = A[q * n + k]; A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk; }
            for (int k = 0; k < n; k++) { double vkp = V[k * n + p], vkq = V[k * n + q]; V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq; }
        }
    }
    ev.resize(n); for (int i = 0; i < n; i++) ev[i] = A[i * n + i];
}

// ---------------------------------------------------------------- engine
static const double BLMIN = 1e-6, BLMAX = 20.0;
struct Move { int s, x, kind; double gain; double tx, ty, tz; char nearUp; };

template <int S> struct Engine {
    int n = 0, N = 0; long npat = 0;
    std::vector<std::string> names;
    std::vector<unsigned char> tipc; std::vector<double> w;
    std::vector<int> par, c0, c1; std::vector<double> bl; int top = -1;
    std::vector<int> depth;
    double freq[S]; std::vector<double> exch; double alpha = 1.0;
    double U[S * S], Ui[S * S], lam[S], rates[4];
    DevCtx<S> d;
    long B = 0, nblk = 1, T = 0, Pn = 0, bufRows = 0, opCap = 0;
    float* dClv; int* dScl; unsigned char* dTip; float* dPmat; double* dW; float* dFreqF;
    double *dU, *dUi, *dLam, *dRates, *dPiU, *dTl, *dTd, *dBuf, *dAcc, *dPart; float* dPd; long capD = 0, segLen = 32;
    Op *dOpsDown, *dOpsUp, *dOps; EOp* dEops; DOp* dDops;
    std::vector<Op> opsDown, opsUp; std::vector<long> lvDown, lvUp;
    std::vector<double> tmpAcc;
    double timeLimit = 1e18;
    long nKernelOps = 0;

    inline int downop(int v) const { return v < n ? -(v + 1) : v - n; }
    inline int upop(int v) const { return par[v] == 0 ? -1 : (n - 2) + v; }
    inline int sib(int v) const { int p = par[v]; return c0[p] == v ? c1[p] : c0[p]; }

    // ---- setup
    void initDevice(int minR) {
        static const double fracs[] = {0.88, 0.72, 0.55, 0.38, 0.22};
        for (int att = 0; att < 5; att++) {
            if (tryInitDevice(minR, fracs[att])) return;
            LOG("device allocation failed at %.0f%% of free memory, retrying smaller", fracs[att] * 100);
            dfreeAll();
        }
        if (g_gpu) {
            LOG("GPU allocation failed repeatedly; falling back to CPU kernels");
            g_gpu = false;
            if (tryInitDevice(minR, 0.88)) return;
        }
        fprintf(stderr, "fatal: cannot allocate working memory\n"); exit(3);
    }
    bool tryInitDevice(int minR, double frac) {
        Pn = (long)(n - 2) + N;
        size_t freeB = (size_t)12 << 30;
#ifndef NO_CUDA
        if (g_gpu) { size_t tot; cuCheck(cudaMemGetInfo(&freeB, &tot), "meminfo"); }
#endif
        double budget = (double)freeB * frac;
        double fixed = 6.0 * N * 4 * S * S * 4 + (double)n * npat + 4.0 * N * 8 + (double)N * 4 * S * 8 + 128e6 + 80.0 * N;
        budget -= fixed;
        double perPat = 16.0 * S + 16;
        long minT = 8L << minR;
        nblk = getenv("TB_FORCE_BLOCKS") ? atoi(getenv("TB_FORCE_BLOCKS")) : 1;
        for (;;) {
            B = (npat + nblk - 1) / nblk;
            double pers = (double)Pn * B * perPat;
            double rem = budget - pers;
            long t = rem > 0 ? (long)(rem / (B * (perPat + 8.5) + 40.0 * S * S + 160.0)) : 0;
            if (t >= minT || B <= 16) { T = std::max<long>(t, 64); break; }
            nblk++;
        }
        if (T > 6000000) T = 6000000;
        bufRows = T; opCap = T + N + 16;
        LOG("device plan: %s, free %.1f GB, pattern blocks %ld x %ld, persistent slots %ld, temp slots %ld", g_gpu ? "GPU" : "CPU-fallback",
            freeB / 1e9, nblk, B, Pn, T);
        size_t slots = (size_t)Pn + T;
        dClv = (float*)dalloc(slots * B * 4 * S * sizeof(float));
        dScl = (int*)dalloc(slots * B * 4 * sizeof(int));
        dTip = (unsigned char*)dalloc((size_t)n * npat);
        dPmat = (float*)dalloc((size_t)(4L * N + 3 * (T / 2) + 8) * 4 * S * S * sizeof(float));
        dW = (double*)dalloc(npat * 8); dFreqF = (float*)dalloc(S * 4);
        dU = (double*)dalloc(S * S * 8); dUi = (double*)dalloc(S * S * 8); dPiU = (double*)dalloc(S * S * 8);
        dLam = (double*)dalloc(S * 8); dRates = (double*)dalloc(4 * 8);
        dTl = (double*)dalloc((size_t)(4L * N + 3 * (T / 2) + 8) * 8); capD = std::max<long>(N, T / 2 + 8); dTd = (double*)dalloc((size_t)capD * 8); dPd = (float*)dalloc((size_t)2 * capD * 4 * S * S * sizeof(float));
        dBuf = (double*)dalloc((size_t)bufRows * B * 8); dAcc = (double*)dalloc((size_t)bufRows * 8);
        segLen = std::min<long>(1024, std::max<long>(32, (long)ceil(sqrt((double)B))));
        dPart = (double*)dalloc((size_t)bufRows * ((B + segLen - 1) / segLen) * 8);
        dOpsDown = (Op*)dalloc((size_t)N * sizeof(Op)); dOpsUp = (Op*)dalloc((size_t)N * sizeof(Op));
        dOps = (Op*)dalloc((size_t)opCap * sizeof(Op)); dEops = (EOp*)dalloc((size_t)opCap * sizeof(EOp));
        dDops = (DOp*)dalloc((size_t)opCap * sizeof(DOp));
        if (g_allocFail) return false;
        h2d(dTip, tipc.data(), (size_t)n * npat); h2d(dW, w.data(), npat * 8);
        d.clv = dClv; d.scl = dScl; d.tip = dTip; d.pmat = dPmat; d.freq = dFreqF; d.B = B; d.Bc = B; d.p0 = 0; d.npat = npat;
        tmpAcc.resize(bufRows);
        return true;
    }
    void setModel() {
        // Q from exchangeabilities + freqs, normalized to 1 expected substitution per unit time
        std::vector<double> Q(S * S, 0);
        double mu = 0;
        for (int i = 0; i < S; i++) { double rs = 0; for (int j = 0; j < S; j++) if (i != j) { Q[i * S + j] = exch[i * S + j] * freq[j]; rs += Q[i * S + j]; } Q[i * S + i] = -rs; mu += freq[i] * rs; }
        for (auto& q : Q) q /= mu;
        std::vector<double> A(S * S), V, ev;
        for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) A[i * S + j] = sqrt(freq[i]) * Q[i * S + j] / sqrt(freq[j]);
        for (int i = 0; i < S; i++) for (int j = i + 1; j < S; j++) { double m = 0.5 * (A[i * S + j] + A[j * S + i]); A[i * S + j] = A[j * S + i] = m; }
        jacobiEig(S, A, V, ev);
        double piU[S * S];
        for (int i = 0; i < S; i++) for (int k = 0; k < S; k++) { U[i * S + k] = V[i * S + k] / sqrt(freq[i]); Ui[k * S + i] = V[i * S + k] * sqrt(freq[i]); piU[i * S + k] = freq[i] * U[i * S + k]; }
        for (int k = 0; k < S; k++) lam[k] = ev[k] > 0 ? 0 : ev[k];
        gammaRates(alpha, rates);
        float ff[S]; for (int i = 0; i < S; i++) ff[i] = (float)freq[i];
        h2d(dFreqF, ff, S * 4); h2d(dU, U, S * S * 8); h2d(dUi, Ui, S * S * 8); h2d(dPiU, piU, S * S * 8);
        h2d(dLam, lam, S * 8); h2d(dRates, rates, 4 * 8);
    }
    void updateP(int k) {
        std::vector<double> tl((size_t)k * N, 0.1);
        for (int v = 1; v < N; v++) {
            tl[v] = bl[v];
            if (k >= 2) tl[N + v] = bl[v] * 0.5;
            if (k >= 3 && par[v] != 0) tl[2 * (size_t)N + v] = bl[sib(v)] + bl[par[v]];
            if (k >= 4 && v >= n) tl[3 * (size_t)N + v] = bl[c0[v]] + bl[c1[v]];
        }
        h2d(dTl, tl.data(), tl.size() * 8);
        PmatK<S> pk{dU, dUi, dLam, dRates, dTl, dPmat, 0};
        launch(pk, (long)k * N * 4 * S, 64);
        PmatK<S> p1{dU, dUi, dLam, dRates, dTl, dPd, 1};
        launch(p1, (long)N * 4 * S, 64);
        PmatK<S> p2{dU, dUi, dLam, dRates, dTl, dPd + (size_t)capD * 4 * S * S, 2};
        launch(p2, (long)N * 4 * S, 64);
    }
    void rebuildOrder() {
        depth.assign(N, 0);
        std::vector<int> order; order.reserve(N); order.push_back(top); depth[top] = 1;
        for (size_t i = 0; i < order.size(); i++) {
            int v = order[i];
            if (v >= n) { depth[c0[v]] = depth[v] + 1; order.push_back(c0[v]); depth[c1[v]] = depth[v] + 1; order.push_back(c1[v]); }
        }
        if ((int)order.size() != N - 1) { fprintf(stderr, "internal error: tree traversal covered %zu of %d nodes\n", order.size(), N - 1); exit(4); }
        opsDown.clear(); lvDown.clear(); opsUp.clear(); lvUp.clear();
        int cur = -1;
        for (long i = (long)order.size() - 1; i >= 0; i--) {
            int v = order[i]; if (v < n) continue;
            if (depth[v] != cur) { lvDown.push_back(opsDown.size()); cur = depth[v]; }
            opsDown.push_back({v - n, downop(c0[v]), c0[v], downop(c1[v]), c1[v]});
        }
        lvDown.push_back(opsDown.size());
        cur = -1;
        for (int v : order) {
            if (v == top) continue;
            if (depth[v] != cur) { lvUp.push_back(opsUp.size()); cur = depth[v]; }
            int s = sib(v), p = par[v];
            opsUp.push_back({(n - 2) + v, downop(s), s, upop(p), p});
        }
        lvUp.push_back(opsUp.size());
        h2d(dOpsDown, opsDown.data(), opsDown.size() * sizeof(Op));
        h2d(dOpsUp, opsUp.data(), opsUp.size() * sizeof(Op));
    }
    void runCombine(const Op* dops, long cnt) { if (cnt <= 0) return; CombineK<S> k{d, dops}; launch(k, cnt * d.Bc * 4); nKernelOps += cnt; }
    void downPass() { for (size_t l = 0; l + 1 < lvDown.size(); l++) runCombine(dOpsDown + lvDown[l], lvDown[l + 1] - lvDown[l]); }
    void upPass() { for (size_t l = 0; l + 1 < lvUp.size(); l++) runCombine(dOpsUp + lvUp[l], lvUp[l + 1] - lvUp[l]); }
    template <class F> void forBlocks(bool up, F f) {
        for (long b = 0; b < nblk; b++) {
            d.p0 = b * B; d.Bc = std::min(B, npat - d.p0);
            downPass(); if (up) upPass();
            f();
        }
    }
    void rowSums(long rows) {
        long nseg = (d.Bc + segLen - 1) / segLen;
        RowSumK1 r1{dBuf, dPart, d.Bc, segLen, nseg}; launch(r1, rows * nseg, 128);
        RowSumK2 r2{dPart, dAcc, nseg}; launch(r2, rows, 64);
    }
    // evaluates cnt EOps (cnt <= bufRows), adds per-op lnL into out[]
    void runEval(const EOp* e, long cnt, double* out) {
        if (cnt <= 0) return;
        h2d(dEops, e, cnt * sizeof(EOp));
        EvalK<S> k{d, dEops, dBuf, dW}; launch(k, cnt * d.Bc);
        rowSums(cnt);
        d2h(tmpAcc.data(), dAcc, cnt * 8);
        for (long i = 0; i < cnt; i++) out[i] += tmpAcc[i];
        nKernelOps += cnt;
    }
    // derivative pass for a list of DOps (already consistent with current partials); accumulates l0,d1,d2 per op
    void runDeriv(const std::vector<DOp>& ops, std::vector<double>& l0, std::vector<double>& d1, std::vector<double>& d2) {
        long nb = ops.size(); long chunk = std::max<long>(1, bufRows / 3);
        h2d(dDops, ops.data(), nb * sizeof(DOp));
        for (long off = 0; off < nb; off += chunk) {
            long cnt = std::min(chunk, nb - off);
            DerivK<S> k{d, dDops + off, dPd, dPd + (size_t)capD * 4 * S * S, dW, dBuf, cnt}; launch(k, cnt * d.Bc);
            rowSums(3 * cnt);
            d2h(tmpAcc.data(), dAcc, 3 * cnt * 8);
            for (long i = 0; i < cnt; i++) { l0[off + i] += tmpAcc[i]; d1[off + i] += tmpAcc[cnt + i]; d2[off + i] += tmpAcc[2 * cnt + i]; }
        }
    }
    double lnL() {
        updateP(1);
        std::vector<DOp> ops{{downop(top), -1, top, top}};
        std::vector<double> l0(1, 0), a(1, 0), b(1, 0);
        forBlocks(false, [&] { runDeriv(ops, l0, a, b); });
        return l0[0];
    }
    double derivPass(std::vector<double>& g, std::vector<double>& h) {
        updateP(1);
        std::vector<DOp> ops(N - 1);
        for (int v = 1; v < N; v++) ops[v - 1] = {downop(v), upop(v), v, v};
        std::vector<double> l0(N - 1, 0), a(N - 1, 0), b(N - 1, 0);
        forBlocks(true, [&] { runDeriv(ops, l0, a, b); });
        g.assign(N, 0); h.assign(N, 0);
        for (int v = 1; v < N; v++) { g[v] = a[v - 1]; h[v] = b[v - 1]; }
        if (getenv("TB_DEBUG")) {
            double mn = 1e300, mx = -1e300; for (double x : l0) { mn = std::min(mn, x); mx = std::max(mx, x); }
            LOG("  debug: lnL over branches min %.4f max %.4f", mn, mx);
        }
        return l0[top - 1];
    }
    static double newT(double t, double g, double h, double damp) {
        double tn;
        if (h < 0) tn = t - g / h; else tn = g > 0 ? t * 2 + 0.01 : t * 0.5;
        double lo = t * 0.1, hi = t * 4 + 0.02;
        if (tn < lo) tn = lo; if (tn > hi) tn = hi;
        tn = t + damp * (tn - t);
        if (tn < BLMIN) tn = BLMIN; if (tn > BLMAX) tn = BLMAX;
        return tn;
    }
    // Jacobi-style simultaneous Newton updates of all branch lengths. Returns lnL of the final state.
    double smooth(int iters, double tol = 0.02) {
        std::vector<double> g, h, pb, pg, ph; double pL = -1e300, damp = 1.0; bool stepped = false;
        for (int it = 0; it < iters; it++) {
            double L = derivPass(g, h);
            if (L < pL - 1e-5) {
                damp *= 0.5;
                for (int v = 1; v < N; v++) bl[v] = newT(pb[v], pg[v], ph[v], damp);
                stepped = true;
                continue;
            }
            bool conv = (L - pL) < tol && it > 0;
            pb = bl; pg = g; ph = h; pL = L; stepped = false;
            if (conv) break;
            for (int v = 1; v < N; v++) bl[v] = newT(bl[v], g[v], h[v], damp);
            stepped = true;
        }
        if (stepped) {
            double L = lnL();
            if (L < pL) { bl = pb; L = pL; }
            return L;
        }
        return pL;
    }
    // ---- model optimization
    template <class F> double golden(F f, double lo, double hi, double tol, double& fbest) {
        const double gr = 0.6180339887498949;
        double a = lo, b = hi, c = b - gr * (b - a), dd = a + gr * (b - a);
        double fc = f(c), fd = f(dd);
        while (b - a > tol) {
            if (fc > fd) { b = dd; dd = c; fd = fc; c = b - gr * (b - a); fc = f(c); }
            else { a = c; c = dd; fc = fd; dd = a + gr * (b - a); fd = f(dd); }
        }
        if (fc > fd) { fbest = fc; return c; } else { fbest = fd; return dd; }
    }
    double optAlpha(double curL) {
        double a0 = alpha, fb;
        double lo = std::max(log(0.03), log(a0) - 1.2), hi = std::min(log(50.0), log(a0) + 1.2);
        double x = golden([&](double la) { alpha = exp(la); setModel(); return lnL(); }, lo, hi, 0.03, fb);
        if (fb > curL) { alpha = exp(x); setModel(); return fb; }
        alpha = a0; setModel(); return curL;
    }
    double optRates(double curL) {  // DNA only: GTR exchangeabilities, GT fixed to 1
        if (S != 4) return curL;
        static const int pi_[5] = {0, 0, 0, 1, 1}, pj_[5] = {1, 2, 3, 2, 3};
        {   // common scale of the five free rates (equivalent to moving the fixed GT reference rate)
            double sv[5]; for (int q = 0; q < 5; q++) sv[q] = exch[pi_[q] * S + pj_[q]];
            auto setScale = [&](double f) { for (int q = 0; q < 5; q++) { double r = std::min(200.0, std::max(0.005, sv[q] * f)); exch[pi_[q] * S + pj_[q]] = exch[pj_[q] * S + pi_[q]] = r; } };
            double fb;
            double x = golden([&](double lf) { setScale(exp(lf)); setModel(); return lnL(); }, -1.0, 1.0, 0.03, fb);
            if (fb > curL) { setScale(exp(x)); curL = fb; } else setScale(1.0);
            setModel();
        }
        for (int q = 0; q < 5; q++) {
            int i = pi_[q], j = pj_[q];
            double r0 = exch[i * S + j], fb;
            double lo = std::max(log(0.01), log(r0) - 1.0), hi = std::min(log(100.0), log(r0) + 1.0);
            double x = golden([&](double lr) { exch[i * S + j] = exch[j * S + i] = exp(lr); setModel(); return lnL(); }, lo, hi, 0.03, fb);
            if (fb > curL) { exch[i * S + j] = exch[j * S + i] = exp(x); curL = fb; }
            else exch[i * S + j] = exch[j * S + i] = r0;
            setModel();
        }
        return curL;
    }
    double optModel(double curL) {
        double L = optAlpha(curL);
        L = optRates(L);
        if (S == 4) L = optAlpha(L);
        if (S == 4) LOG("model: alpha %.4f  GTR rates AC %.3f AG %.3f AT %.3f CG %.3f CT %.3f GT 1  lnL %.3f", alpha, exch[1], exch[2], exch[3], exch[1 * 4 + 2], exch[1 * 4 + 3], L);
        else LOG("model: alpha %.4f  lnL %.3f", alpha, L);
        return L;
    }
    // ---- SPR
    bool inSubtree(int x, int s) const { for (int v = x; v > 0; v = par[v]) if (v == s) return true; return false; }
    void replaceChild(int h, int oldc, int newc) { if (c0[h] == oldc) c0[h] = newc; else c1[h] = newc; }
    bool applyMove(int s, int x) {
        int p = par[s]; if (p <= 0) return false;
        int c = sib(s), g = par[p];
        if (x == s || x == p || x == c || x <= 0) return false;
        if (inSubtree(x, s)) return false;
        replaceChild(g, p, c); par[c] = g; bl[c] = std::min(BLMAX, bl[c] + bl[p]); if (g == 0) top = c;
        int h = par[x]; replaceChild(h, x, p); par[p] = h; if (h == 0) top = p;
        c0[p] = s; c1[p] = x; par[x] = p; par[s] = p;
        double half = std::max(BLMIN, bl[x] * 0.5); bl[p] = half; bl[x] = half;
        return true;
    }
    // v internal; x a strict descendant of a child of v (not the child itself). Moves the "upper" part of the tree
    // (attached through v's parent edge) onto the edge above x, i.e. re-roots the subtree below v.
    bool applyUpMove(int v, int x, std::vector<int>* pathOut = nullptr) {
        if (v < n || x <= 0) return false;
        std::vector<int> u; u.push_back(x);
        while (true) { int q = par[u.back()]; if (q <= 0) return false; if (q == v) break; u.push_back(q); if ((int)u.size() > N) return false; }
        int k = (int)u.size() - 1; if (k < 1) return false;
        int a1 = u[k], a2 = sib(a1);
        std::vector<double> ob(k + 1); for (int i = 0; i <= k; i++) ob[i] = bl[u[i]];
        double ba2 = bl[a2];
        for (int i = k; i >= 1; i--) {
            int node = u[i], onPath = u[i - 1];
            int other = c0[node] == onPath ? c1[node] : c0[node];
            int newPar = i == 1 ? v : u[i - 1];
            int second = i == k ? a2 : u[i + 1];
            c0[node] = other; c1[node] = second; par[second] = node; par[node] = newPar;
            bl[second] = i == k ? std::min(BLMAX, ob[k] + ba2) : ob[i];
        }
        c0[v] = x; c1[v] = u[1]; par[x] = v; par[u[1]] = v;
        double half = std::max(BLMIN, ob[0] * 0.5); bl[x] = half; bl[u[1]] = half;
        if (pathOut) { *pathOut = u; pathOut->push_back(a2); }
        return true;
    }
    // SPR scan. For every prunable subtree ("down" subtrees and their complements, "up"), all regraft edges within
    // radius R are scored with fixed branch lengths (lazy); the K best per subtree are then re-scored after Newton
    // optimisation of the three branches around the insertion point (thorough).
    void sprScan(int R, int K, std::vector<Move>& moves, double thr, const std::vector<char>* active = nullptr) {
        updateP(4);
        struct Pr { int v, kind; };
        std::vector<Pr> pr;
        for (int v = 1; v < N; v++) {
            if (active && !(*active)[v]) continue;
            if (par[v] != 0) pr.push_back({v, 0});
            if (v >= n && (c0[v] >= n || c1[v] >= n)) pr.push_back({v, 1});
        }
        moves.clear(); lastCands = 0; lastSel = 0; radiusLimited = 0; tStage2 = 0; nChunks = 0;
        if (pr.empty()) return;
        std::vector<double> base(pr.size(), 0);
        std::vector<int> gP, gX; std::vector<char> gF; std::vector<double> gL;
        bool multi = nblk > 1; bool first = true;
        if (multi) K = 0;
        long Tl = K > 0 ? T / 2 : T;
        const long PB = 4L * N;   // base index of per-candidate transition matrices
        forBlocks(true, [&] {
            {
                std::vector<EOp> be(pr.size());
                for (size_t i = 0; i < pr.size(); i++) {
                    int v = pr[i].v;
                    if (pr[i].kind == 0) { int c = sib(v), p = par[v]; be[i] = {downop(v), v, downop(c), c, upop(p), p}; }
                    else be[i] = {upop(v), v, downop(c0[v]), c0[v], downop(c1[v]), c1[v]};
                }
                std::vector<double> tb(be.size(), 0);
                for (size_t off = 0; off < be.size(); off += bufRows) { long cnt = std::min<long>(bufRows, be.size() - off); runEval(&be[off], cnt, &tb[off]); }
                for (size_t i = 0; i < pr.size(); i++) base[i] += tb[i];
            }
            // level-synchronous traversal away from the pruning point, with likelihood cutoff beyond radius Rfull
            struct Fr { int pi, x, t, kind; };
            std::vector<Fr> cur, nxt; std::vector<Op> ops; std::vector<EOp> eops;
            std::vector<int> cP, cX; std::vector<char> cF; std::vector<double> cl;
            long nt = 0; size_t gi = 0;
            auto newtmp = [&]() { return (int)(Pn + nt++); };
            int RfullEff = multi ? R : Rfull;
            size_t i0 = 0;
            double estPer = std::max(16.0, (double)(4L << std::min(R, RfullEff + 1)));
            while (i0 < pr.size()) {
                long want = std::max<long>(1, (long)(Tl * 0.5 / estPer));
                size_t i1 = std::min(pr.size(), i0 + (size_t)want);
                nt = 0; eops.clear(); cP.clear(); cX.clear(); cF.clear(); cl.clear(); cur.clear(); ops.clear();
                for (size_t pi = i0; pi < i1; pi++) {
                    int v = pr[pi].v;
                    if (pr[pi].kind == 0) {
                        int s_ = v, c = sib(s_), p = par[s_], g = par[p];
                        if (c >= n) {
                            int xs[2] = {c0[c], c1[c]};
                            for (int q = 0; q < 2; q++) { int x = xs[q], y = xs[1 - q]; int t = newtmp(); ops.push_back({t, downop(y), y, upop(p), 2 * N + s_}); cur.push_back({(int)pi, x, t, 0}); }
                        }
                        if (g != 0) {
                            int q = sib(p);
                            int t = newtmp(); ops.push_back({t, downop(c), 2 * N + s_, upop(g), g}); cur.push_back({(int)pi, q, t, 0});
                            t = newtmp(); ops.push_back({t, downop(c), 2 * N + s_, downop(q), q}); cur.push_back({(int)pi, g, t, 1});
                        }
                    } else {
                        int as[2] = {c0[v], c1[v]};
                        for (int qa = 0; qa < 2; qa++) {
                            int a_ = as[qa], a2 = as[1 - qa];
                            if (a_ < n) continue;
                            int xs[2] = {c0[a_], c1[a_]};
                            for (int q = 0; q < 2; q++) { int x = xs[q], y = xs[1 - q]; int t = newtmp(); ops.push_back({t, downop(y), y, downop(a2), 3 * N + v}); cur.push_back({(int)pi, x, t, 0}); }
                        }
                    }
                }
                for (int dd = 1; dd <= R && !cur.empty(); dd++) {
                    h2d(dOps, ops.data(), ops.size() * sizeof(Op)); runCombine(dOps, ops.size());
                    size_t e0 = eops.size();
                    for (const Fr& f : cur) {
                        int v = pr[f.pi].v;
                        int stemOp = pr[f.pi].kind == 0 ? downop(v) : upop(v);
                        int far = f.kind == 0 ? downop(f.x) : upop(f.x);
                        eops.push_back({stemOp, v, f.t, N + f.x, far, N + f.x});
                        cP.push_back(f.pi); cX.push_back(f.x); cF.push_back(f.kind == 0);
                    }
                    cl.resize(eops.size(), 0);
                    runEval(&eops[e0], cur.size(), &cl[e0]);
                    if (dd == R) {
                        if (first) for (size_t q = 0; q < cur.size(); q++) {
                            const Fr& f = cur[q];
                            if (dd >= RfullEff && cl[e0 + q] - base[f.pi] < -cutoff) continue;
                            if (f.kind == 0 ? (f.x >= n) : (par[f.x] != 0)) radiusLimited++;
                        }
                        break;
                    }
                    nxt.clear(); ops.clear();
                    for (size_t q = 0; q < cur.size(); q++) {
                        Fr f = cur[q];
                        if (dd >= RfullEff && cl[e0 + q] - base[f.pi] < -cutoff) continue;
                        if (nt + 2 > Tl) { truncated++; continue; }
                        if (f.kind == 0) {
                            int x = f.x; if (x < n) continue;
                            int xs[2] = {c0[x], c1[x]};
                            for (int q2 = 0; q2 < 2; q2++) { int x2 = xs[q2], y2 = xs[1 - q2]; int t = newtmp(); ops.push_back({t, downop(y2), y2, f.t, x}); nxt.push_back({f.pi, x2, t, 0}); }
                        } else {
                            int u = f.x; int h = par[u]; if (h == 0) continue;
                            int wv = sib(u);
                            int t = newtmp(); ops.push_back({t, f.t, u, upop(h), h}); nxt.push_back({f.pi, wv, t, 0});
                            t = newtmp(); ops.push_back({t, f.t, u, downop(wv), wv}); nxt.push_back({f.pi, h, t, 1});
                        }
                    }
                    cur.swap(nxt);
                }
                if (first) lastCands += nt;
                nChunks++;
                estPer = std::max(16.0, std::max(0.7 * estPer, 1.3 * (double)nt / (double)(i1 - i0)));
                if (multi) {
                    if (first) { gP.insert(gP.end(), cP.begin(), cP.end()); gX.insert(gX.end(), cX.begin(), cX.end()); gF.insert(gF.end(), cF.begin(), cF.end()); gL.resize(gi + nt, 0); }
                    for (long i = 0; i < nt; i++) gL[gi + i] += cl[i];
                    gi += nt;
                } else if (nt > 0) {
                    // bucket candidates by pruned subtree
                    size_t np_ = i1 - i0;
                    std::vector<int> cnt(np_ + 1, 0), ord(nt);
                    for (long c = 0; c < nt; c++) cnt[cP[c] - i0 + 1]++;
                    for (size_t q = 0; q < np_; q++) cnt[q + 1] += cnt[q];
                    { std::vector<int> pos(cnt.begin(), cnt.end() - 1); for (long c = 0; c < nt; c++) ord[pos[cP[c] - i0]++] = (int)c; }
                    std::vector<int> sel; std::vector<std::pair<double, int>> grp;
                    for (size_t q = 0; q < np_; q++) {
                        if (cnt[q] == cnt[q + 1]) continue;
                        grp.clear();
                        for (int z = cnt[q]; z < cnt[q + 1]; z++) grp.push_back({-cl[ord[z]], ord[z]});
                        int ppi = (int)(i0 + q);
                        if (K <= 0) {
                            auto it = std::min_element(grp.begin(), grp.end());
                            double gain = -it->first - base[ppi]; int c = it->second;
                            if (gain > thr) { double hx = bl[cX[c]] * 0.5; moves.push_back({pr[ppi].v, cX[c], pr[ppi].kind, gain, bl[pr[ppi].v], hx, hx, cF[c]}); }
                        } else {
                            int kk = std::min<int>(K, grp.size());
                            std::partial_sort(grp.begin(), grp.begin() + kk, grp.end());
                            for (int z = 0; z < kk; z++) if (-grp[z].first - base[ppi] > -lazyCut) sel.push_back(grp[z].second);
                        }
                    }
                    long nsel = sel.size();
                    if (nsel > 0) {
                        double tS2 = now();
                        lastSel += nsel;
                        std::vector<double> t(3 * nsel);
                        for (long j = 0; j < nsel; j++) { int c = sel[j]; t[3 * j] = bl[pr[cP[c]].v]; t[3 * j + 1] = t[3 * j + 2] = bl[cX[c]] * 0.5; }
                        auto upT = [&]() {
                            h2d(dTl + PB, t.data(), 3 * nsel * 8);
                            PmatK<S> pk{dU, dUi, dLam, dRates, dTl + PB, dPmat + (size_t)PB * 4 * S * S, 0};
                            launch(pk, 3 * nsel * 4 * S, 64);
                        };
                        upT();
                        std::vector<Op> wops(nsel); std::vector<DOp> dops(nsel); std::vector<double> tc(nsel), l0, g, h;
                        for (int round = 0; round < thoroughRounds; round++) for (int coord = 0; coord < 3; coord++) {
                            #pragma omp parallel for schedule(static)
                            for (long j = 0; j < nsel; j++) {
                                const EOp& e = eops[sel[j]];
                                int src[3] = {e.a, e.b, e.c}; int pm[3] = {(int)(PB + 3 * j), (int)(PB + 3 * j + 1), (int)(PB + 3 * j + 2)};
                                int o1 = (coord + 1) % 3, o2 = (coord + 2) % 3;
                                wops[j] = {(int)(Pn + nt + j), src[o1], pm[o1], src[o2], pm[o2]};
                                dops[j] = {src[coord], (int)(Pn + nt + j), pm[coord], (int)j};
                                tc[j] = t[3 * j + coord];
                            }
                            h2d(dOps, wops.data(), nsel * sizeof(Op)); runCombine(dOps, nsel);
                            h2d(dTd, tc.data(), nsel * 8);
                            { PmatK<S> p1{dU, dUi, dLam, dRates, dTd, dPd, 1}; launch(p1, nsel * 4 * S, 64);
                              PmatK<S> p2{dU, dUi, dLam, dRates, dTd, dPd + (size_t)capD * 4 * S * S, 2}; launch(p2, nsel * 4 * S, 64); }
                            l0.assign(nsel, 0); g.assign(nsel, 0); h.assign(nsel, 0);
                            runDeriv(dops, l0, g, h);
                            for (long j = 0; j < nsel; j++) t[3 * j + coord] = newT(t[3 * j + coord], g[j], h[j], 1.0);
                            upT();
                        }
                        std::vector<EOp> fe(nsel);
                        for (long j = 0; j < nsel; j++) { const EOp& e = eops[sel[j]]; fe[j] = {e.a, (int)(PB + 3 * j), e.b, (int)(PB + 3 * j + 1), e.c, (int)(PB + 3 * j + 2)}; }
                        std::vector<double> fl(nsel, 0);
                        runEval(fe.data(), nsel, fl.data());
                        for (long j = 0; j < nsel;) {
                            long j2 = j; long bj = j; int ppi = cP[sel[j]];
                            for (; j2 < nsel && cP[sel[j2]] == ppi; j2++) if (fl[j2] > fl[bj]) bj = j2;
                            double gain = fl[bj] - base[ppi]; int c = sel[bj];
                            if (gain > thr) moves.push_back({pr[ppi].v, cX[c], pr[ppi].kind, gain, t[3 * bj], t[3 * bj + 1], t[3 * bj + 2], cF[c]});
                            j = j2;
                        }
                        tStage2 += now() - tS2;
                    }
                }
                i0 = i1;
            }
            first = false;
        });
        if (multi) {
            size_t i = 0;
            while (i < gP.size()) {
                int ppi = gP[i]; double best = -1e300; size_t bc = i; size_t j = i;
                for (; j < gP.size() && gP[j] == ppi; j++) if (gL[j] > best) { best = gL[j]; bc = j; }
                double gain = best - base[ppi];
                if (gain > thr) { double hx = bl[gX[bc]] * 0.5; moves.push_back({pr[ppi].v, gX[bc], pr[ppi].kind, gain, bl[pr[ppi].v], hx, hx, gF[bc]}); }
                i = j;
            }
        }
    }
    int actDist = getenv("TB_ACT") ? atoi(getenv("TB_ACT")) : 7;
    double distAlpha = 0.0, pertMinTime = 6.0, pertMaxTime = 25.0, pertFrac = 0.5, lastFullScan = 0, tSmooth6 = 0;
    long lastCands = 0, lastSel = 0, truncated = 0, radiusLimited = 0; double tStage2 = 0; long nChunks = 0; double lazyCut = 40.0, cutoff = 80.0; int thoroughRounds = 2, Rfull = 4;
    // apply a batch of non-conflicting moves; verify by full re-optimised likelihood; back off if worse.
    int applyMoves(std::vector<Move>& moves, double& curL, std::vector<int>* touched = nullptr) {
        std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) { return a.gain > b.gain; });
        std::vector<int> spar = par, sc0 = c0, sc1 = c1; std::vector<double> sbl = bl; int stop_ = top;
        long k = moves.size();
        std::vector<char> mark(N);
        while (k > 0) {
            std::fill(mark.begin(), mark.end(), 0);
            int na = 0; std::vector<int> appliedNodes, path;
            for (long i = 0; i < k; i++) {
                const Move& m = moves[i];
                int s = m.s, x = m.x;
                if (m.kind == 0) {
                    int p = par[s]; if (p <= 0) continue;
                    int c = sib(s), g = par[p], h = par[x];
                    if (mark[s] || mark[p] || mark[c] || mark[g] || mark[x] || mark[h]) continue;
                    if (!applyMove(s, x)) continue;
                    mark[s] = mark[p] = mark[c] = mark[g] = mark[x] = mark[h] = 1;
                    bl[s] = m.tx; if (m.nearUp) { bl[p] = m.ty; bl[x] = m.tz; } else { bl[x] = m.ty; bl[p] = m.tz; }
                    appliedNodes.push_back(s); appliedNodes.push_back(p); appliedNodes.push_back(c); appliedNodes.push_back(x);
                    if (g > 0) appliedNodes.push_back(g); if (h > 0) appliedNodes.push_back(h);
                } else {
                    // check marks along the path first
                    bool ok = !mark[s]; int q = x; int steps = 0;
                    while (ok && q != s) { if (q <= 0 || mark[q] || ++steps > N) { ok = false; break; } q = par[q]; }
                    if (!ok) continue;
                    if (mark[c0[s]] || mark[c1[s]]) continue;
                    if (!applyUpMove(s, x, &path)) continue;
                    mark[s] = 1; appliedNodes.push_back(s);
                    for (int u : path) { mark[u] = 1; appliedNodes.push_back(u); }
                    int u1 = c0[s] == x ? c1[s] : c0[s];
                    bl[s] = m.tx; bl[u1] = m.ty; bl[x] = m.tz;
                }
                na++;
            }
            if (!na) break;
            rebuildOrder();
            double L = smooth(3);
            if (L > curL + 1e-3) {
                curL = L;
                if (touched) *touched = appliedNodes;
                return na;
            }
            LOG("  batch of %d moves rejected (lnL %.3f < %.3f), backing off", na, L, curL);
            par = spar; c0 = sc0; c1 = sc1; bl = sbl; top = stop_;
            rebuildOrder();
            k = na <= 1 ? 0 : std::max<long>(1, na / 4);
        }
        par = spar; c0 = sc0; c1 = sc1; bl = sbl; top = stop_;
        rebuildOrder();
        return 0;
    }
    // nodes within tree distance dist of any seed node
    void markNear(const std::vector<int>& seeds, int dist, std::vector<char>& act) {
        act.assign(N, 0);
        std::vector<int> cur = seeds, nxt;
        for (int v : cur) act[v] = 1;
        for (int dd = 0; dd < dist; dd++) {
            nxt.clear();
            for (int v : cur) {
                int nb[3] = {par[v], v >= n ? c0[v] : -1, v >= n ? c1[v] : -1};
                if (v == 0) { nb[0] = top; }
                for (int q = 0; q < 3; q++) { int u = nb[q]; if (u >= 0 && !act[u]) { act[u] = 1; nxt.push_back(u); } }
            }
            cur.swap(nxt);
        }
    }
    // ---- I/O
    void writeNewick(const char* path) {
        std::string out;
        out.reserve((size_t)n * 40);
        char buf[64];
        // iterative post-order emit
        struct Fr { int v; int st; };
        std::vector<Fr> stk;
        auto emitLeaf = [&](int v) { out += names[v]; snprintf(buf, sizeof buf, ":%.8f", bl[v]); out += buf; };
        out += "(";
        out += names[0]; snprintf(buf, sizeof buf, ":%.8f", bl[top]); out += buf;
        int kids[2] = {c0[top], c1[top]};
        for (int q = 0; q < 2; q++) {
            out += ",";
            stk.push_back({kids[q], 0});
            while (!stk.empty()) {
                Fr& f = stk.back(); int v = f.v;
                if (v < n) { emitLeaf(v); stk.pop_back(); continue; }
                if (f.st == 0) { out += "("; f.st = 1; stk.push_back({c0[v], 0}); }
                else if (f.st == 1) { out += ","; f.st = 2; stk.push_back({c1[v], 0}); }
                else { snprintf(buf, sizeof buf, "):%.8f", bl[v]); out += buf; stk.pop_back(); }
            }
        }
        out += ");\n";
        // write to a temporary file and rename, so the output path always holds a complete tree
        std::string tmp = std::string(path) + ".tmp";
        FILE* fo = fopen(tmp.c_str(), "w");
        if (fo) {
            size_t wr = fwrite(out.data(), 1, out.size(), fo);
            bool ok = (wr == out.size()); ok = (fclose(fo) == 0) && ok;
            if (ok && rename(tmp.c_str(), path) == 0) return;
        }
        fo = fopen(path, "w");
        if (!fo) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
        fwrite(out.data(), 1, out.size(), fo); fclose(fo);
    }
    void buildStartTree(const std::vector<unsigned char>& raw, long L) {
        std::vector<float> D((size_t)n * n);
        computeDist(raw.data(), n, L, S, D.data(), getenv("TB_DALPHA") ? atof(getenv("TB_DALPHA")) : distAlpha, getenv("TB_DCAP") ? atof(getenv("TB_DCAP")) : 4.0);
        LOG("distance matrix done");
        std::vector<int> ea, eb; std::vector<double> el;
        njTree(n, D.data(), ea, eb, el);
        LOG("neighbor joining done");
        std::vector<std::vector<std::pair<int, double>>> adj(N);
        for (size_t i = 0; i < ea.size(); i++) { adj[ea[i]].push_back({eb[i], el[i]}); adj[eb[i]].push_back({ea[i], el[i]}); }
        orient(adj);
    }
    void orient(std::vector<std::vector<std::pair<int, double>>>& adj) {
        par.assign(N, -1); c0.assign(N, -1); c1.assign(N, -1); bl.assign(N, 0.1);
        std::vector<int> st; st.push_back(0);
        std::vector<char> seen(N, 0); seen[0] = 1;
        while (!st.empty()) {
            int v = st.back(); st.pop_back();
            for (auto& e : adj[v]) {
                int u = e.first; if (seen[u]) continue; seen[u] = 1;
                par[u] = v; bl[u] = std::min(BLMAX, std::max(1e-4, e.second));
                if (c0[v] < 0) c0[v] = u; else c1[v] = u;
                st.push_back(u);
            }
        }
        top = c0[0];
    }
    // dev/diagnostic: read a binary Newick tree as the starting topology (TB_START)
    bool readStartTree(const char* path) {
        FILE* f = fopen(path, "rb"); if (!f) return false;
        std::string s; char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k); fclose(f);
        std::vector<std::vector<std::pair<int, double>>> adj(N + 2);
        std::vector<int> stk; int next = n; size_t i = 0;
        std::vector<std::vector<int>> kids(N + 2); std::vector<double> len(N + 2, 0.1);
        auto readLen = [&](int v) { if (i < s.size() && s[i] == ':') { i++; size_t j = i; while (j < s.size() && s[j] != ',' && s[j] != ')' && s[j] != ';') j++; len[v] = atof(s.substr(i, j - i).c_str()); i = j; } };
        std::vector<int> open_;
        int root = -1;
        while (i < s.size()) {
            char ch = s[i];
            if (ch == '(') { if (next >= N + 2) return false; open_.push_back(next++); i++; }
            else if (ch == ',') i++;
            else if (ch == ')') { int v = open_.back(); open_.pop_back(); i++; while (i < s.size() && s[i] != ':' && s[i] != ',' && s[i] != ')' && s[i] != ';') i++; readLen(v); if (!open_.empty()) kids[open_.back()].push_back(v); else root = v; }
            else if (ch == ';' || isspace((unsigned char)ch)) i++;
            else { size_t j = i; while (j < s.size() && s[j] != ':' && s[j] != ',' && s[j] != ')') j++; std::string nm = s.substr(i, j - i); i = j;
                int v = -1; for (int q = 0; q < n; q++) if (names[q] == nm) { v = q; break; }
                if (v < 0 || open_.empty()) return false; readLen(v); kids[open_.back()].push_back(v); }
        }
        if (root < 0) return false;
        // collapse a bifurcating root
        std::vector<int> id(N + 2, -1); int cnt = n;
        for (int v = 0; v < n; v++) id[v] = v;
        for (int v = n; v < next; v++) { if (v == root && kids[v].size() == 2) continue; id[v] = cnt++; }
        if (cnt != N) return false;
        std::vector<std::vector<std::pair<int, double>>> a2(N);
        for (int v = n; v < next; v++) {
            if (v == root && kids[v].size() == 2) { int a = kids[v][0], b = kids[v][1]; double l = len[a] + len[b]; a2[id[a]].push_back({id[b], l}); a2[id[b]].push_back({id[a], l}); continue; }
            for (int c : kids[v]) { a2[id[v]].push_back({id[c], len[c]}); a2[id[c]].push_back({id[v], len[c]}); }
        }
        for (int v = n; v < N; v++) if (a2[v].size() != 3) return false;
        orient(a2);
        return true;
    }

    void run(const std::vector<std::string>& nm, const std::vector<unsigned char>& raw, long L, const char* outPath) {
        names = nm; n = (int)nm.size(); N = 2 * n - 2;
        // pattern compression
        {
            std::vector<unsigned char> col((size_t)L * n);
            #pragma omp parallel for schedule(static)
            for (long j = 0; j < L; j++) for (int i = 0; i < n; i++) col[(size_t)j * n + i] = raw[(size_t)i * L + j];
            std::vector<long> idx(L); std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](long a, long b) { int c = memcmp(&col[(size_t)a * n], &col[(size_t)b * n], n); return c < 0 || (c == 0 && a < b); });
            std::vector<long> rep;
            for (long q = 0; q < L; q++) {
                if (q > 0 && memcmp(&col[(size_t)idx[q] * n], &col[(size_t)idx[q - 1] * n], n) == 0) { w.back() += 1; continue; }
                rep.push_back(idx[q]); w.push_back(1);
            }
            npat = rep.size();
            tipc.resize((size_t)n * npat);
            for (long q = 0; q < npat; q++) for (int i = 0; i < n; i++) tipc[(size_t)i * npat + q] = col[(size_t)rep[q] * n + i];
        }
        LOG("%d taxa, %ld sites, %ld patterns, %s", n, L, npat, S == 4 ? "DNA (GTR+G4)" : "protein (LG+F+G4)");
        // empirical frequencies
        {
            double cnt[S]; for (int s = 0; s < S; s++) cnt[s] = 1.0;
            for (int i = 0; i < n; i++) for (long q = 0; q < npat; q++) { int c = tipc[(size_t)i * npat + q]; if (c < S) cnt[c] += w[q]; }
            double tot = 0; for (int s = 0; s < S; s++) tot += cnt[s];
            for (int s = 0; s < S; s++) freq[s] = cnt[s] / tot;
        }
        exch.assign(S * S, 1.0);
        if (S == 20) { int k = 0; for (int i = 1; i < 20; i++) for (int j = 0; j < i; j++) { exch[i * S + j] = exch[j * S + i] = LG_EXCH[k++]; } }
        buildStartTree(raw, L);
        if (getenv("TB_START")) { if (readStartTree(getenv("TB_START"))) LOG("using start tree from TB_START"); else { LOG("failed to read TB_START tree"); exit(5); } }
        writeNewick(outPath);   // safety: a valid (NJ) tree is on disk before any GPU work
        initDevice(5);
        setModel();
        rebuildOrder();
        double L0 = lnL();
        LOG("initial lnL %.3f", L0);
        double curL = smooth(6);
        LOG("after branch smoothing lnL %.3f", curL);
        curL = optModel(curL);
        curL = smooth(4);
        curL = optModel(curL);
        curL = smooth(3);
        LOG("after model+smoothing lnL %.3f", curL);
        writeNewick(outPath);   // safety: a valid tree is on disk early

        int R = getenv("TB_R0") ? atoi(getenv("TB_R0")) : 8;
        int Rmax = getenv("TB_RMAX") ? atoi(getenv("TB_RMAX")) : 64;
        if (getenv("TB_CUT")) cutoff = atof(getenv("TB_CUT"));
        if (getenv("TB_RFULL")) Rfull = atoi(getenv("TB_RFULL"));
        if (nblk > 1) { R = std::min(R, 5); Rmax = R; }   // pattern-block mode: lazy scoring only, fixed small radius
        int K = getenv("TB_K") ? atoi(getenv("TB_K")) : 6;
        if (!g_gpu) { R = 3; Rmax = 3; K = 1; }
        while (R > 2 && (8L << R) > T) R--;
        if (Rfull > R) Rfull = R;
        int maxRounds = getenv("TB_ROUNDS") ? atoi(getenv("TB_ROUNDS")) : 3000;
        int sinceModel = 0; bool fullScan = true; long prevFullCands = -1;
        std::vector<char> active; std::vector<int> touched;
        int roundNo = 0;
        auto searchLoop = [&]() {
        fullScan = true; prevFullCands = -1;
        for (; roundNo < maxRounds;) {
            int round = ++roundNo;
            if (now() - T0 > timeLimit) { LOG("time limit reached, stopping search"); break; }
            double t1 = now();
            std::vector<Move> moves;
            sprScan(R, K, moves, 0.05, fullScan ? nullptr : &active);
            double t2 = now();
            if (fullScan) lastFullScan = t2 - t1;
            double before = curL; size_t nm_ = moves.size();
            touched.clear();
            int na = applyMoves(moves, curL, &touched);
            LOG("round %d: radius %d%s, %ld candidates (%ld thorough), %zu improving, %d applied, lnL %.3f (+%.3f), scan %.2fs (thorough %.2fs, %ld chunks) apply %.2fs", round, R, fullScan ? " full" : "", lastCands, lastSel, nm_, na, curL, curL - before, t2 - t1, tStage2, nChunks, now() - t2);
            if (na == 0) {
                if (!fullScan) { fullScan = true; continue; }
                if (R >= Rmax) break;
                if (radiusLimited == 0) break;           // no traversal was stopped by the radius: a larger one adds nothing
                if (prevFullCands == lastCands) break;   // larger radius added no candidates: cutoff stops everything
                prevFullCands = lastCands;
                R = std::min(Rmax, R < 8 ? 8 : R + R / 2); fullScan = true;
                continue;
            }
            writeNewick(outPath);
            markNear(touched, std::min(R + 2, actDist), active); fullScan = false;
            if (++sinceModel >= 6) { curL = optModel(curL); curL = smooth(2); sinceModel = 0; }
        }
        };
        searchLoop();
        {
            double b4 = curL;
            curL = optModel(curL);
            { double ts = now(); curL = smooth(6, 0.01); tSmooth6 = now() - ts; }
            writeNewick(outPath);
            if (curL - b4 > std::max(1.0, 2e-6 * fabs(curL)) && maxRounds > 0 && now() - T0 < timeLimit) {   // model moved: polish the topology once more
                R = std::min(R, 8); Rmax = R;
                searchLoop();
                curL = optModel(curL);
                curL = smooth(4, 0.01);
                writeNewick(outPath);
            }
        }
        // ---- stochastic phase: random-NNI perturbation + local SPR hill climbing, accepted only if lnL improves
        {
            double tSearch = now() - T0;
            double pBudget = getenv("TB_PTIME") ? atof(getenv("TB_PTIME")) : std::min(pertMaxTime, std::max(pertMinTime, pertFrac * tSearch));
            if (!getenv("TB_PTIME") && n > 4000) pBudget = 0;
            int maxIter = getenv("TB_PITER") ? atoi(getenv("TB_PITER")) : 1000;
            int maxFail = getenv("TB_PFAIL") ? atoi(getenv("TB_PFAIL")) : 40;
            double pfrac = getenv("TB_PFRAC") ? atof(getenv("TB_PFRAC")) : 0.02;
            int Rp = std::min(R, 5);
            unsigned long long rs = 0x9E3779B97F4A7C15ULL;
            auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
            double tP0 = now(); int fails = 0, succ = 0, iters = 0; double lastIter = 0;
            if (!getenv("TB_PTIME") && 5.0 * (2.0 * lastFullScan + 0.2 * tSmooth6) > pBudget) { maxIter = 0; LOG("stochastic phase skipped (iterations too costly for this data size)"); }
            std::vector<char> mark(N);
            for (int iter = 0; iter < maxIter && fails < maxFail; iter++) {
                double el = now() - tP0;
                if (el + lastIter > pBudget || now() - T0 > timeLimit) break;
                double ti = now();
                std::vector<int> spar = par, sc0 = c0, sc1 = c1; std::vector<double> sbl = bl; int stop_ = top;
                int m = std::max(3, (int)(pfrac * (n - 3)));
                std::fill(mark.begin(), mark.end(), 0);
                touched.clear();
                for (int q = 0, tries = 0; q < m && tries < 20 * m; tries++) {
                    int v = n + (int)(rnd() % (unsigned long long)(n - 2));
                    int pp = par[v]; if (pp <= 0) continue;
                    int c = (rnd() & 1) ? c0[v] : c1[v]; int sb = sib(v);
                    if (mark[v] || mark[pp] || mark[c] || mark[sb]) continue;
                    // NNI: swap child c of v with the sibling of v
                    replaceChild(v, c, sb); replaceChild(pp, sb, c); par[sb] = v; par[c] = pp;
                    mark[v] = mark[pp] = mark[c] = mark[sb] = 1;
                    touched.push_back(v); touched.push_back(pp); touched.push_back(c); touched.push_back(sb);
                    q++;
                }
                rebuildOrder();
                double L = smooth(2);
                markNear(touched, Rp + 2, active);
                for (int rr = 0; rr < 40; rr++) {
                    std::vector<Move> moves;
                    sprScan(Rp, K, moves, 0.05, &active);
                    if (moves.empty()) break;
                    touched.clear();
                    int na = applyMoves(moves, L, &touched);
                    if (!na) break;
                    markNear(touched, Rp + 2, active);
                }
                L = smooth(3, 0.01);
                iters++;
                if (L > curL + 0.01) { LOG("perturbation %d: lnL %.3f (+%.3f) accepted", iter + 1, L, L - curL); curL = L; fails = 0; succ++; writeNewick(outPath); }
                else { par = spar; c0 = sc0; c1 = sc1; bl = sbl; top = stop_; rebuildOrder(); fails++; }
                lastIter = now() - ti;
            }
            LOG("stochastic phase: %d iterations, %d accepted, %.1fs, lnL %.3f", iters, succ, now() - tP0, curL);
        }
        curL = optModel(curL);
        curL = smooth(12, 0.005);
        LOG("final lnL %.3f, kernel ops %ld", curL, nKernelOps);
        writeNewick(outPath);
    }
};

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    T0 = now();
    if (argc < 3) { fprintf(stderr, "usage: %s msa.fasta out.nwk [threads]\n", argv[0]); return 1; }
    int threads = argc > 3 ? atoi(argv[3]) : 1; if (threads < 1) threads = 1;
    omp_set_num_threads(threads);
    // read FASTA
    std::vector<std::string> names, seqs;
    {
        FILE* f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
        std::string data; char buf[1 << 16]; size_t k;
        while ((k = fread(buf, 1, sizeof buf, f)) > 0) data.append(buf, k);
        fclose(f);
        size_t pos = 0;
        while (pos < data.size()) {
            size_t e = data.find('\n', pos); if (e == std::string::npos) e = data.size();
            if (e > pos) {
                if (data[pos] == '>') {
                    size_t a = pos + 1, b = a;
                    while (b < e && !isspace((unsigned char)data[b])) b++;
                    names.push_back(data.substr(a, b - a)); seqs.emplace_back();
                } else if (!seqs.empty()) {
                    for (size_t i = pos; i < e; i++) { char ch = data[i]; if (!isspace((unsigned char)ch)) seqs.back().push_back(ch); }
                }
            }
            pos = e + 1;
        }
    }
    int n = (int)names.size();
    if (n < 4) {
        FILE* fo = fopen(argv[2], "w"); if (!fo) return 2;
        fprintf(fo, "("); for (int i = 0; i < n; i++) fprintf(fo, "%s%s:0.1", i ? "," : "", names[i].c_str()); fprintf(fo, ");\n"); fclose(fo); return 0;
    }
    size_t L = 0; for (auto& s : seqs) L = std::max(L, s.size());
    for (auto& s : seqs) s.resize(L, '-');
    // data type detection
    long nuc = 0, letters = 0;
    for (auto& s : seqs) for (char ch : s) {
        char u = toupper(ch);
        if (u >= 'A' && u <= 'Z') { letters++; if (u == 'A' || u == 'C' || u == 'G' || u == 'T' || u == 'U' || u == 'N') nuc++; }
    }
    bool dna = letters == 0 || (double)nuc / letters > 0.9;
    std::vector<unsigned char> raw((size_t)n * L);
    if (dna) {
        unsigned char map[256]; memset(map, 4 + 15, sizeof map);
        auto setm = [&](char ch, int mask) { int code = (mask == 1) ? 0 : (mask == 2) ? 1 : (mask == 4) ? 2 : (mask == 8) ? 3 : 4 + mask; map[(unsigned char)ch] = code; map[(unsigned char)tolower(ch)] = code; };
        setm('A', 1); setm('C', 2); setm('G', 4); setm('T', 8); setm('U', 8); setm('R', 5); setm('Y', 10); setm('S', 6); setm('W', 9);
        setm('K', 12); setm('M', 3); setm('B', 14); setm('D', 13); setm('H', 11); setm('V', 7);
        for (int i = 0; i < n; i++) for (size_t j = 0; j < L; j++) raw[(size_t)i * L + j] = map[(unsigned char)seqs[i][j]];
    } else {
        unsigned char map[256]; memset(map, 20, sizeof map);
        const char* aa = "ARNDCQEGHILKMFPSTWYV";
        for (int i = 0; i < 20; i++) { map[(unsigned char)aa[i]] = i; map[(unsigned char)tolower(aa[i])] = i; }
        map['B'] = map['b'] = 21; map['Z'] = map['z'] = 22; map['J'] = map['j'] = 23;
        for (int i = 0; i < n; i++) for (size_t j = 0; j < L; j++) raw[(size_t)i * L + j] = map[(unsigned char)seqs[i][j]];
    }
    seqs.clear(); seqs.shrink_to_fit();
#ifndef NO_CUDA
    if (!getenv("TB_NOGPU")) {
        int cnt = 0;
        if (cudaGetDeviceCount(&cnt) == cudaSuccess && cnt > 0 && cudaSetDevice(0) == cudaSuccess) {
            size_t fr, tot;
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) g_gpu = true;
        }
        if (!g_gpu) fprintf(stderr, "warning: no usable CUDA device, falling back to CPU kernels\n");
    }
#endif
    double tl = getenv("TB_TIME_LIMIT") ? atof(getenv("TB_TIME_LIMIT")) : (n <= 2500 ? 2400.0 : 4.0 * 3600);
    if (dna) { Engine<4>* e = new Engine<4>(); e->timeLimit = tl; e->run(names, raw, (long)L, argv[2]); }
    else { Engine<20>* e = new Engine<20>(); e->timeLimit = tl; e->run(names, raw, (long)L, argv[2]); }
    LOG("done");
    return 0;
}
