// CanopyML-GPU: host-side (CPU) helpers: pairwise distances and neighbor joining.
// Written from scratch for this tool. Compiled with g++ (function multiversioning for AVX2).
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfloat>
#include <cstdlib>
#include <omp.h>

#if defined(__x86_64__) && !defined(NO_CLONES)
#define MV __attribute__((target_clones("avx2", "default")))
#else
#define MV
#endif

MV static void pairCount(const unsigned char* a, const unsigned char* b, long L, int S, long& cnt, long& diff) {
    long c = 0, d = 0;
    const unsigned char s = (unsigned char)S;
    for (long k0 = 0; k0 < L; k0 += 128) {
        long k1 = k0 + 128 < L ? k0 + 128 : L;
        unsigned char cc = 0, dd = 0;
        for (long k = k0; k < k1; k++) {
            unsigned char v = (unsigned char)((a[k] < s) & (b[k] < s));
            cc += v;
            dd += (unsigned char)(v & (a[k] != b[k]));
        }
        c += cc; d += dd;
    }
    cnt = c; diff = d;
}

// codes: n x L (row-major), states < S are unambiguous. D: n x n float.
// alpha > 0: gamma-corrected distance d = b*alpha*((1-p/b)^(-1/alpha) - 1); alpha <= 0: d = -b ln(1-p/b).
void computeDist(const unsigned char* codes, int n, long L, int S, float* D, double alpha, double dcap) {
    const double b = (S - 1.0) / S;
    const double pcap = b * 0.98;
    const float dmax = (float)dcap;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) {
        D[(size_t)i * n + i] = 0;
        for (int j = 0; j < i; j++) {
            long cnt, diff;
            pairCount(codes + (size_t)i * L, codes + (size_t)j * L, L, S, cnt, diff);
            float d;
            if (cnt <= 0) d = dmax;
            else {
                double p = (double)diff / cnt;
                // small-sample shrink for tiny overlaps
                if (p >= pcap) d = dmax;
                else {
                    double dd = alpha > 0 ? b * alpha * (pow(1.0 - p / b, -1.0 / alpha) - 1.0) : -b * log(1.0 - p / b);
                    d = dd > dcap ? dmax : (float)dd;
                }
            }
            D[(size_t)i * n + j] = d;
            D[(size_t)j * n + i] = d;
        }
    }
}

MV static float rowMin(const float* row, const float* Rf, float fm2, int cnt) {
    float rmin = FLT_MAX;
    for (int j = 0; j < cnt; j++) {
        float q = fm2 * row[j] - Rf[j];
        rmin = q < rmin ? q : rmin;
    }
    return rmin;
}

// Neighbor joining (Saitou & Nei 1987; Studier & Keppler 1988 formulation), exact, O(n^2) memory.
// Row minima of the Q criterion are cached together with a lower bound that stays valid over later
// iterations: the term (m-2) d_ij - R_j can drop by at most max_j d_ij per join (R_j never increases), so a row
// only has to be rescanned when its bound falls below the current best pair. Worst case O(n^3), typically far less.
// Output: edges (child, parent, length). Internal nodes are numbered n..2n-3.
void njTree(int n, float* D, std::vector<int>& ea, std::vector<int>& eb, std::vector<double>& el) {
    std::vector<int> id(n);
    std::vector<double> R(n);
    std::vector<float> Rf(n), cmin(n, 0.f), rmax(n, 0.f), lb(n);
    std::vector<int> stamp(n, -1);
    std::vector<char> force(n, 1);
    for (int i = 0; i < n; i++) id[i] = i;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        double s = 0; float mx = 0; const float* row = D + (size_t)i * n;
        for (int j = 0; j < n; j++) { s += row[j]; mx = row[j] > mx ? row[j] : mx; }
        R[i] = s; rmax[i] = mx;
    }
    int m = n, next = n, iter = 0;
    int newCol[2] = {-1, -1};
    std::vector<int> todo;
    long rescans = 0;
    while (m > 3) {
        for (int i = 0; i < m; i++) Rf[i] = (float)R[i];
        float fm2 = (float)(m - 2);
        // account for columns that changed in the previous join
        for (int q = 0; q < 2; q++) {
            int c = newCol[q]; if (c < 0 || c >= m) continue;
            for (int k = c + 1; k < m; k++) {
                if (force[k]) continue;
                float t = fm2 * D[(size_t)k * n + c] - Rf[c] + (float)(iter - stamp[k]) * rmax[k];
                if (t < cmin[k]) cmin[k] = t;
            }
        }
        // lower bounds
        float bestLB = FLT_MAX; int cand = -1;
        for (int i = 1; i < m; i++) {
            lb[i] = force[i] ? -FLT_MAX : cmin[i] - (float)(iter - stamp[i]) * rmax[i] - Rf[i];
            if (lb[i] < bestLB || cand < 0) { bestLB = lb[i]; cand = i; }
        }
        cmin[cand] = rowMin(D + (size_t)cand * n, Rf.data(), fm2, cand); stamp[cand] = iter; force[cand] = 0;
        float qbest = cmin[cand] - Rf[cand]; int bi = cand;
        float slack = 1e-4f * fabsf(qbest) + 1e-3f;
        todo.clear();
        for (int i = 1; i < m; i++) if (i != cand && lb[i] <= qbest + slack) todo.push_back(i);
        rescans += (long)todo.size() + 1;
        long nt = (long)todo.size();
        if (nt > 16) {
            #pragma omp parallel for schedule(dynamic, 8)
            for (long q = 0; q < nt; q++) { int i = todo[q]; cmin[i] = rowMin(D + (size_t)i * n, Rf.data(), fm2, i); }
        } else {
            for (long q = 0; q < nt; q++) { int i = todo[q]; cmin[i] = rowMin(D + (size_t)i * n, Rf.data(), fm2, i); }
        }
        for (long q = 0; q < nt; q++) {
            int i = todo[q]; stamp[i] = iter; force[i] = 0;
            float qv = cmin[i] - Rf[i];
            if (qv < qbest || (qv == qbest && i < bi)) { qbest = qv; bi = i; }
        }
        int bj = 0; {
            const float* row = D + (size_t)bi * n; float best = FLT_MAX;
            for (int j = 0; j < bi; j++) { float q = fm2 * row[j] - Rf[j]; if (q < best) { best = q; bj = j; } }
        }
        int i = bi, j = bj;
        double dij = D[(size_t)i * n + j];
        double li = 0.5 * dij + (R[i] - R[j]) / (2.0 * (m - 2));
        double lj = dij - li;
        if (li < 0) { li = 0; lj = dij; }
        if (lj < 0) { lj = 0; li = dij; }
        int u = next++;
        ea.push_back(id[i]); eb.push_back(u); el.push_back(li);
        ea.push_back(id[j]); eb.push_back(u); el.push_back(lj);
        float* ri = D + (size_t)i * n; float* rj = D + (size_t)j * n;
        double Ru = 0;
        for (int k = 0; k < m; k++) {
            if (k == i || k == j) continue;
            double duk = 0.5 * ((double)ri[k] + rj[k] - dij);
            if (duk < 0) duk = 0;
            R[k] += duk - ri[k] - rj[k];
            rj[k] = (float)duk; D[(size_t)k * n + j] = (float)duk;
            Ru += duk;
        }
        R[j] = Ru; rj[j] = 0; id[j] = u;
        rmax[j] = rmax[i] > rmax[j] ? rmax[i] : rmax[j];
        force[j] = 1;
        int last = m - 1;
        newCol[0] = j; newCol[1] = -1;
        if (i != last) {
            float* rl = D + (size_t)last * n;
            for (int k = 0; k < m; k++) ri[k] = rl[k];
            for (int k = 0; k < m; k++) D[(size_t)k * n + i] = D[(size_t)k * n + last];
            ri[i] = 0; R[i] = R[last]; id[i] = id[last];
            cmin[i] = cmin[last]; stamp[i] = stamp[last]; rmax[i] = rmax[last]; force[i] = force[last];
            newCol[1] = i;
        }
        m--; iter++;
    }
    if (getenv("TB_DEBUG")) fprintf(stderr, "  debug: NJ row rescans %ld (naive %ld)\n", rescans, (long)n * n / 2);
    // final three
    int u = next++;
    double dab = D[0 * (size_t)n + 1], dac = D[0 * (size_t)n + 2], dbc = D[1 * (size_t)n + 2];
    double la = 0.5 * (dab + dac - dbc), lb_ = 0.5 * (dab + dbc - dac), lc = 0.5 * (dac + dbc - dab);
    if (la < 0) la = 0; if (lb_ < 0) lb_ = 0; if (lc < 0) lc = 0;
    ea.push_back(id[0]); eb.push_back(u); el.push_back(la);
    ea.push_back(id[1]); eb.push_back(u); el.push_back(lb_);
    ea.push_back(id[2]); eb.push_back(u); el.push_back(lc);
}
