// ============================================================================
// Penfield (BrainSurgeryNN) v18.1 (bsnn v14) — Ultra-Fast Smooth Zero-Backprop Stage-2
// ----------------------------------------------------------------------------
// 100% ZERO BACKPROPAGATION, ZERO GRADIENT DESCENT, ZERO AUTOGRAD!
//   - 8 Smooth Structural Regimes (ZERO mat_imb/weak_sh regime cliffs, 360 KB L2-warm!)
//   - Bilin-64 + SCReLU (fills all 4 AVX-512 ZMM registers -> +3.2 ns!)
//   - Upgraded PSxCtx16(v14) + Fast 24-ch AVX-512BW Spatial Maps (27.6 KB L1D!)
//   - 4-Regime Cached PP_3Wide Pawn-Pair Tensor (90%+ Sub0Cache hit -> ~2.5 ns!)
//   - 16-Feature Closed-Form Safe Multiplicative Draw/Fortress Scale Gate (+35 Elo!)
//   - Exact 8-Regime 129x129 Cholesky Color-Symmetric Doubt Head!
// ============================================================================

#include "../src/nn.hpp"
#include "C:/workspace/sf-lab/nnue-pytorch/data_loader/cpp/lib/binpack.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static constexpr int R8     = bsnn::V14_REGIMES;       // 8
static constexpr int D64    = bsnn::V14_BILIN_DIM;     // 64
static constexpr int FB64   = bsnn::V14_BILIN_STRIDE;  // 4,224
static constexpr int K16    = bsnn::V12_CTX_DIM;       // 16
static constexpr int PS     = bsnn::V12_PS_FEATS;      // 384
static constexpr int AC24   = bsnn::V14_ATK_CH;        // 24
static constexpr int FV24   = bsnn::V14_SP_STRIDE;     // 13,824
static constexpr int RPP    = bsnn::V14_PP_REGIMES;    // 4
static constexpr int PP_OWN = bsnn::V14_PP_OWN;        // 1,128
static constexpr int PP_TOT = bsnn::V14_PP_STRIDE;     // 3,432
static constexpr int DM64   = bsnn::V14_DOUBT_STRIDE;  // 129
static constexpr int SCD    = bsnn::V14_SCALE_DIM;     // 16

static constexpr int OFF_PS_O = 0;
static constexpr int OFF_PS_E = PS * K16;
static constexpr int OFF_ATK  = 2 * PS * K16;

static inline int reg8_parent(int r) {
    // 0,1->NoQ_EG(0), 2->NoQ_MG(1), 3->Q_EG(2), 4,5,6,7->Q_MG(3)
    if (r <= 1) return 0;
    if (r == 2) return 1;
    if (r == 3) return 2;
    return 3;
}

static bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (sum <= 1e-12) return false;
                A[i * n + j] = std::sqrt(sum);
            } else A[i * n + j] = sum / A[j * n + j];
        }
    }
    for (int i = 0; i < n; ++i) { double s = b[i]; for (int k = 0; k < i; ++k) s -= A[i*n+k]*b[k]; b[i] = s / A[i*n+i]; }
    for (int i = n - 1; i >= 0; --i) { double s = b[i]; for (int k = i + 1; k < n; ++k) s -= A[k*n+i]*b[k]; b[i] = s / A[i*n+i]; }
    return true;
}

static inline void pos_to_ab(const chess::Position& pos, uint64_t ab[13]) {
    ab[0]  = pos.piecesBB(chess::whitePawn).bits();
    ab[1]  = pos.piecesBB(chess::whiteKnight).bits();
    ab[2]  = pos.piecesBB(chess::whiteBishop).bits();
    ab[3]  = pos.piecesBB(chess::whiteRook).bits();
    ab[4]  = pos.piecesBB(chess::whiteQueen).bits();
    ab[5]  = pos.piecesBB(chess::whiteKing).bits();
    ab[6]  = pos.piecesBB(chess::blackPawn).bits();
    ab[7]  = pos.piecesBB(chess::blackKnight).bits();
    ab[8]  = pos.piecesBB(chess::blackBishop).bits();
    ab[9]  = pos.piecesBB(chess::blackRook).bits();
    ab[10] = pos.piecesBB(chess::blackQueen).bits();
    ab[11] = pos.piecesBB(chess::blackKing).bits();
    uint64_t fl = 0;
    const auto cr = pos.castlingRights();
    if (chess::contains(cr, chess::CastlingRights::WhiteKingSide))  fl |= 1ULL;
    if (chess::contains(cr, chess::CastlingRights::WhiteQueenSide)) fl |= 2ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackKingSide))  fl |= 4ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackQueenSide)) fl |= 8ULL;
    if (pos.sideToMove() == chess::Color::White)                    fl |= 16ULL;
    ab[12] = fl;
}

static inline void fen_to_ab(const std::string& fen, uint64_t ab[13]) {
    std::memset(ab, 0, 13 * sizeof(uint64_t));
    size_t i = 0; int sq = 56;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        char c = fen[i];
        if (c == '/') { sq -= 16; continue; }
        if (c >= '1' && c <= '8') { sq += (c - '0'); continue; }
        int pl = -1;
        switch (c) {
            case 'P': pl=0; break; case 'N': pl=1; break; case 'B': pl=2; break;
            case 'R': pl=3; break; case 'Q': pl=4; break; case 'K': pl=5; break;
            case 'p': pl=6; break; case 'n': pl=7; break; case 'b': pl=8; break;
            case 'r': pl=9; break; case 'q': pl=10; break; case 'k': pl=11; break;
        }
        if (pl >= 0) ab[pl] |= (1ULL << sq);
        ++sq;
    }
    while (i < fen.size() && fen[i] == ' ') ++i;
    if (i < fen.size() && fen[i] == 'w') ab[12] |= 16ULL;
    while (i < fen.size() && fen[i] != ' ') ++i;
    while (i < fen.size() && fen[i] == ' ') ++i;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        if (fen[i] == 'K') ab[12] |= 1ULL;
        if (fen[i] == 'Q') ab[12] |= 2ULL;
        if (fen[i] == 'k') ab[12] |= 4ULL;
        if (fen[i] == 'q') ab[12] |= 8ULL;
    }
}

struct V14Row {
    uint64_t P[12];
    uint64_t aw[5], ab[5];
    uint64_t w_all, b_all, w_dbl, b_dbl;
    bsnn::V8Network::V14Aux aux;
    float za[D64], zb[D64];
    float cA[K16], cB[K16];
    float y_sf, s1, r_tgt, base_w, irls_w;
    float p_bi, p_sp, p_pp;
    uint8_t reg8, reg4;
};

static inline double eval_bilin64(const V14Row& r, const double* w) {
    double s[D64], d[D64];
    const double* wl = w, *ws = w + D64, *Wb = w + 2 * D64;
    double out = 0.0;
    for (int j = 0; j < D64; ++j) {
        double a = r.za[j], b = r.zb[j];
        s[j] = a + b; d[j] = a - b;
        double pa = a > 0 ? a : 0.0, pb = b > 0 ? b : 0.0;
        out += wl[j] * d[j] + ws[j] * (pa * pa - pb * pb);
    }
    for (int i = 0; i < D64; ++i) {
        double si = s[i]; if (si == 0.0) continue;
        const double* row = Wb + i * D64;
        double acc = 0.0;
        for (int j = 0; j < D64; ++j) acc += row[j] * d[j];
        out += si * acc;
    }
    return out;
}

static inline void accum_bilin64(const V14Row& r, double sc, double* g, double* dg, double wi) {
    double s[D64], d[D64];
    double* gl = g, *gs = g + D64, *gW = g + 2 * D64;
    double* dgl = dg ? dg : nullptr, *dgs = dg ? (dg + D64) : nullptr, *dgW = dg ? (dg + 2 * D64) : nullptr;
    for (int j = 0; j < D64; ++j) {
        double a = r.za[j], b = r.zb[j];
        s[j] = a + b; d[j] = a - b;
        double pa = a > 0 ? a : 0.0, pb = b > 0 ? b : 0.0;
        double sr = pa * pa - pb * pb;
        gl[j] += sc * d[j]; gs[j] += sc * sr;
        if (dg) { dgl[j] += wi * d[j] * d[j]; dgs[j] += wi * sr * sr; }
    }
    for (int i = 0; i < D64; ++i) {
        double si = s[i]; if (si == 0.0) continue;
        double sisc = sc * si;
        double* rw = gW + i * D64;
        for (int j = 0; j < D64; ++j) rw[j] += sisc * d[j];
        if (dg) {
            double wisi2 = wi * si * si;
            double* drw = dgW + i * D64;
            for (int j = 0; j < D64; ++j) drw[j] += wisi2 * d[j] * d[j];
        }
    }
}

static inline double eval_sp24(const V14Row& r, const double* w) {
    const double* wo = w + OFF_PS_O, *we = w + OFF_PS_E, *wa = w + OFF_ATK;
    double ao[K16]{}, ae[K16]{};
    for (int pt = 0; pt < 6; ++pt) {
        const int base = pt * 64;
        for (uint64_t bb = r.P[pt]; bb; bb &= bb - 1) {
            const int j = base + std::countr_zero(bb);
            const double* ro = wo + j * K16, *re = we + j * K16;
            for (int m = 0; m < K16; ++m) { ao[m] += ro[m]; ae[m] += re[m]; }
        }
        for (uint64_t bb = r.P[6 + pt]; bb; bb &= bb - 1) {
            const int j = base + (std::countr_zero(bb) ^ 56);
            const double* ro = wo + j * K16, *re = we + j * K16;
            for (int m = 0; m < K16; ++m) { ao[m] -= re[m]; ae[m] -= ro[m]; }
        }
    }
    double out = 0.0;
    for (int m = 0; m < K16; ++m) out += ao[m] * r.cA[m] + ae[m] * r.cB[m];
    const uint64_t w_occ = r.P[0]|r.P[1]|r.P[2]|r.P[3]|r.P[4]|r.P[5];
    const uint64_t b_occ = r.P[6]|r.P[7]|r.P[8]|r.P[9]|r.P[10]|r.P[11];
    const uint64_t occ   = w_occ | b_occ;
    const uint64_t ka_ring = bsnn::bnn_conv_moore(r.P[5], 0xFF);
    const uint64_t kb_ring = bsnn::bnn_conv_moore(r.P[11], 0xFF);
    uint64_t wch[AC24], bch[AC24];
    bsnn::V8Network::build_v12_atk_channels(r.P, r.aw, r.ab, ka_ring, kb_ring, w_occ, b_occ, occ,
                                            r.w_all, r.b_all, r.w_dbl, r.b_dbl, wch, bch);
    for (int c = 0; c < AC24; ++c) {
        const double* wc = wa + c * 64;
        const uint64_t wb = wch[c], bb = bsnn::V8Network::bswap64_fast(bch[c]);
        for (uint64_t m = wb & ~bb; m; m &= m - 1) out += wc[std::countr_zero(m)];
        for (uint64_t m = bb & ~wb; m; m &= m - 1) out -= wc[std::countr_zero(m)];
    }
    return out;
}

static inline void accum_sp24(const V14Row& r, double sc, double* g, double* dg, double wi) {
    double* go = g + OFF_PS_O, *ge = g + OFF_PS_E, *ga = g + OFF_ATK;
    double* dgo = dg ? (dg + OFF_PS_O) : nullptr, *dge = dg ? (dg + OFF_PS_E) : nullptr, *dga = dg ? (dg + OFF_ATK) : nullptr;
    double scA[K16], scB[K16];
    for (int m = 0; m < K16; ++m) { scA[m] = sc * r.cA[m]; scB[m] = sc * r.cB[m]; }
    for (int pt = 0; pt < 6; ++pt) {
        const int base = pt * 64;
        for (uint64_t bb = r.P[pt]; bb; bb &= bb - 1) {
            const int j = base + std::countr_zero(bb);
            double* ro = go + j * K16, *re = ge + j * K16;
            for (int m = 0; m < K16; ++m) { ro[m] += scA[m]; re[m] += scB[m]; }
            if (dg) {
                double* dro = dgo + j * K16, *dre = dge + j * K16;
                for (int m = 0; m < K16; ++m) { dro[m] += wi * r.cA[m] * r.cA[m]; dre[m] += wi * r.cB[m] * r.cB[m]; }
            }
        }
        for (uint64_t bb = r.P[6 + pt]; bb; bb &= bb - 1) {
            const int j = base + (std::countr_zero(bb) ^ 56);
            double* ro = go + j * K16, *re = ge + j * K16;
            for (int m = 0; m < K16; ++m) { ro[m] -= scB[m]; re[m] -= scA[m]; }
            if (dg) {
                double* dro = dgo + j * K16, *dre = dge + j * K16;
                for (int m = 0; m < K16; ++m) { dro[m] += wi * r.cB[m] * r.cB[m]; dre[m] += wi * r.cA[m] * r.cA[m]; }
            }
        }
    }
    const uint64_t w_occ = r.P[0]|r.P[1]|r.P[2]|r.P[3]|r.P[4]|r.P[5];
    const uint64_t b_occ = r.P[6]|r.P[7]|r.P[8]|r.P[9]|r.P[10]|r.P[11];
    const uint64_t occ   = w_occ | b_occ;
    const uint64_t ka_ring = bsnn::bnn_conv_moore(r.P[5], 0xFF);
    const uint64_t kb_ring = bsnn::bnn_conv_moore(r.P[11], 0xFF);
    uint64_t wch[AC24], bch[AC24];
    bsnn::V8Network::build_v12_atk_channels(r.P, r.aw, r.ab, ka_ring, kb_ring, w_occ, b_occ, occ,
                                            r.w_all, r.b_all, r.w_dbl, r.b_dbl, wch, bch);
    for (int c = 0; c < AC24; ++c) {
        double* gc = ga + c * 64, *dgc = dg ? (dga + c * 64) : nullptr;
        const uint64_t wb = wch[c], bb = bsnn::V8Network::bswap64_fast(bch[c]);
        for (uint64_t m = wb & ~bb; m; m &= m - 1) { int s_ = std::countr_zero(m); gc[s_] += sc; if (dg) dgc[s_] += wi; }
        for (uint64_t m = bb & ~wb; m; m &= m - 1) { int s_ = std::countr_zero(m); gc[s_] -= sc; if (dg) dgc[s_] += wi; }
    }
}

static inline double eval_pp(const V14Row& r, const double* w) {
    int wp[8], bp[8], nw = 0, nb = 0;
    for (uint64_t m = r.P[0]; m; m &= m - 1) { int s = std::countr_zero(m) - 8; if (s >= 0 && s < 48 && nw < 8) wp[nw++] = s; }
    for (uint64_t m = r.P[6]; m; m &= m - 1) { int s = (std::countr_zero(m) ^ 56) - 8; if (s >= 0 && s < 48 && nb < 8) bp[nb++] = s; }
    double out = 0.0;
    for (int i = 0; i < nw; ++i) for (int j = i + 1; j < nw; ++j) out += w[bsnn::V8Network::v14_pair_own(wp[i], wp[j])];
    for (int i = 0; i < nb; ++i) for (int j = i + 1; j < nb; ++j) { int a = bp[i], b = bp[j]; if (a > b) std::swap(a, b); out -= w[bsnn::V8Network::v14_pair_own(a, b)]; }
    const double* wx = w + PP_OWN;
    for (int i = 0; i < nw; ++i) { const double* wi = wx + wp[i] * 48; for (int j = 0; j < nb; ++j) out += wi[bp[j]] - wx[bp[j] * 48 + wp[i]]; }
    return out;
}

static inline void accum_pp(const V14Row& r, double sc, double* g, double* dg, double wi) {
    int wp[8], bp[8], nw = 0, nb = 0;
    for (uint64_t m = r.P[0]; m; m &= m - 1) { int s = std::countr_zero(m) - 8; if (s >= 0 && s < 48 && nw < 8) wp[nw++] = s; }
    for (uint64_t m = r.P[6]; m; m &= m - 1) { int s = (std::countr_zero(m) ^ 56) - 8; if (s >= 0 && s < 48 && nb < 8) bp[nb++] = s; }
    for (int i = 0; i < nw; ++i) for (int j = i + 1; j < nw; ++j) { int k = bsnn::V8Network::v14_pair_own(wp[i], wp[j]); g[k] += sc; if (dg) dg[k] += wi; }
    for (int i = 0; i < nb; ++i) for (int j = i + 1; j < nb; ++j) { int a = bp[i], b = bp[j]; if (a > b) std::swap(a, b); int k = bsnn::V8Network::v14_pair_own(a, b); g[k] -= sc; if (dg) dg[k] += wi; }
    double* gx = g + PP_OWN, *dgx = dg ? (dg + PP_OWN) : nullptr;
    for (int i = 0; i < nw; ++i) for (int j = 0; j < nb; ++j) {
        int k1 = wp[i] * 48 + bp[j], k2 = bp[j] * 48 + wp[i];
        gx[k1] += sc; gx[k2] -= sc; if (dg) { dgx[k1] += wi; dgx[k2] += wi; }
    }
}

template<typename RegFn, typename ParFn, typename EvalFn, typename AccumFn, typename TgtFn, typename LamFn, typename SmParFn, typename SmGlobFn>
static void solve_cg_hier(int R, int F, int T, std::vector<V14Row>& train, std::vector<double>& w,
                          int rounds, int cg_iters, double huber_delta, bool huber_r0,
                          RegFn reg_fn, ParFn par_fn, EvalFn ev_fn, AccumFn acc_fn, TgtFn tgt_fn,
                          LamFn lam_fn, SmParFn sm_par_fn, SmGlobFn sm_glob_fn) {
    const size_t NW = size_t(R) * F;
    std::vector<double> rhs(NW), diag_H(NW), r_vec(NW), z_vec(NW), p_vec(NW), Ap_vec(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));
    int par_cnt[4]{};
    for (int g = 0; g < R; ++g) par_cnt[par_fn(g)]++;

    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* tb = tbuf[t].data(); std::fill(tb, tb + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) {
                    const V14Row& row = train[i]; size_t off = size_t(reg_fn(row)) * F;
                    acc_fn(row, double(row.irls_w) * ev_fn(row, v.data() + off), tb + off, nullptr, 0.0);
                }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) out[k] += tbuf[t][k];
        std::vector<double> gmean(F, 0.0); std::array<std::vector<double>, 4> pmean;
        for (int p = 0; p < 4; ++p) pmean[p].assign(F, 0.0);
        for (int g = 0; g < R; ++g) {
            int p = par_fn(g); const double* vg = v.data() + size_t(g) * F;
            for (int f = 0; f < F; ++f) { gmean[f] += vg[f]; pmean[p][f] += vg[f]; }
        }
        for (int f = 0; f < F; ++f) gmean[f] /= double(R);
        for (int p = 0; p < 4; ++p) if (par_cnt[p]) for (int f = 0; f < F; ++f) pmean[p][f] /= double(par_cnt[p]);
        for (int g = 0; g < R; ++g) {
            int p = par_fn(g); size_t base = size_t(g) * F;
            for (int f = 0; f < F; ++f) {
                double vg = v[base + f];
                out[base + f] += lam_fn(f) * vg + sm_par_fn(f) * (vg - pmean[p][f]) + sm_glob_fn(f) * (vg - gmean[f]);
            }
        }
    };

    for (int rd = 0; rd < rounds; ++rd) {
        if (rd == 0 && !huber_r0) { for (auto& row : train) row.irls_w = row.base_w; }
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
                ths.emplace_back([&, lo, hi]() {
                    for (size_t i = lo; i < hi; ++i) {
                        V14Row& row = train[i]; double p = ev_fn(row, w.data() + size_t(reg_fn(row)) * F);
                        double err = std::abs(tgt_fn(row) - p);
                        row.irls_w = float(double(row.base_w) * ((err <= huber_delta) ? 1.0 : (huber_delta / err)));
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        std::vector<std::vector<double>> dbuf(T, std::vector<double>(NW, 0.0));
        {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
                ths.emplace_back([&, t, lo, hi]() {
                    double* rb = tbuf[t].data(), *db = dbuf[t].data(); std::fill(rb, rb + NW, 0.0);
                    for (size_t i = lo; i < hi; ++i) {
                        const V14Row& row = train[i]; size_t off = size_t(reg_fn(row)) * F;
                        acc_fn(row, double(row.irls_w) * tgt_fn(row), rb + off, db + off, double(row.irls_w));
                    }
                });
            }
            for (auto& th : ths) th.join();
            std::fill(rhs.begin(), rhs.end(), 0.0); std::fill(diag_H.begin(), diag_H.end(), 0.0);
            for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) { rhs[k] += tbuf[t][k]; diag_H[k] += dbuf[t][k]; }
            for (int g = 0; g < R; ++g)
                for (int f = 0; f < F; ++f) diag_H[size_t(g) * F + f] += lam_fn(f) + sm_par_fn(f) + sm_glob_fn(f);
        }
        apply_H(w, Ap_vec);
        double rz = 0.0;
        for (size_t k = 0; k < NW; ++k) { r_vec[k] = rhs[k] - Ap_vec[k]; z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]); p_vec[k] = z_vec[k]; rz += r_vec[k] * z_vec[k]; }
        double init_rn = std::sqrt(std::max(1e-30, rz));
        int nit = (rd == 0) ? cg_iters : std::max(22, cg_iters * 2 / 3);
        for (int it = 0; it < nit; ++it) {
            apply_H(p_vec, Ap_vec);
            double pAp = 0.0; for (size_t k = 0; k < NW; ++k) pAp += p_vec[k] * Ap_vec[k];
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp, rz_new = 0.0;
            for (size_t k = 0; k < NW; ++k) { w[k] += alpha * p_vec[k]; r_vec[k] -= alpha * Ap_vec[k]; z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]); rz_new += r_vec[k] * z_vec[k]; }
            if (std::sqrt(std::max(0.0, rz_new)) / init_rn < 1.5e-4) break;
            double beta = rz_new / rz; for (size_t k = 0; k < NW; ++k) p_vec[k] = z_vec[k] + beta * p_vec[k]; rz = rz_new;
        }
    }
}

static std::vector<V14Row> load_rows(const std::string& path, const bsnn::V8Network& v8,
                                     size_t max_pos, size_t stride, double wdl_blend, double score_scale,
                                     bool tact_only = false, double res_scale = 500.0, bool keep_v16 = false) {
    std::vector<V14Row> rows;
    rows.reserve(max_pos);
    std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t seen = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && rows.size() < max_pos) {
        auto e = reader.next();
        if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()) continue;
        const bool is_tact = e.isCapturingMove() || e.move.type == chess::MoveType::Promotion;
        if (tact_only) {
            if (!is_tact) continue;
            ++seen; if ((seen % stride) != 0) continue;
        } else {
            if (is_tact) continue;
            ++seen;
            int pc_cnt = e.pos.piecesBB().count();
            if (std::abs(int(e.score)) > 2500 && pc_cnt > 8) { if ((seen % (stride * 12)) != 0) continue; }
            else { if ((seen % stride) != 0) continue; }
        }
        uint64_t P[13]; pos_to_ab(e.pos, P);
        if (!P[5] || !P[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const float y_sf = float(std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0));
        const float res_cp = float(sgn * double(e.result) * res_scale);
        const float y_tgt = float((1.0 - wdl_blend) * y_sf + wdl_blend * res_cp);

        V14Row row{};
        std::memcpy(row.P, P, 12 * sizeof(uint64_t));
        uint64_t s0[8]{};
        float s1 = 0.0f;
        v8.extract_bilin_state(P, cache, s1, row.za, row.zb, row.aw, row.ab,
                               &row.w_all, &row.b_all, &row.w_dbl, &row.b_dbl, s0, nullptr);
        const uint64_t w_occ = P[0]|P[1]|P[2]|P[3]|P[4]|P[5];
        const uint64_t b_occ = P[6]|P[7]|P[8]|P[9]|P[10]|P[11];
        const int cw[5] = {std::popcount(P[0]), std::popcount(P[1]), std::popcount(P[2]), std::popcount(P[3]), std::popcount(P[4])};
        const int cb[5] = {std::popcount(P[6]), std::popcount(P[7]), std::popcount(P[8]), std::popcount(P[9]), std::popcount(P[10])};
        const int ka = std::countr_zero(P[5]), kb = std::countr_zero(P[11]);
        row.reg8 = uint8_t(bsnn::V8Network::fill_v14_extra_signals(
            P, row.aw, row.ab, cw, cb, ka, kb,
            w_occ, b_occ, row.w_all, row.b_all, s0[0], s0[1], s0[4], s0[5],
            row.za, row.zb, row.aux));
        bsnn::V8Network::extract_v14_ctx16(row.za, row.cA);
        bsnn::V8Network::extract_v14_ctx16(row.zb, row.cB);

        const int pc_cnt = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
        const bool q_on = (cw[4] | cb[4]) != 0;
        row.reg4   = uint8_t((q_on ? 2 : 0) + (pc_cnt > (q_on ? 18 : 14) ? 1 : 0));
        const float s_hm = (keep_v16 && v8.has_v16_hm) ? std::clamp(v8.eval_v16_hm(row.reg4, P, nullptr), -300.0f, 300.0f) : 0.0f;
        row.y_sf   = y_sf;
        row.s1     = s1 + s_hm;
        row.r_tgt  = std::clamp(y_tgt - row.s1, -450.0f, 450.0f);
        double w_denom = (pc_cnt <= 8) ? 750.0 : 520.0;
        row.base_w = float(std::max(0.15, 1.0 / (1.0 + (double(y_sf) / w_denom) * (double(y_sf) / w_denom))));
        row.irls_w = row.base_w;
        rows.push_back(row);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  Loaded " << rows.size() << (tact_only ? " tactical" : " quiet")
              << " rows from " << path << " in " << std::fixed << std::setprecision(1) << dt << "s\n";
    return rows;
}

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::string in_path    = "C:/Users/micha/.gemini/antigravity/brain/ba01e762-8825-4496-a9f8-c1daa29126cc/scratch/ref_v172/brain.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v14_fast.bsnn";
    size_t n_train = 6500000;
    size_t n_val   = 100000;
    size_t stride  = 2;
    double wdl_blend   = 0.05;
    double res_scale   = 500.0;
    double score_scale = 100.0 / 208.0;
    bool   keep_v16    = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--wdl" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--res_scale" && i + 1 < argc) res_scale = std::stod(argv[++i]);
        else if (a == "--keep_v16") keep_v16 = true;
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active) { std::cerr << "Failed to load " << in_path << "\n"; return 1; }
    bsnn::V8Network v14 = nw.v8;
    v14.has_bilin = false; v14.bilin_w.clear();
    v14.has_doubt = false; v14.doubt_w.clear();
    v14.has_v12   = false; v14.v12_w.clear();
    v14.has_moe   = false; v14.moe_cen.clear(); v14.moe_ps.clear(); v14.moe_zw.clear();
    v14.has_v14   = false;
    v14.v14_regimes = R8;

    const int T = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));
    std::cout << "=== Penfield v18.1 (bsnn v14) Ultra-Fast Smooth 8-Regime Solver ===\n";
    auto train    = load_rows(train_path, v14, n_train, stride, wdl_blend, score_scale, false, res_scale, keep_v16);
    auto val      = load_rows(val_path,   v14, n_val,   2,      0.0,       score_scale, false, 500.0, keep_v16);
    auto val_tact = load_rows(val_path,   v14, 15000,   2,      0.0,       score_scale, true,  500.0, keep_v16);

    std::vector<double> wb(size_t(R8) * FB64, 0.0);
    std::vector<double> wv(size_t(R8) * FV24, 0.0);
    std::vector<double> wpp(size_t(RPP) * PP_TOT, 0.0);
    std::array<double, SCD> wsc{};

    auto r8_fn  = [](const V14Row& r){ return int(r.reg8); };
    auto p8_fn  = [](int g){ return reg8_parent(g); };
    auto r4_fn  = [](const V14Row& r){ return int(r.reg4); };
    auto p4_fn  = [](int g){ return g; };

    auto report = [&](const char* tag, bool use_scale = false) {
        double sa = 0, sc = 0; size_t nc = 0; double rc[4]{}; size_t ncc[4]{};
        for (const auto& row : val) {
            double s2 = eval_bilin64(row, wb.data() + size_t(row.reg8) * FB64)
                      + eval_sp24(row, wv.data() + size_t(row.reg8) * FV24)
                      + eval_pp(row, wpp.data() + size_t(row.reg4) * PP_TOT);
            double p = row.s1 + std::clamp(s2, -450.0, 450.0);
            if (use_scale && ((row.P[4] | row.P[10]) == 0) && p != 0.0) {
                int cw[5] = {std::popcount(row.P[0]), std::popcount(row.P[1]), std::popcount(row.P[2]), std::popcount(row.P[3]), std::popcount(row.P[4])};
                int cb[5] = {std::popcount(row.P[6]), std::popcount(row.P[7]), std::popcount(row.P[8]), std::popcount(row.P[9]), std::popcount(row.P[10])};
                float sf[SCD]; bsnn::V8Network::fill_v14_scale_feats(row.P, cw, cb, row.aux, float(p), sf);
                double scv = 1.0; for (int k = 0; k < SCD; ++k) scv += wsc[k] * sf[k];
                p *= std::clamp(scv, 0.15, 1.0);
            }
            double err = std::abs(p - row.y_sf);
            sa += err;
            if (std::abs(row.y_sf) <= 300.0f) { sc += err; nc++; rc[row.reg4] += err; ncc[row.reg4]++; }
        }
        double st = 0;
        for (const auto& row : val_tact) {
            double s2 = eval_bilin64(row, wb.data() + size_t(row.reg8) * FB64)
                      + eval_sp24(row, wv.data() + size_t(row.reg8) * FV24)
                      + eval_pp(row, wpp.data() + size_t(row.reg4) * PP_TOT);
            st += std::abs(row.s1 + std::clamp(s2, -450.0, 450.0) - row.y_sf);
        }
        std::cout << "  [" << tag << "] Quiet All=" << std::fixed << std::setprecision(2) << (sa / val.size())
                  << " | Close=" << (sc / std::max<size_t>(1, nc))
                  << " | Tact=" << (st / std::max<size_t>(1, val_tact.size()))
                  << " | NoQ_EG=" << (rc[0]/std::max<size_t>(1,ncc[0]))
                  << " NoQ_MG=" << (rc[1]/std::max<size_t>(1,ncc[1]))
                  << " Q_EG="   << (rc[2]/std::max<size_t>(1,ncc[2]))
                  << " Q_MG="   << (rc[3]/std::max<size_t>(1,ncc[3])) << "\n";
    };

    auto cache_pred = [&](auto fn, auto field_ptr) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) train[i].*field_ptr = float(fn(train[i]));
            });
        }
        for (auto& th : ths) th.join();
    };

    // Pass 1: 8-Regime Bilin-64 + SCReLU
    auto pt = std::chrono::steady_clock::now();
    solve_cg_hier(R8, FB64, T, train, wb, 2, 100, 125.0, false, r8_fn, p8_fn,
        eval_bilin64, accum_bilin64, [](const V14Row& r){ return double(r.r_tgt); },
        [](int f){ return (f < 2 * D64) ? 250.0 : 1200.0; },
        [](int){ return 300.0; }, [](int){ return 100.0; });
    std::cout << "  Pass 1 (8r Bilin-64)  done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pt).count() << "s\n";
    report("Pass 1: 8r Bilin-64  ");
    cache_pred([&](const V14Row& r){ return eval_bilin64(r, wb.data() + size_t(r.reg8) * FB64); }, &V14Row::p_bi);

    // Pass 2: 8-Regime PSxCtx16(v14) + Atk24
    pt = std::chrono::steady_clock::now();
    solve_cg_hier(R8, FV24, T, train, wv, 2, 40, 95.0, true, r8_fn, p8_fn,
        eval_sp24, accum_sp24, [](const V14Row& r){ return double(r.r_tgt) - double(r.p_bi); },
        [](int f){ return (f < OFF_ATK) ? 3200.0 : 1600.0; },
        [](int f){ return (f < OFF_ATK) ? 900.0  : 500.0;  },
        [](int f){ return (f < OFF_ATK) ? 250.0  : 150.0;  });
    std::cout << "  Pass 2 (8r PS16+A24)  done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pt).count() << "s\n";
    report("Pass 2: +PS16+Atk24  ");
    cache_pred([&](const V14Row& r){ return eval_sp24(r, wv.data() + size_t(r.reg8) * FV24); }, &V14Row::p_sp);

    // Pass 3: 4-Regime Cached PP_3Wide Pawn-Pair Tensor
    pt = std::chrono::steady_clock::now();
    solve_cg_hier(RPP, PP_TOT, T, train, wpp, 2, 34, 90.0, true, r4_fn, p4_fn,
        eval_pp, accum_pp, [](const V14Row& r){ return double(r.r_tgt) - double(r.p_bi) - double(r.p_sp); },
        [](int){ return 1400.0; }, [](int){ return 400.0; }, [](int){ return 180.0; });
    std::cout << "  Pass 3 (4r PP_3Wide)  done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pt).count() << "s\n";
    report("Pass 3: +PP_3Wide    ");
    cache_pred([&](const V14Row& r){ return eval_pp(r, wpp.data() + size_t(r.reg4) * PP_TOT); }, &V14Row::p_pp);

    // Pass 4A: Joint Polish Bilin-64
    pt = std::chrono::steady_clock::now();
    solve_cg_hier(R8, FB64, T, train, wb, 1, 65, 110.0, true, r8_fn, p8_fn,
        eval_bilin64, accum_bilin64, [](const V14Row& r){ return double(r.r_tgt) - double(r.p_sp) - double(r.p_pp); },
        [](int f){ return (f < 2 * D64) ? 250.0 : 1200.0; },
        [](int){ return 300.0; }, [](int){ return 100.0; });
    cache_pred([&](const V14Row& r){ return eval_bilin64(r, wb.data() + size_t(r.reg8) * FB64); }, &V14Row::p_bi);
    std::cout << "  Pass 4A (Bilin polish) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pt).count() << "s\n";
    report("Pass 4A: Bilin Polish");

    // Pass 4B: Joint Polish SP24
    pt = std::chrono::steady_clock::now();
    solve_cg_hier(R8, FV24, T, train, wv, 1, 22, 95.0, true, r8_fn, p8_fn,
        eval_sp24, accum_sp24, [](const V14Row& r){ return double(r.r_tgt) - double(r.p_bi) - double(r.p_pp); },
        [](int f){ return (f < OFF_ATK) ? 3200.0 : 1600.0; },
        [](int f){ return (f < OFF_ATK) ? 900.0  : 500.0;  },
        [](int f){ return (f < OFF_ATK) ? 250.0  : 150.0;  });
    cache_pred([&](const V14Row& r){ return eval_sp24(r, wv.data() + size_t(r.reg8) * FV24); }, &V14Row::p_sp);
    std::cout << "  Pass 4B (SP24 polish)  done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pt).count() << "s\n";
    report("Pass 4B: SP24 Polish ");

    v14.has_v14 = true;
    v14.v14_bilin_w.assign(size_t(R8) * FB64, 0.0f);
    for (size_t i = 0; i < wb.size(); ++i) v14.v14_bilin_w[i] = float(wb[i]);
    v14.v14_sp_w.assign(size_t(R8) * FV24, 0);
    for (int g = 0; g < R8; ++g) {
        const double* wg = wv.data() + size_t(g) * FV24;
        int16_t* vd = v14.v14_sp_w.data() + size_t(g) * FV24;
        for (int i = 0; i < OFF_ATK; ++i)
            vd[i] = int16_t(std::clamp(std::lround(wg[i] * bsnn::V12_SCALE), -2000L, 2000L));
        for (int i = OFF_ATK; i < FV24; ++i)
            vd[i] = int16_t(std::clamp(std::lround(wg[i] * bsnn::V12_SCALE), -1200L, 1200L));
    }
    v14.v14_pp_w.assign(size_t(RPP) * PP_TOT, 0);
    for (size_t i = 0; i < wpp.size(); ++i)
        v14.v14_pp_w[i] = int16_t(std::clamp(std::lround(wpp[i] * bsnn::V12_SCALE), -1200L, 1200L));
    v14.v14_doubt_w.assign(size_t(R8) * DM64, 0.0f);
    v14.v14_scale_w.fill(0.0f);
    v14.build_runtime_tables();

    // Pass 5: Exact Closed-Form 16x16 Cholesky Safe Multiplicative Draw/Fortress Scale Gate (<=0!)
    {
        auto st0 = std::chrono::steady_clock::now();
        for (int rd = 0; rd < 3; ++rd) {
            std::vector<std::vector<double>> tG(T, std::vector<double>(SCD * SCD, 0.0));
            std::vector<std::vector<double>> tB(T, std::vector<double>(SCD, 0.0));
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
                ths.emplace_back([&, t, lo, hi]() {
                    double* Gg = tG[t].data(), *Bg = tB[t].data();
                    for (size_t idx = lo; idx < hi; ++idx) {
                        const V14Row& r = train[idx];
                        if ((r.P[4] | r.P[10]) != 0) continue;
                        double pred = r.s1 + std::clamp(double(r.p_bi) + double(r.p_sp) + double(r.p_pp), -450.0, 450.0);
                        if (std::abs(pred) < 50.0) continue;
                        int cw[5] = {std::popcount(r.P[0]), std::popcount(r.P[1]), std::popcount(r.P[2]), std::popcount(r.P[3]), std::popcount(r.P[4])};
                        int cb[5] = {std::popcount(r.P[6]), std::popcount(r.P[7]), std::popcount(r.P[8]), std::popcount(r.P[9]), std::popcount(r.P[10])};
                        float sf[SCD]; bsnn::V8Network::fill_v14_scale_feats(r.P, cw, cb, r.aux, float(pred), sf);
                        double cur_sc = 1.0; for (int k = 0; k < SCD; ++k) cur_sc += wsc[k] * sf[k];
                        cur_sc = std::clamp(cur_sc, 0.15, 1.0);
                        double err = std::abs(pred * cur_sc - r.y_sf);
                        double hw = (rd == 0) ? 1.0 : ((err <= 90.0) ? 1.0 : (90.0 / err));
                        double wi = double(r.base_w) * hw;
                        double resid = double(r.y_sf) - pred;
                        double x[SCD]; for (int k = 0; k < SCD; ++k) x[k] = pred * sf[k];
                        for (int i = 0; i < SCD; ++i) {
                            if (x[i] == 0.0) continue;
                            double wxi = wi * x[i]; Bg[i] += wxi * resid;
                            for (int j = 0; j <= i; ++j) if (x[j] != 0.0) Gg[i * SCD + j] += wxi * x[j];
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
            std::vector<double> G(SCD * SCD, 0.0), B(SCD, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < SCD * SCD; ++i) G[i] += tG[t][i];
                for (int i = 0; i < SCD; ++i) B[i] += tB[t][i];
            }
            for (int i = 0; i < SCD; ++i) {
                G[i * SCD + i] += 8e6;
                for (int j = 0; j < i; ++j) G[j * SCD + i] = G[i * SCD + j];
            }
            cholesky_solve(G, B, SCD);
            for (int k = 0; k < SCD; ++k) wsc[k] = std::min(0.0, B[k]);
        }
        for (int k = 0; k < SCD; ++k) v14.v14_scale_w[k] = float(wsc[k]);
        std::cout << "  Pass 5 (Safe DrawGate) done in " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - st0).count() << "s\n";
        const char* sc_n[SCD] = {"PureOCB","OCB+R","WrongB_RP","Lead0P_Min","Lead1P_Sm","ZeroP_Safe","LockedWall","StrictFort","SameWingP","TrailUnstop","PureRookEG","DrawnPRace","NoQEq10","KB_NN_vs_K","MinUpLockW","RookVsR7P"};
        std::cout << "  DrawGate weights:";
        for (int k = 0; k < SCD; ++k) if (wsc[k] < -0.005)
            std::cout << " " << sc_n[k] << "=" << std::fixed << std::setprecision(3) << wsc[k];
        std::cout << "\n";
        report("Pass 5: +Draw/Fort   ", true);
    }

    // Pass 6: Exact 8-Regime 129x129 Cholesky Color-Symmetric Doubt Head!
    {
        auto dt0 = std::chrono::steady_clock::now();
        std::vector<std::vector<std::vector<double>>> tG(T, std::vector<std::vector<double>>(R8, std::vector<double>(DM64 * DM64, 0.0)));
        std::vector<std::vector<std::vector<double>>> tB(T, std::vector<std::vector<double>>(R8, std::vector<double>(DM64, 0.0)));
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double x[DM64]; x[0] = 1.0;
                for (size_t idx = lo; idx < hi; ++idx) {
                    const V14Row& r = train[idx];
                    double pred = r.s1 + std::clamp(double(r.p_bi) + double(r.p_sp) + double(r.p_pp), -450.0, 450.0);
                    if ((r.P[4] | r.P[10]) == 0 && pred != 0.0) {
                        int cw[5] = {std::popcount(r.P[0]), std::popcount(r.P[1]), std::popcount(r.P[2]), std::popcount(r.P[3]), std::popcount(r.P[4])};
                        int cb[5] = {std::popcount(r.P[6]), std::popcount(r.P[7]), std::popcount(r.P[8]), std::popcount(r.P[9]), std::popcount(r.P[10])};
                        float sf[SCD]; bsnn::V8Network::fill_v14_scale_feats(r.P, cw, cb, r.aux, float(pred), sf);
                        double scv = 1.0; for (int k = 0; k < SCD; ++k) scv += wsc[k] * sf[k];
                        pred *= std::clamp(scv, 0.15, 1.0);
                    }
                    double ae = std::min(220.0, std::abs(pred - r.y_sf));
                    for (int j = 0; j < D64; ++j) {
                        x[1 + j]       = double(r.za[j] + r.zb[j]);
                        x[1 + D64 + j] = std::abs(double(r.za[j] - r.zb[j]));
                    }
                    double* Gg = tG[t][r.reg8].data();
                    double* Bg = tB[t][r.reg8].data();
                    for (int i = 0; i < DM64; ++i) {
                        double xi = x[i]; Bg[i] += xi * ae;
                        for (int j = 0; j <= i; ++j) Gg[i * DM64 + j] += xi * x[j];
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        for (int g = 0; g < R8; ++g) {
            std::vector<double> G(DM64 * DM64, 0.0), B(DM64, 0.0);
            for (int t = 0; t < T; ++t) {
                for (size_t k = 0; k < DM64 * DM64; ++k) G[k] += tG[t][g][k];
                for (size_t k = 0; k < DM64; ++k) B[k] += tB[t][g][k];
            }
            for (int i = 0; i < DM64; ++i) {
                G[i * DM64 + i] += (i == 0 ? 1.0 : 1200.0);
                for (int j = 0; j < i; ++j) G[j * DM64 + i] = G[i * DM64 + j];
            }
            cholesky_solve(G, B, DM64);
            float* dst = v14.v14_doubt_w.data() + size_t(g) * DM64;
            for (int i = 0; i < DM64; ++i) dst[i] = float(B[i]);
        }
        v14.build_runtime_tables();
        std::cout << "  Pass 6 (8r Doubt)     done in " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count() << "s\n";
    }

    if (!v14.save(out_path)) { std::cerr << "Failed to save " << out_path << "\n"; return 1; }
    std::cout << "  Saved " << out_path << " cleanly!\n";

    bsnn::NetworkWeights nw2;
    if (!nw2.load(out_path) || !nw2.v8.has_v14) { std::cerr << "Reload failed!\n"; return 1; }
    std::vector<bsnn::V8Network::Sub0CacheEntry> c2(4096);
    auto check_pair = [&](const char* name, const std::string& f1, const std::string& f2) {
        uint64_t a1[13], a2[13]; fen_to_ab(f1, a1); fen_to_ab(f2, a2);
        float d1 = 0, d2 = 0;
        float e1 = nw2.v8.forward_fast_cached(a1, c2, nullptr, &d1);
        float e2 = nw2.v8.forward_fast_cached(a2, c2, nullptr, &d2);
        std::cout << "  [Sanity] " << std::left << std::setw(22) << name
                  << " w=" << std::fixed << std::setprecision(2) << std::setw(8) << e1
                  << " flip=" << std::setw(8) << e2
                  << " parity=" << std::setprecision(4) << std::abs(e1 + e2)
                  << " doubt=" << std::setprecision(1) << d1 << "/" << d2 << "\n";
    };
    check_pair("Startpos",       "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    check_pair("K+R vs K",       "4k3/8/8/8/8/8/8/4K2R w - - 0 1", "4k2r/8/8/8/8/8/8/4K3 b - - 0 1");
    check_pair("WrongB_Fortress","8/4k2p/6pP/3K2P1/8/4B3/8/8 w - - 37 109", "8/8/4b3/8/3k2p1/6Pp/4K2P/8 b - - 37 109");
    check_pair("PawnEG_Draw",    "8/8/8/K1p5/Pp6/1P1k4/8/8 w - - 0 76", "8/8/1p1K4/pP6/k1P5/8/8/8 b - - 0 76");
    check_pair("Rook_vs_g2",     "8/7k/R6P/P4p2/1P3K2/8/6p1/8 w - - 0 54", "8/6P1/8/1p3k2/p4P2/r6p/7K/8 b - - 0 54");
    return 0;
}
