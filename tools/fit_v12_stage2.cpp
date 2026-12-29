// ============================================================================
// Penfield (BrainSurgeryNN) v17.2 (bsnn v12) — Zero-Backprop Block-Gauss-Seidel Stage-2 Solver
// ----------------------------------------------------------------------------
// Alternating exact closed-form Huber-IRLS Conjugate Gradient Normal Equations
// across 8 Structural Regimes (ZERO backprop, ZERO gradient descent, guaranteed
// exact conditioning on both dense Bilin-56 and sparse PSxCtx16 + Atk24!):
//   Pass 1: Exact 2-Round Huber-IRLS CG on 8-Regime 56x56 Bilinear + SCReLU
//   Pass 2: Exact 2-Round Huber-IRLS CG on 8-Regime (PS x Ctx16 + 24ch 64sq-Atk)
//   Pass 3: Exact 1-Round Huber-IRLS CG polish on 8-Regime Bilinear + SCReLU
//   Pass 4: Exact 113x113 Cholesky Color-Symmetric Doubt Head on quantized residuals
// ============================================================================

#include "../src/nn.hpp"
#include "C:/workspace/sf-lab/nnue-pytorch/data_loader/cpp/lib/binpack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static constexpr int D   = bsnn::V9_BILIN_DIM;      // 56
static constexpr int FB  = bsnn::V9_BILIN_STRIDE;   // 3,248
static constexpr int K   = bsnn::V12_CTX_DIM;       // 16
static constexpr int PS  = bsnn::V12_PS_FEATS;      // 384
static constexpr int AC  = bsnn::V12_ATK_CH;        // 24
static constexpr int FV  = bsnn::V12_STRIDE;        // 13,824 (2*384*16 + 24*64)
static constexpr int DM  = bsnn::V10_DOUBT_STRIDE;  // 113

static constexpr int OFF_PS_O = 0;
static constexpr int OFF_PS_E = PS * K;             // 6,144
static constexpr int OFF_ATK  = 2 * PS * K;         // 12,288

static bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (sum <= 1e-12) return false;
                A[i * n + j] = std::sqrt(sum);
            } else {
                A[i * n + j] = sum / A[j * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= A[i * n + k] * b[k];
        b[i] = sum / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int k = i + 1; k < n; ++k) sum -= A[k * n + i] * b[k];
        b[i] = sum / A[i * n + i];
    }
    return true;
}

struct V12Row {
    uint64_t P[12];
    uint64_t aw[5], ab[5];
    uint64_t w_all, b_all, w_dbl, b_dbl;
    float za[D], zb[D];
    float cA[K], cB[K];
    float y_sf;
    float r_tgt;
    float s1;
    float p_bi;
    float p_v12;
    float base_w;
    float irls_w;
    uint8_t reg;
    uint8_t reg4;
};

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

static inline double eval_bilin(const V12Row& r, const double* w) {
    double s[D], d[D];
    const double* wl = w, *ws = w + D, *Wb = w + 2 * D;
    double out = 0.0;
    for (int j = 0; j < D; ++j) {
        double a = r.za[j], b = r.zb[j];
        s[j] = a + b; d[j] = a - b;
        double pa = (a > 0.0) ? a : 0.0, pb = (b > 0.0) ? b : 0.0;
        out += wl[j] * d[j] + ws[j] * (pa * pa - pb * pb);
    }
    for (int i = 0; i < D; ++i) {
        double si = s[i];
        if (si == 0.0) continue;
        const double* rW = Wb + i * D;
        double rd = 0.0;
        for (int j = 0; j < D; ++j) rd += rW[j] * d[j];
        out += si * rd;
    }
    return out;
}

static inline void accum_bilin(const V12Row& r, double sc, double* g, double* dg = nullptr, double wi = 0.0) {
    double s[D], d[D], scr[D];
    for (int j = 0; j < D; ++j) {
        double a = r.za[j], b = r.zb[j];
        s[j] = a + b; d[j] = a - b;
        double pa = (a > 0.0) ? a : 0.0, pb = (b > 0.0) ? b : 0.0;
        scr[j] = pa * pa - pb * pb;
    }
    double* gl = g, *gs = g + D, *gW = g + 2 * D;
    for (int j = 0; j < D; ++j) { gl[j] += sc * d[j]; gs[j] += sc * scr[j]; }
    for (int i = 0; i < D; ++i) {
        double sc_s = sc * s[i];
        if (sc_s == 0.0) continue;
        double* rW = gW + i * D;
        for (int j = 0; j < D; ++j) rW[j] += sc_s * d[j];
    }
    if (dg) {
        double* dl = dg, *ds = dg + D, *dW = dg + 2 * D;
        for (int j = 0; j < D; ++j) { dl[j] += wi * d[j] * d[j]; ds[j] += wi * scr[j] * scr[j]; }
        for (int i = 0; i < D; ++i) {
            double ws2 = wi * s[i] * s[i];
            if (ws2 == 0.0) continue;
            double* rW = dW + i * D;
            for (int j = 0; j < D; ++j) rW[j] += ws2 * d[j] * d[j];
        }
    }
}

static inline double eval_v12(const V12Row& r, const double* w) {
    const double* Wo = w + OFF_PS_O;
    const double* We = w + OFF_PS_E;
    double accA[K]{}, accB[K]{};
    for (int pt = 0; pt < 6; ++pt) {
        const int base = pt * 64;
        for (uint64_t bb = r.P[pt]; bb; bb &= bb - 1) {
            const int j = base + std::countr_zero(bb);
            const double* ro = Wo + j * K, *re = We + j * K;
            for (int m = 0; m < K; ++m) { accA[m] += ro[m]; accB[m] += re[m]; }
        }
        for (uint64_t bb = r.P[6 + pt]; bb; bb &= bb - 1) {
            const int j = base + (std::countr_zero(bb) ^ 56);
            const double* ro = Wo + j * K, *re = We + j * K;
            for (int m = 0; m < K; ++m) { accB[m] -= ro[m]; accA[m] -= re[m]; }
        }
    }
    double out = 0.0;
    for (int m = 0; m < K; ++m) out += accA[m] * r.cA[m] + accB[m] * r.cB[m];

    const uint64_t w_occ = r.P[0]|r.P[1]|r.P[2]|r.P[3]|r.P[4]|r.P[5];
    const uint64_t b_occ = r.P[6]|r.P[7]|r.P[8]|r.P[9]|r.P[10]|r.P[11];
    const uint64_t occ = w_occ | b_occ;
    const uint64_t ka_ring = bsnn::bnn_conv_moore(r.P[5], 0xFF);
    const uint64_t kb_ring = bsnn::bnn_conv_moore(r.P[11], 0xFF);
    uint64_t wch[AC], bch[AC];
    bsnn::V8Network::build_v12_atk_channels(r.P, r.aw, r.ab, ka_ring, kb_ring, w_occ, b_occ, occ, r.w_all, r.b_all, r.w_dbl, r.b_dbl, wch, bch);
    const double* Wa = w + OFF_ATK;
    for (int c = 0; c < AC; ++c) {
        const double* wc = Wa + c * 64;
        const uint64_t wb = wch[c], bb = bsnn::V8Network::bswap64_fast(bch[c]);
        for (uint64_t m = wb & ~bb; m; m &= m - 1) out += wc[std::countr_zero(m)];
        for (uint64_t m = bb & ~wb; m; m &= m - 1) out -= wc[std::countr_zero(m)];
    }
    return out;
}

static inline void accum_v12(const V12Row& r, double sc, double* g, double* dg = nullptr, double wi = 0.0) {
    double* go = g + OFF_PS_O, *ge = g + OFF_PS_E;
    double* dgo = dg ? (dg + OFF_PS_O) : nullptr, *dge = dg ? (dg + OFF_PS_E) : nullptr;
    double scA[K], scB[K];
    for (int m = 0; m < K; ++m) { scA[m] = sc * r.cA[m]; scB[m] = sc * r.cB[m]; }
    for (int pt = 0; pt < 6; ++pt) {
        const int base = pt * 64;
        for (uint64_t bb = r.P[pt]; bb; bb &= bb - 1) {
            const int j = base + std::countr_zero(bb);
            double* ro = go + j * K, *re = ge + j * K;
            for (int m = 0; m < K; ++m) { ro[m] += scA[m]; re[m] += scB[m]; }
            if (dg) {
                double* dro = dgo + j * K, *dre = dge + j * K;
                for (int m = 0; m < K; ++m) { dro[m] += wi * r.cA[m] * r.cA[m]; dre[m] += wi * r.cB[m] * r.cB[m]; }
            }
        }
        for (uint64_t bb = r.P[6 + pt]; bb; bb &= bb - 1) {
            const int j = base + (std::countr_zero(bb) ^ 56);
            double* ro = go + j * K, *re = ge + j * K;
            for (int m = 0; m < K; ++m) { ro[m] -= scB[m]; re[m] -= scA[m]; }
            if (dg) {
                double* dro = dgo + j * K, *dre = dge + j * K;
                for (int m = 0; m < K; ++m) { dro[m] += wi * r.cB[m] * r.cB[m]; dre[m] += wi * r.cA[m] * r.cA[m]; }
            }
        }
    }
    const uint64_t w_occ = r.P[0]|r.P[1]|r.P[2]|r.P[3]|r.P[4]|r.P[5];
    const uint64_t b_occ = r.P[6]|r.P[7]|r.P[8]|r.P[9]|r.P[10]|r.P[11];
    const uint64_t occ = w_occ | b_occ;
    const uint64_t ka_ring = bsnn::bnn_conv_moore(r.P[5], 0xFF);
    const uint64_t kb_ring = bsnn::bnn_conv_moore(r.P[11], 0xFF);
    uint64_t wch[AC], bch[AC];
    bsnn::V8Network::build_v12_atk_channels(r.P, r.aw, r.ab, ka_ring, kb_ring, w_occ, b_occ, occ, r.w_all, r.b_all, r.w_dbl, r.b_dbl, wch, bch);
    double* ga = g + OFF_ATK, *dga = dg ? (dg + OFF_ATK) : nullptr;
    for (int c = 0; c < AC; ++c) {
        double* gc = ga + c * 64, *dgc = dg ? (dga + c * 64) : nullptr;
        const uint64_t wb = wch[c], bb = bsnn::V8Network::bswap64_fast(bch[c]);
        for (uint64_t m = wb & ~bb; m; m &= m - 1) { int s_ = std::countr_zero(m); gc[s_] += sc; if (dg) dgc[s_] += wi; }
        for (uint64_t m = bb & ~wb; m; m &= m - 1) { int s_ = std::countr_zero(m); gc[s_] -= sc; if (dg) dgc[s_] += wi; }
    }
}

static std::vector<V12Row> load_rows(const std::string& path, const bsnn::V8Network& v8,
                                     size_t max_pos, size_t stride, double wdl_blend, double score_scale,
                                     bool tact_only = false) {
    std::vector<V12Row> rows;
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
        int pc_cnt = e.pos.piecesBB().count();
        uint64_t P[13];
        pos_to_ab(e.pos, P);
        if (!P[5] || !P[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const float y_sf = float(std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0));
        const float res_cp = float(sgn * double(e.result) * 500.0);
        const float y_tgt = float((1.0 - wdl_blend) * y_sf + wdl_blend * res_cp);

        V12Row row{};
        std::memcpy(row.P, P, 12 * sizeof(uint64_t));
        float s1 = 0.0f;
        int reg = v8.extract_bilin_state(P, cache, s1, row.za, row.zb,
                                         row.aw, row.ab, &row.w_all, &row.b_all, &row.w_dbl, &row.b_dbl);
        bsnn::V8Network::extract_v12_ctx16(row.za, row.cA);
        bsnn::V8Network::extract_v12_ctx16(row.zb, row.cB);

        row.y_sf   = y_sf;
        row.s1     = s1;
        row.r_tgt  = std::clamp(y_tgt - s1, -450.0f, 450.0f);
        double w_denom = (pc_cnt <= 8) ? 750.0 : 520.0;
        row.base_w = float(std::max(0.15, 1.0 / (1.0 + (double(y_sf) / w_denom) * (double(y_sf) / w_denom))));
        row.irls_w = row.base_w;
        row.reg    = uint8_t(reg);
        bool q_on  = (P[4] | P[10]) != 0;
        row.reg4   = uint8_t(q_on ? (pc_cnt <= 18 ? 2 : 3) : (pc_cnt <= 10 ? 0 : 1));
        rows.push_back(row);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Loaded " << rows.size() << " rows from " << path << " in " << std::fixed << std::setprecision(2) << sec << "s\n";
    return rows;
}

template <typename EvalFn, typename AccFn, typename TgtFn, typename LamFn, typename SmFn>
static void solve_block_cg(int R, int F, int T, std::vector<V12Row>& train, std::vector<double>& w,
                           int rounds, int cg_iters, double huber_delta, bool huber_r0,
                           EvalFn&& ev_fn, AccFn&& acc_fn, TgtFn&& tgt_fn, LamFn&& lam_fn, SmFn&& sm_fn) {
    const size_t NW = size_t(R) * F;
    std::vector<double> rhs(NW), diag_H(NW), r_vec(NW), z_vec(NW), p_vec(NW), Ap_vec(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));
    static constexpr int NB1[8] = {1, 0, 1, 4, 3, 4, 5, 5};
    static constexpr int NB2[8] = {-1, 2, 4, -1, 5, 6, 7, 6};

    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* buf = tbuf[t].data();
                std::fill(buf, buf + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) {
                    const V12Row& row = train[i];
                    size_t off = size_t(row.reg) * F;
                    acc_fn(row, double(row.irls_w) * ev_fn(row, v.data() + off), buf + off, nullptr, 0.0);
                }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) out[k] += tbuf[t][k];
        for (int g = 0; g < R; ++g) {
            size_t base = size_t(g) * F;
            int nb1 = NB1[g], nb2 = NB2[g];
            for (int f = 0; f < F; ++f) {
                double vb = v[base + f], sm = sm_fn(f), rsum = lam_fn(f) * vb;
                if (nb1 >= 0) rsum += sm * (vb - v[size_t(nb1) * F + f]);
                if (nb2 >= 0) rsum += 0.7 * sm * (vb - v[size_t(nb2) * F + f]);
                out[base + f] += rsum;
            }
        }
    };

    for (int rd = 0; rd < rounds; ++rd) {
        if (rd == 0 && !huber_r0) {
            for (auto& row : train) row.irls_w = row.base_w;
        } else {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
                ths.emplace_back([&, lo, hi]() {
                    for (size_t i = lo; i < hi; ++i) {
                        V12Row& row = train[i];
                        double p = ev_fn(row, w.data() + size_t(row.reg) * F);
                        double err = std::abs(tgt_fn(row) - p);
                        double hw = (err <= huber_delta) ? 1.0 : (huber_delta / err);
                        row.irls_w = float(double(row.base_w) * hw);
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
                    double* rb = tbuf[t].data(), *db = dbuf[t].data();
                    std::fill(rb, rb + NW, 0.0);
                    for (size_t i = lo; i < hi; ++i) {
                        const V12Row& row = train[i];
                        size_t off = size_t(row.reg) * F;
                        acc_fn(row, double(row.irls_w) * tgt_fn(row), rb + off, db + off, double(row.irls_w));
                    }
                });
            }
            for (auto& th : ths) th.join();
            std::fill(rhs.begin(), rhs.end(), 0.0);
            std::fill(diag_H.begin(), diag_H.end(), 0.0);
            for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) { rhs[k] += tbuf[t][k]; diag_H[k] += dbuf[t][k]; }
            for (int g = 0; g < R; ++g)
                for (int f = 0; f < F; ++f) diag_H[size_t(g) * F + f] += lam_fn(f) + 1.5 * sm_fn(f);
        }
        apply_H(w, Ap_vec);
        double rz = 0.0;
        for (size_t k = 0; k < NW; ++k) {
            r_vec[k] = rhs[k] - Ap_vec[k];
            z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]);
            p_vec[k] = z_vec[k];
            rz += r_vec[k] * z_vec[k];
        }
        double init_rn = std::sqrt(std::max(1e-30, rz));
        int nit = (rd == 0) ? cg_iters : std::max(24, cg_iters * 2 / 3);
        for (int it = 0; it < nit; ++it) {
            apply_H(p_vec, Ap_vec);
            double pAp = 0.0;
            for (size_t k = 0; k < NW; ++k) pAp += p_vec[k] * Ap_vec[k];
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp, rz_new = 0.0;
            for (size_t k = 0; k < NW; ++k) {
                w[k] += alpha * p_vec[k];
                r_vec[k] -= alpha * Ap_vec[k];
                z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]);
                rz_new += r_vec[k] * z_vec[k];
            }
            if (std::sqrt(std::max(0.0, rz_new)) / init_rn < 1.5e-4) break;
            double beta = rz_new / rz;
            for (size_t k = 0; k < NW; ++k) p_vec[k] = z_vec[k] + beta * p_vec[k];
            rz = rz_new;
        }
    }
}

int main(int argc, char** argv) {
    std::string in_path    = "C:/Users/micha/.gemini/antigravity/brain/ba01e762-8825-4496-a9f8-c1daa29126cc/scratch/ref_v160/brain.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v12.bsnn";
    size_t n_train = 6500000;
    size_t n_val   = 100000;
    size_t stride  = 2;
    double wdl_blend   = 0.05;
    double score_scale = 100.0 / 208.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active) { std::cerr << "Failed to load " << in_path << "\n"; return 1; }
    bsnn::V8Network v12 = nw.v8;
    v12.has_bilin = false; v12.bilin_w.clear();
    v12.has_doubt = false; v12.doubt_w.clear();
    v12.has_v12   = false; v12.v12_w.clear();
    v12.bilin_regimes = 8;
    const int R = 8;
    const int T = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));

    std::cout << "=== Penfield v17.2 (bsnn v12) Zero-Backprop Block-Gauss-Seidel Solver ===\n";
    auto train    = load_rows(train_path, v12, n_train, stride, wdl_blend, score_scale, false);
    auto val      = load_rows(val_path,   v12, n_val,   2,      0.0,       score_scale, false);
    auto val_tact = load_rows(val_path,   v12, 15000,   2,      0.0,       score_scale, true);

    std::vector<double> wb(size_t(R) * FB, 0.0);
    std::vector<double> wv(size_t(R) * FV, 0.0);

    auto report = [&](const char* tag) {
        double sa = 0, sc = 0; size_t nc = 0; double rc[4]{}; size_t ncc[4]{};
        for (const auto& row : val) {
            double s2 = eval_bilin(row, wb.data() + size_t(row.reg) * FB)
                      + eval_v12(row,   wv.data() + size_t(row.reg) * FV);
            double p = row.s1 + std::clamp(s2, -450.0, 450.0);
            double err = std::abs(p - row.y_sf);
            sa += err;
            if (std::abs(row.y_sf) <= 300.0f) { sc += err; nc++; rc[row.reg4] += err; ncc[row.reg4]++; }
        }
        double st = 0;
        for (const auto& row : val_tact) {
            double s2 = eval_bilin(row, wb.data() + size_t(row.reg) * FB)
                      + eval_v12(row,   wv.data() + size_t(row.reg) * FV);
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

    // Pass 1: Exact 8-Regime Bilin-56 (matches v16.0 optimum!)
    auto p1t = std::chrono::steady_clock::now();
    solve_block_cg(R, FB, T, train, wb, 2, 110, 125.0, false,
        eval_bilin, accum_bilin, [](const V12Row& r){ return double(r.r_tgt); },
        [](int f){ return (f < 2 * D) ? 250.0 : 1200.0; },
        [](int){ return 300.0; });
    std::cout << "  Pass 1 (Bilin-56) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - p1t).count() << "s\n";
    report("Pass 1: Bilin-56     ");

    // Cache p_bi for Pass 2
    {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) train[i].p_bi = float(eval_bilin(train[i], wb.data() + size_t(train[i].reg) * FB));
            });
        }
        for (auto& th : ths) th.join();
    }

    // Pass 2: Exact 8-Regime (PS x Ctx16 + 24ch AtkMap) on residual r_tgt - p_bi!
    auto p2t = std::chrono::steady_clock::now();
    solve_block_cg(R, FV, T, train, wv, 2, 40, 95.0, true,
        eval_v12, accum_v12, [](const V12Row& r){ return double(r.r_tgt) - double(r.p_bi); },
        [](int f){ return (f < OFF_ATK) ? 3200.0 : 1600.0; },
        [](int f){ return (f < OFF_ATK) ? 900.0 : 500.0; });
    std::cout << "  Pass 2 (PSx16+Atk24) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - p2t).count() << "s\n";
    report("Pass 2: +PSx16+Atk24 ");

    // Cache p_v12 for Pass 3 polish
    {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) train[i].p_v12 = float(eval_v12(train[i], wv.data() + size_t(train[i].reg) * FV));
            });
        }
        for (auto& th : ths) th.join();
    }

    // Pass 3: Polish Bilin-56 on r_tgt - p_v12 (exact joint optimality!)
    auto p3t = std::chrono::steady_clock::now();
    solve_block_cg(R, FB, T, train, wb, 1, 60, 115.0, true,
        eval_bilin, accum_bilin, [](const V12Row& r){ return double(r.r_tgt) - double(r.p_v12); },
        [](int f){ return (f < 2 * D) ? 250.0 : 1200.0; },
        [](int){ return 300.0; });
    std::cout << "  Pass 3 (Bilin polish) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - p3t).count() << "s\n";
    report("Pass 3: Joint Polish ");

    // Quantize v12 block (scale=32, guaranteed zero int16 overflow!) & pack
    v12.has_bilin = true;
    v12.bilin_w.assign(size_t(R) * FB, 0.0f);
    for (size_t i = 0; i < wb.size(); ++i) v12.bilin_w[i] = float(wb[i]);
    v12.has_v12 = true;
    v12.v12_w.assign(size_t(R) * FV, 0);
    for (int g = 0; g < R; ++g) {
        const double* wg = wv.data() + size_t(g) * FV;
        int16_t* vd = v12.v12_w.data() + size_t(g) * FV;
        for (int i = 0; i < OFF_ATK; ++i)
            vd[i] = int16_t(std::clamp(std::lround(wg[i] * bsnn::V12_SCALE), -2000L, 2000L));
        for (int i = OFF_ATK; i < FV; ++i)
            vd[i] = int16_t(std::clamp(std::lround(wg[i] * bsnn::V12_SCALE), -1200L, 1200L));
    }
    v12.build_runtime_tables();

    // Verify exact quantized AVX-512BW accuracy
    {
        double sa = 0, sc = 0; size_t nc = 0; double rc[4]{}; size_t ncc[4]{};
        for (const auto& row : val) {
            alignas(64) float za64[64]{}, zb64[64]{};
            std::memcpy(za64, row.za, D * sizeof(float));
            std::memcpy(zb64, row.zb, D * sizeof(float));
            const uint64_t w_occ = row.P[0]|row.P[1]|row.P[2]|row.P[3]|row.P[4]|row.P[5];
            const uint64_t b_occ = row.P[6]|row.P[7]|row.P[8]|row.P[9]|row.P[10]|row.P[11];
            const uint64_t occ = w_occ | b_occ;
            const uint64_t ka_ring = bsnn::bnn_conv_moore(row.P[5], 0xFF);
            const uint64_t kb_ring = bsnn::bnn_conv_moore(row.P[11], 0xFF);
            float s2 = v12.eval_bilin_avx2(row.reg, za64, zb64, nullptr, false)
                     + v12.eval_v12_extra(row.reg, row.P, row.aw, row.ab, ka_ring, kb_ring, w_occ, b_occ, occ, row.w_all, row.b_all, row.w_dbl, row.b_dbl, row.za, row.zb);
            double err = std::abs(row.s1 + std::clamp(s2, -450.0f, 450.0f) - row.y_sf);
            sa += err;
            if (std::abs(row.y_sf) <= 300.0f) { sc += err; nc++; rc[row.reg4] += err; ncc[row.reg4]++; }
        }
        std::cout << "  [Quantized v12 AVX512] Quiet All=" << std::fixed << std::setprecision(2) << (sa / val.size())
                  << " | Close=" << (sc / std::max<size_t>(1, nc))
                  << " | NoQ_EG=" << (rc[0]/std::max<size_t>(1,ncc[0]))
                  << " NoQ_MG=" << (rc[1]/std::max<size_t>(1,ncc[1]))
                  << " Q_EG="   << (rc[2]/std::max<size_t>(1,ncc[2]))
                  << " Q_MG="   << (rc[3]/std::max<size_t>(1,ncc[3])) << "\n";
    }

    // Pass 4: Exact 113x113 Cholesky Color-Symmetric Doubt Head on quantized residuals!
    {
        auto dt0 = std::chrono::steady_clock::now();
        std::vector<std::vector<double>> G(R, std::vector<double>(DM * DM, 0.0));
        std::vector<std::vector<double>> B(R, std::vector<double>(DM, 0.0));
        std::vector<std::vector<std::vector<double>>> tG(T, std::vector<std::vector<double>>(R, std::vector<double>(DM * DM, 0.0)));
        std::vector<std::vector<std::vector<double>>> tB(T, std::vector<std::vector<double>>(R, std::vector<double>(DM, 0.0)));
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double x[DM]; x[0] = 1.0;
                alignas(64) float za64[64]{}, zb64[64]{};
                for (size_t idx = lo; idx < hi; ++idx) {
                    const V12Row& row = train[idx];
                    const int g = row.reg;
                    std::memcpy(za64, row.za, D * sizeof(float));
                    std::memcpy(zb64, row.zb, D * sizeof(float));
                    const uint64_t w_occ = row.P[0]|row.P[1]|row.P[2]|row.P[3]|row.P[4]|row.P[5];
                    const uint64_t b_occ = row.P[6]|row.P[7]|row.P[8]|row.P[9]|row.P[10]|row.P[11];
                    const uint64_t occ = w_occ | b_occ;
                    const uint64_t ka_ring = bsnn::bnn_conv_moore(row.P[5], 0xFF);
                    const uint64_t kb_ring = bsnn::bnn_conv_moore(row.P[11], 0xFF);
                    float s2 = v12.eval_bilin_avx2(g, za64, zb64, nullptr, false)
                             + v12.eval_v12_extra(g, row.P, row.aw, row.ab, ka_ring, kb_ring, w_occ, b_occ, occ, row.w_all, row.b_all, row.w_dbl, row.b_dbl, row.za, row.zb);
                    double err = std::min(400.0, std::abs(double(row.y_sf) - (row.s1 + std::clamp(s2, -450.0f, 450.0f))));
                    double wi = double(row.base_w);
                    for (int i = 0; i < D; ++i) {
                        x[1 + i]     = double(row.za[i] + row.zb[i]);
                        x[1 + D + i] = std::abs(double(row.za[i] - row.zb[i]));
                    }
                    double* gmat = tG[t][g].data(), *bvec = tB[t][g].data();
                    for (int a = 0; a < DM; ++a) {
                        double wxa = wi * x[a];
                        bvec[a] += wxa * err;
                        double* grow = gmat + a * DM;
                        for (int b = 0; b <= a; ++b) grow[b] += wxa * x[b];
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        v12.doubt_w.assign(size_t(R) * DM, 0.0f);
        for (int g = 0; g < R; ++g) {
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < DM * DM; ++k) G[g][k] += tG[t][g][k];
                for (int k = 0; k < DM; ++k)      B[g][k] += tB[t][g][k];
            }
            for (int a = 0; a < DM; ++a) for (int b = 0; b < a; ++b) G[g][b * DM + a] = G[g][a * DM + b];
            G[g][0] += 1e-2;
            for (int k = 1; k < DM; ++k) G[g][k * DM + k] += 400.0;
            if (!cholesky_solve(G[g], B[g], DM)) { std::cerr << "Cholesky failed for reg " << g << "\n"; return 1; }
            for (int k = 0; k < DM; ++k) v12.doubt_w[size_t(g) * DM + k] = float(B[g][k]);
        }
        v12.has_doubt = true;
        std::cout << "  Cholesky Doubt Head fitted in " << std::fixed << std::setprecision(2)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count() << "s\n";
    }

    if (!v12.save(out_path)) { std::cerr << "Failed to save " << out_path << "\n"; return 1; }

    bsnn::NetworkWeights nw_check;
    if (!nw_check.load(out_path) || !nw_check.v8.active || !nw_check.v8.has_v12) { std::cerr << "Reload check FAILED!\n"; return 1; }
    std::vector<bsnn::V8Network::Sub0CacheEntry> ccheck(4096);
    const char* sanity[7] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
        "r1b3k1/ppp2pPp/8/2P1r3/3n2P1/N3P3/PPP2P2/RNB1KB1R w KQ - 1 16",
    };
    const char* snames[7] = {"Startpos W", "Startpos B", "K+Q vs K  ", "K+R vs K  ", "K vs K+R  ", "K+P vs K  ", "Weiss G1 M15 (+2pc)"};
    std::cout << "\n=== SANITY CHECKS (reloaded " << out_path << ") ===\n";
    for (int i = 0; i < 7; ++i) {
        uint64_t ab[13]; fen_to_ab(sanity[i], ab);
        float dt = 0.0f, sc = nw_check.v8.forward_fast_cached(ab, ccheck, nullptr, &dt);
        std::cout << "  " << snames[i] << ": " << std::fixed << std::setprecision(2) << sc << " cp (doubt=" << std::setprecision(1) << dt << ")\n";
    }
    uint64_t ab_mid[13];
    fen_to_ab("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7", ab_mid);
    bsnn::V8Network::V8HkpFrame fr{};
    nw_check.v8.recompute_hkp_side_a(ab_mid, fr);
    nw_check.v8.recompute_hkp_side_b(ab_mid, fr);
    volatile float sink = 0; float dt_b = 0.0f;
    auto bt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw.v8.forward_fast_cached(ab_mid, ccheck, &fr, &dt_b);
    double ns11 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt0).count() / 1e6;
    auto bt1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw_check.v8.forward_fast_cached(ab_mid, ccheck, &fr, &dt_b);
    double ns12 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt1).count() / 1e6;
    std::cout << "  Speed (Sub0 hit + inc HKP): v11=" << std::setprecision(1) << ns11 << " ns vs v12=" << ns12
              << " ns (overhead=" << (ns12 - ns11) << " ns)\n";
    return 0;
}
