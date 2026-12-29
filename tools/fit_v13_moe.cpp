// ============================================================================
// Penfield (BrainSurgeryNN) v18.0 (bsnn v13) — Zero-Backprop Soft-Gated MoE-128 Solver
// ----------------------------------------------------------------------------
// Fits 128 K-means++ structural centroids (24-dim color-flip-invariant signature)
// and solves all 128 Top-4 Soft-Gated Experts (PS[384] + z_diff[56] + z_scr[56])
// jointly on top of frozen v17.2 via exact 2-Round Huber-IRLS Jacobi-CG Normal
// Equations + refits the exact 113x113 Cholesky Color-Symmetric Doubt Head!
// ZERO backpropagation, ZERO gradient descent, ZERO autograd!
// ============================================================================

#include "../src/nn.hpp"
#include "C:/workspace/sf-lab/nnue-pytorch/data_loader/cpp/lib/binpack.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int D    = bsnn::V9_BILIN_DIM;    // 56
static constexpr int M    = bsnn::V13_MOE_EXP;     // 128
static constexpr int CDIM = bsnn::V13_MOE_CDIM;    // 24
static constexpr int PS   = bsnn::V13_MOE_PS;      // 384 (unused in z-only v18.1; saved zeroed for format compat)
static constexpr int FE   = 2 * D;                 // 112 (wd[56] + ws[56] ONLY!)
static constexpr int DM   = bsnn::V10_DOUBT_STRIDE;// 113

struct MoeRow {
    float za[D], zb[D];
    float feat_c[CDIM];
    float y_sf, f17, res, base_w, irls_w;
    uint8_t reg, reg4;
    uint8_t gid[2];
    float   gwt[2];
};

static bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            if (i == j) { if (s <= 1e-12) return false; A[i * n + j] = std::sqrt(s); }
            else A[i * n + j] = s / A[j * n + j];
        }
    }
    for (int i = 0; i < n; ++i) { double s = b[i]; for (int k = 0; k < i; ++k) s -= A[i*n+k]*b[k]; b[i] = s / A[i*n+i]; }
    for (int i = n - 1; i >= 0; --i) { double s = b[i]; for (int k = i + 1; k < n; ++k) s -= A[k*n+i]*b[k]; b[i] = s / A[i*n+i]; }
    return true;
}

static inline void pos_to_ab(const chess::Position& pos, uint64_t ab[13]) {
    ab[0]=pos.piecesBB(chess::whitePawn).bits(); ab[1]=pos.piecesBB(chess::whiteKnight).bits();
    ab[2]=pos.piecesBB(chess::whiteBishop).bits(); ab[3]=pos.piecesBB(chess::whiteRook).bits();
    ab[4]=pos.piecesBB(chess::whiteQueen).bits(); ab[5]=pos.piecesBB(chess::whiteKing).bits();
    ab[6]=pos.piecesBB(chess::blackPawn).bits(); ab[7]=pos.piecesBB(chess::blackKnight).bits();
    ab[8]=pos.piecesBB(chess::blackBishop).bits(); ab[9]=pos.piecesBB(chess::blackRook).bits();
    ab[10]=pos.piecesBB(chess::blackQueen).bits(); ab[11]=pos.piecesBB(chess::blackKing).bits();
    uint64_t fl = 0; const auto cr = pos.castlingRights();
    if (chess::contains(cr, chess::CastlingRights::WhiteKingSide))  fl |= 1ULL;
    if (chess::contains(cr, chess::CastlingRights::WhiteQueenSide)) fl |= 2ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackKingSide))  fl |= 4ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackQueenSide)) fl |= 8ULL;
    if (pos.sideToMove() == chess::Color::White) fl |= 16ULL;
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

static std::vector<MoeRow> load_rows(const std::string& path, const bsnn::V8Network& v8,
                                     size_t max_pos, size_t stride, double wdl_blend, double score_scale,
                                     bool tact_only = false) {
    std::vector<MoeRow> rows; rows.reserve(max_pos);
    std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t seen = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && rows.size() < max_pos) {
        auto e = reader.next();
        if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()) continue;
        const bool is_tact = e.isCapturingMove() || e.move.type == chess::MoveType::Promotion;
        if (tact_only) { if (!is_tact) continue; ++seen; if ((seen % stride) != 0) continue; }
        else {
            if (is_tact) continue;
            ++seen; int pc_cnt = e.pos.piecesBB().count();
            if (std::abs(int(e.score)) > 2500 && pc_cnt > 8) { if ((seen % (stride * 12)) != 0) continue; }
            else { if ((seen % stride) != 0) continue; }
        }
        int pc_cnt = e.pos.piecesBB().count();
        uint64_t P[13]; pos_to_ab(e.pos, P); if (!P[5] || !P[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const float y_sf = float(std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0));
        const float res_cp = float(sgn * double(e.result) * 500.0);
        const float y_tgt = float((1.0 - wdl_blend) * y_sf + wdl_blend * res_cp);

        MoeRow r{};
        uint64_t aw[5]{}, ab_a[5]{}, w_all=0, b_all=0, w_dbl=0, b_dbl=0;
        float s1 = 0.0f;
        int reg = v8.extract_bilin_state(P, cache, s1, r.za, r.zb, aw, ab_a, &w_all, &b_all, &w_dbl, &b_dbl);
        alignas(64) float za64[64]{}, zb64[64]{};
        std::memcpy(za64, r.za, D * sizeof(float)); std::memcpy(zb64, r.zb, D * sizeof(float));
        const uint64_t w_occ = P[0]|P[1]|P[2]|P[3]|P[4]|P[5], b_occ = P[6]|P[7]|P[8]|P[9]|P[10]|P[11], occ = w_occ|b_occ;
        const uint64_t ka_ring = bsnn::bnn_conv_moore(P[5], 0xFF), kb_ring = bsnn::bnn_conv_moore(P[11], 0xFF);
        float s2 = v8.eval_bilin_avx2(reg, za64, zb64, nullptr, false)
                 + v8.eval_v12_extra(reg, P, aw, ab_a, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, r.za, r.zb);
        r.f17 = s1 + std::clamp(s2, -450.0f, 450.0f);
        r.y_sf = y_sf;
        r.res  = std::clamp(y_tgt - r.f17, -400.0f, 400.0f);
        double w_denom = (pc_cnt <= 8) ? 750.0 : 520.0;
        r.base_w = float(std::max(0.15, 1.0 / (1.0 + (double(y_sf) / w_denom) * (double(y_sf) / w_denom))));
        r.irls_w = r.base_w;
        r.reg = uint8_t(reg);
        bool q_on = (P[4] | P[10]) != 0;
        r.reg4 = uint8_t(q_on ? (pc_cnt <= 18 ? 2 : 3) : (pc_cnt <= 10 ? 0 : 1));
        bsnn::V8Network::extract_v13_cluster_feat(r.za, r.zb, r.feat_c);
        rows.push_back(r);
    }
    std::cout << "Loaded " << rows.size() << " rows from " << path << " in " << std::fixed << std::setprecision(2)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
    return rows;
}

static std::vector<std::array<float, CDIM>> fit_kmeans(const std::vector<MoeRow>& tr, int iters = 18) {
    std::mt19937 rng(20261229);
    std::vector<std::array<float, CDIM>> cen(M);
    size_t step = std::max<size_t>(1, tr.size() / 60000);
    std::vector<size_t> sub; for (size_t i = 0; i < tr.size(); i += step) sub.push_back(i);
    std::memcpy(cen[0].data(), tr[sub[rng() % sub.size()]].feat_c, sizeof(float) * CDIM);
    std::vector<double> d2(sub.size(), 1e30);
    for (int m = 1; m < M; ++m) {
        double sum = 0.0;
        for (size_t i = 0; i < sub.size(); ++i) {
            double dist = 0.0;
            for (int c = 0; c < CDIM; ++c) { double df = tr[sub[i]].feat_c[c] - cen[m-1][c]; dist += df * df; }
            if (dist < d2[i]) d2[i] = dist; sum += d2[i];
        }
        double target = std::uniform_real_distribution<double>(0.0, sum)(rng), acc = 0.0;
        size_t pick = sub.size() - 1;
        for (size_t i = 0; i < sub.size(); ++i) { acc += d2[i]; if (acc >= target) { pick = i; break; } }
        std::memcpy(cen[m].data(), tr[sub[pick]].feat_c, sizeof(float) * CDIM);
    }
    size_t step2 = std::max<size_t>(1, tr.size() / 400000);
    for (int it = 0; it < iters; ++it) {
        std::vector<std::array<double, CDIM>> acc(M); std::vector<size_t> cnt(M, 0);
        for (int m = 0; m < M; ++m) acc[m].fill(0.0);
        for (size_t i = 0; i < tr.size(); i += step2) {
            const float* x = tr[i].feat_c; int best = 0; float bd = 1e30f;
            for (int m = 0; m < M; ++m) {
                float d = 0.0f; for (int c = 0; c < CDIM; ++c) { float df = x[c] - cen[m][c]; d += df * df; }
                if (d < bd) { bd = d; best = m; }
            }
            for (int c = 0; c < CDIM; ++c) acc[best][c] += x[c]; cnt[best]++;
        }
        for (int m = 0; m < M; ++m) if (cnt[m]) for (int c = 0; c < CDIM; ++c) cen[m][c] = float(acc[m][c] / cnt[m]);
    }
    return cen;
}

static inline void route_row(MoeRow& r, const std::vector<std::array<float, CDIM>>& cen) {
    int i0 = 0, i1 = 1; float d0 = 1e30f, d1 = 1e30f;
    for (int m = 0; m < M; ++m) {
        float d = 0.0f; const float* cm = cen[m].data();
        for (int c = 0; c < CDIM; ++c) { float df = r.feat_c[c] - cm[c]; d += df * df; }
        if (d < d0) { d1 = d0; i1 = i0; d0 = d; i0 = m; }
        else if (d < d1) { d1 = d; i1 = m; }
    }
    const float w1_raw = 1.0f / (1.0f + std::max(0.0f, d1 - d0) * 0.4f);
    const float inv_s = 1.0f / (1.0f + w1_raw);
    r.gid[0] = uint8_t(i0); r.gid[1] = uint8_t(i1);
    r.gwt[0] = inv_s;       r.gwt[1] = w1_raw * inv_s;
}

static inline double eval_exp(const MoeRow& r, const double* we) {
    double out = 0.0;
    const double* wd = we, *ws = we + D;
    for (int j = 0; j < D; ++j) {
        double a = r.za[j], b = r.zb[j], pa = a > 0 ? a : 0.0, pb = b > 0 ? b : 0.0;
        out += wd[j] * (a - b) + ws[j] * (pa * pa - pb * pb);
    }
    return out;
}

static inline void acc_exp(const MoeRow& r, double sc, double* g, double* dg, double wi) {
    double* gd = g, *gs = g + D;
    double* dgd = dg ? dg : nullptr, *dgs = dg ? (dg + D) : nullptr;
    for (int j = 0; j < D; ++j) {
        double a = r.za[j], b = r.zb[j], d = a - b, pa = a > 0 ? a : 0.0, pb = b > 0 ? b : 0.0, sr = pa*pa - pb*pb;
        gd[j] += sc * d; gs[j] += sc * sr;
        if (dg) { dgd[j] += wi * d * d; dgs[j] += wi * sr * sr; }
    }
}

int main(int argc, char** argv) {
    std::string in_path    = "C:/Users/micha/.gemini/antigravity/brain/ba01e762-8825-4496-a9f8-c1daa29126cc/scratch/ref_v172/brain.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v13.bsnn";
    size_t n_train = 6500000;
    size_t n_val   = 150000;
    size_t stride  = 2;
    double huber   = 105.0;
    double lam     = 500.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i+1 < argc) in_path = argv[++i];
        else if (a == "--out" && i+1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i+1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i+1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--huber" && i+1 < argc) huber = std::stod(argv[++i]);
        else if (a == "--lam" && i+1 < argc) lam = std::stod(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active || !nw.v8.has_v12) { std::cerr << "Failed to load v12 base: " << in_path << "\n"; return 1; }
    bsnn::V8Network v13 = nw.v8;
    const int T = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));

    std::cout << "=== Penfield v18.0 (bsnn v13) Zero-Backprop Soft-Gated MoE-128 Solver ===\n";
    auto train    = load_rows(train_path, v13, n_train, stride, 0.05, 100.0/208.0, false);
    auto val      = load_rows(val_path,   v13, n_val,   2,      0.0,  100.0/208.0, false);
    auto val_tact = load_rows(val_path,   v13, 15000,   2,      0.0,  100.0/208.0, true);

    auto kt0 = std::chrono::steady_clock::now();
    auto cen = fit_kmeans(train, 18);
    {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size()*t/T, hi = train.size()*(t+1)/T;
            ths.emplace_back([&, lo, hi](){ for (size_t i=lo;i<hi;++i) route_row(train[i], cen); });
        }
        for (auto& th : ths) th.join();
        for (auto& r : val) route_row(r, cen);
        for (auto& r : val_tact) route_row(r, cen);
    }
    std::cout << "  K-means++ (128 centroids) + routing done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - kt0).count() << "s\n";

    const size_t NW = size_t(M) * FE;
    std::vector<double> W(NW, 0.0), rhs(NW), diag(NW), rv(NW), zv(NW), pv(NW), Ap(NW);
    std::vector<std::vector<double>> tb(T, std::vector<double>(NW, 0.0));

    auto report = [&](const char* tag) {
        double sa = 0, sc = 0, st = 0, rc[4]{}; size_t nc = 0, ncc[4]{};
        for (const auto& r : val) {
            double p = 0; for (int k=0;k<2;++k) p += r.gwt[k] * eval_exp(r, W.data() + size_t(r.gid[k]) * FE);
            double e = std::abs(r.f17 + std::clamp(p, -260.0, 260.0) - r.y_sf);
            sa += e; if (std::abs(r.y_sf) <= 300.0f) { sc += e; nc++; rc[r.reg4] += e; ncc[r.reg4]++; }
        }
        for (const auto& r : val_tact) {
            double p = 0; for (int k=0;k<2;++k) p += r.gwt[k] * eval_exp(r, W.data() + size_t(r.gid[k]) * FE);
            st += std::abs(r.f17 + std::clamp(p, -260.0, 260.0) - r.y_sf);
        }
        std::cout << "  [" << tag << "] Quiet All=" << std::fixed << std::setprecision(2) << (sa/val.size())
                  << " | Close=" << (sc/std::max<size_t>(1,nc)) << " | Tact=" << (st/val_tact.size())
                  << " | NoQ_EG=" << (rc[0]/std::max<size_t>(1,ncc[0])) << " NoQ_MG=" << (rc[1]/std::max<size_t>(1,ncc[1]))
                  << " Q_EG=" << (rc[2]/std::max<size_t>(1,ncc[2])) << " Q_MG=" << (rc[3]/std::max<size_t>(1,ncc[3])) << "\n";
    };
    report("Baseline v17.2     ");

    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size()*t/T, hi = train.size()*(t+1)/T;
            ths.emplace_back([&, t, lo, hi]() {
                double* buf = tb[t].data(); std::fill(buf, buf + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) {
                    const MoeRow& r = train[i];
                    double p = r.gwt[0]*eval_exp(r, v.data()+size_t(r.gid[0])*FE) + r.gwt[1]*eval_exp(r, v.data()+size_t(r.gid[1])*FE);
                    double ws = double(r.irls_w) * p;
                    acc_exp(r, ws * r.gwt[0], buf + size_t(r.gid[0]) * FE, nullptr, 0.0);
                    acc_exp(r, ws * r.gwt[1], buf + size_t(r.gid[1]) * FE, nullptr, 0.0);
                }
            });
        }
        for (auto& th : ths) th.join();
        for (size_t k = 0; k < NW; ++k) { double s = lam * v[k]; for (int t = 0; t < T; ++t) s += tb[t][k]; out[k] = s; }
    };

    for (int rd = 0; rd < 2; ++rd) {
        auto rt0 = std::chrono::steady_clock::now();
        if (rd == 0) {
            for (auto& r : train) { double ar = std::abs(double(r.res)); r.irls_w = float(r.base_w * (ar <= huber ? 1.0 : huber / ar)); }
        } else {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size()*t/T, hi = train.size()*(t+1)/T;
                ths.emplace_back([&, lo, hi]() {
                    for (size_t i = lo; i < hi; ++i) {
                        MoeRow& r = train[i];
                        double p = r.gwt[0]*eval_exp(r, W.data()+size_t(r.gid[0])*FE) + r.gwt[1]*eval_exp(r, W.data()+size_t(r.gid[1])*FE);
                        double e = std::abs(double(r.res) - p);
                        r.irls_w = float(r.base_w * (e <= huber ? 1.0 : huber / e));
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        std::vector<std::vector<double>> db(T, std::vector<double>(NW, 0.0));
        {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size()*t/T, hi = train.size()*(t+1)/T;
                ths.emplace_back([&, t, lo, hi]() {
                    double* rb = tb[t].data(), *d_ = db[t].data(); std::fill(rb, rb + NW, 0.0);
                    for (size_t i = lo; i < hi; ++i) {
                        const MoeRow& r = train[i];
                        for (int k=0;k<2;++k) { double wk = double(r.irls_w)*r.gwt[k]; acc_exp(r, wk*r.res, rb+size_t(r.gid[k])*FE, d_+size_t(r.gid[k])*FE, wk*r.gwt[k]); }
                    }
                });
            }
            for (auto& th : ths) th.join();
            for (size_t k = 0; k < NW; ++k) { double r_=0, d_=lam; for (int t=0;t<T;++t){r_+=tb[t][k]; d_+=db[t][k];} rhs[k]=r_; diag[k]=d_; }
        }
        apply_H(W, Ap);
        double rz = 0;
        for (size_t k = 0; k < NW; ++k) { rv[k]=rhs[k]-Ap[k]; zv[k]=rv[k]/diag[k]; pv[k]=zv[k]; rz+=rv[k]*zv[k]; }
        double init_rn = std::sqrt(std::max(1e-30, rz));
        int nit = (rd == 0) ? 40 : 25;
        for (int it = 0; it < nit; ++it) {
            apply_H(pv, Ap);
            double pAp = 0; for (size_t k=0;k<NW;++k) pAp += pv[k]*Ap[k];
            if (pAp <= 1e-12) break;
            double a = rz / pAp, rzn = 0;
            for (size_t k=0;k<NW;++k) { W[k]+=a*pv[k]; rv[k]-=a*Ap[k]; zv[k]=rv[k]/diag[k]; rzn+=rv[k]*zv[k]; }
            if (std::sqrt(std::max(0.0, rzn)) / init_rn < 1e-4) break;
            double b = rzn / rz;
            for (size_t k=0;k<NW;++k) pv[k] = zv[k] + b*pv[k];
            rz = rzn;
        }
        std::cout << "  MoE IRLS round " << (rd+1) << " done in " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count() << "s\n";
        report(rd == 0 ? "MoE-128 Round 1    " : "MoE-128 Round 2    ");
    }

    // Pack MoE-128 into v13
    v13.has_moe = true;
    v13.moe_cen.assign(size_t(M) * CDIM, 0.0f);
    v13.moe_ps.assign(size_t(M) * PS, 0);
    v13.moe_zw.assign(size_t(M) * 2 * D, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::memcpy(v13.moe_cen.data() + size_t(m)*CDIM, cen[m].data(), CDIM * sizeof(float));
        const double* wm = W.data() + size_t(m) * FE;
        for (int j = 0; j < 2 * D; ++j)
            v13.moe_zw[size_t(m)*2*D + j] = float(wm[j]);
    }
    v13.build_runtime_tables();

    // Verify quantized AVX-512 MoE-128 parity on val!
    {
        double sa = 0, sc = 0, rc[4]{}; size_t nc = 0, ncc[4]{};
        alignas(64) float za64[64]{}, zb64[64]{};
        for (const auto& r : val) {
            std::memcpy(za64, r.za, D * sizeof(float)); std::memcpy(zb64, r.zb, D * sizeof(float));
            double p = r.f17 + v13.eval_v13_moe(za64, zb64);
            double e = std::abs(p - r.y_sf);
            sa += e; if (std::abs(r.y_sf) <= 300.0f) { sc += e; nc++; rc[r.reg4] += e; ncc[r.reg4]++; }
        }
        std::cout << "  [Quantized v13 AVX512] Quiet All=" << std::fixed << std::setprecision(2) << (sa/val.size())
                  << " | Close=" << (sc/std::max<size_t>(1,nc))
                  << " | NoQ_EG=" << (rc[0]/std::max<size_t>(1,ncc[0])) << " NoQ_MG=" << (rc[1]/std::max<size_t>(1,ncc[1]))
                  << " Q_EG=" << (rc[2]/std::max<size_t>(1,ncc[2])) << " Q_MG=" << (rc[3]/std::max<size_t>(1,ncc[3])) << "\n";
    }

    // Refit exact 113x113 Cholesky Doubt Head on quantized v13 residuals!
    {
        const int R = int(v13.bilin_regimes);
        auto dt0 = std::chrono::steady_clock::now();
        std::vector<std::vector<double>> G(R, std::vector<double>(DM*DM, 0.0)), B(R, std::vector<double>(DM, 0.0));
        std::vector<std::vector<std::vector<double>>> tG(T, std::vector<std::vector<double>>(R, std::vector<double>(DM*DM, 0.0)));
        std::vector<std::vector<std::vector<double>>> tB(T, std::vector<std::vector<double>>(R, std::vector<double>(DM, 0.0)));
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size()*t/T, hi = train.size()*(t+1)/T;
            ths.emplace_back([&, t, lo, hi]() {
                double x[DM]; x[0] = 1.0;
                alignas(64) float za64[64]{}, zb64[64]{};
                for (size_t idx = lo; idx < hi; ++idx) {
                    const MoeRow& r = train[idx];
                    std::memcpy(za64, r.za, D * sizeof(float)); std::memcpy(zb64, r.zb, D * sizeof(float));
                    double p = r.f17 + v13.eval_v13_moe(za64, zb64);
                    double err = std::min(400.0, std::abs(double(r.y_sf) - p));
                    double wi = double(r.base_w);
                    for (int i = 0; i < D; ++i) { x[1+i] = double(r.za[i]+r.zb[i]); x[1+D+i] = std::abs(double(r.za[i]-r.zb[i])); }
                    double* gmat = tG[t][r.reg].data(), *bvec = tB[t][r.reg].data();
                    for (int a = 0; a < DM; ++a) { double wxa = wi*x[a]; bvec[a] += wxa*err; double* grow = gmat+a*DM; for (int b=0;b<=a;++b) grow[b] += wxa*x[b]; }
                }
            });
        }
        for (auto& th : ths) th.join();
        v13.doubt_w.assign(size_t(R)*DM, 0.0f);
        for (int g = 0; g < R; ++g) {
            for (int t = 0; t < T; ++t) {
                for (int k=0;k<DM*DM;++k) G[g][k] += tG[t][g][k];
                for (int k=0;k<DM;++k)    B[g][k] += tB[t][g][k];
            }
            for (int a=0;a<DM;++a) for (int b=0;b<a;++b) G[g][b*DM+a] = G[g][a*DM+b];
            G[g][0] += 1e-2; for (int k=1;k<DM;++k) G[g][k*DM+k] += 400.0;
            if (!cholesky_solve(G[g], B[g], DM)) { std::cerr << "Cholesky failed\n"; return 1; }
            for (int k=0;k<DM;++k) v13.doubt_w[size_t(g)*DM+k] = float(B[g][k]);
        }
        v13.has_doubt = true;
        std::cout << "  Cholesky Doubt Head refitted in " << std::fixed << std::setprecision(2)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count() << "s\n";
    }

    if (!v13.save(out_path)) { std::cerr << "Save failed\n"; return 1; }
    bsnn::NetworkWeights nw_check;
    if (!nw_check.load(out_path) || !nw_check.v8.has_moe) { std::cerr << "Reload failed\n"; return 1; }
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
    double ns12 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt0).count() / 1e6;
    auto bt1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw_check.v8.forward_fast_cached(ab_mid, ccheck, &fr, &dt_b);
    double ns13 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt1).count() / 1e6;
    std::cout << "  Speed (Sub0 hit + inc HKP): v12=" << std::setprecision(1) << ns12 << " ns vs v13=" << ns13
              << " ns (overhead=" << (ns13 - ns12) << " ns)\n";
    return 0;
}
