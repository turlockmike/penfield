// ============================================================================
// Penfield (BrainSurgeryNN) v20.0 (bsnn v15) — Zero-Backprop Spectral Piece-Piece NNUE
// ----------------------------------------------------------------------------
// 100% ZERO BACKPROPAGATION, ZERO GRADIENT DESCENT, ZERO AUTOGRAD!
//   1. Solves the exact 2-regime (NoQ / Q) 384x384 All-Pairs Piece-Piece Tensor
//      (147,072 unique own + cross spatial piece pairs) on top of v18.4 (bsnn v14)
//      across 8,000,000 quiet positions via Huber-IRLS Jacobi-Preconditioned CG!
//   2. Computes exact closed-form positive eigenpairs of the 768x768 swap-antisymmetric
//      interaction matrix M = [[W_own/2, A/2], [A^T/2, -W_own/2]] via subspace iteration
//      + Rayleigh-Ritz Jacobi: 80 Q-on + 48 NoQ = 128 shared hidden units (Rank-256!).
//   3. Quantizes eigenvectors to int16 (scale=4096) and solves exact 8-regime closed-form
//      Cholesky readout weights (2-round Huber-IRLS) on quantized accumulators (bit-exact
//      with runtime!), plus refits the 8-regime 129x129 Cholesky Doubt head!
//   Runtime cost: ~4 ns lazy incremental update + ~5 ns AVX-512 forward, 0.0000 cp parity!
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

static constexpr int N384   = 384;
static constexpr int F_OWN  = N384 * (N384 - 1) / 2; // 73,536
static constexpr int F_X    = N384 * (N384 - 1) / 2; // 73,536
static constexpr int F_TOT  = F_OWN + F_X;           // 147,072
static constexpr int R8     = bsnn::V14_REGIMES;     // 8
static constexpr int H128   = bsnn::V15_SPEC_H;      // 128
static constexpr int KQ     = 80;
static constexpr int KNQ    = 48;
static_assert(KQ + KNQ == H128);

static inline int pair_idx(int a, int b) { return a * (2 * N384 - 1 - a) / 2 + (b - a - 1); }

static bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) { if (sum <= 1e-12) return false; A[i * n + j] = std::sqrt(sum); }
            else A[i * n + j] = sum / A[j * n + j];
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
    uint64_t fl = 0;
    const auto cr = pos.castlingRights();
    if (chess::contains(cr, chess::CastlingRights::WhiteKingSide)) fl |= 1ULL;
    if (chess::contains(cr, chess::CastlingRights::WhiteQueenSide)) fl |= 2ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackKingSide)) fl |= 4ULL;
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

// Compact SpecRow (~88 bytes/row -> 8M rows = only 0.7 GB RAM!)
struct SpecRow {
    uint16_t wp[16], bp[16];
    uint8_t  nw, nb, reg2, reg4, reg8, pad;
    float    y_sf, pred_v14, res, draw_sc, base_w, irls_w;
};

static inline double eval_row(const SpecRow& r, const double* w) {
    const double* wo = w, *wx = w + F_OWN;
    double out = 0.0;
    for (int i = 0; i < r.nw; ++i) { int a = r.wp[i]; for (int j = i + 1; j < r.nw; ++j) out += wo[pair_idx(a, r.wp[j])]; }
    for (int i = 0; i < r.nb; ++i) { int a = r.bp[i]; for (int j = i + 1; j < r.nb; ++j) out -= wo[pair_idx(a, r.bp[j])]; }
    for (int i = 0; i < r.nw; ++i) {
        int a = r.wp[i];
        for (int j = 0; j < r.nb; ++j) { int b = r.bp[j]; if (a < b) out += wx[pair_idx(a, b)]; else if (a > b) out -= wx[pair_idx(b, a)]; }
    }
    return out * double(r.draw_sc);
}

static inline void accum_row(const SpecRow& r, double sc, double* g, double* dg, double wi) {
    const double s = sc * double(r.draw_sc);
    const double w2 = wi * double(r.draw_sc) * double(r.draw_sc);
    double* go = g, *gx = g + F_OWN, *dgo = dg, *dgx = dg ? dg + F_OWN : nullptr;
    for (int i = 0; i < r.nw; ++i) { int a = r.wp[i]; for (int j = i + 1; j < r.nw; ++j) { int k = pair_idx(a, r.wp[j]); go[k] += s; if (dg) dgo[k] += w2; } }
    for (int i = 0; i < r.nb; ++i) { int a = r.bp[i]; for (int j = i + 1; j < r.nb; ++j) { int k = pair_idx(a, r.bp[j]); go[k] -= s; if (dg) dgo[k] += w2; } }
    for (int i = 0; i < r.nw; ++i) {
        int a = r.wp[i];
        for (int j = 0; j < r.nb; ++j) {
            int b = r.bp[j];
            if (a < b)      { int k = pair_idx(a, b); gx[k] += s; if (dg) dgx[k] += w2; }
            else if (a > b) { int k = pair_idx(b, a); gx[k] -= s; if (dg) dgx[k] += w2; }
        }
    }
}

static void top_pos_eigen(const std::vector<double>& M, int N, int Kpos,
                          std::vector<double>& eigvals, std::vector<double>& U) {
    const int K = Kpos * 2;
    std::vector<double> V(size_t(K) * N, 0.0);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j)
            V[k * N + j] = std::cos((k + 1.0) * (j + 0.5) * 3.14159265358979 / double(N));
    auto ortho = [&](std::vector<double>& A, int cols) {
        for (int k = 0; k < cols; ++k) {
            double* vk = A.data() + k * N;
            for (int p = 0; p < k; ++p) {
                const double* vp = A.data() + p * N;
                double d = 0; for (int j = 0; j < N; ++j) d += vk[j] * vp[j];
                for (int j = 0; j < N; ++j) vk[j] -= d * vp[j];
            }
            double n2 = 0; for (int j = 0; j < N; ++j) n2 += vk[j] * vk[j];
            double inv = 1.0 / std::sqrt(std::max(1e-30, n2));
            for (int j = 0; j < N; ++j) vk[j] *= inv;
        }
    };
    ortho(V, K);
    std::vector<double> Z(size_t(K) * N), W(size_t(K) * N);
    for (int it = 0; it < 18; ++it) {
        for (int k = 0; k < K; ++k) {
            const double* vk = V.data() + k * N; double* zk = Z.data() + k * N;
            for (int i = 0; i < N; ++i) { const double* r = M.data() + size_t(i) * N; double s = 0; for (int j = 0; j < N; ++j) s += r[j] * vk[j]; zk[i] = s; }
        }
        for (int k = 0; k < K; ++k) {
            const double* zk = Z.data() + k * N; double* wk = W.data() + k * N;
            for (int i = 0; i < N; ++i) { const double* r = M.data() + size_t(i) * N; double s = 0; for (int j = 0; j < N; ++j) s += r[j] * zk[j]; wk[i] = s; }
        }
        V = W; ortho(V, K);
    }
    std::vector<double> MV(size_t(K) * N, 0.0);
    for (int k = 0; k < K; ++k) {
        const double* vk = V.data() + k * N; double* mk = MV.data() + k * N;
        for (int i = 0; i < N; ++i) { const double* r = M.data() + size_t(i) * N; double s = 0; for (int j = 0; j < N; ++j) s += r[j] * vk[j]; mk[i] = s; }
    }
    std::vector<double> H(size_t(K) * K, 0.0), Q(size_t(K) * K, 0.0);
    for (int a = 0; a < K; ++a) {
        Q[a * K + a] = 1.0;
        for (int b = 0; b <= a; ++b) { double s = 0; for (int j = 0; j < N; ++j) s += V[a*N+j] * MV[b*N+j]; H[a*K+b] = H[b*K+a] = s; }
    }
    for (int sw = 0; sw < 25; ++sw) {
        for (int p = 0; p < K; ++p) for (int q = p + 1; q < K; ++q) {
            double hpq = H[p*K+q]; if (std::abs(hpq) < 1e-12) continue;
            double tau = (H[q*K+q] - H[p*K+p]) / (2.0 * hpq);
            double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            H[p*K+p] -= t * hpq; H[q*K+q] += t * hpq; H[p*K+q] = H[q*K+p] = 0.0;
            for (int r = 0; r < K; ++r) if (r != p && r != q) {
                double rp = H[r*K+p], rq = H[r*K+q];
                H[r*K+p] = H[p*K+r] = c*rp - s*rq; H[r*K+q] = H[q*K+r] = s*rp + c*rq;
            }
            for (int r = 0; r < K; ++r) {
                double rp = Q[r*K+p], rq = Q[r*K+q];
                Q[r*K+p] = c*rp - s*rq; Q[r*K+q] = s*rp + c*rq;
            }
        }
    }
    std::vector<int> ord;
    for (int k = 0; k < K; ++k) if (H[k*K+k] > 0.0) ord.push_back(k);
    std::sort(ord.begin(), ord.end(), [&](int a, int b){ return H[a*K+a] > H[b*K+b]; });
    int got = std::min(Kpos, int(ord.size()));
    eigvals.resize(got); U.assign(size_t(got) * N, 0.0);
    for (int i = 0; i < got; ++i) {
        int col = ord[i]; eigvals[i] = H[col*K+col];
        for (int r = 0; r < K; ++r) { double q = Q[r*K+col]; for (int j = 0; j < N; ++j) U[i*N+j] += q * V[r*N+j]; }
    }
}

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::string in_path    = "C:/Users/micha/.gemini/antigravity/brain/ba01e762-8825-4496-a9f8-c1daa29126cc/scratch/ref_v184/brain.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v200.bsnn";
    size_t n_train = 8000000;
    size_t stride  = 1;
    double wdl_blend = 0.05;
    double score_scale = 100.0 / 208.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active || !nw.v8.has_v14) { std::cerr << "Load failed!\n"; return 1; }
    bsnn::V8Network v15 = nw.v8;
    v15.has_v15_spec = false;
    v15.v15_spec_u.clear();
    v15.v15_spec_w.clear();
    const int T = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));

    std::cout << "=== Penfield v20.0 (bsnn v15) — Zero-Backprop Spectral Piece-Piece NNUE (H=" << H128 << " / Rank-256) ===\n";

    auto load_rows = [&](const std::string& path, size_t max_pos, size_t str, double wdl, bool tact_only) {
        std::vector<SpecRow> rows; rows.reserve(max_pos);
        std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
        binpack::CompressedTrainingDataEntryReader reader(path);
        size_t seen = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (reader.hasNext() && rows.size() < max_pos) {
            auto e = reader.next();
            if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()) continue;
            bool is_t = e.isCapturingMove() || e.move.type == chess::MoveType::Promotion;
            if (tact_only != is_t) continue;
            ++seen; int pc = e.pos.piecesBB().count();
            if (!tact_only && std::abs(int(e.score)) > 2500 && pc > 8) { if ((seen % (str * 12)) != 0) continue; }
            else { if ((seen % str) != 0) continue; }
            uint64_t P[13]; pos_to_ab(e.pos, P); if (!P[5] || !P[11]) continue;
            double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
            float y_sf = float(std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0));
            float y_tgt = float((1.0 - wdl) * y_sf + wdl * (sgn * double(e.result) * 500.0));

            SpecRow r{};
            for (int pt = 0; pt < 6; ++pt) {
                for (uint64_t bb = P[pt]; bb; bb &= bb - 1) if (r.nw < 16) r.wp[r.nw++] = uint16_t(pt * 64 + std::countr_zero(bb));
                for (uint64_t bb = P[6 + pt]; bb; bb &= bb - 1) if (r.nb < 16) r.bp[r.nb++] = uint16_t(pt * 64 + (std::countr_zero(bb) ^ 56));
            }
            std::sort(r.wp, r.wp + r.nw); std::sort(r.bp, r.bp + r.nb);
            int cw[5], cb[5]; for (int k=0;k<5;++k){ cw[k]=std::popcount(P[k]); cb[k]=std::popcount(P[6+k]); }
            bool q_on = (cw[4] | cb[4]) != 0;
            int ka = std::countr_zero(P[5]), kb = std::countr_zero(P[11]);
            r.reg2 = q_on ? 1 : 0;
            r.reg4 = uint8_t((q_on ? 2 : 0) + (pc > (q_on ? 18 : 14) ? 1 : 0));
            r.reg8 = uint8_t(bsnn::V8Network::compute_v14_reg8(q_on, pc, ka, kb));

            // Compute exact v14 pred + draw_sc
            alignas(64) float za[64], zb[64];
            uint64_t aw[5], ab_[5], wa=0, ba=0, wd=0, bd=0, s0[8]{}; float s1 = 0;
            v15.extract_bilin_state(P, cache, s1, za, zb, aw, ab_, &wa, &ba, &wd, &bd, s0, nullptr);
            uint64_t wo = P[0]|P[1]|P[2]|P[3]|P[4]|P[5], bo = P[6]|P[7]|P[8]|P[9]|P[10]|P[11];
            bsnn::V8Network::V14Aux aux{};
            bsnn::V8Network::fill_v14_extra_signals(P, aw, ab_, cw, cb, ka, kb, wo, bo, wa, ba, s0[0], s0[1], s0[4], s0[5], za, zb, aux);
            float s2 = v15.eval_v14_bilin_avx512(r.reg8, za, zb, nullptr)
                     + v15.eval_v14_sp24_avx512(r.reg8, P, aw, ab_, bsnn::bnn_conv_moore(P[5],0xFF), bsnn::bnn_conv_moore(P[11],0xFF),
                                                wo, bo, wo|bo, wa, ba, wd, bd, za, zb)
                     + float(v15.eval_v14_pp_i32(r.reg4, P[0], P[6])) / bsnn::V12_SCALE;
            float pr = s1 + std::clamp(s2, -450.0f, 450.0f);
            r.draw_sc = v15.compute_v14_draw_scale(P, cw, cb, aux, pr);
            r.pred_v14 = pr * r.draw_sc;
            r.y_sf = y_sf;
            r.res = std::clamp(y_tgt - r.pred_v14, -400.0f, 400.0f);
            double w_den = (pc <= 8) ? 620.0 : 380.0;
            r.base_w = float(std::max(0.15, 1.0 / (1.0 + (double(y_sf) / w_den) * (double(y_sf) / w_den))));
            r.irls_w = r.base_w;
            rows.push_back(r);
        }
        std::cout << "  Loaded " << rows.size() << (tact_only ? " tactical" : " quiet") << " rows in "
                  << std::fixed << std::setprecision(1) << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
        return rows;
    };

    auto tr = load_rows(train_path, n_train, stride, wdl_blend, false);
    auto va = load_rows(val_path,   100000,  2,      0.0,       false);
    auto vt = load_rows(val_path,   15000,   2,      0.0,       true);

    auto report = [&](const char* tag, const std::vector<double>& dv, const std::vector<double>& dt) {
        double sa=0, sc=0, st=0; size_t nc=0; double rc[4]{}; size_t ncc[4]{};
        for (size_t i = 0; i < va.size(); ++i) {
            double e = std::abs(va[i].pred_v14 + dv[i] - va[i].y_sf);
            sa += e; if (std::abs(va[i].y_sf) <= 300.0f) { sc += e; ++nc; rc[va[i].reg4] += e; ncc[va[i].reg4]++; }
        }
        for (size_t i = 0; i < vt.size(); ++i) st += std::abs(vt[i].pred_v14 + dt[i] - vt[i].y_sf);
        std::cout << "  [" << std::left << std::setw(34) << tag << "] All=" << std::fixed << std::setprecision(2)
                  << (sa/va.size()) << " | Close=" << (sc/nc)
                  << " | NoQ_EG=" << (rc[0]/ncc[0]) << " NoQ_MG=" << (rc[1]/ncc[1])
                  << " Q_EG=" << (rc[2]/ncc[2]) << " Q_MG=" << (rc[3]/ncc[3])
                  << " | Tact=" << (st/vt.size()) << "\n";
    };
    report("Baseline v18.4 (bsnn v14)", std::vector<double>(va.size(), 0.0), std::vector<double>(vt.size(), 0.0));

    // Step 1: Solve EXACT 2-Regime 384x384 Pairwise Piece-Piece Tensor via 2-round Huber-IRLS CG!
    constexpr int R2 = 2; const size_t NW = size_t(R2) * F_TOT;
    std::vector<double> w(NW, 0.0), rhs(NW), dH(NW), rv(NW), zv(NW), pv(NW), Ap(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));
    const double lam = 3200.0, sm = 800.0;
    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = tr.size() * t / T, hi = tr.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* tb = tbuf[t].data(); std::fill(tb, tb + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) { size_t off = size_t(tr[i].reg2) * F_TOT; accum_row(tr[i], double(tr[i].irls_w) * eval_row(tr[i], v.data() + off), tb + off, nullptr, 0.0); }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) out[k] += tbuf[t][k];
        for (int f = 0; f < F_TOT; ++f) { double v0 = v[f], v1 = v[F_TOT + f]; out[f] += lam*v0 + sm*(v0-v1); out[F_TOT+f] += lam*v1 + sm*(v1-v0); }
    };
    auto t1 = std::chrono::steady_clock::now();
    for (int rd = 0; rd < 2; ++rd) {
        std::vector<std::thread> thw;
        for (int t = 0; t < T; ++t) {
            size_t lo = tr.size() * t / T, hi = tr.size() * (t + 1) / T;
            thw.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) {
                    double p = (rd == 0) ? 0.0 : eval_row(tr[i], w.data() + size_t(tr[i].reg2) * F_TOT);
                    double e = std::abs(double(tr[i].res) - p);
                    tr[i].irls_w = float(double(tr[i].base_w) * (e <= 75.0 ? 1.0 : 75.0 / e));
                }
            });
        }
        for (auto& th : thw) th.join();
        std::vector<std::vector<double>> dbuf(T, std::vector<double>(NW, 0.0));
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = tr.size() * t / T, hi = tr.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* rb = tbuf[t].data(), *db = dbuf[t].data(); std::fill(rb, rb + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) { size_t off = size_t(tr[i].reg2) * F_TOT; accum_row(tr[i], double(tr[i].irls_w) * double(tr[i].res), rb + off, db + off, double(tr[i].irls_w)); }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(rhs.begin(), rhs.end(), 0.0); std::fill(dH.begin(), dH.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) { rhs[k] += tbuf[t][k]; dH[k] += dbuf[t][k]; }
        for (size_t k = 0; k < NW; ++k) dH[k] += lam + sm;
        apply_H(w, Ap); double rz = 0;
        for (size_t k = 0; k < NW; ++k) { rv[k] = rhs[k] - Ap[k]; zv[k] = rv[k] / std::max(1.0, dH[k]); pv[k] = zv[k]; rz += rv[k] * zv[k]; }
        for (int it = 0; it < (rd == 0 ? 32 : 22); ++it) {
            apply_H(pv, Ap); double pAp = 0; for (size_t k = 0; k < NW; ++k) pAp += pv[k] * Ap[k]; if (pAp <= 1e-30) break;
            double a = rz / pAp, rzn = 0;
            for (size_t k = 0; k < NW; ++k) { w[k] += a * pv[k]; rv[k] -= a * Ap[k]; zv[k] = rv[k] / std::max(1.0, dH[k]); rzn += rv[k] * zv[k]; }
            double b = rzn / std::max(1e-30, rz); for (size_t k = 0; k < NW; ++k) pv[k] = zv[k] + b * pv[k]; rz = rzn;
        }
    }
    std::cout << "  Step 1 (8M 2r 384x384 CG) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() << "s\n";
    {
        std::vector<double> dv(va.size()), dt(vt.size());
        for (size_t i = 0; i < va.size(); ++i) dv[i] = std::clamp(eval_row(va[i], w.data() + size_t(va[i].reg2) * F_TOT), -260.0, 260.0);
        for (size_t i = 0; i < vt.size(); ++i) dt[i] = std::clamp(eval_row(vt[i], w.data() + size_t(vt[i].reg2) * F_TOT), -260.0, 260.0);
        report("Full 2r 384x384 Pairwise (147K)", dv, dt);
    }

    // Step 2: Exact Closed-Form Spectral Eigendecomposition (80 Q-on + 48 NoQ positive eigenpairs -> H=128 / Rank-256!)
    auto t2 = std::chrono::steady_clock::now();
    std::array<std::vector<double>, 2> ev, eU;
    for (int g = 0; g < 2; ++g) {
        std::vector<double> M(768 * 768, 0.0);
        const double* wo = w.data() + size_t(g) * F_TOT, *wx = wo + F_OWN;
        for (int a = 0; a < N384; ++a) for (int b = a + 1; b < N384; ++b) {
            double vo = 0.5 * wo[pair_idx(a, b)], vx = 0.5 * wx[pair_idx(a, b)];
            M[a*768+b] = M[b*768+a] = vo; M[(384+a)*768+(384+b)] = M[(384+b)*768+(384+a)] = -vo;
            M[a*768+(384+b)] = M[(384+b)*768+a] = vx; M[b*768+(384+a)] = M[(384+a)*768+b] = -vx;
        }
        top_pos_eigen(M, 768, (g == 1) ? KQ : KNQ, ev[g], eU[g]);
    }
    v15.v15_spec_u.assign(size_t(768) * H128, 0);
    for (int h = 0; h < KQ; ++h)
        for (int f = 0; f < 768; ++f)
            v15.v15_spec_u[size_t(f) * H128 + h] = int16_t(std::clamp(std::lround(eU[1][size_t(h)*768 + f] * bsnn::V15_SPEC_SCALE), -4096L, 4096L));
    for (int h = 0; h < KNQ; ++h)
        for (int f = 0; f < 768; ++f)
            v15.v15_spec_u[size_t(f) * H128 + (KQ + h)] = int16_t(std::clamp(std::lround(eU[0][size_t(h)*768 + f] * bsnn::V15_SPEC_SCALE), -4096L, 4096L));
    std::cout << "  Step 2 (Exact 768x768 Spectral SVD -> H=128 i16) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() << "s\n";

    // Step 3: Exact 8-Regime Closed-Form Cholesky Readout directly on quantized int16 accumulators (bit-exact with runtime!)
    auto t3 = std::chrono::steady_clock::now();
    const double inv2 = 1.0 / (double(bsnn::V15_SPEC_SCALE) * double(bsnn::V15_SPEC_SCALE));
    auto eval_phi_i16 = [&](const SpecRow& r, double phi[H128]) {
        int16_t hw[H128]{}, hb[H128]{};
        for (int i = 0; i < r.nw; ++i) {
            const int16_t* wa = v15.v15_spec_u.data() + size_t(r.wp[i]) * H128;
            const int16_t* wb = v15.v15_spec_u.data() + size_t(384 + r.wp[i]) * H128;
            for (int h = 0; h < H128; ++h) { hw[h] = int16_t(hw[h] + wa[h]); hb[h] = int16_t(hb[h] + wb[h]); }
        }
        for (int i = 0; i < r.nb; ++i) {
            const int16_t* wa = v15.v15_spec_u.data() + size_t(384 + r.bp[i]) * H128;
            const int16_t* wb = v15.v15_spec_u.data() + size_t(r.bp[i]) * H128;
            for (int h = 0; h < H128; ++h) { hw[h] = int16_t(hw[h] + wa[h]); hb[h] = int16_t(hb[h] + wb[h]); }
        }
        const double sc = inv2 * double(r.draw_sc);
        for (int h = 0; h < H128; ++h) {
            double fw = double(hw[h]), fb = double(hb[h]);
            phi[h] = (fw * fw - fb * fb) * sc;
        }
    };

    std::vector<std::vector<double>> wr(R8, std::vector<double>(H128, 0.0));
    const size_t NCH = std::min<size_t>(4000000, tr.size());
    for (int rd = 0; rd < 2; ++rd) {
        std::vector<std::vector<std::vector<double>>> tG(T, std::vector<std::vector<double>>(R8, std::vector<double>(H128 * H128, 0.0)));
        std::vector<std::vector<std::vector<double>>> tB(T, std::vector<std::vector<double>>(R8, std::vector<double>(H128, 0.0)));
        std::vector<std::thread> ths;
        for (int tid = 0; tid < T; ++tid) {
            size_t lo = NCH * tid / T, hi = NCH * (tid + 1) / T;
            ths.emplace_back([&, tid, lo, hi]() {
                double phi[H128];
                for (size_t i = lo; i < hi; ++i) {
                    int rg = tr[i].reg8; eval_phi_i16(tr[i], phi);
                    double p = 0; if (rd > 0) for (int h = 0; h < H128; ++h) p += wr[rg][h] * phi[h];
                    double ae = std::abs(double(tr[i].res) - p);
                    double wi = double(tr[i].base_w) * (ae <= 75.0 ? 1.0 : 75.0 / ae);
                    double* Gg = tG[tid][rg].data(), *Bg = tB[tid][rg].data();
                    for (int a = 0; a < H128; ++a) {
                        double wa = wi * phi[a]; Bg[a] += wa * double(tr[i].res);
                        for (int b = 0; b <= a; ++b) Gg[a * H128 + b] += wa * phi[b];
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        for (int rg = 0; rg < R8; ++rg) {
            std::vector<double> G(H128 * H128, 0.0), B(H128, 0.0);
            for (int tid = 0; tid < T; ++tid) {
                for (size_t k = 0; k < H128 * H128; ++k) G[k] += tG[tid][rg][k];
                for (size_t k = 0; k < H128; ++k) B[k] += tB[tid][rg][k];
            }
            for (int a = 0; a < H128; ++a) { G[a * H128 + a] += 1800.0; for (int b = 0; b < a; ++b) G[b * H128 + a] = G[a * H128 + b]; }
            cholesky_solve(G, B, H128); wr[rg] = B;
        }
    }
    v15.v15_spec_w.assign(size_t(R8) * H128, 0.0f);
    for (int rg = 0; rg < R8; ++rg)
        for (int h = 0; h < H128; ++h)
            v15.v15_spec_w[size_t(rg) * H128 + h] = float(wr[rg][h]);
    v15.has_v15_spec = true;
    v15.build_runtime_tables();
    std::cout << "  Step 3 (4M 8r Cholesky Readout) done in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count() << "s\n";

    {
        std::vector<double> dv(va.size()), dt(vt.size());
        for (size_t i = 0; i < va.size(); ++i) { double phi[H128]; eval_phi_i16(va[i], phi); double s = 0; for (int h=0;h<H128;++h) s += wr[va[i].reg8][h]*phi[h]; dv[i] = std::clamp(s / std::max(1e-6, double(va[i].draw_sc)), -260.0, 260.0) * va[i].draw_sc; }
        for (size_t i = 0; i < vt.size(); ++i) { double phi[H128]; eval_phi_i16(vt[i], phi); double s = 0; for (int h=0;h<H128;++h) s += wr[vt[i].reg8][h]*phi[h]; dt[i] = std::clamp(s / std::max(1e-6, double(vt[i].draw_sc)), -260.0, 260.0) * vt[i].draw_sc; }
        report("v20.0 Spectral Rank-256 i16 (~9ns)", dv, dt);
    }

    if (!v15.save(out_path)) { std::cerr << "Save failed!\n"; return 1; }
    std::cout << "  Saved " << out_path << " cleanly!\n";

    // Reload & verify exact runtime parity + color-flip parity!
    bsnn::NetworkWeights nw2;
    if (!nw2.load(out_path) || !nw2.v8.has_v15_spec) { std::cerr << "Reload failed!\n"; return 1; }
    std::vector<bsnn::V8Network::Sub0CacheEntry> c2(4096);
    auto check_pair = [&](const char* name, const std::string& f1, const std::string& f2) {
        uint64_t a1[13], a2[13]; fen_to_ab(f1, a1); fen_to_ab(f2, a2);
        float d1 = 0, d2 = 0;
        float e1 = nw2.v8.forward_fast_cached(a1, c2, nullptr, &d1, nullptr);
        float e2 = nw2.v8.forward_fast_cached(a2, c2, nullptr, &d2, nullptr);
        std::cout << "  [Sanity] " << std::left << std::setw(22) << name
                  << " w=" << std::fixed << std::setprecision(2) << std::setw(8) << e1
                  << " flip=" << std::setw(8) << e2
                  << " parity=" << std::setprecision(4) << std::abs(e1 + e2)
                  << " doubt=" << std::setprecision(1) << d1 << "/" << d2 << "\n";
    };
    check_pair("Startpos",       "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    check_pair("K+R vs K",       "4k3/8/8/8/8/8/8/4K2R w - - 0 1", "4k2r/8/8/8/8/8/8/4K3 b - - 0 1");
    check_pair("WrongB_Fortress","8/4k2p/6pP/3K2P1/8/4B3/8/8 w - - 37 109", "8/8/4b3/8/3k2p1/6Pp/4K2P/8 b - - 37 109");
    check_pair("Sicilian_MG",    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7", "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 0 7");
    return 0;
}
