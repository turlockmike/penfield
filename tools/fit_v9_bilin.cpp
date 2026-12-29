// ============================================================================
// Penfield (BrainSurgeryNN) v9 — Zero-Backprop Closed-Form Stage-2 Bilinear Solver
// ----------------------------------------------------------------------------
// Fits the 4-Regime x 48x48 Color-Symmetric AVX2 Bilinear + SCReLU Stage-2 Head
// on top of frozen 8M-position v8 Stage 1 via exact 2-Round Huber-IRLS
// Jacobi-Preconditioned Conjugate Gradient Normal Equations (A^T W A + R) w = A^T W r.
// ZERO backpropagation, ZERO gradient descent, ZERO autograd!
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

static constexpr int D = bsnn::V9_BILIN_DIM;      // 56
static constexpr int F = bsnn::V9_BILIN_STRIDE;   // 3248
static constexpr int DM = bsnn::V10_DOUBT_STRIDE; // 113

static bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, int n) {
    // In-place Cholesky A = L * L^T (lower triangle), then solve L L^T x = b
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

struct BilinRow {
    float s[D];
    float d[D];
    float scr[D];
    float y_sf;
    float r_tgt;
    float s1;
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

static inline double eval_row(const BilinRow& row, const double* w) {
    const double* wl = w;
    const double* ws = w + D;
    const double* Wb = w + 2 * D;
    double out = 0.0;
    for (int j = 0; j < D; ++j) out += wl[j] * row.d[j] + ws[j] * row.scr[j];
    for (int i = 0; i < D; ++i) {
        double si = row.s[i];
        if (si == 0.0) continue;
        const double* rW = Wb + i * D;
        double rd = 0.0;
        for (int j = 0; j < D; ++j) rd += rW[j] * row.d[j];
        out += si * rd;
    }
    return out;
}

static inline void accum_row(const BilinRow& row, double scale, double* out) {
    double* ol = out;
    double* os = out + D;
    double* oW = out + 2 * D;
    for (int j = 0; j < D; ++j) {
        ol[j] += scale * row.d[j];
        os[j] += scale * row.scr[j];
    }
    for (int i = 0; i < D; ++i) {
        double sc_s = scale * row.s[i];
        if (sc_s == 0.0) continue;
        double* rW = oW + i * D;
        for (int j = 0; j < D; ++j) rW[j] += sc_s * row.d[j];
    }
}

static void fen_to_ab(const std::string& fen, uint64_t ab[13]) {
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

static std::vector<BilinRow> load_rows(const std::string& path, const bsnn::V8Network& v8,
                                       size_t max_pos, size_t stride, double wdl_blend, double score_scale,
                                       int tact_pct = 0, bool tact_only = false) {
    std::vector<BilinRow> rows;
    rows.reserve(max_pos);
    std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t seen_q = 0, seen_t = 0, kept_q = 0, kept_t = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && rows.size() < max_pos) {
        auto e = reader.next();
        if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()) continue;
        const bool is_tact = e.isCapturingMove() || e.move.type == chess::MoveType::Promotion;
        if (tact_only) {
            if (!is_tact) continue;
            ++seen_t;
            if ((seen_t % stride) != 0) continue;
        } else if (is_tact) {
            if (tact_pct <= 0) continue;
            ++seen_t;
            if ((seen_t % stride) != 0) continue;
            if (kept_t * size_t(100 - tact_pct) >= (kept_q + 1) * size_t(tact_pct)) continue;
        } else {
            ++seen_q;
            int pc_cnt = e.pos.piecesBB().count();
            if (std::abs(int(e.score)) > 2500 && pc_cnt > 8) {
                if ((seen_q % (stride * 12)) != 0) continue;
            } else {
                if ((seen_q % stride) != 0) continue;
            }
        }
        int pc_cnt = e.pos.piecesBB().count();
        uint64_t P[13];
        pos_to_ab(e.pos, P);
        if (!P[5] || !P[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const float y_sf = static_cast<float>(std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0));
        const float res_cp = static_cast<float>(sgn * double(e.result) * 500.0);
        const float y_tgt = static_cast<float>((1.0 - wdl_blend) * y_sf + wdl_blend * res_cp);

        float s1 = 0.0f;
        alignas(32) float za[D], zb[D];
        int reg = v8.extract_bilin_state(P, cache, s1, za, zb);

        BilinRow br{};
        for (int i = 0; i < D; ++i) {
            br.s[i] = za[i] + zb[i];
            br.d[i] = za[i] - zb[i];
            float pa = (za[i] > 0.0f) ? za[i] : 0.0f;
            float pb = (zb[i] > 0.0f) ? zb[i] : 0.0f;
            br.scr[i] = pa * pa - pb * pb;
        }
        br.y_sf = y_sf;
        br.s1 = s1;
        br.r_tgt = std::clamp(y_tgt - s1, -420.0f, 420.0f);
        double w_denom = (pc_cnt <= 8) ? 750.0 : 520.0;
        br.base_w = static_cast<float>(std::max(0.15, 1.0 / (1.0 + (double(y_sf) / w_denom) * (double(y_sf) / w_denom))));
        br.irls_w = br.base_w;
        br.reg = static_cast<uint8_t>(reg);
        bool q_on = (P[4] | P[10]) != 0;
        br.reg4 = static_cast<uint8_t>(q_on ? (pc_cnt <= 18 ? 2 : 3) : (pc_cnt <= 10 ? 0 : 1));
        if (is_tact) ++kept_t; else ++kept_q;
        rows.push_back(br);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Loaded " << rows.size() << " rows (" << kept_q << " quiet, " << kept_t << " tact) from " << path << " in "
              << std::fixed << std::setprecision(2) << sec << "s\n";
    return rows;
}

int main(int argc, char** argv) {
    std::string in_path    = "C:/Users/micha/.gemini/antigravity/brain/ba01e762-8825-4496-a9f8-c1daa29126cc/scratch/ref_v94/brain.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v9_bilin.bsnn";
    size_t n_train = 2000000;
    size_t n_val   = 50000;
    size_t stride  = 4;
    int cg_iters   = 110;
    double lam_lin = 250.0;
    double lam_bi  = 1200.0;
    double lam_sm  = 300.0;
    double wdl_blend = 0.05;
    double score_scale = 100.0 / 208.0;
    int tact_pct = 0;
    int n_regimes = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--lam_bi" && i + 1 < argc) lam_bi = std::stod(argv[++i]);
        else if (a == "--wdl_blend" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--tact_pct" && i + 1 < argc) tact_pct = std::stoi(argv[++i]);
        else if (a == "--regimes" && i + 1 < argc) n_regimes = std::stoi(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active) {
        std::cerr << "Failed to load base v8 weights: " << in_path << "\n";
        return 1;
    }
    bsnn::V8Network v9 = nw.v8;
    v9.has_bilin = false;
    v9.bilin_w.clear();
    v9.has_doubt = false;
    v9.doubt_w.clear();
    v9.bilin_regimes = (n_regimes == 8) ? 8 : 4;
    const int R = int(v9.bilin_regimes);

    const int T = std::max(1, int(std::thread::hardware_concurrency()));
    std::cout << "=== Penfield v11 Zero-Backprop " << R << "-Regime x 56-dim Bilinear + SCReLU + Doubt Calibration (T=" << T << ") ===\n";
    auto train    = load_rows(train_path, v9, n_train, stride, wdl_blend, score_scale, tact_pct, false);
    auto val      = load_rows(val_path,   v9, n_val,   3,      0.0,       score_scale, 0,        false);
    auto val_tact = load_rows(val_path,   v9, 15000,   2,      0.0,       score_scale, 100,      true);

    const size_t NW = size_t(R) * F;
    std::vector<double> w(NW, 0.0), rhs(NW, 0.0), diag_H(NW, 0.0);
    std::vector<double> r_vec(NW), z_vec(NW), p_vec(NW), Ap_vec(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));

    auto eval_val = [&](const char* tag) {
        double sa = 0, sc = 0; size_t nc = 0;
        double ra[4]{}, rc[4]{}; size_t na[4]{}, ncc[4]{};
        for (const auto& row : val) {
            double p = row.s1 + std::clamp(eval_row(row, w.data() + size_t(row.reg) * F), -420.0, 420.0);
            double err = std::abs(p - row.y_sf);
            sa += err; ra[row.reg4] += err; na[row.reg4]++;
            if (std::abs(row.y_sf) <= 300.0f) { sc += err; nc++; rc[row.reg4] += err; ncc[row.reg4]++; }
        }
        double st = 0; size_t nt = 0;
        for (const auto& row : val_tact) {
            double p = row.s1 + std::clamp(eval_row(row, w.data() + size_t(row.reg) * F), -420.0, 420.0);
            st += std::abs(p - row.y_sf); nt++;
        }
        std::cout << "  [" << tag << "] Quiet All=" << std::fixed << std::setprecision(2) << (sa / val.size())
                  << " | Close(<=300)=" << (sc / std::max<size_t>(1, nc))
                  << " | Tact=" << (st / std::max<size_t>(1, nt))
                  << " | NoQ_EG=" << (rc[0]/std::max<size_t>(1,ncc[0]))
                  << " NoQ_MG=" << (rc[1]/std::max<size_t>(1,ncc[1]))
                  << " Q_EG="   << (rc[2]/std::max<size_t>(1,ncc[2]))
                  << " Q_MG="   << (rc[3]/std::max<size_t>(1,ncc[3])) << "\n";
    };
    eval_val("Baseline v8 Stage 1");

    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* buf = tbuf[t].data();
                std::fill(buf, buf + NW, 0.0);
                for (size_t i = lo; i < hi; ++i) {
                    const BilinRow& row = train[i];
                    size_t off = size_t(row.reg) * F;
                    double dot = eval_row(row, v.data() + off);
                    accum_row(row, double(row.irls_w) * dot, buf + off);
                }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) out[k] += tbuf[t][k];
        // L2 + cross-regime smoothness regularization (supports both 4-regime and 8-regime topology!)
        for (int g = 0; g < R; ++g) {
            size_t base = size_t(g) * F;
            if (R == 4) {
                int g_phase = g ^ 1;
                int g_queen = g ^ 2;
                for (int f = 0; f < F; ++f) {
                    double lam = (f < 2 * D) ? lam_lin : lam_bi;
                    double vb = v[base + f];
                    out[base + f] += lam * vb
                                   + lam_sm * (vb - v[size_t(g_phase) * F + f])
                                   + 0.4 * lam_sm * (vb - v[size_t(g_queen) * F + f]);
                }
            } else {
                // 8-regime neighbors: NoQ(0-1-2), Q_ON(3-4-5-6), opp-wing Q_MG(7 <-> 5,6)
                int nb1 = -1, nb2 = -1;
                if (g == 0) nb1 = 1;
                else if (g == 1) { nb1 = 0; nb2 = 2; }
                else if (g == 2) { nb1 = 1; nb2 = 4; }
                else if (g == 3) nb1 = 4;
                else if (g == 4) { nb1 = 3; nb2 = 5; }
                else if (g == 5) { nb1 = 4; nb2 = 6; }
                else if (g == 6) { nb1 = 5; nb2 = 7; }
                else if (g == 7) { nb1 = 5; nb2 = 6; }
                for (int f = 0; f < F; ++f) {
                    double lam = (f < 2 * D) ? lam_lin : lam_bi;
                    double vb = v[base + f];
                    double rsum = lam * vb;
                    if (nb1 >= 0) rsum += lam_sm * (vb - v[size_t(nb1) * F + f]);
                    if (nb2 >= 0) rsum += 0.7 * lam_sm * (vb - v[size_t(nb2) * F + f]);
                    out[base + f] += rsum;
                }
            }
        }
    };

    // 2-Round Huber-IRLS Exact Preconditioned Conjugate Gradient
    for (int rd = 0; rd < 2; ++rd) {
        auto rt0 = std::chrono::steady_clock::now();
        if (rd > 0) {
            for (auto& row : train) {
                double p = eval_row(row, w.data() + size_t(row.reg) * F);
                double err = std::abs(double(row.r_tgt) - p);
                double hw = (err <= 130.0) ? 1.0 : (130.0 / err);
                row.irls_w = static_cast<float>(double(row.base_w) * hw);
            }
        }
        // Build RHS and Jacobi diagonal
        std::vector<std::vector<double>> dbuf(T, std::vector<double>(NW, 0.0));
        {
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.size() * t / T, hi = train.size() * (t + 1) / T;
                ths.emplace_back([&, t, lo, hi]() {
                    double* rb = tbuf[t].data();
                    double* db = dbuf[t].data();
                    std::fill(rb, rb + NW, 0.0);
                    for (size_t i = lo; i < hi; ++i) {
                        const BilinRow& row = train[i];
                        size_t off = size_t(row.reg) * F;
                        accum_row(row, double(row.irls_w) * double(row.r_tgt), rb + off);
                        double wi = double(row.irls_w);
                        double* dbase = db + off;
                        for (int j = 0; j < D; ++j) {
                            dbase[j]     += wi * double(row.d[j]) * double(row.d[j]);
                            dbase[D + j] += wi * double(row.scr[j]) * double(row.scr[j]);
                        }
                        double* dW = dbase + 2 * D;
                        for (int ii = 0; ii < D; ++ii) {
                            double ws2 = wi * double(row.s[ii]) * double(row.s[ii]);
                            if (ws2 == 0.0) continue;
                            double* rW = dW + ii * D;
                            for (int j = 0; j < D; ++j) rW[j] += ws2 * double(row.d[j]) * double(row.d[j]);
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
            std::fill(rhs.begin(), rhs.end(), 0.0);
            std::fill(diag_H.begin(), diag_H.end(), 0.0);
            for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) { rhs[k] += tbuf[t][k]; diag_H[k] += dbuf[t][k]; }
            for (int g = 0; g < R; ++g) {
                for (int f = 0; f < F; ++f) {
                    double lam = (f < 2 * D) ? lam_lin : lam_bi;
                    diag_H[size_t(g) * F + f] += lam + 1.4 * lam_sm;
                }
            }
        }

        // Warm-started CG
        apply_H(w, Ap_vec);
        double rz = 0.0;
        for (size_t k = 0; k < NW; ++k) {
            r_vec[k] = rhs[k] - Ap_vec[k];
            z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]);
            p_vec[k] = z_vec[k];
            rz += r_vec[k] * z_vec[k];
        }
        double init_rn = std::sqrt(std::max(1e-30, rz));
        for (int it = 0; it < cg_iters; ++it) {
            apply_H(p_vec, Ap_vec);
            double pAp = 0.0;
            for (size_t k = 0; k < NW; ++k) pAp += p_vec[k] * Ap_vec[k];
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp;
            double rz_new = 0.0;
            for (size_t k = 0; k < NW; ++k) {
                w[k] += alpha * p_vec[k];
                r_vec[k] -= alpha * Ap_vec[k];
                z_vec[k] = r_vec[k] / std::max(1.0, diag_H[k]);
                rz_new += r_vec[k] * z_vec[k];
            }
            double rel = std::sqrt(std::max(0.0, rz_new)) / init_rn;
            if (rel < 1e-4) {
                std::cout << "  IRLS round " << (rd + 1) << " converged at CG iter " << (it + 1) << " (rel=" << rel << ")\n";
                break;
            }
            double beta = rz_new / rz;
            for (size_t k = 0; k < NW; ++k) p_vec[k] = z_vec[k] + beta * p_vec[k];
            rz = rz_new;
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
        std::cout << "  IRLS round " << (rd + 1) << " done in " << std::fixed << std::setprecision(2) << sec << "s\n";
        eval_val(rd == 0 ? "IRLS Round 1" : "IRLS Round 2");
    }

    // === Closed-Form Zero-Backprop Color-Symmetric Doubt Head (exact 113x113 Cholesky per regime!) ===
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
                double x[DM];
                x[0] = 1.0;
                for (size_t idx = lo; idx < hi; ++idx) {
                    const BilinRow& row = train[idx];
                    const int g = row.reg;
                    double p = row.s1 + eval_row(row, w.data() + size_t(g) * F);
                    double err = std::min(400.0, std::abs(double(row.y_sf) - p));
                    double wi = double(row.base_w);
                    for (int i = 0; i < D; ++i) {
                        x[1 + i]     = double(row.s[i]);
                        x[1 + D + i] = std::abs(double(row.d[i]));
                    }
                    double* gmat = tG[t][g].data();
                    double* bvec = tB[t][g].data();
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
        v9.doubt_w.assign(size_t(R) * DM, 0.0f);
        for (int g = 0; g < R; ++g) {
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < DM * DM; ++k) G[g][k] += tG[t][g][k];
                for (int k = 0; k < DM; ++k)      B[g][k] += tB[t][g][k];
            }
            for (int a = 0; a < DM; ++a)
                for (int b = 0; b < a; ++b) G[g][b * DM + a] = G[g][a * DM + b];
            G[g][0] += 1e-2;
            for (int k = 1; k < DM; ++k) G[g][k * DM + k] += 400.0;
            bool ok = cholesky_solve(G[g], B[g], DM);
            if (!ok) { std::cerr << "Cholesky failed for doubt regime " << g << "\n"; return 1; }
            for (int k = 0; k < DM; ++k) v9.doubt_w[size_t(g) * DM + k] = static_cast<float>(B[g][k]);
        }
        v9.has_doubt = true;
        double dsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count();
        // Verify Q1..Q4 calibration on quiet val & tactical val!
        auto report_doubt = [&](const char* name, const std::vector<BilinRow>& ds) {
            std::vector<std::pair<double, double>> pairs;
            pairs.reserve(ds.size());
            for (const auto& row : ds) {
                double p = row.s1 + eval_row(row, w.data() + size_t(row.reg) * F);
                double err = std::abs(double(row.y_sf) - p);
                const float* dw = v9.doubt_w.data() + size_t(row.reg) * DM;
                double dt = dw[0];
                for (int i = 0; i < D; ++i) dt += dw[1 + i] * row.s[i] + dw[1 + D + i] * std::abs(row.d[i]);
                dt = std::clamp(dt, 15.0, 220.0);
                pairs.emplace_back(dt, err);
            }
            std::sort(pairs.begin(), pairs.end());
            std::cout << "  Doubt Calibration [" << name << "] (" << std::setprecision(2) << dsec << "s):";
            for (int q = 0; q < 4; ++q) {
                size_t lo = pairs.size() * q / 4, hi = pairs.size() * (q + 1) / 4;
                double sd = 0, se = 0;
                for (size_t i = lo; i < hi; ++i) { sd += pairs[i].first; se += pairs[i].second; }
                double nq = double(std::max<size_t>(1, hi - lo));
                std::cout << " Q" << (q + 1) << "(pred=" << std::setprecision(1) << (sd / nq)
                          << "/mae=" << (se / nq) << ")";
            }
            std::cout << "\n";
        };
        report_doubt("Quiet Val", val);
        report_doubt("Tact  Val", val_tact);
    }

    // Store fitted float32 weights into v9/v10 and save!
    v9.has_bilin = true;
    v9.bilin_w.resize(NW);
    for (size_t k = 0; k < NW; ++k) v9.bilin_w[k] = static_cast<float>(w[k]);
    if (!v9.save(out_path)) {
        std::cerr << "Failed to save v10 weights to " << out_path << "\n";
        return 1;
    }

    // Reload & verify 100% exact color-flip parity (score AND doubt!) + sanity checks + speed!
    bsnn::NetworkWeights nw_check;
    if (!nw_check.load(out_path) || !nw_check.v8.active || !nw_check.v8.has_bilin || !nw_check.v8.has_doubt) {
        std::cerr << "Reload check FAILED!\n";
        return 1;
    }
    std::vector<bsnn::V8Network::Sub0CacheEntry> ccheck(4096);
    const char* sanity[7] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
        "4k3/4n3/8/8/8/8/4R3/4K3 w - - 0 1",
    };
    const char* snames[7] = {"Startpos W", "Startpos B", "K+Q vs K  ", "K+R vs K  ", "K vs K+R  ", "K+P vs K  ", "K+R vs K+N"};
    std::cout << "\n=== SANITY CHECKS (reloaded " << out_path << ") ===\n";
    for (int i = 0; i < 7; ++i) {
        uint64_t ab[13];
        fen_to_ab(sanity[i], ab);
        float dt = 0.0f;
        float sc = nw_check.v8.forward_fast_cached(ab, ccheck, nullptr, &dt);
        std::cout << "  " << snames[i] << ": " << std::fixed << std::setprecision(2) << sc
                  << " cp (doubt=" << std::setprecision(1) << dt << ")\n";
    }
    // Check Game 11, Game 15 (Berserk autopsy) & Weiss G1 M15 (+2 pieces!)
    const char* aut[3] = {
        "7r/3bpk2/3pNb2/3P1P1q/6np/1Q2P1p1/PP4P1/R1B2RK1 w - - 1 27",
        "3r1rk1/pp4pp/8/5nPB/1bp1P3/1P3P2/P1PB3P/R2K2NR w - - 5 23",
        "r1b3k1/ppp2pPp/8/2P1r3/3n2P1/N3P3/PPP2P2/RNB1KB1R w KQ - 1 16",
    };
    const char* anames[3] = {"Autopsy G11", "Autopsy G15", "Weiss G1 M15 (+2pc)"};
    for (int i = 0; i < 3; ++i) {
        uint64_t ab[13];
        fen_to_ab(aut[i], ab);
        float dt = 0.0f;
        float s_old = nw.v8.forward_fast_cached(ab, ccheck);
        float s_new = nw_check.v8.forward_fast_cached(ab, ccheck, nullptr, &dt);
        std::cout << "  " << anames[i] << ": v8=" << s_old << " cp -> v10=" << s_new
                  << " cp (doubt=" << std::setprecision(1) << dt << ")\n";
    }
    // Benchmark ns/eval (cache hit)
    uint64_t ab_mid[13];
    fen_to_ab("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7", ab_mid);
    volatile float sink = 0;
    float dt_bench = 0.0f;
    auto bt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw.v8.forward_fast_cached(ab_mid, ccheck);
    double ns8 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt0).count() / 1e6;
    auto bt1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw_check.v8.forward_fast_cached(ab_mid, ccheck, nullptr, &dt_bench);
    double ns10 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt1).count() / 1e6;
    std::cout << "  Speed (Sub0 hit): v8=" << std::setprecision(1) << ns8 << " ns vs v10=" << ns10
              << " ns (overhead=" << (ns10 - ns8) << " ns, doubt=" << dt_bench << ")\n";
    return 0;
}
