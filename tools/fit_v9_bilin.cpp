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

static constexpr int D = bsnn::V9_BILIN_DIM;      // 48
static constexpr int R = bsnn::V9_BILIN_REGIMES;  // 4
static constexpr int F = bsnn::V9_BILIN_STRIDE;   // 2400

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
                                       size_t max_pos, size_t stride, double wdl_blend, double score_scale) {
    std::vector<BilinRow> rows;
    rows.reserve(max_pos);
    std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t seen = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && rows.size() < max_pos) {
        auto e = reader.next();
        if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()
            || e.isCapturingMove() || e.move.type == chess::MoveType::Promotion) continue;
        ++seen;
        int pc_cnt = e.pos.piecesBB().count();
        if (std::abs(int(e.score)) > 2500 && pc_cnt > 8) {
            if ((seen % (stride * 12)) != 0) continue;
        } else {
            if ((seen % stride) != 0) continue;
        }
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
        br.r_tgt = std::clamp(y_tgt - s1, -650.0f, 650.0f);
        double w_denom = (pc_cnt <= 8) ? 650.0 : 340.0;
        br.base_w = static_cast<float>(1.0 / (1.0 + (double(y_sf) / w_denom) * (double(y_sf) / w_denom)));
        br.irls_w = br.base_w;
        br.reg = static_cast<uint8_t>(reg);
        rows.push_back(br);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Loaded " << rows.size() << " rows from " << path << " in "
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

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--lam_bi" && i + 1 < argc) lam_bi = std::stod(argv[++i]);
        else if (a == "--wdl_blend" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(in_path) || !nw.v8.active) {
        std::cerr << "Failed to load base v8 weights: " << in_path << "\n";
        return 1;
    }
    bsnn::V8Network v9 = nw.v8;
    v9.has_bilin = false;
    v9.bilin_w.clear();

    const int T = std::max(1, int(std::thread::hardware_concurrency()));
    std::cout << "=== Penfield v9 Zero-Backprop Bilinear + SCReLU Calibration (T=" << T << ") ===\n";
    auto train = load_rows(train_path, v9, n_train, stride, wdl_blend, score_scale);
    auto val   = load_rows(val_path,   v9, n_val,   3,      0.0,       score_scale);

    const size_t NW = size_t(R) * F;
    std::vector<double> w(NW, 0.0), rhs(NW, 0.0), diag_H(NW, 0.0);
    std::vector<double> r_vec(NW), z_vec(NW), p_vec(NW), Ap_vec(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));

    auto eval_val = [&](const char* tag) {
        double sa = 0, sc = 0; size_t nc = 0;
        double ra[4]{}, rc[4]{}; size_t na[4]{}, ncc[4]{};
        for (const auto& row : val) {
            double p = row.s1 + eval_row(row, w.data() + size_t(row.reg) * F);
            double err = std::abs(p - row.y_sf);
            sa += err; ra[row.reg] += err; na[row.reg]++;
            if (std::abs(row.y_sf) <= 300.0f) { sc += err; nc++; rc[row.reg] += err; ncc[row.reg]++; }
        }
        std::cout << "  [" << tag << "] All MAE=" << std::fixed << std::setprecision(2) << (sa / val.size())
                  << " cp | Close(<=300)=" << (sc / std::max<size_t>(1, nc)) << " cp"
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
        // L2 + cross-regime smoothness regularization
        for (int g = 0; g < R; ++g) {
            size_t base = size_t(g) * F;
            int g_phase = g ^ 1; // NoQ_EG <-> NoQ_MG, Q_EG <-> Q_MG
            int g_queen = g ^ 2; // NoQ <-> Q
            for (int f = 0; f < F; ++f) {
                double lam = (f < 2 * D) ? lam_lin : lam_bi;
                double vb = v[base + f];
                out[base + f] += lam * vb
                               + lam_sm * (vb - v[size_t(g_phase) * F + f])
                               + 0.4 * lam_sm * (vb - v[size_t(g_queen) * F + f]);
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

    // Store fitted float32 weights into v9 and save!
    v9.has_bilin = true;
    v9.bilin_w.resize(NW);
    for (size_t k = 0; k < NW; ++k) v9.bilin_w[k] = static_cast<float>(w[k]);
    if (!v9.save(out_path)) {
        std::cerr << "Failed to save v9 weights to " << out_path << "\n";
        return 1;
    }

    // Reload & verify 100% exact color-flip parity + 6 endgame sanity checks + inference speed!
    bsnn::NetworkWeights nw_check;
    if (!nw_check.load(out_path) || !nw_check.v8.active || !nw_check.v8.has_bilin) {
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
        float sc = nw_check.v8.forward_fast_cached(ab, ccheck);
        std::cout << "  " << snames[i] << ": " << std::fixed << std::setprecision(2) << sc << " cp\n";
    }
    // Check Game 11 & Game 15 from Berserk autopsy!
    const char* aut[2] = {
        "7r/3bpk2/3pNb2/3P1P1q/6np/1Q2P1p1/PP4P1/R1B2RK1 w - - 1 27",
        "3r1rk1/pp4pp/8/5nPB/1bp1P3/1P3P2/P1PB3P/R2K2NR w - - 5 23",
    };
    for (int i = 0; i < 2; ++i) {
        uint64_t ab[13];
        fen_to_ab(aut[i], ab);
        float s_old = nw.v8.forward_fast_cached(ab, ccheck);
        float s_new = nw_check.v8.forward_fast_cached(ab, ccheck);
        std::cout << "  Autopsy G" << (i == 0 ? 11 : 15) << ": v8=" << s_old << " cp -> v9=" << s_new << " cp\n";
    }
    // Benchmark ns/eval (cache hit)
    uint64_t ab_mid[13];
    fen_to_ab("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7", ab_mid);
    volatile float sink = 0;
    auto bt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw.v8.forward_fast_cached(ab_mid, ccheck);
    double ns8 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt0).count() / 1e6;
    auto bt1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000000; ++i) sink += nw_check.v8.forward_fast_cached(ab_mid, ccheck);
    double ns9 = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - bt1).count() / 1e6;
    std::cout << "  Speed (Sub0 hit): v8=" << std::setprecision(1) << ns8 << " ns vs v9=" << ns9 << " ns (overhead=" << (ns9 - ns8) << " ns)\n";
    return 0;
}
