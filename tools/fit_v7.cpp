// ============================================================================
// Penfield (BrainSurgeryNN) v7 — Zero-Backprop Closed-Form Ridge Solver
// ----------------------------------------------------------------------------
// Solves the exact weighted normal equations (A^T W A + R) w = A^T W y
// using Jacobi-Preconditioned Conjugate Gradient + Huber-IRLS reweighting.
// ZERO backpropagation, ZERO gradient descent, ZERO autograd!
// All nonlinearities live in the hand-wired non-differentiable bsnn v7 circuits.
// ============================================================================

#include "../src/nn.hpp"
#include "C:/workspace/sf-lab/nnue-pytorch/data_loader/cpp/lib/binpack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

struct SparseEntry {
    uint16_t idx;
    int16_t  val;
};

struct RowMeta {
    uint64_t offset;
    uint16_t len;
    uint8_t  ob;
    uint8_t  pad;
    float    y_target;   // Blended training target (White-POV cp)
    float    y_sf;       // Pure Stockfish eval (White-POV cp, for clean Val MAE reporting)
    float    draw_scale; // Exact V7Network draw-damping multiplier (1 - damp)
    float    base_w;     // WDL importance weight
    float    irls_w;     // Current IRLS weight (base_w * huber_w)
};

struct Dataset {
    std::vector<SparseEntry> entries;
    std::vector<RowMeta>     rows;
};

static inline void position_to_active_bits(const chess::Position& pos, uint64_t active_bits[13]) {
    active_bits[0]  = pos.piecesBB(chess::whitePawn).bits();
    active_bits[1]  = pos.piecesBB(chess::whiteKnight).bits();
    active_bits[2]  = pos.piecesBB(chess::whiteBishop).bits();
    active_bits[3]  = pos.piecesBB(chess::whiteRook).bits();
    active_bits[4]  = pos.piecesBB(chess::whiteQueen).bits();
    active_bits[5]  = pos.piecesBB(chess::whiteKing).bits();
    active_bits[6]  = pos.piecesBB(chess::blackPawn).bits();
    active_bits[7]  = pos.piecesBB(chess::blackKnight).bits();
    active_bits[8]  = pos.piecesBB(chess::blackBishop).bits();
    active_bits[9]  = pos.piecesBB(chess::blackRook).bits();
    active_bits[10] = pos.piecesBB(chess::blackQueen).bits();
    active_bits[11] = pos.piecesBB(chess::blackKing).bits();

    uint64_t flags = 0;
    const auto cr = pos.castlingRights();
    if (chess::contains(cr, chess::CastlingRights::WhiteKingSide))  flags |= 1ULL;
    if (chess::contains(cr, chess::CastlingRights::WhiteQueenSide)) flags |= 2ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackKingSide))  flags |= 4ULL;
    if (chess::contains(cr, chess::CastlingRights::BlackQueenSide)) flags |= 8ULL;
    if (pos.sideToMove() == chess::Color::White)                    flags |= 16ULL;
    active_bits[12] = flags;
}

static Dataset load_binpack_dataset(
    const std::string& path,
    const bsnn::V7Network& net,
    size_t max_positions,
    size_t stride,
    double wdl_blend,
    double score_scale,
    bool print_samples)
{
    Dataset ds;
    ds.rows.reserve(max_positions);
    ds.entries.reserve(max_positions * 96);

    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t scanned = 0, quiet_seen = 0;
    uint64_t active_bits[13];
    std::vector<std::pair<uint16_t, int32_t>> tmp;
    tmp.reserve(160);

    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && ds.rows.size() < max_positions) {
        auto e = reader.next();
        ++scanned;

        if (e.ply < 8) continue;
        if (std::abs(int(e.score)) > 2500) continue; // skip mates / extreme scores
        if (e.isInCheck()) continue;
        if (e.isCapturingMove()) continue;
        if (e.move.type == chess::MoveType::Promotion) continue;

        ++quiet_seen;
        if ((quiet_seen % stride) != 0) continue;

        position_to_active_bits(e.pos, active_bits);
        if (!active_bits[5] || !active_bits[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const double sf_cp = std::clamp(sgn * double(e.score) * score_scale, -1600.0, 1600.0);
        const double res_cp = sgn * double(e.result) * 400.0;
        const double y_target = (1.0 - wdl_blend) * sf_cp + wdl_blend * res_cp;

        if (print_samples && ds.rows.size() < 5) {
            std::cout << "  [Sample " << ds.rows.size() << "] ply=" << e.ply
                      << " raw_score=" << e.score << " raw_res=" << e.result
                      << " stm=" << (sgn > 0 ? "W" : "B")
                      << " -> sf_cp=" << std::fixed << std::setprecision(1) << sf_cp
                      << " y=" << y_target
                      << " | " << e.pos.fen() << "\n";
        }

        tmp.clear();
        int ob = net.extract_features(active_bits, [&](uint32_t idx, float val) {
            int32_t iv = static_cast<int32_t>(std::lround(val));
            if (iv != 0) tmp.emplace_back(static_cast<uint16_t>(idx), iv);
        });

        // Sort and coalesce duplicate feature indices in this row
        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        uint64_t row_off = ds.entries.size();
        for (size_t i = 0; i < tmp.size(); ) {
            uint16_t idx = tmp[i].first;
            int32_t sum = tmp[i].second;
            ++i;
            while (i < tmp.size() && tmp[i].first == idx) {
                sum += tmp[i].second;
                ++i;
            }
            if (sum != 0) {
                ds.entries.push_back({idx, static_cast<int16_t>(sum)});
            }
        }
        uint16_t row_len = static_cast<uint16_t>(ds.entries.size() - row_off);

        float draw_scale = net.compute_draw_scale(active_bits);
        // WDL-importance weighting: focus precision in [-400, +400] cp decisive region
        double base_w = 1.0 / (1.0 + (sf_cp / 400.0) * (sf_cp / 400.0));

        ds.rows.push_back(RowMeta{
            row_off, row_len, static_cast<uint8_t>(ob), 0,
            static_cast<float>(y_target),
            static_cast<float>(sf_cp),
            draw_scale,
            static_cast<float>(base_w),
            static_cast<float>(base_w)
        });
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Loaded " << ds.rows.size() << " quiet positions from " << path
              << " (scanned " << scanned << ", quiet " << quiet_seen
              << ", nnz=" << ds.entries.size()
              << ", avg_nnz=" << std::fixed << std::setprecision(1)
              << (ds.rows.empty() ? 0.0 : double(ds.entries.size()) / ds.rows.size())
              << ") in " << std::setprecision(2) << sec << "s\n";
    return ds;
}

struct Metrics {
    double mae_sf = 0;
    double rmse_sf = 0;
    double mae_wdl = 0;
    double mae_close = 0; // |sf_cp| <= 300
    size_t n_close = 0;
};

static Metrics evaluate_dataset(const Dataset& ds, const std::vector<double>& w, uint32_t F) {
    double sum_abs = 0, sum_sq = 0, sum_wabs = 0, sum_w = 0, sum_close = 0;
    size_t n_close = 0;
    for (const auto& r : ds.rows) {
        const double* wb = w.data() + size_t(r.ob) * F;
        double dot = 0.0;
        const SparseEntry* e = ds.entries.data() + r.offset;
        for (uint16_t j = 0; j < r.len; ++j) {
            dot += double(e[j].val) * wb[e[j].idx];
        }
        double pred = double(r.draw_scale) * dot;
        double err = pred - double(r.y_sf);
        double aerr = std::abs(err);
        sum_abs += aerr;
        sum_sq += err * err;
        sum_wabs += double(r.base_w) * aerr;
        sum_w += double(r.base_w);
        if (std::abs(r.y_sf) <= 300.0f) {
            sum_close += aerr;
            ++n_close;
        }
    }
    Metrics m;
    double inv_n = ds.rows.empty() ? 0.0 : 1.0 / double(ds.rows.size());
    m.mae_sf = sum_abs * inv_n;
    m.rmse_sf = std::sqrt(sum_sq * inv_n);
    m.mae_wdl = (sum_w > 0) ? (sum_wabs / sum_w) : 0.0;
    m.mae_close = (n_close > 0) ? (sum_close / double(n_close)) : 0.0;
    m.n_close = n_close;
    return m;
}

int main(int argc, char** argv) {
    std::string skel_path  = "brain_v7_skel.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v7_fitted.bsnn";
    size_t n_train = 2000000;
    size_t n_val   = 50000;
    size_t stride  = 5;
    double l2_sparse = 120.0;   // L2 on HalfKP / KK (sparse)
    double l2_dense  = 15.0;    // L2 on BNN / mobility / shelter / material (dense)
    double smooth_sparse = 600.0; // Cross-bucket smoothness on HalfKP / KK
    double smooth_dense  = 100.0; // Cross-bucket smoothness on BNN / mobility / material
    double wdl_blend = 0.15;
    double score_scale = 100.0 / 208.0; // Stockfish NNUE internal units -> centipawns
    int cg_iters = 90;
    int irls_rounds = 2;
    double huber_delta = 250.0;
    int num_threads = std::max(1, int(std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--skel" && i + 1 < argc) skel_path = argv[++i];
        else if (a == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--n_val" && i + 1 < argc) n_val = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--l2" && i + 1 < argc) l2_sparse = std::stod(argv[++i]);
        else if (a == "--l2_dense" && i + 1 < argc) l2_dense = std::stod(argv[++i]);
        else if (a == "--smooth" && i + 1 < argc) smooth_sparse = std::stod(argv[++i]);
        else if (a == "--smooth_dense" && i + 1 < argc) smooth_dense = std::stod(argv[++i]);
        else if (a == "--wdl_blend" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--score_scale" && i + 1 < argc) score_scale = std::stod(argv[++i]);
        else if (a == "--cg_iters" && i + 1 < argc) cg_iters = std::stoi(argv[++i]);
        else if (a == "--irls" && i + 1 < argc) irls_rounds = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
    }

    bsnn::NetworkWeights nw;
    if (!nw.load(skel_path) || !nw.v7.active) {
        std::cerr << "Failed to load bsnn v7 skeleton: " << skel_path << "\n";
        return 1;
    }
    const bsnn::V7Network& net = nw.v7;
    const uint32_t F = net.feats_per_bucket;
    const size_t N_W = size_t(bsnn::V7_OUT_BUCKETS) * F;

    std::cout << "=== Penfield v7 Zero-Backprop Ridge Calibration ===\n";
    std::cout << "  Weights: " << F << " feats x " << bsnn::V7_OUT_BUCKETS << " buckets = " << N_W << "\n";
    std::cout << "  Threads: " << num_threads << " | l2=" << l2_sparse << "/" << l2_dense
              << " | smooth=" << smooth_sparse << "/" << smooth_dense
              << " | wdl_blend=" << wdl_blend << " | score_scale=" << score_scale << "\n";

    Dataset train = load_binpack_dataset(train_path, net, n_train, stride, wdl_blend, score_scale, true);
    Dataset val   = load_binpack_dataset(val_path, net, n_val, 3, 0.0, score_scale, false);

    // Bucket distribution report
    size_t bucket_cnt[bsnn::V7_OUT_BUCKETS]{};
    for (const auto& r : train.rows) bucket_cnt[r.ob]++;
    std::cout << "  Bucket counts:";
    for (int b = 0; b < bsnn::V7_OUT_BUCKETS; ++b) std::cout << " [" << b << "]=" << bucket_cnt[b];
    std::cout << "\n";

    // Build per-feature regularization arrays
    std::vector<double> reg_l2(F, l2_dense);
    std::vector<double> reg_sm(F, smooth_dense);
    for (uint32_t f = 0; f < net.off_pairwise && f < F; ++f) {
        reg_l2[f] = l2_sparse;
        reg_sm[f] = smooth_sparse;
    }

    std::vector<double> w(N_W, 0.0);
    std::vector<double> rhs(N_W, 0.0);
    std::vector<double> diag_H(N_W, 0.0);
    std::vector<double> r_vec(N_W, 0.0), z_vec(N_W, 0.0), p_vec(N_W, 0.0), Ap_vec(N_W, 0.0);
    std::vector<std::vector<double>> thread_bufs(num_threads, std::vector<double>(N_W, 0.0));

    // Helper: parallel SpMV Av = (A^T W A + R) v
    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        const size_t n_rows = train.rows.size();
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (int t = 0; t < num_threads; ++t) {
            size_t lo = (n_rows * t) / num_threads;
            size_t hi = (n_rows * (t + 1)) / num_threads;
            workers.emplace_back([&, t, lo, hi]() {
                double* buf = thread_bufs[t].data();
                std::fill(buf, buf + N_W, 0.0);
                const RowMeta* rows = train.rows.data();
                const SparseEntry* ents = train.entries.data();
                for (size_t i = lo; i < hi; ++i) {
                    const RowMeta& rm = rows[i];
                    const size_t base = size_t(rm.ob) * F;
                    const double* vb = v.data() + base;
                    const SparseEntry* e = ents + rm.offset;
                    double dot = 0.0;
                    for (uint16_t j = 0; j < rm.len; ++j) {
                        dot += double(e[j].val) * vb[e[j].idx];
                    }
                    double s = double(rm.irls_w) * double(rm.draw_scale) * double(rm.draw_scale) * dot;
                    double* obuf = buf + base;
                    for (uint16_t j = 0; j < rm.len; ++j) {
                        obuf[e[j].idx] += s * double(e[j].val);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < num_threads; ++t) {
            const double* buf = thread_bufs[t].data();
            for (size_t k = 0; k < N_W; ++k) out[k] += buf[k];
        }

        // Add L2 + cross-bucket smoothness regularizer R * v
        for (int b = 0; b < bsnn::V7_OUT_BUCKETS; ++b) {
            const size_t base = size_t(b) * F;
            for (uint32_t f = 0; f < F; ++f) {
                double vb = v[base + f];
                double rv = reg_l2[f] * vb;
                double sm = reg_sm[f];
                if (b > 0) rv += sm * (vb - v[base - F + f]);
                if (b + 1 < bsnn::V7_OUT_BUCKETS) rv += sm * (vb - v[base + F + f]);
                out[base + f] += rv;
            }
        }
    };

    for (int round = 0; round < irls_rounds; ++round) {
        auto rt0 = std::chrono::steady_clock::now();
        // Update IRLS weights after round 0 (Huber robust weighting against tactical outliers)
        if (round > 0) {
            size_t clipped = 0;
            for (auto& rm : train.rows) {
                const double* wb = w.data() + size_t(rm.ob) * F;
                const SparseEntry* e = train.entries.data() + rm.offset;
                double dot = 0.0;
                for (uint16_t j = 0; j < rm.len; ++j) dot += double(e[j].val) * wb[e[j].idx];
                double err = std::abs(double(rm.draw_scale) * dot - double(rm.y_target));
                double hw = (err <= huber_delta) ? 1.0 : (huber_delta / err);
                if (hw < 1.0) ++clipped;
                rm.irls_w = static_cast<float>(double(rm.base_w) * hw);
            }
            std::cout << "\n--- IRLS Round " << (round + 1) << "/" << irls_rounds
                      << " (Huber clipped " << clipped << " / " << train.rows.size() << " rows) ---\n";
        } else {
            std::cout << "\n--- IRLS Round 1/" << irls_rounds << " (WDL-Weighted Ridge) ---\n";
        }

        // Build RHS = A^T W y and diagonal preconditioner diag(H) in parallel
        {
            const size_t n_rows = train.rows.size();
            std::vector<std::vector<double>> diag_bufs(num_threads, std::vector<double>(N_W, 0.0));
            std::vector<std::thread> workers;
            for (int t = 0; t < num_threads; ++t) {
                size_t lo = (n_rows * t) / num_threads;
                size_t hi = (n_rows * (t + 1)) / num_threads;
                workers.emplace_back([&, t, lo, hi]() {
                    double* rbuf = thread_bufs[t].data();
                    double* dbuf = diag_bufs[t].data();
                    std::fill(rbuf, rbuf + N_W, 0.0);
                    const RowMeta* rows = train.rows.data();
                    const SparseEntry* ents = train.entries.data();
                    for (size_t i = lo; i < hi; ++i) {
                        const RowMeta& rm = rows[i];
                        const size_t base = size_t(rm.ob) * F;
                        const SparseEntry* e = ents + rm.offset;
                        const double wy = double(rm.irls_w) * double(rm.draw_scale) * double(rm.y_target);
                        const double wg2 = double(rm.irls_w) * double(rm.draw_scale) * double(rm.draw_scale);
                        double* rb = rbuf + base;
                        double* db = dbuf + base;
                        for (uint16_t j = 0; j < rm.len; ++j) {
                            double ev = double(e[j].val);
                            rb[e[j].idx] += wy * ev;
                            db[e[j].idx] += wg2 * ev * ev;
                        }
                    }
                });
            }
            for (auto& th : workers) th.join();

            std::fill(rhs.begin(), rhs.end(), 0.0);
            std::fill(diag_H.begin(), diag_H.end(), 0.0);
            for (int t = 0; t < num_threads; ++t) {
                for (size_t k = 0; k < N_W; ++k) {
                    rhs[k] += thread_bufs[t][k];
                    diag_H[k] += diag_bufs[t][k];
                }
            }
            for (int b = 0; b < bsnn::V7_OUT_BUCKETS; ++b) {
                const size_t base = size_t(b) * F;
                double sm_mult = (b == 0 || b + 1 == bsnn::V7_OUT_BUCKETS) ? 1.0 : 2.0;
                for (uint32_t f = 0; f < F; ++f) {
                    diag_H[base + f] += reg_l2[f] + sm_mult * reg_sm[f];
                }
            }
        }

        // Preconditioned Conjugate Gradient: solve H * w = rhs (warm-started from current w!)
        apply_H(w, Ap_vec);
        double rhs_norm = 0.0, r_norm = 0.0, rz_old = 0.0;
        for (size_t k = 0; k < N_W; ++k) {
            r_vec[k] = rhs[k] - Ap_vec[k];
            z_vec[k] = r_vec[k] / std::max(diag_H[k], 1e-6);
            p_vec[k] = z_vec[k];
            rhs_norm += rhs[k] * rhs[k];
            r_norm += r_vec[k] * r_vec[k];
            rz_old += r_vec[k] * z_vec[k];
        }
        rhs_norm = std::sqrt(rhs_norm);

        int iters = (round == 0) ? cg_iters : std::max(40, cg_iters / 2);
        for (int it = 1; it <= iters; ++it) {
            apply_H(p_vec, Ap_vec);
            double pAp = 0.0;
            for (size_t k = 0; k < N_W; ++k) pAp += p_vec[k] * Ap_vec[k];
            if (pAp <= 1e-18) break;
            double alpha = rz_old / pAp;

            double rz_new = 0.0;
            r_norm = 0.0;
            for (size_t k = 0; k < N_W; ++k) {
                w[k] += alpha * p_vec[k];
                r_vec[k] -= alpha * Ap_vec[k];
                z_vec[k] = r_vec[k] / std::max(diag_H[k], 1e-6);
                rz_new += r_vec[k] * z_vec[k];
                r_norm += r_vec[k] * r_vec[k];
            }
            double rel_res = std::sqrt(r_norm) / std::max(rhs_norm, 1e-12);
            if (it % 20 == 0 || it == iters || rel_res < 5e-5) {
                auto vm = evaluate_dataset(val, w, F);
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
                std::cout << "  CG iter " << std::setw(3) << it
                          << " | rel_res=" << std::scientific << std::setprecision(2) << rel_res
                          << " | Val MAE=" << std::fixed << std::setprecision(2) << vm.mae_sf
                          << " cp | Val Close(<=300)=" << vm.mae_close
                          << " cp | Val RMSE=" << vm.rmse_sf
                          << " cp [" << std::setprecision(1) << sec << "s]\n";
                if (rel_res < 5e-5) break;
            }
            double beta = rz_new / std::max(rz_old, 1e-30);
            for (size_t k = 0; k < N_W; ++k) p_vec[k] = z_vec[k] + beta * p_vec[k];
            rz_old = rz_new;
        }
    }

    auto tm = evaluate_dataset(train, w, F);
    auto vm = evaluate_dataset(val, w, F);
    std::cout << "\n=== Final Float Summary ===\n";
    std::cout << "  Train MAE: " << std::fixed << std::setprecision(2) << tm.mae_sf
              << " cp | Close(<=300): " << tm.mae_close << " cp | RMSE: " << tm.rmse_sf << " cp\n";
    std::cout << "  Val   MAE: " << vm.mae_sf
              << " cp | Close(<=300): " << vm.mae_close << " cp | RMSE: " << vm.rmse_sf << " cp\n";

    // Quantize to int16 (scale = 16) and write out_path preserving exact skeleton prefix
    std::ifstream in_f(skel_path, std::ios::binary | std::ios::ate);
    size_t skel_bytes = static_cast<size_t>(in_f.tellg());
    size_t w_bytes = N_W * sizeof(int16_t);
    size_t prefix_bytes = skel_bytes - w_bytes;
    in_f.seekg(0, std::ios::beg);
    std::vector<char> prefix(prefix_bytes);
    in_f.read(prefix.data(), prefix_bytes);
    in_f.close();

    std::vector<int16_t> qw(N_W);
    size_t clamped_cnt = 0;
    double max_abs_w = 0.0;
    for (size_t k = 0; k < N_W; ++k) {
        max_abs_w = std::max(max_abs_w, std::abs(w[k]));
        long long q = std::llround(w[k] * double(bsnn::V7_SCALE));
        if (q > 32000 || q < -32000) { ++clamped_cnt; q = std::clamp(q, -32000LL, 32000LL); }
        qw[k] = static_cast<int16_t>(q);
    }

    std::ofstream out_f(out_path, std::ios::binary);
    out_f.write(prefix.data(), prefix_bytes);
    out_f.write(reinterpret_cast<const char*>(qw.data()), w_bytes);
    out_f.close();
    std::cout << "\nSaved quantized bsnn v7 weights to " << out_path
              << " (max|w|=" << std::setprecision(1) << max_abs_w
              << " cp, clamped=" << clamped_cnt << ")\n";

    // Reload and verify bit-exact parity between forward_fast_cached and extract_features!
    bsnn::NetworkWeights check_nw;
    if (!check_nw.load(out_path) || !check_nw.v7.active) {
        std::cerr << "ERROR: Failed to reload written bsnn v7 file!\n";
        return 2;
    }
    std::vector<bsnn::V7Network::Sub0CacheEntry> cache(4096);
    binpack::CompressedTrainingDataEntryReader vreader(val_path);
    double max_parity_diff = 0.0;
    double q_abs_err = 0.0;
    size_t checked = 0;
    while (vreader.hasNext() && checked < 2000) {
        auto e = vreader.next();
        if (e.ply < 8 || std::abs(int(e.score)) > 2500 || e.isInCheck() || e.isCapturingMove()) continue;
        uint64_t ab[13];
        position_to_active_bits(e.pos, ab);
        if (!ab[5] || !ab[11]) continue;

        float f_fast = check_nw.v7.forward_fast_cached(ab, cache);
        std::vector<std::pair<uint32_t, float>> fv;
        fv.reserve(128);
        int ob = check_nw.v7.extract_features(ab, [&](uint32_t idx, float val) {
            fv.emplace_back(idx, val);
        });
        double dot_q = 0.0;
        for (const auto& [idx, val] : fv) {
            dot_q += double(val) * double(check_nw.v7.weights[size_t(ob) * F + idx]);
        }
        float f_ref = static_cast<float>(dot_q / double(bsnn::V7_SCALE)) * check_nw.v7.compute_draw_scale(ab);
        max_parity_diff = std::max(max_parity_diff, std::abs(double(f_fast - f_ref)));

        double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        double sf_cp = std::clamp(sgn * double(e.score) * score_scale, -1600.0, 1600.0);
        q_abs_err += std::abs(double(f_fast) - sf_cp);
        ++checked;
    }

    // Check exact Startpos W/B symmetry
    uint64_t sp[13] = {
        0x000000000000FF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL,
        0x1FULL // KQkq + White to move
    };
    float sp_w = check_nw.v7.forward_fast_cached(sp, cache);
    sp[12] = 0x0FULL; // KQkq + Black to move
    float sp_b = check_nw.v7.forward_fast_cached(sp, cache);

    std::cout << "=== Verification ===\n";
    std::cout << "  forward_fast_cached vs extract_features max diff (" << checked << " pos): "
              << std::fixed << std::setprecision(4) << max_parity_diff << " cp\n";
    std::cout << "  Quantized Val MAE (" << checked << " pos): " << std::setprecision(2)
              << (checked ? q_abs_err / checked : 0.0) << " cp\n";
    std::cout << "  Startpos symmetry: WhiteToMove=" << sp_w << " cp, BlackToMove=" << sp_b
              << " cp (sum=" << (sp_w + sp_b) << " cp)\n";
    return 0;
}
