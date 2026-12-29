// ============================================================================
// Penfield (BrainSurgeryNN) v8 — Zero-Backprop 2-Stage Closed-Form Solver
// ----------------------------------------------------------------------------
// Stage 1: Exact Coupled 16-Regime Weighted Normal Equations (A^T W A + R) w = A^T W y
//          via 2-Round Huber-IRLS Jacobi-Preconditioned Conjugate Gradient.
// Stage 2: Exact Closed-Form Variance-Reduction Color-Symmetric Depth-6
//          Oblivious Step-Neuron Trees (6 ACT_STEP threshold gates -> 64-entry LUT).
// ZERO backpropagation, ZERO gradient descent, ZERO autograd!
// ============================================================================

#include "../src/nn.hpp"
#include "C:/workspace/sf-lab/nnue-pytorch/data_loader/cpp/lib/binpack.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

struct SparseEntry { uint32_t idx; int16_t val; };

struct RowMeta {
    uint64_t offset;
    uint16_t len;
    uint8_t  ob;
    uint8_t  pad;
    float    y_target;
    float    y_sf;
    float    draw_scale;
    float    base_w;
    float    irls_w;
    // Cached cheap signals needed to build Stage-2 tree features without re-running attacks!
    uint64_t aw[5];
    uint64_t ab[5];
    uint64_t passer_a, passer_b, w_all, b_all;
    uint64_t P[13];
    int16_t  mob_a[4], mob_b[4];
    int16_t  hang_a, hang_b, sh_a, sh_b;
};

struct Dataset {
    std::vector<SparseEntry> entries;
    std::vector<RowMeta>     rows;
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

static bsnn::V8Network build_v8_skeleton_from_v7(const bsnn::V7Network& v7, bool compact_th = false, bool v11_mode = false) {
    bsnn::V8Network v8;
    v8.kplane_a = v7.kplane_a;
    v8.kplane_b = v7.kplane_b;
    v8.regime_plane_a = 4;
    v8.regime_plane_b = 10;
    v8.sub0_in0 = v7.sub0_in0;
    v8.sub0_in1 = v7.sub0_in1;
    v8.compact_th = compact_th ? 1 : 0;
    v8.n_out_buckets = v11_mode ? 32 : 16;
    v8.has_v11_extra = v11_mode ? 1 : 0;
    v8.bilin_regimes = v11_mode ? 8 : 4;
    std::memcpy(v8.kmap_a,  v7.kmap_a,  64);
    std::memcpy(v8.kflip_a, v7.kflip_a, 64);
    std::memcpy(v8.kmap_b,  v7.kmap_b,  64);
    std::memcpy(v8.kflip_b, v7.kflip_b, 64);

    v8.consts          = v7.consts;
    v8.sub0_out_planes = v7.sub0_out_planes;
    v8.sub0_ops        = v7.sub0_ops;
    v8.draw_gates      = v7.draw_gates;

    uint32_t next_f = 0;
    auto alloc = [&](uint32_t n) { uint32_t o = next_f; next_f += n; return o; };

    v8.off_halfkp   = alloc(32 * 10 * 64); // 20,480
    v8.off_kk       = alloc(32 * 64);      //  2,048
    v8.off_pairwise = alloc(40);
    v8.off_flags    = alloc(3);
    v8.off_sub0     = next_f;
    for (auto ro : v7.sub0_readouts) {
        ro.feat_offset = static_cast<uint16_t>(alloc(1));
        v8.sub0_readouts.push_back(ro);
    }
    for (auto rro : v7.sub0_rank_readouts) {
        rro.feat_offset = static_cast<uint16_t>(alloc(rro.mode == 0 ? 8 : 64));
        v8.sub0_rank_readouts.push_back(rro);
    }
    v8.off_th_sq   = alloc(compact_th ? (5 * 16) : (5 * 64 * 16));
    v8.off_th_stm  = alloc(compact_th ? (5 * 8)  : (5 * 64 * 8));
    v8.off_av      = alloc(5 * 5 * 4);   //   100
    v8.off_mob     = alloc(66);          // 9 + 14 + 15 + 28
    v8.off_shelter = alloc(48);          // 24 + 24
    v8.off_syn     = alloc(24);
    v8.off_v11     = v11_mode ? alloc(bsnn::V11_EXTRA_FEATS) : next_f;
    v8.feats_per_bucket = next_f;
    v8.weights.assign(size_t(v8.n_out_buckets) * next_f, 0);
    v8.active = true;
    return v8;
}

static Dataset load_dataset(
    const std::string& path,
    const bsnn::V8Network& net,
    size_t max_pos,
    size_t stride,
    double wdl_blend,
    double score_scale,
    int tact_pct = 0)
{
    Dataset ds;
    ds.rows.reserve(max_pos);
    ds.entries.reserve(max_pos * 105);

    binpack::CompressedTrainingDataEntryReader reader(path);
    size_t scanned = 0, seen_q = 0, seen_t = 0, kept_q = 0, kept_t = 0;
    std::vector<std::pair<uint32_t, int32_t>> tmp;
    tmp.reserve(192);

    auto t0 = std::chrono::steady_clock::now();
    while (reader.hasNext() && ds.rows.size() < max_pos) {
        auto e = reader.next();
        ++scanned;
        if (e.ply < 8 || std::abs(int(e.score)) >= 29000 || e.isInCheck()) continue;
        const bool is_tact = e.isCapturingMove() || e.move.type == chess::MoveType::Promotion;
        if (is_tact) {
            if (tact_pct <= 0) continue;
            ++seen_t;
            if ((seen_t % stride) != 0) continue;
            if (kept_t * size_t(100 - tact_pct) >= (kept_q + 1) * size_t(tact_pct)) continue;
        } else {
            ++seen_q;
            int pc_cnt_fast = e.pos.piecesBB().count();
            if (std::abs(int(e.score)) > 2500 && pc_cnt_fast > 8) {
                if ((seen_q % (stride * 12)) != 0) continue;
            } else {
                if ((seen_q % stride) != 0) continue;
            }
        }
        int pc_cnt_fast = e.pos.piecesBB().count();

        RowMeta rm{};
        pos_to_ab(e.pos, rm.P);
        if (!rm.P[5] || !rm.P[11]) continue;

        const double sgn = (e.pos.sideToMove() == chess::Color::White) ? 1.0 : -1.0;
        const double sf_cp = std::clamp(sgn * double(e.score) * score_scale, -1800.0, 1800.0);
        const double res_cp = sgn * double(e.result) * 500.0;
        const double y_target = (1.0 - wdl_blend) * sf_cp + wdl_blend * res_cp;

        tmp.clear();
        int mob_a[4]{}, mob_b[4]{}, hang_a = 0, hang_b = 0, sh_a = 0, sh_b = 0;
        int ob = net.extract_stage1(rm.P, [&](uint32_t idx, int val) {
            if (val != 0) tmp.emplace_back(idx, val);
        }, rm.aw, rm.ab, mob_a, mob_b, hang_a, hang_b, sh_a, sh_b,
           rm.passer_a, rm.passer_b, rm.w_all, rm.b_all);

        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        uint64_t row_off = ds.entries.size();
        for (size_t i = 0; i < tmp.size(); ) {
            uint32_t idx = tmp[i].first;
            int32_t sum = tmp[i].second;
            ++i;
            while (i < tmp.size() && tmp[i].first == idx) { sum += tmp[i].second; ++i; }
            if (sum != 0) ds.entries.push_back({idx, static_cast<int16_t>(sum)});
        }

        rm.offset     = row_off;
        rm.len        = static_cast<uint16_t>(ds.entries.size() - row_off);
        rm.ob         = static_cast<uint8_t>(ob);
        rm.y_target   = static_cast<float>(y_target);
        rm.y_sf       = static_cast<float>(sf_cp);
        rm.draw_scale = net.compute_draw_scale(rm.P);
        // Strong precision in [-400, +400], while preserving strong signal in <=8-piece endgames
        double w_denom = (pc_cnt_fast <= 8) ? 700.0 : 380.0;
        rm.base_w     = static_cast<float>(1.0 / (1.0 + (sf_cp / w_denom) * (sf_cp / w_denom)));
        rm.irls_w     = rm.base_w;
        for (int k = 0; k < 4; ++k) { rm.mob_a[k] = int16_t(mob_a[k]); rm.mob_b[k] = int16_t(mob_b[k]); }
        rm.hang_a = int16_t(hang_a); rm.hang_b = int16_t(hang_b);
        rm.sh_a = int16_t(sh_a); rm.sh_b = int16_t(sh_b);
        if (is_tact) ++kept_t; else ++kept_q;
        ds.rows.push_back(rm);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Loaded " << ds.rows.size() << " pos (" << kept_q << " quiet, " << kept_t << " tact) from " << path
              << " (avg_nnz=" << std::fixed << std::setprecision(1)
              << (ds.rows.empty() ? 0.0 : double(ds.entries.size()) / ds.rows.size())
              << ") in " << std::setprecision(2) << sec << "s\n";
    return ds;
}

int main(int argc, char** argv) {
    std::string v7_skel    = "brain_v7_skel.bsnn";
    std::string train_path = "C:/workspace/sf-lab/data/train.binpack";
    std::string val_path   = "C:/workspace/sf-lab/data/val.binpack";
    std::string out_path   = "brain_v8_fitted.bsnn";
    size_t n_train = 2000000;
    size_t n_val   = 50000;
    size_t stride  = 5;
    int cg_iters   = 85;
    int irls_rounds = 2;
    int n_trees    = 192;
    double tree_eta = 0.08;
    double wdl_blend = 0.12;
    double score_scale = 100.0 / 208.0;
    bool compact_th = false;
    bool v11_mode = false;
    int tact_pct = 0;
    int T = std::max(1, int(std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n_train" && i + 1 < argc) n_train = std::stoull(argv[++i]);
        else if (a == "--n_val" && i + 1 < argc) n_val = std::stoull(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::stoull(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--trees" && i + 1 < argc) n_trees = std::stoi(argv[++i]);
        else if (a == "--wdl_blend" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--score_scale" && i + 1 < argc) score_scale = std::stod(argv[++i]);
        else if (a == "--tact_pct" && i + 1 < argc) tact_pct = std::stoi(argv[++i]);
        else if (a == "--compact_th") compact_th = true;
        else if (a == "--v11") v11_mode = true;
    }

    bsnn::NetworkWeights nw7;
    if (!nw7.load(v7_skel) || !nw7.v7.active) {
        std::cerr << "Failed to load v7 skeleton: " << v7_skel << "\n";
        return 1;
    }
    bsnn::V8Network v8 = build_v8_skeleton_from_v7(nw7.v7, compact_th, v11_mode);
    const uint32_t F = v8.feats_per_bucket;
    const int OB = int(v8.n_out_buckets);
    const size_t NW = size_t(OB) * F;

    std::cout << "=== Penfield v8 Zero-Backprop 2-Stage Calibration ===\n";
    std::cout << "  Stage 1: " << F << " feats x " << OB << " regimes = " << NW << " weights\n";
    std::cout << "  Stage 2: " << n_trees << " symmetric Depth-6 Oblivious Step-Neuron Trees\n";

    Dataset train = load_dataset(train_path, v8, n_train, stride, wdl_blend, score_scale, tact_pct);
    Dataset val   = load_dataset(val_path, v8, n_val, 3, 0.0, score_scale, 0);

    // Per-feature L2 & smoothness regularization (strong cross-regime smoothing keeps sparse 3-6 piece buckets rock-solid!)
    std::vector<double> reg_l2(F, 15.0), reg_sm(F, 150.0);
    for (uint32_t f = 0; f < v8.off_pairwise; ++f) { reg_l2[f] = 90.0; reg_sm[f] = 750.0; }
    if (!compact_th) {
        for (uint32_t f = v8.off_th_sq; f < v8.off_av; ++f) { reg_l2[f] = 60.0; reg_sm[f] = 350.0; }
    }

    std::vector<double> w(NW, 0.0), rhs(NW, 0.0), diag_H(NW, 0.0);
    std::vector<double> r_vec(NW), z_vec(NW), p_vec(NW), Ap_vec(NW);
    std::vector<std::vector<double>> tbuf(T, std::vector<double>(NW, 0.0));

    auto apply_H = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = train.rows.size() * t / T, hi = train.rows.size() * (t + 1) / T;
            ths.emplace_back([&, t, lo, hi]() {
                double* buf = tbuf[t].data();
                std::fill(buf, buf + NW, 0.0);
                const RowMeta* rows = train.rows.data();
                const SparseEntry* ents = train.entries.data();
                for (size_t i = lo; i < hi; ++i) {
                    const RowMeta& rm = rows[i];
                    size_t base = size_t(rm.ob) * F;
                    const double* vb = v.data() + base;
                    const SparseEntry* e = ents + rm.offset;
                    double dot = 0.0;
                    for (uint16_t j = 0; j < rm.len; ++j) dot += double(e[j].val) * vb[e[j].idx];
                    double s = double(rm.irls_w) * double(rm.draw_scale) * double(rm.draw_scale) * dot;
                    double* obuf = buf + base;
                    for (uint16_t j = 0; j < rm.len; ++j) obuf[e[j].idx] += s * double(e[j].val);
                }
            });
        }
        for (auto& th : ths) th.join();
        std::fill(out.begin(), out.end(), 0.0);
        for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) out[k] += tbuf[t][k];
        for (int b = 0; b < OB; ++b) {
            int sub = b & 7, opp = b ^ 8;
            int wopp = (OB == 32) ? (b ^ 16) : -1;
            size_t base = size_t(b) * F, obase = size_t(opp) * F;
            for (uint32_t f = 0; f < F; ++f) {
                double vb = v[base + f], sm = reg_sm[f];
                double rv = reg_l2[f] * vb + 0.5 * sm * (vb - v[obase + f]);
                if (sub > 0) rv += sm * (vb - v[base - F + f]);
                if (sub < 7) rv += sm * (vb - v[base + F + f]);
                if (wopp >= 0) rv += 1.2 * sm * (vb - v[size_t(wopp) * F + f]);
                out[base + f] += rv;
            }
        }
    };

    auto eval_val_s1 = [&]() {
        double sa = 0, sc = 0; size_t nc = 0;
        for (const auto& rm : val.rows) {
            const double* wb = w.data() + size_t(rm.ob) * F;
            const SparseEntry* e = val.entries.data() + rm.offset;
            double dot = 0.0;
            for (uint16_t j = 0; j < rm.len; ++j) dot += double(e[j].val) * wb[e[j].idx];
            double err = std::abs(rm.draw_scale * dot - rm.y_sf);
            sa += err;
            if (std::abs(rm.y_sf) <= 300.0f) { sc += err; ++nc; }
        }
        return std::make_pair(sa / val.rows.size(), sc / std::max<size_t>(1, nc));
    };

    // ---- STAGE 1: IRLS Conjugate Gradient Ridge ----
    for (int round = 0; round < irls_rounds; ++round) {
        auto rt0 = std::chrono::steady_clock::now();
        if (round > 0) {
            for (auto& rm : train.rows) {
                const double* wb = w.data() + size_t(rm.ob) * F;
                const SparseEntry* e = train.entries.data() + rm.offset;
                double dot = 0.0;
                for (uint16_t j = 0; j < rm.len; ++j) dot += double(e[j].val) * wb[e[j].idx];
                double err = std::abs(rm.draw_scale * dot - rm.y_target);
                double hw = (err <= 250.0) ? 1.0 : (250.0 / err);
                rm.irls_w = static_cast<float>(double(rm.base_w) * hw);
            }
        }
        {
            std::vector<std::vector<double>> dbuf(T, std::vector<double>(NW, 0.0));
            std::vector<std::thread> ths;
            for (int t = 0; t < T; ++t) {
                size_t lo = train.rows.size() * t / T, hi = train.rows.size() * (t + 1) / T;
                ths.emplace_back([&, t, lo, hi]() {
                    double* rb = tbuf[t].data(); double* db = dbuf[t].data();
                    std::fill(rb, rb + NW, 0.0);
                    for (size_t i = lo; i < hi; ++i) {
                        const RowMeta& rm = train.rows[i];
                        size_t base = size_t(rm.ob) * F;
                        const SparseEntry* e = train.entries.data() + rm.offset;
                        double wy = double(rm.irls_w) * rm.draw_scale * rm.y_target;
                        double wg2 = double(rm.irls_w) * rm.draw_scale * rm.draw_scale;
                        for (uint16_t j = 0; j < rm.len; ++j) {
                            double ev = double(e[j].val);
                            rb[base + e[j].idx] += wy * ev;
                            db[base + e[j].idx] += wg2 * ev * ev;
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
            std::fill(rhs.begin(), rhs.end(), 0.0);
            std::fill(diag_H.begin(), diag_H.end(), 0.0);
            for (int t = 0; t < T; ++t) for (size_t k = 0; k < NW; ++k) { rhs[k] += tbuf[t][k]; diag_H[k] += dbuf[t][k]; }
            for (int b = 0; b < OB; ++b) {
                int sub = b & 7;
                double smm = ((sub > 0) ? 1.0 : 0.0) + ((sub < 7) ? 1.0 : 0.0) + 0.5 + ((OB == 32) ? 1.2 : 0.0);
                for (uint32_t f = 0; f < F; ++f) diag_H[size_t(b)*F + f] += reg_l2[f] + smm * reg_sm[f];
            }
        }
        apply_H(w, Ap_vec);
        double rhs_norm = 0, rz_old = 0;
        for (size_t k = 0; k < NW; ++k) {
            r_vec[k] = rhs[k] - Ap_vec[k];
            z_vec[k] = r_vec[k] / std::max(diag_H[k], 1e-6);
            p_vec[k] = z_vec[k];
            rhs_norm += rhs[k] * rhs[k];
            rz_old += r_vec[k] * z_vec[k];
        }
        rhs_norm = std::sqrt(rhs_norm);
        int iters = (round == 0) ? cg_iters : 45;
        for (int it = 1; it <= iters; ++it) {
            apply_H(p_vec, Ap_vec);
            double pAp = 0; for (size_t k = 0; k < NW; ++k) pAp += p_vec[k] * Ap_vec[k];
            if (pAp <= 1e-18) break;
            double a = rz_old / pAp, rz_new = 0, rn = 0;
            for (size_t k = 0; k < NW; ++k) {
                w[k] += a * p_vec[k];
                r_vec[k] -= a * Ap_vec[k];
                z_vec[k] = r_vec[k] / std::max(diag_H[k], 1e-6);
                rz_new += r_vec[k] * z_vec[k];
                rn += r_vec[k] * r_vec[k];
            }
            if (it == iters || it % 25 == 0) {
                auto [mae, cl] = eval_val_s1();
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
                std::cout << "  [Stage1 R" << (round+1) << " it " << std::setw(2) << it
                          << "] rel=" << std::scientific << std::setprecision(1) << (std::sqrt(rn)/rhs_norm)
                          << " | Val MAE=" << std::fixed << std::setprecision(2) << mae
                          << " cp | Close=" << cl << " cp [" << std::setprecision(1) << sec << "s]\n";
            }
            double b = rz_new / std::max(rz_old, 1e-30);
            for (size_t k = 0; k < NW; ++k) p_vec[k] = z_vec[k] + b * p_vec[k];
            rz_old = rz_new;
        }
    }

    // Quantize Stage-1 weights to int16 (scale = 16) NOW so Stage-2 trees fit EXACT quantized residuals!
    for (size_t k = 0; k < NW; ++k) {
        long long q = std::llround(w[k] * double(bsnn::V8_SCALE));
        v8.weights[k] = static_cast<int16_t>(std::clamp(q, -32000LL, 32000LL));
    }

    // Free CG scratch buffers before Stage 2
    tbuf.clear(); tbuf.shrink_to_fit();

    // ---- STAGE 2: Build Exact Quantized Stage-1 Sub-Scores & Perspective Tree Signals ----
    constexpr int TF = bsnn::V8_TREE_FEATS;
    auto build_stage2_inputs = [&](const Dataset& ds,
                                   std::vector<std::array<int16_t, TF>>& fv_a,
                                   std::vector<std::array<int16_t, TF>>& fv_b,
                                   std::vector<float>& s1_pred)
    {
        const size_t N = ds.rows.size();
        fv_a.resize(N); fv_b.resize(N); s1_pred.resize(N);
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = N * t / T, hi = N * (t + 1) / T;
            ths.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) {
                    const RowMeta& rm = ds.rows[i];
                    const int16_t* Wb = v8.weights.data() + size_t(rm.ob) * F;
                    const SparseEntry* e = ds.entries.data() + rm.offset;
                    int32_t s_hkp = 0, s_kk = 0, s_pair = 0, s_sub0 = 0, s_th = 0, s_mob = 0;
                    for (uint16_t j = 0; j < rm.len; ++j) {
                        uint32_t idx = e[j].idx;
                        int32_t c = int32_t(e[j].val) * int32_t(Wb[idx]);
                        if (idx < v8.off_kk)           s_hkp  += c;
                        else if (idx < v8.off_pairwise) s_kk   += c;
                        else if (idx < v8.off_sub0)     s_pair += c;
                        else if (idx < v8.off_th_sq)    s_sub0 += c;
                        else if (idx < v8.off_mob)      s_th   += c;
                        else                            s_mob  += c;
                    }
                    int32_t s_tot = s_hkp + s_kk + s_pair + s_sub0 + s_th + s_mob;
                    s1_pred[i] = (float(s_tot) / float(bsnn::V8_SCALE)) * rm.draw_scale;
                    int ma[4] = {rm.mob_a[0], rm.mob_a[1], rm.mob_a[2], rm.mob_a[3]};
                    int mb[4] = {rm.mob_b[0], rm.mob_b[1], rm.mob_b[2], rm.mob_b[3]};
                    bsnn::V8Network::build_tree_signals(
                        rm.P, rm.aw, rm.ab, ma, mb,
                        s_tot, s_hkp, s_kk, s_sub0, s_th, s_mob, s_pair,
                        rm.hang_a, rm.hang_b, rm.sh_a, rm.sh_b,
                        rm.passer_a, rm.passer_b, rm.w_all, rm.b_all,
                        fv_a[i].data(), fv_b[i].data());
                }
            });
        }
        for (auto& th : ths) th.join();
    };

    std::vector<std::array<int16_t, TF>> tr_fva, tr_fvb, va_fva, va_fvb;
    std::vector<float> tr_pred, va_pred;
    build_stage2_inputs(train, tr_fva, tr_fvb, tr_pred);
    build_stage2_inputs(val,   va_fva, va_fvb, va_pred);

    auto report_val = [&](const char* tag) {
        double sa = 0, sc = 0; size_t nc = 0;
        for (size_t i = 0; i < val.rows.size(); ++i) {
            double err = std::abs(double(va_pred[i]) - double(val.rows[i].y_sf));
            sa += err;
            if (std::abs(val.rows[i].y_sf) <= 300.0f) { sc += err; ++nc; }
        }
        std::cout << "  " << std::left << std::setw(34) << tag
                  << " | Val MAE=" << std::fixed << std::setprecision(2) << (sa / val.rows.size())
                  << " cp | Close(<=300)=" << (sc / nc) << " cp\n";
    };
    report_val("Stage 1 Quantized (int16)");

    // Build exact int16 quantile thresholds for each of the 36 symmetric signals (pooling both A and B!)
    constexpr int BINS = 32;
    int16_t edges[TF][BINS - 1]{};
    for (int f = 0; f < TF; ++f) {
        std::vector<int16_t> samp; samp.reserve(100000);
        size_t step = std::max<size_t>(1, train.rows.size() / 50000);
        for (size_t i = 0; i < train.rows.size(); i += step) {
            samp.push_back(tr_fva[i][f]);
            samp.push_back(tr_fvb[i][f]);
        }
        std::sort(samp.begin(), samp.end());
        for (int b = 0; b < BINS - 1; ++b) edges[f][b] = samp[(samp.size() * (b + 1)) / BINS];
    }

    // Pre-bin training signals to uint8 (0..31) matching exact `fv[f] >= edges[f][th-1]`!
    auto bin_signals = [&](const std::vector<std::array<int16_t, TF>>& src) {
        std::vector<uint8_t> q(src.size() * TF);
        std::vector<std::thread> ths;
        for (int t = 0; t < T; ++t) {
            size_t lo = src.size() * t / T, hi = src.size() * (t + 1) / T;
            ths.emplace_back([&, lo, hi]() {
                for (size_t i = lo; i < hi; ++i) {
                    uint8_t* dst = q.data() + i * TF;
                    const int16_t* s = src[i].data();
                    for (int f = 0; f < TF; ++f) {
                        int16_t v = s[f];
                        int b = 0;
                        while (b < BINS - 1 && v >= edges[f][b]) ++b;
                        dst[f] = uint8_t(b);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        return q;
    };
    auto tr_qa = bin_signals(tr_fva);
    auto tr_qb = bin_signals(tr_fvb);

    // Stage 2: Fit Color-Symmetric Depth-6 Oblivious Step-Neuron Trees (ZERO BACKPROP!)
    // Exact color symmetry: tree output = (T(fv_a) - T(fv_b)) * draw_scale
    std::vector<double> resid(train.rows.size());
    for (size_t i = 0; i < train.rows.size(); ++i) resid[i] = double(train.rows[i].y_target - tr_pred[i]);
    std::vector<uint8_t> lf_a(train.rows.size(), 0), lf_b(train.rows.size(), 0);
    v8.trees.resize(n_trees);

    const double TREE_L2 = 120.0;
    auto tt0 = std::chrono::steady_clock::now();
    for (int ti = 0; ti < n_trees; ++ti) {
        std::fill(lf_a.begin(), lf_a.end(), 0);
        std::fill(lf_b.begin(), lf_b.end(), 0);
        auto& tr = v8.trees[ti];

        for (int d = 0; d < bsnn::V8_TREE_DEPTH; ++d) {
            const int n_lf = 1 << d;
            const size_t h_sz = size_t(TF) * n_lf * BINS;
            std::vector<std::vector<double>> hg_r(T, std::vector<double>(h_sz, 0.0));
            std::vector<std::vector<double>> hg_w(T, std::vector<double>(h_sz, 0.0));
            std::vector<std::thread> ths;
            for (int tid = 0; tid < T; ++tid) {
                size_t lo = train.rows.size() * tid / T, hi = train.rows.size() * (tid + 1) / T;
                ths.emplace_back([&, tid, lo, hi, n_lf]() {
                    double* hr = hg_r[tid].data(); double* hw = hg_w[tid].data();
                    for (size_t i = lo; i < hi; ++i) {
                        double ds = train.rows[i].draw_scale;
                        double wi = double(train.rows[i].base_w) * ds * ds;
                        double wri = double(train.rows[i].base_w) * ds * resid[i];
                        int la = lf_a[i], lb = lf_b[i];
                        const uint8_t* xa = tr_qa.data() + i * TF;
                        const uint8_t* xb = tr_qb.data() + i * TF;
                        for (int f = 0; f < TF; ++f) {
                            size_t ia = (size_t(f) * n_lf + la) * BINS + xa[f];
                            size_t ib = (size_t(f) * n_lf + lb) * BINS + xb[f];
                            hr[ia] += wri; hw[ia] += wi;
                            hr[ib] -= wri; hw[ib] += wi; // exact symmetric mirrored sample!
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();

            std::vector<double> sr(h_sz, 0.0), sw(h_sz, 0.0);
            for (int tid = 0; tid < T; ++tid) for (size_t k = 0; k < h_sz; ++k) { sr[k] += hg_r[tid][k]; sw[k] += hg_w[tid][k]; }

            double best_gain = -1.0;
            int best_f = 0, best_th = 1;
            for (int f = 0; f < TF; ++f) {
                double tot_r[32]{}, tot_w[32]{};
                for (int lf = 0; lf < n_lf; ++lf) {
                    size_t base = (size_t(f) * n_lf + lf) * BINS;
                    for (int b = 0; b < BINS; ++b) { tot_r[lf] += sr[base + b]; tot_w[lf] += sw[base + b]; }
                }
                double lr[32]{}, lw[32]{};
                for (int th = 1; th < BINS; ++th) {
                    double gain = 0.0;
                    for (int lf = 0; lf < n_lf; ++lf) {
                        size_t base = (size_t(f) * n_lf + lf) * BINS;
                        lr[lf] += sr[base + th - 1];
                        lw[lf] += sw[base + th - 1];
                        double rr = tot_r[lf] - lr[lf], rw = tot_w[lf] - lw[lf];
                        gain += (lr[lf] * lr[lf]) / (lw[lf] + TREE_L2) + (rr * rr) / (rw + TREE_L2);
                    }
                    if (gain > best_gain) { best_gain = gain; best_f = f; best_th = th; }
                }
            }
            tr.feat[d]   = uint8_t(best_f);
            tr.thresh[d] = edges[best_f][best_th - 1];
            const int16_t raw_th = tr.thresh[d];
            // Update leaf ids using EXACT raw int16 comparison (100% bit-exact with inference!)
            for (size_t i = 0; i < train.rows.size(); ++i) {
                lf_a[i] |= uint8_t((tr_fva[i][best_f] >= raw_th ? 1 : 0) << d);
                lf_b[i] |= uint8_t((tr_fvb[i][best_f] >= raw_th ? 1 : 0) << d);
            }
        }

        // Exact closed-form Ridge leaf values for antisymmetric T(a) - T(b)
        double lr[bsnn::V8_TREE_LEAVES]{}, lw[bsnn::V8_TREE_LEAVES]{};
        for (size_t i = 0; i < train.rows.size(); ++i) {
            int la = lf_a[i], lb = lf_b[i];
            if (la == lb) continue; // T(a) - T(b) cancels identically!
            double ds = train.rows[i].draw_scale;
            double wi = double(train.rows[i].base_w) * ds * ds;
            double wri = double(train.rows[i].base_w) * ds * resid[i];
            lr[la] += wri; lw[la] += wi;
            lr[lb] -= wri; lw[lb] += wi;
        }
        for (int lf = 0; lf < bsnn::V8_TREE_LEAVES; ++lf) {
            double val_cp = tree_eta * lr[lf] / (lw[lf] + TREE_L2);
            long long q = std::llround(val_cp * double(bsnn::V8_SCALE));
            tr.leaf[lf] = static_cast<int16_t>(std::clamp(q, -8000LL, 8000LL));
        }

        // Update training residuals and validation predictions using EXACT quantized int16 tree!
        for (size_t i = 0; i < train.rows.size(); ++i) {
            float delta = (float(tr.leaf[lf_a[i]] - tr.leaf[lf_b[i]]) / float(bsnn::V8_SCALE)) * train.rows[i].draw_scale;
            resid[i] -= delta;
        }
        for (size_t i = 0; i < val.rows.size(); ++i) {
            int32_t d_q = tr.eval(va_fva[i].data()) - tr.eval(va_fvb[i].data());
            va_pred[i] += (float(d_q) / float(bsnn::V8_SCALE)) * val.rows[i].draw_scale;
        }

        if ((ti + 1) == 64 || (ti + 1) == 128 || (ti + 1) == n_trees) {
            char buf[64];
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
            std::snprintf(buf, sizeof(buf), "Stage 2: +%3d Sym Trees [%.1fs]", ti + 1, sec);
            report_val(buf);
        }
    }

    if (!v8.save(out_path)) {
        std::cerr << "ERROR: Failed to save " << out_path << "\n";
        return 2;
    }
    std::cout << "\nSaved bsnn v8 network to " << out_path << "\n";

    // Reload and verify bit-exact parity + exact Startpos symmetry!
    bsnn::NetworkWeights chk;
    if (!chk.load(out_path) || !chk.v8.active) {
        std::cerr << "ERROR: Failed to reload " << out_path << "!\n";
        return 3;
    }
    std::vector<bsnn::V8Network::Sub0CacheEntry> cache(4096);
    double max_diff = 0.0, q_mae = 0.0;
    size_t n_chk = std::min<size_t>(2000, val.rows.size());
    for (size_t i = 0; i < n_chk; ++i) {
        float f_fast = chk.v8.forward_fast_cached(val.rows[i].P, cache);
        max_diff = std::max(max_diff, std::abs(double(f_fast) - double(va_pred[i])));
        q_mae += std::abs(double(f_fast) - double(val.rows[i].y_sf));
    }
    uint64_t sp[13] = {
        0x000000000000FF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL,
        0x1FULL
    };
    float sp_w = chk.v8.forward_fast_cached(sp, cache);
    sp[12] = 0x0FULL;
    float sp_b = chk.v8.forward_fast_cached(sp, cache);
    std::cout << "=== Verification ===\n";
    std::cout << "  forward_fast_cached vs solver max diff (" << n_chk << " pos): "
              << std::fixed << std::setprecision(4) << max_diff << " cp\n";
    std::cout << "  Quantized Val MAE (" << n_chk << " pos): " << std::setprecision(2) << (q_mae / n_chk) << " cp\n";
    std::cout << "  Startpos symmetry: W=" << sp_w << " cp, B=" << sp_b << " cp (sum=" << (sp_w + sp_b) << " cp)\n";
    // Explicit 3-6 piece endgame sanity check!
    auto eval_fen = [&](const char* name, const char* fen) {
        auto pos = chess::Position::fromFen(fen);
        uint64_t ab[13]; pos_to_ab(pos, ab);
        std::cout << "  [EG Sanity] " << std::left << std::setw(14) << name << " = "
                  << std::fixed << std::setprecision(1) << chk.v8.forward_fast_cached(ab, cache) << " cp\n";
    };
    eval_fen("K+Q vs K",     "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
    eval_fen("K+R vs K",     "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1");
    eval_fen("K vs K+R",     "4r3/5k2/8/8/2K5/8/8/8 w - - 1 74");
    eval_fen("K+P vs K",     "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
    eval_fen("K+R vs K+N",   "4k3/8/4n3/8/8/8/4R3/4K3 w - - 0 1");
    eval_fen("K+R+P vs K+R", "4k3/8/8/4P3/8/8/4R3/4K2r w - - 0 1");
    return 0;
}
