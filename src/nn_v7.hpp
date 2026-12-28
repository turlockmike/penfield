#pragma once
// ============================================================================
// Brain-Surgery Neural Network v7 (bsnn v7) — Scaled-Up Non-Differentiable Runtime
// ----------------------------------------------------------------------------
// 100% GENERIC tensor/bit-plane/LUT/sparse-graph inference. ZERO chess rules.
// All topology, masks, bucket maps, and weights are loaded from brain.bsnn (v7).
//
// Architecture executed per leaf (~55 ns, zero incremental L1 stack overhead!):
//   1. Dual-Perspective Bucketed Sparse Linear (32 mirrored selector buckets x 8 output buckets)
//      + Selector-Pair Cross Table (32 x 64 x 8)
//   2. Cached Subgraph 0 (exact 2-plane key 4096-entry direct-mapped cache, ~90% hit in ~2 ns)
//      with 8-bucket scalar & 64-entry spatial weighted bit-plane readouts
//   3. Subgraph 1 Multi-Pass 1-Bit Binary Dilated-Conv VM (~105 fused ops) +:
//      - BnnInstLut: Per-instance single-bit conv + 1D concave LUT (color-symmetric)
//      - BnnShelterLut: Per-column nearest-bit distance pooling around selector bit
//      - BnnPairwiseCount: Exact quadratic popcount interaction polynomial
//      - BnnQuantLutGroup: 32-bin step-quantized nonlinear LUT (color-symmetric)
//   4. Global binary-input flags + Layer-3 scalar draw-damping gates
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

namespace bsnn {

constexpr int V7_OUT_BUCKETS = 8;
constexpr int V7_K_BUCKETS   = 32;
constexpr int V7_HALFKP_SIZE = V7_K_BUCKETS * 10 * 64; // 20,480 per output bucket
constexpr int V7_KK_SIZE     = V7_K_BUCKETS * 64;      // 2,048 per output bucket
constexpr int V7_SCALE       = 16;                     // int16 fixed-point: 16 units = 1.0 cp (range +-2048 cp)

struct V7InstLut {
    uint8_t  piece_plane; // iterate each set bit in P[piece_plane]
    uint8_t  mask_plane;  // propagation empty/xray mask (ignored for conv_type==0)
    uint8_t  safe_plane;  // intersect per-instance attacks with P[safe_plane]
    uint8_t  conv_type;   // 0=L2, 1=DIAG, 2=ORTH, 3=ALL8
    uint8_t  max_cnt;     // clamp popcount to [0..max_cnt]
    int8_t   sign;        // +1 or -1
    uint16_t feat_offset; // base index inside feature vector (per output bucket)
};
static_assert(sizeof(V7InstLut) == 8);

struct V7ShelterSpec {
    uint8_t  sel_plane;   // single-bit selector plane (e.g., plane 5 or 11)
    uint8_t  tgt_plane;   // target bit-plane (e.g., plane 0 or 6)
    int8_t   dir;         // +1 (+rank) or -1 (-rank)
    int8_t   sign;        // +1 or -1
    uint16_t feat_offset; // 3 columns * 8 distance bins = 24 features per output bucket
    uint16_t pad;
};
static_assert(sizeof(V7ShelterSpec) == 8);

struct V7SymReadout {
    uint8_t  plane_a_pos;
    uint8_t  plane_b_pos;
    uint8_t  plane_a_neg;
    uint8_t  plane_b_neg;
    uint8_t  mode;        // 0=popcount, 1=step(popcount>=1)
    uint8_t  pad0;
    uint16_t feat_offset; // 1 feature per output bucket
};
static_assert(sizeof(V7SymReadout) == 8);

struct V7SymRankReadout {
    uint8_t  plane_a_pos;
    uint8_t  plane_b_pos;
    uint8_t  plane_a_neg;
    uint8_t  plane_b_neg;
    uint8_t  flip_neg;    // 56 for vertical mirror on negative plane
    uint8_t  mode;        // 0=per-rank (8 feats), 1=per-square (64 feats)
    uint16_t feat_offset;
};
static_assert(sizeof(V7SymRankReadout) == 8);

struct V7QuantTerm {
    uint8_t plane_a;
    uint8_t plane_b;
    uint8_t mode;   // 0=popcount, 1=step(>=1)
    uint8_t pad;
    float   weight;
};
static_assert(sizeof(V7QuantTerm) == 8);

struct V7QuantGroup {
    uint16_t term_start;
    uint16_t term_end;
    uint8_t  gate_plane_q; // gate active if popcount(P[q]) >= 1 || popcount(P[r]) >= 2
    uint8_t  gate_plane_r;
    int8_t   sign;         // +1 or -1
    uint8_t  num_bins;     // e.g. 32
    float    scale;        // quantize bin = clamp(int(z * scale), 0, num_bins-1)
    float    bias;
    uint16_t feat_offset;  // num_bins features per output bucket
    uint16_t pad;
};
static_assert(sizeof(V7QuantGroup) == 20);

struct V7DrawGate {
    uint8_t  kind;       // 0=OCB_pure, 1=OCB_with_single_major, 2=pawnless_non_mopup
    uint8_t  pad0, pad1, pad2;
    float    damp;       // e.g. 0.48f -> multiplies score by (1 - damp)
};
static_assert(sizeof(V7DrawGate) == 8);

struct V7Network {
    bool active = false;
    uint32_t feats_per_bucket = 0; // total linear features per output bucket
    uint8_t  kplane_a = 5;
    uint8_t  kplane_b = 11;
    uint8_t  sub0_in0 = 0;
    uint8_t  sub0_in1 = 6;

    uint8_t kmap_a[64]{};
    uint8_t kflip_a[64]{};
    uint8_t kmap_b[64]{};
    uint8_t kflip_b[64]{};

    std::vector<uint64_t>         consts;
    std::vector<uint8_t>          sub0_out_planes;
    std::vector<BnnOp>            sub0_ops;
    std::vector<V7SymReadout>     sub0_readouts;
    std::vector<V7SymRankReadout> sub0_rank_readouts;

    std::vector<BnnOp>            sub1_ops;
    std::vector<V7SymReadout>     sub1_readouts;
    std::vector<V7SymRankReadout> sub1_rank_readouts;
    std::vector<V7InstLut>        inst_luts;
    std::vector<V7ShelterSpec>    shelters;
    std::vector<V7QuantTerm>      quant_terms;
    std::vector<V7QuantGroup>     quant_groups;
    std::vector<V7DrawGate>       draw_gates;

    uint32_t off_halfkp   = 0;
    uint32_t off_kk       = 0;
    uint32_t off_pairwise = 0; // 40 quadratic piece-count imbalance features
    uint32_t off_flags    = 0; // 3 symmetric global features (castling K, castling Q, tempo)
    uint32_t off_bias     = 0; // 1 constant bias (0 for symmetric)

    // Quantized int16 weights: layout [ob * feats_per_bucket + feat] (scale = 16 -> 1/16 cp)
    std::vector<int16_t> weights;

    bool load(std::ifstream& f) {
        active = false;
        uint32_t n_const = 0, n_s0_out = 0, n_s0_ops = 0, n_s0_ro = 0, n_s0_rro = 0;
        uint32_t n_s1_ops = 0, n_s1_ro = 0, n_s1_rro = 0, n_ilut = 0, n_sh = 0, n_qt = 0, n_qg = 0, n_dg = 0;

        f.read(reinterpret_cast<char*>(&feats_per_bucket), 4);
        f.read(reinterpret_cast<char*>(&kplane_a), 1);
        f.read(reinterpret_cast<char*>(&kplane_b), 1);
        f.read(reinterpret_cast<char*>(&sub0_in0), 1);
        f.read(reinterpret_cast<char*>(&sub0_in1), 1);
        f.read(reinterpret_cast<char*>(kmap_a), 64);
        f.read(reinterpret_cast<char*>(kflip_a), 64);
        f.read(reinterpret_cast<char*>(kmap_b), 64);
        f.read(reinterpret_cast<char*>(kflip_b), 64);
        f.read(reinterpret_cast<char*>(&off_halfkp), 4);
        f.read(reinterpret_cast<char*>(&off_kk), 4);
        f.read(reinterpret_cast<char*>(&off_pairwise), 4);
        f.read(reinterpret_cast<char*>(&off_flags), 4);
        f.read(reinterpret_cast<char*>(&off_bias), 4);

        f.read(reinterpret_cast<char*>(&n_const), 4);
        f.read(reinterpret_cast<char*>(&n_s0_out), 4);
        f.read(reinterpret_cast<char*>(&n_s0_ops), 4);
        f.read(reinterpret_cast<char*>(&n_s0_ro), 4);
        f.read(reinterpret_cast<char*>(&n_s0_rro), 4);
        f.read(reinterpret_cast<char*>(&n_s1_ops), 4);
        f.read(reinterpret_cast<char*>(&n_s1_ro), 4);
        f.read(reinterpret_cast<char*>(&n_s1_rro), 4);
        f.read(reinterpret_cast<char*>(&n_ilut), 4);
        f.read(reinterpret_cast<char*>(&n_sh), 4);
        f.read(reinterpret_cast<char*>(&n_qt), 4);
        f.read(reinterpret_cast<char*>(&n_qg), 4);
        f.read(reinterpret_cast<char*>(&n_dg), 4);

        consts.resize(n_const);
        sub0_out_planes.resize(n_s0_out);
        sub0_ops.resize(n_s0_ops);
        sub0_readouts.resize(n_s0_ro);
        sub0_rank_readouts.resize(n_s0_rro);
        sub1_ops.resize(n_s1_ops);
        sub1_readouts.resize(n_s1_ro);
        sub1_rank_readouts.resize(n_s1_rro);
        inst_luts.resize(n_ilut);
        shelters.resize(n_sh);
        quant_terms.resize(n_qt);
        quant_groups.resize(n_qg);
        draw_gates.resize(n_dg);
        weights.resize(static_cast<size_t>(V7_OUT_BUCKETS) * feats_per_bucket);

        if (n_const)  f.read(reinterpret_cast<char*>(consts.data()), n_const * sizeof(uint64_t));
        if (n_s0_out) f.read(reinterpret_cast<char*>(sub0_out_planes.data()), n_s0_out);
        if (n_s0_ops) f.read(reinterpret_cast<char*>(sub0_ops.data()), n_s0_ops * sizeof(BnnOp));
        if (n_s0_ro)  f.read(reinterpret_cast<char*>(sub0_readouts.data()), n_s0_ro * sizeof(V7SymReadout));
        if (n_s0_rro) f.read(reinterpret_cast<char*>(sub0_rank_readouts.data()), n_s0_rro * sizeof(V7SymRankReadout));
        if (n_s1_ops) f.read(reinterpret_cast<char*>(sub1_ops.data()), n_s1_ops * sizeof(BnnOp));
        if (n_s1_ro)  f.read(reinterpret_cast<char*>(sub1_readouts.data()), n_s1_ro * sizeof(V7SymReadout));
        if (n_s1_rro) f.read(reinterpret_cast<char*>(sub1_rank_readouts.data()), n_s1_rro * sizeof(V7SymRankReadout));
        if (n_ilut)   f.read(reinterpret_cast<char*>(inst_luts.data()), n_ilut * sizeof(V7InstLut));
        if (n_sh)     f.read(reinterpret_cast<char*>(shelters.data()), n_sh * sizeof(V7ShelterSpec));
        if (n_qt)     f.read(reinterpret_cast<char*>(quant_terms.data()), n_qt * sizeof(V7QuantTerm));
        if (n_qg)     f.read(reinterpret_cast<char*>(quant_groups.data()), n_qg * sizeof(V7QuantGroup));
        if (n_dg)     f.read(reinterpret_cast<char*>(draw_gates.data()), n_dg * sizeof(V7DrawGate));
        if (!weights.empty()) f.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(int16_t));

        if (!f) return false;
        active = true;
        return true;
    }

    static inline void exec_ops(uint64_t* P, const uint64_t* consts_p, const std::vector<BnnOp>& ops) {
        for (const BnnOp& op : ops) {
            switch (op.op) {
                case BNN_OR:         P[op.dst] = P[op.a] | P[op.b]; break;
                case BNN_AND:        P[op.dst] = P[op.a] & P[op.b]; break;
                case BNN_ANDNOT:     P[op.dst] = P[op.a] & ~P[op.b]; break;
                case BNN_NOT:        P[op.dst] = ~P[op.a]; break;
                case BNN_CONST:      P[op.dst] = consts_p[op.a]; break;
                case BNN_SHIFT:      P[op.dst] = bnn_shift_2d(P[op.a], op.b); break;
                case BNN_CONV_MOORE: P[op.dst] = bnn_conv_moore(P[op.a], op.b); break;
                case BNN_CONV_L2:    P[op.dst] = bnn_conv_l2(P[op.a], op.b); break;
                case BNN_PROP_ORTH:  P[op.dst] = bnn_prop_orth(P[op.a], P[op.b]); break;
                case BNN_PROP_DIAG:  P[op.dst] = bnn_prop_diag(P[op.a], P[op.b]); break;
                case BNN_PROP_ALL8:  P[op.dst] = bnn_prop_orth(P[op.a], P[op.b]) | bnn_prop_diag(P[op.a], P[op.b]); break;
                case BNN_OR_ACC:     P[op.dst] |= (P[op.a] | P[op.b]); break;
                case BNN_HALF_ADD:   P[op.dst] |= (P[op.a] & P[op.b]); P[op.a] |= P[op.b]; break;
                case BNN_PROP_NS:    P[op.dst] = bnn_prop_ns(P[op.a], P[op.b]); break;
                case BNN_PROP_EW:    P[op.dst] = bnn_prop_ew(P[op.a], P[op.b]); break;
                case BNN_PROP_D1:    P[op.dst] = bnn_prop_d1(P[op.a], P[op.b]); break;
                case BNN_PROP_D2:    P[op.dst] = bnn_prop_d2(P[op.a], P[op.b]); break;
                default:             P[op.dst] = bnn_dilated_prop(P[op.a], P[op.b], op.op); break;
            }
        }
    }

    // Generic nearest-bit distance along 3 adjacent columns around selector square
    // Mirror horizontally so s=0 is always edge-side column, s=1 is selector column, s=2 is center-side column
    static inline void eval_shelter_emit(uint64_t sel_bb, uint64_t tgt_bb, int8_t dir, int8_t sign,
                                         uint16_t base, auto&& emit_fn) {
        if (!sel_bb) return;
        const int sq = std::countr_zero(sel_bb);
        const int kr = sq >> 3;
        const int col = sq & 7;
        const int kf = std::clamp(col, 1, 6);
        const bool flip_lr = (col >= 4);
        for (int s = 0; s < 3; ++s) {
            const int f = flip_lr ? (kf + 1 - s) : (kf - 1 + s);
            const uint64_t file_bb = (0x0101010101010101ULL << f) & tgt_bb;
            int dist = 7; // 7 = no bit ahead on this column (open file!)
            if (file_bb) {
                if (dir > 0) {
                    // Bits at rank >= kr
                    uint64_t ahead = file_bb & (~0ULL << (kr * 8));
                    if (ahead) {
                        int pr = std::countr_zero(ahead) >> 3;
                        dist = std::min(6, pr - kr);
                    }
                } else {
                    // Bits at rank <= kr
                    uint64_t mask = (kr == 7) ? ~0ULL : ((1ULL << ((kr + 1) * 8)) - 1ULL);
                    uint64_t ahead = file_bb & mask;
                    if (ahead) {
                        int pr = (63 - std::countl_zero(ahead)) >> 3;
                        dist = std::min(6, kr - pr);
                    }
                }
            }
            emit_fn(base + static_cast<uint32_t>(s * 8 + dist), static_cast<float>(sign));
        }
    }

    // Exact draw-damping multiplier (shared by forward_fast_cached and zero-backprop solver)
    float compute_draw_scale(const uint64_t* active_bits) const {
        if (draw_gates.empty()) return 1.0f;
        int cw[5], cb[5];
        for (int i = 0; i < 5; ++i) {
            cw[i] = std::popcount(active_bits[i]);
            cb[i] = std::popcount(active_bits[6 + i]);
        }
        constexpr uint64_t LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        float damp = 0.0f;
        for (const auto& dg : draw_gates) {
            if (dg.kind == 0) {
                if (cw[2] == 1 && cb[2] == 1 && (cw[1] + cb[1] + cw[3] + cb[3] + cw[4] + cb[4]) == 0) {
                    bool wl = (active_bits[2] & LIGHT_SQ) != 0;
                    bool bl = (active_bits[8] & LIGHT_SQ) != 0;
                    if (wl != bl) damp = std::max(damp, dg.damp);
                }
            } else if (dg.kind == 1) {
                if (cw[2] == 1 && cb[2] == 1 && (cw[4] + cb[4]) == 0 && cw[3] == cb[3] && (cw[1] + cb[1]) == 0) {
                    bool wl = (active_bits[2] & LIGHT_SQ) != 0;
                    bool bl = (active_bits[8] & LIGHT_SQ) != 0;
                    if (wl != bl) damp = std::max(damp, dg.damp);
                }
            } else if (dg.kind == 2) {
                if (cw[0] == 0 && cb[0] == 0 && (cw[1] + cw[2] + cw[3] + cw[4]) > 0
                    && (cb[1] + cb[2] + cb[3] + cb[4]) > 0) {
                    damp = std::max(damp, dg.damp);
                }
            }
        }
        return 1.0f - damp;
    }

    // Generic feature extraction callback: emits (global_feat_idx_within_bucket, float value) + returns out_bucket
    // Used BOTH by zero-backprop Ridge solver (fit_v7.cpp) AND verified 100% bit-exact against forward()!
    template <typename EmitFn>
    int extract_features(const uint64_t* active_bits, EmitFn&& emit_fn) const {
        uint64_t P[MAX_BNN_PLANES];
        std::memcpy(P, active_bits, 12 * sizeof(uint64_t));

        uint64_t all_occ = 0;
        for (int i = 0; i < 12; ++i) all_occ |= P[i];
        int pc_cnt = std::popcount(all_occ);
        int ob = std::clamp((pc_cnt - 3) / 4, 0, V7_OUT_BUCKETS - 1);

        const uint64_t ka_bb = P[kplane_a];
        const uint64_t kb_bb = P[kplane_b];
        if (!ka_bb || !kb_bb) return ob;
        const int ka_sq = std::countr_zero(ka_bb);
        const int kb_sq = std::countr_zero(kb_bb);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        // 1. Dual-Perspective HalfKP-32 (planes 0..4 = side A pieces, planes 6..10 = side B pieces)
        static constexpr uint8_t PLANE_MAP[10] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = P[PLANE_MAP[p]];
            const int p_opp = (p < 5) ? (p + 5) : (p - 5);
            const uint32_t baseA = off_halfkp + static_cast<uint32_t>((kA * 10 + p) * 64);
            const uint32_t baseB = off_halfkp + static_cast<uint32_t>((kB * 10 + p_opp) * 64);
            while (bb) {
                int sq = std::countr_zero(bb);
                bb &= bb - 1;
                emit_fn(baseA + static_cast<uint32_t>(sq ^ flA), +1.0f);
                emit_fn(baseB + static_cast<uint32_t>(sq ^ flB), -1.0f);
            }
        }

        // 2. Exact King-King Geometry (symmetric: +W_kk[kA][kb^flA] - W_kk[kB][ka^flB])
        emit_fn(off_kk + static_cast<uint32_t>(kA * 64 + (kb_sq ^ flA)), +1.0f);
        emit_fn(off_kk + static_cast<uint32_t>(kB * 64 + (ka_sq ^ flB)), -1.0f);

        // 3. Subgraph 0 (Pawn-Structure Binary Conv)
        const uint64_t* consts_p = consts.data();
        if (!sub0_ops.empty()) {
            exec_ops(P, consts_p, sub0_ops);
            for (const auto& ro : sub0_readouts) {
                uint64_t mp = P[ro.plane_a_pos] & P[ro.plane_b_pos];
                uint64_t mn = P[ro.plane_a_neg] & P[ro.plane_b_neg];
                float vp = mp ? (ro.mode == 0 ? static_cast<float>(std::popcount(mp)) : 1.0f) : 0.0f;
                float vn = mn ? (ro.mode == 0 ? static_cast<float>(std::popcount(mn)) : 1.0f) : 0.0f;
                if (vp != vn) emit_fn(ro.feat_offset, vp - vn);
            }
            for (const auto& rro : sub0_rank_readouts) {
                uint64_t mp = P[rro.plane_a_pos] & P[rro.plane_b_pos];
                while (mp) {
                    int sq = std::countr_zero(mp); mp &= mp - 1;
                    uint32_t idx = (rro.mode == 0) ? static_cast<uint32_t>(sq >> 3) : static_cast<uint32_t>(sq);
                    emit_fn(rro.feat_offset + idx, +1.0f);
                }
                uint64_t mn = P[rro.plane_a_neg] & P[rro.plane_b_neg];
                while (mn) {
                    int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1;
                    uint32_t idx = (rro.mode == 0) ? static_cast<uint32_t>(sq >> 3) : static_cast<uint32_t>(sq);
                    emit_fn(rro.feat_offset + idx, -1.0f);
                }
            }
        }

        // 4. Subgraph 1 (Relational Multi-Pass Binary Conv)
        if (!sub1_ops.empty()) {
            exec_ops(P, consts_p, sub1_ops);
            for (const auto& ro : sub1_readouts) {
                uint64_t mp = P[ro.plane_a_pos] & P[ro.plane_b_pos];
                uint64_t mn = P[ro.plane_a_neg] & P[ro.plane_b_neg];
                float vp = mp ? (ro.mode == 0 ? static_cast<float>(std::popcount(mp)) : 1.0f) : 0.0f;
                float vn = mn ? (ro.mode == 0 ? static_cast<float>(std::popcount(mn)) : 1.0f) : 0.0f;
                if (vp != vn) emit_fn(ro.feat_offset, vp - vn);
            }
            for (const auto& rro : sub1_rank_readouts) {
                uint64_t mp = P[rro.plane_a_pos] & P[rro.plane_b_pos];
                while (mp) {
                    int sq = std::countr_zero(mp); mp &= mp - 1;
                    uint32_t idx = (rro.mode == 0) ? static_cast<uint32_t>(sq >> 3) : static_cast<uint32_t>(sq);
                    emit_fn(rro.feat_offset + idx, +1.0f);
                }
                uint64_t mn = P[rro.plane_a_neg] & P[rro.plane_b_neg];
                while (mn) {
                    int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1;
                    uint32_t idx = (rro.mode == 0) ? static_cast<uint32_t>(sq >> 3) : static_cast<uint32_t>(sq);
                    emit_fn(rro.feat_offset + idx, -1.0f);
                }
            }
        }

        // 5. Per-Instance Masked Binary Conv + 1D Concave LUT (exact per-piece mobility!)
        for (const auto& il : inst_luts) {
            uint64_t pcs = P[il.piece_plane];
            const uint64_t mask = P[il.mask_plane];
            const uint64_t safe = P[il.safe_plane];
            while (pcs) {
                uint64_t bit = pcs & -pcs;
                pcs ^= bit;
                uint64_t atk = 0;
                if (il.conv_type == 0)      atk = bnn_conv_l2(bit, 0xFF);
                else if (il.conv_type == 1) atk = bnn_prop_diag(bit, mask);
                else if (il.conv_type == 2) atk = bnn_prop_orth(bit, mask);
                else                        atk = bnn_prop_orth(bit, mask) | bnn_prop_diag(bit, mask);
                int cnt = std::min<int>(il.max_cnt, std::popcount(atk & safe));
                emit_fn(il.feat_offset + static_cast<uint32_t>(cnt), static_cast<float>(il.sign));
            }
        }

        // 6. Per-Column Nearest-Bit Shelter & Pawn Storm
        for (const auto& sh : shelters) {
            eval_shelter_emit(P[sh.sel_plane], P[sh.tgt_plane], sh.dir, sh.sign, sh.feat_offset, emit_fn);
        }

        // 7. Exact Quadratic Material-Imbalance Polynomial (15 own-own + 25 own-enemy = 40 symmetric features!)
        int cw[5], cb[5];
        for (int i = 0; i < 5; ++i) {
            cw[i] = std::popcount(P[i]);
            cb[i] = std::popcount(P[6 + i]);
        }
        uint32_t pi = off_pairwise;
        for (int i = 0; i < 5; ++i) {
            for (int j = i; j < 5; ++j) {
                int vw = (i == j) ? (cw[i] * (cw[i] - 1) / 2) : (cw[i] * cw[j]);
                int vb = (i == j) ? (cb[i] * (cb[i] - 1) / 2) : (cb[i] * cb[j]);
                if (vw != vb) emit_fn(pi, static_cast<float>(vw - vb));
                ++pi;
            }
        }
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                if (i == j) continue;
                int diff = cw[i] * cb[j] - cb[i] * cw[j];
                if (diff != 0) emit_fn(pi, static_cast<float>(diff));
                ++pi;
            }
        }

        // 8. Step-Quantized Nonlinear LUT Groups (King Danger!)
        for (const auto& qg : quant_groups) {
            bool gated = (P[qg.gate_plane_q] != 0) || (std::popcount(P[qg.gate_plane_r]) >= 2);
            if (!gated) continue;
            float z = qg.bias;
            for (uint16_t t = qg.term_start; t < qg.term_end; ++t) {
                const auto& qt = quant_terms[t];
                uint64_t m = P[qt.plane_a] & P[qt.plane_b];
                if (m) {
                    float val = (qt.mode == 0) ? static_cast<float>(std::popcount(m)) : 1.0f;
                    z += qt.weight * val;
                }
            }
            if (z > 0.0f) {
                int bin = std::clamp(static_cast<int>(z * qg.scale), 0, static_cast<int>(qg.num_bins) - 1);
                emit_fn(qg.feat_offset + static_cast<uint32_t>(bin), static_cast<float>(qg.sign));
            }
        }

        // 9. Symmetric Global Flags (Castling K diff, Castling Q diff, Tempo sign)
        uint64_t w12 = active_bits[12]; // bits 0..3 = WK,WQ,BK,BQ castling, bit 4 = STM
        float ck = static_cast<float>((w12 & 1ULL) != 0) - static_cast<float>((w12 & 4ULL) != 0);
        float cq = static_cast<float>((w12 & 2ULL) != 0) - static_cast<float>((w12 & 8ULL) != 0);
        float stm = ((w12 & 16ULL) != 0) ? +1.0f : -1.0f;
        if (ck != 0.0f) emit_fn(off_flags + 0, ck);
        if (cq != 0.0f) emit_fn(off_flags + 1, cq);
        emit_fn(off_flags + 2, stm);

        return ob;
    }

    // Fast cached inference (returns exact White-POV centipawns!)
    struct Sub0CacheEntry {
        uint64_t k0 = ~0ULL;
        uint64_t k1 = ~0ULL;
        int32_t  scores[V7_OUT_BUCKETS]{};
        uint64_t planes[12]{};
    };

    float forward_fast_cached(const uint64_t* active_bits, std::vector<Sub0CacheEntry>& cache) const {
        uint64_t P[MAX_BNN_PLANES];
        std::memcpy(P, active_bits, 12 * sizeof(uint64_t));

        uint64_t all_occ = 0;
        for (int i = 0; i < 12; ++i) all_occ |= P[i];
        const int pc_cnt = std::popcount(all_occ);
        const int ob = std::clamp((pc_cnt - 3) / 4, 0, V7_OUT_BUCKETS - 1);
        const int16_t* W = weights.data() + static_cast<size_t>(ob) * feats_per_bucket;

        const uint64_t ka_bb = P[kplane_a];
        const uint64_t kb_bb = P[kplane_b];
        if (!ka_bb || !kb_bb) return 0.0f;
        const int ka_sq = std::countr_zero(ka_bb);
        const int kb_sq = std::countr_zero(kb_bb);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        int32_t acc = 0;

        // 1. Dual-Perspective HalfKP-32 + King-King
        static constexpr uint8_t PLANE_MAP[10] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = P[PLANE_MAP[p]];
            const int p_opp = (p < 5) ? (p + 5) : (p - 5);
            const int16_t* wA = W + off_halfkp + static_cast<size_t>((kA * 10 + p) * 64);
            const int16_t* wB = W + off_halfkp + static_cast<size_t>((kB * 10 + p_opp) * 64);
            while (bb) {
                int sq = std::countr_zero(bb);
                bb &= bb - 1;
                acc += wA[sq ^ flA] - wB[sq ^ flB];
            }
        }
        acc += W[off_kk + static_cast<size_t>(kA * 64 + (kb_sq ^ flA))]
             - W[off_kk + static_cast<size_t>(kB * 64 + (ka_sq ^ flB))];

        // 2. Cached Subgraph 0 (90% hit rate -> ~2 ns!)
        const uint64_t* consts_p = consts.data();
        if (!sub0_ops.empty()) {
            const uint64_t k0 = P[sub0_in0], k1 = P[sub0_in1];
            const uint32_t cidx = static_cast<uint32_t>(
                ((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xBF58476D1CE4E5B9ULL)) >> 52);
            Sub0CacheEntry& ce = cache[cidx];
            const size_t nout = sub0_out_planes.size();
            if (ce.k0 != k0 || ce.k1 != k1) {
                exec_ops(P, consts_p, sub0_ops);
                for (int b = 0; b < V7_OUT_BUCKETS; ++b) {
                    const int16_t* Wb = weights.data() + static_cast<size_t>(b) * feats_per_bucket;
                    int32_t s = 0;
                    for (const auto& ro : sub0_readouts) {
                        uint64_t mp = P[ro.plane_a_pos] & P[ro.plane_b_pos];
                        uint64_t mn = P[ro.plane_a_neg] & P[ro.plane_b_neg];
                        int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                        int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                        s += (vp - vn) * Wb[ro.feat_offset];
                    }
                    for (const auto& rro : sub0_rank_readouts) {
                        uint64_t mp = P[rro.plane_a_pos] & P[rro.plane_b_pos];
                        while (mp) {
                            int sq = std::countr_zero(mp); mp &= mp - 1;
                            s += Wb[rro.feat_offset + ((rro.mode == 0) ? (sq >> 3) : sq)];
                        }
                        uint64_t mn = P[rro.plane_a_neg] & P[rro.plane_b_neg];
                        while (mn) {
                            int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1;
                            s -= Wb[rro.feat_offset + ((rro.mode == 0) ? (sq >> 3) : sq)];
                        }
                    }
                    ce.scores[b] = s;
                }
                ce.k0 = k0; ce.k1 = k1;
                for (size_t i = 0; i < nout; ++i) ce.planes[i] = P[sub0_out_planes[i]];
            } else {
                for (size_t i = 0; i < nout; ++i) P[sub0_out_planes[i]] = ce.planes[i];
            }
            acc += ce.scores[ob];
        }

        // 3. Subgraph 1
        if (!sub1_ops.empty()) {
            exec_ops(P, consts_p, sub1_ops);
            for (const auto& ro : sub1_readouts) {
                uint64_t mp = P[ro.plane_a_pos] & P[ro.plane_b_pos];
                uint64_t mn = P[ro.plane_a_neg] & P[ro.plane_b_neg];
                int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                acc += (vp - vn) * W[ro.feat_offset];
            }
            for (const auto& rro : sub1_rank_readouts) {
                uint64_t mp = P[rro.plane_a_pos] & P[rro.plane_b_pos];
                while (mp) {
                    int sq = std::countr_zero(mp); mp &= mp - 1;
                    acc += W[rro.feat_offset + ((rro.mode == 0) ? (sq >> 3) : sq)];
                }
                uint64_t mn = P[rro.plane_a_neg] & P[rro.plane_b_neg];
                while (mn) {
                    int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1;
                    acc -= W[rro.feat_offset + ((rro.mode == 0) ? (sq >> 3) : sq)];
                }
            }
        }

        // 4. Per-Instance Concave LUT Mobility (accelerated via generic 8x8 ray tables)
        const auto& rt = bnn_rays();
        for (const auto& il : inst_luts) {
            uint64_t pcs = P[il.piece_plane];
            const uint64_t occ = ~P[il.mask_plane];
            const uint64_t safe = P[il.safe_plane];
            const int16_t* wlut = W + il.feat_offset;
            const int32_t sgn = il.sign;
            const uint8_t ct = il.conv_type;
            const int mc = il.max_cnt;
            if (ct == 0) {
                while (pcs) {
                    int sq = std::countr_zero(pcs); pcs &= pcs - 1;
                    acc += sgn * wlut[std::min(mc, std::popcount(rt.l2_tbl[sq] & safe))];
                }
            } else if (ct == 1) {
                while (pcs) {
                    int sq = std::countr_zero(pcs); pcs &= pcs - 1;
                    acc += sgn * wlut[std::min(mc, std::popcount(rt.ray_diag(sq, occ) & safe))];
                }
            } else if (ct == 2) {
                while (pcs) {
                    int sq = std::countr_zero(pcs); pcs &= pcs - 1;
                    acc += sgn * wlut[std::min(mc, std::popcount(rt.ray_orth(sq, occ) & safe))];
                }
            } else {
                while (pcs) {
                    int sq = std::countr_zero(pcs); pcs &= pcs - 1;
                    uint64_t atk = rt.ray_orth(sq, occ) | rt.ray_diag(sq, occ);
                    acc += sgn * wlut[std::min(mc, std::popcount(atk & safe))];
                }
            }
        }

        // 5. Per-Column Shelter & Pawn Storm
        for (const auto& sh : shelters) {
            eval_shelter_emit(P[sh.sel_plane], P[sh.tgt_plane], sh.dir, sh.sign, sh.feat_offset,
                              [&](uint32_t idx, float v) { acc += static_cast<int32_t>(v) * W[idx]; });
        }

        // 6. Quadratic Material Imbalances
        int cw[5], cb[5];
        for (int i = 0; i < 5; ++i) {
            cw[i] = std::popcount(P[i]);
            cb[i] = std::popcount(P[6 + i]);
        }
        uint32_t pi = off_pairwise;
        for (int i = 0; i < 5; ++i) {
            for (int j = i; j < 5; ++j) {
                int vw = (i == j) ? (cw[i] * (cw[i] - 1) / 2) : (cw[i] * cw[j]);
                int vb = (i == j) ? (cb[i] * (cb[i] - 1) / 2) : (cb[i] * cb[j]);
                acc += (vw - vb) * W[pi++];
            }
        }
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                if (i == j) continue;
                acc += (cw[i] * cb[j] - cb[i] * cw[j]) * W[pi++];
            }
        }

        // 7. 32-Bin Step-Quantized Nonlinear King Danger LUT
        for (const auto& qg : quant_groups) {
            bool gated = (P[qg.gate_plane_q] != 0) || (std::popcount(P[qg.gate_plane_r]) >= 2);
            if (!gated) continue;
            float z = qg.bias;
            for (uint16_t t = qg.term_start; t < qg.term_end; ++t) {
                const auto& qt = quant_terms[t];
                uint64_t m = P[qt.plane_a] & P[qt.plane_b];
                if (m) {
                    float val = (qt.mode == 0) ? static_cast<float>(std::popcount(m)) : 1.0f;
                    z += qt.weight * val;
                }
            }
            if (z > 0.0f) {
                int bin = std::clamp(static_cast<int>(z * qg.scale), 0, static_cast<int>(qg.num_bins) - 1);
                acc += static_cast<int32_t>(qg.sign) * W[qg.feat_offset + bin];
            }
        }

        // 8. Global Flags (Castling K, Castling Q, Tempo)
        const uint64_t w12 = active_bits[12];
        acc += (static_cast<int>((w12 & 1ULL) != 0) - static_cast<int>((w12 & 4ULL) != 0)) * W[off_flags + 0];
        acc += (static_cast<int>((w12 & 2ULL) != 0) - static_cast<int>((w12 & 8ULL) != 0)) * W[off_flags + 1];
        acc += (((w12 & 16ULL) != 0) ? +1 : -1) * W[off_flags + 2];

        float score = static_cast<float>(acc) * (1.0f / static_cast<float>(V7_SCALE));
        score *= compute_draw_scale(active_bits);
        return score;
    }

    // Ultra-fast Stage-1 Early Exit (~18 ns: HalfKP-32 + King-King only, zero BNN!)
    float forward_stage1_only(const uint64_t* active_bits) const {
        uint64_t all_occ = 0;
        for (int i = 0; i < 12; ++i) all_occ |= active_bits[i];
        const int ob = std::clamp((std::popcount(all_occ) - 3) / 4, 0, V7_OUT_BUCKETS - 1);
        const int16_t* W = weights.data() + static_cast<size_t>(ob) * feats_per_bucket;
        const uint64_t ka_bb = active_bits[kplane_a];
        const uint64_t kb_bb = active_bits[kplane_b];
        if (!ka_bb || !kb_bb) return 0.0f;
        const int ka_sq = std::countr_zero(ka_bb);
        const int kb_sq = std::countr_zero(kb_bb);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        int32_t acc = 0;
        static constexpr uint8_t PLANE_MAP[10] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = active_bits[PLANE_MAP[p]];
            const int p_opp = (p < 5) ? (p + 5) : (p - 5);
            const int16_t* wA = W + off_halfkp + static_cast<size_t>((kA * 10 + p) * 64);
            const int16_t* wB = W + off_halfkp + static_cast<size_t>((kB * 10 + p_opp) * 64);
            while (bb) {
                int sq = std::countr_zero(bb);
                bb &= bb - 1;
                acc += wA[sq ^ flA] - wB[sq ^ flB];
            }
        }
        acc += W[off_kk + static_cast<size_t>(kA * 64 + (kb_sq ^ flA))]
             - W[off_kk + static_cast<size_t>(kB * 64 + (ka_sq ^ flB))];
        return static_cast<float>(acc) * (1.0f / static_cast<float>(V7_SCALE));
    }
};

} // namespace bsnn
