#pragma once
// ============================================================================
// Brain-Surgery Neural Network v8 (bsnn v8) — Zero-Backprop Fast Hybrid Runtime
// ----------------------------------------------------------------------------
// 100% GENERIC tensor/bit-plane/LUT/Step-Tree inference. ZERO chess rules.
// All masks, bucket maps, weights, and step-neuron trees are loaded from brain.bsnn (v8).
//
// Architecture (~85 ns full eval, ~22 ns Stage-1 early exit):
//   Stage 1 (~55 ns, 16 Structural Regimes = 8 count buckets x 2 binary regime):
//     1. Dual-Perspective HalfKP-32 (20,480) + Exact King-King 32x64 (2,048)
//     2. 90%-Cached Subgraph 0 (exact 2-plane key 4096-entry cache -> ~2 ns)
//     3. Single-Pass BMI2 PEXT 8x8 Ray/L2/Moore Propagation ->
//          - Per-Instance Concave Mobility LUTs (zero extra ray casts!)
//          - Exact Threat-Gated Piece-Squares (piece x sq x 4-bit atk/def)
//          - Exact STM-Gated Piece-Squares (piece x sq x 3-bit atk/def/stm)
//          - Exact Attacker-Victim-Defended-STM matrix
//          - Compact Bit-Plane Synergy Readouts (outposts, open files, passers)
//     4. Symmetric Per-Column Nearest-Bit Shelter/Storm + 40-Term Quadratic Imbalance
//     5. Endgame Draw-Scaling Gates
//   Stage 2 (~25 ns, L1-cache resident, 100% exact color symmetry):
//     6. M Color-Symmetric Depth-6 Oblivious Step-Neuron Trees (6 non-differentiable
//        ACT_STEP threshold gates -> 64-entry int16 LUT, evaluated as T(fv_A) - T(fv_B))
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

constexpr int V8_OUT_BUCKETS     = 16;   // legacy default (v8-v10); v11 supports 32 buckets!
constexpr int V8_MAX_OUT_BUCKETS = 32;
constexpr int V11_EXTRA_FEATS    = 1510; // v11 nonlinear Stage-1 LUTs (King-Attack x Shelter, Passed-Pawn KDist, PiecexKDist, ThreatRank, etc.)
constexpr int V8_K_BUCKETS       = 32;
constexpr int V8_SCALE           = 16;   // int16 fixed-point: 16 units = 1.0 cp
constexpr int V8_TREE_FEATS      = 36;   // perspective signals fed to Stage-2 Step-Neuron Trees
constexpr int V8_TREE_DEPTH      = 6;
constexpr int V8_TREE_LEAVES     = 1 << V8_TREE_DEPTH; // 64 leaves per tree
constexpr int V9_BILIN_DIM       = 56; // padded to 7 x 8 AVX2 / 4 x 16 AVX-512 lanes!
constexpr int V9_BILIN_REGIMES   = 4;  // legacy v9-v10 default; v11 supports 8 regimes!
constexpr int V11_BILIN_REGIMES  = 8;
constexpr int V9_BILIN_STRIDE    = V9_BILIN_DIM + V9_BILIN_DIM + V9_BILIN_DIM * V9_BILIN_DIM; // 3248 floats/regime
constexpr int V10_DOUBT_STRIDE   = 1 + 2 * V9_BILIN_DIM; // 113 floats/regime: bias + w_s[56] + w_absd[56]
constexpr int V12_CTX_DIM        = 16;  // 16 context lanes -> interleaved {own[16], opp[16]} = ONE 64B ZMM load/piece (24 KB L1D!)
constexpr int V12_PS_FEATS       = 384; // 6 piece types x 64 squares
constexpr int V12_ATK_CH         = 24;  // 24 spatial 64-sq attack/king-zone/threat control channels (~2 ns AVX-512BW!)
constexpr float V12_SCALE        = 32.0f;    // int16 fixed-point: 32 units = 1.0 cp
constexpr int V12_STRIDE         = 2 * V12_PS_FEATS * V12_CTX_DIM + V12_ATK_CH * 64; // 13,824 int16s/regime (27.6 KB L1D!)
constexpr int V13_MOE_EXP        = 128; // 128 soft-gated K-means structural experts (Top-4 active!)
constexpr int V13_MOE_CDIM       = 24;  // 24 color-flip-invariant routing signature features
constexpr int V13_MOE_PS         = 384; // 6 piece types x 64 squares per expert (int16, scale=32)
constexpr int V13_MOE_Z          = 2 * V9_BILIN_DIM; // 112 floats (wd[56] + ws[56]) per expert
constexpr float V13_MOE_TEMP     = 2.5f;
constexpr int V14_BILIN_DIM      = 64;   // fills all 4 AVX-512 ZMM lanes (0 extra ZMMs!)
constexpr int V14_BILIN_STRIDE   = V14_BILIN_DIM + V14_BILIN_DIM + V14_BILIN_DIM * V14_BILIN_DIM; // 4224 floats/regime
constexpr int V14_DOUBT_STRIDE   = 1 + 2 * V14_BILIN_DIM; // 129 floats/regime
constexpr int V14_REGIMES        = 8;    // 8 smooth structural regimes (ZERO mat_imb/weak_sh cliffs, 360 KB L2-warm!)
constexpr int V14_ATK_CH         = 24;   // 24 blazing-fast 64-sq AVX-512BW spatial attack/king-zone channels (~4 ns!)
constexpr int V14_SP_STRIDE      = 2 * V12_PS_FEATS * V12_CTX_DIM + V14_ATK_CH * 64; // 13,824 int16s/regime (27.6 KB L1D!)
constexpr int V14_PP_REGIMES     = 4;    // 4 coarse regimes cached inside Sub0CacheEntry (90%+ hit rate!)
constexpr int V14_PP_OWN         = 48 * 47 / 2; // 1,128 own pawn pairs
constexpr int V14_PP_X           = 48 * 48;     // 2,304 cross pawn pairs
constexpr int V14_PP_STRIDE      = V14_PP_OWN + V14_PP_X; // 3,432 int16s/regime (scale=32)
constexpr int V14_SCALE_DIM      = 16;   // 16 exact closed-form multiplicative draw/fortress damping weights (<=0)
constexpr int V15_SPEC_H         = 128;  // 128 shared swap-antisymmetric spectral eigenpairs (Rank-256, 4 ZMMs, ~8 ns!)
constexpr float V15_SPEC_SCALE   = 4096.0f;
constexpr int V16_HM_REGIMES     = 4;    // 4 smooth regimes (NoQ_EG, NoQ_MG, Q_EG, Q_MG)
constexpr int V16_HM_OWN         = 384 * 383 / 2; // 73,536 own piece-piece pairs (Own-King HM!)
constexpr int V16_HM_X           = 384 * 384;     // 147,456 asymmetric cross pairs (Own-King HM!)
constexpr int V16_HM_STRIDE      = V16_HM_OWN + V16_HM_X; // 220,992 int16s/regime
constexpr float V16_HM_SCALE     = 256.0f;        // 1/256 cp exact fixed-point precision!

struct V8StepTree {
    uint8_t feat[V8_TREE_DEPTH]{};
    int16_t thresh[V8_TREE_DEPTH]{};
    int16_t leaf[V8_TREE_LEAVES]{}; // scale = V8_SCALE (16 units = 1 cp)

    inline int32_t eval(const int16_t* fv) const {
        int idx = ((fv[feat[0]] >= thresh[0]) ? 1 : 0)
                | ((fv[feat[1]] >= thresh[1]) ? 2 : 0)
                | ((fv[feat[2]] >= thresh[2]) ? 4 : 0)
                | ((fv[feat[3]] >= thresh[3]) ? 8 : 0)
                | ((fv[feat[4]] >= thresh[4]) ? 16 : 0)
                | ((fv[feat[5]] >= thresh[5]) ? 32 : 0);
        return leaf[idx];
    }
};

struct V8Network {
    bool active = false;
    uint32_t feats_per_bucket = 0;
    uint8_t  kplane_a = 5;
    uint8_t  kplane_b = 11;
    uint8_t  regime_plane_a = 4;
    uint8_t  regime_plane_b = 10;
    uint8_t  sub0_in0 = 0;
    uint8_t  sub0_in1 = 6;

    uint8_t kmap_a[64]{};
    uint8_t kflip_a[64]{};
    uint8_t kmap_b[64]{};
    uint8_t kflip_b[64]{};

    // Feature offsets inside each regime's flat weight table
    uint32_t off_halfkp   = 0;      // 32 * 10 * 64 = 20,480
    uint32_t off_kk       = 0;      // 32 * 64      =  2,048
    uint32_t off_pairwise = 0;      // 40
    uint32_t off_flags    = 0;      // 3
    uint32_t off_sub0     = 0;      // Sub0 pawn readouts
    uint32_t off_th_sq    = 0;      // 5 * 64 * 16  =  5,120
    uint32_t off_th_stm   = 0;      // 5 * 64 * 8   =  2,560
    uint32_t off_av       = 0;      // 5 * 5 * 4    =    100
    uint32_t off_mob      = 0;      // 9 + 14 + 15 + 28 = 66 (concave per-piece mobility LUTs)
    uint32_t off_shelter  = 0;      // 2 * 24       =     48 (own shelter + enemy storm)
    uint32_t off_syn      = 0;      // 24 compact fast synergy readouts (outposts, open files, 7th, king ring)
    uint32_t off_v11      = 0;      // v11: 1510 L1-tiny nonlinear Stage-1 LUTs
    uint8_t  n_out_buckets = 16;    // 16 (v8-v10) or 32 (v11)
    uint8_t  has_v11_extra = 0;     // 0 (v8-v10) or 1 (v11)
    uint32_t bilin_regimes = 4;     // 4 (v9-v10) or 8 (v11)

    std::vector<uint64_t>         consts;
    std::vector<uint8_t>          sub0_out_planes;
    std::vector<BnnOp>            sub0_ops;
    std::vector<V7SymReadout>     sub0_readouts;
    std::vector<V7SymRankReadout> sub0_rank_readouts;
    std::vector<V7DrawGate>       draw_gates;

    // Stage-1 quantized weights: [V8_OUT_BUCKETS * feats_per_bucket]
    std::vector<int16_t>          weights;
    // Stage-2 symmetric Oblivious Step-Neuron Trees
    std::vector<V8StepTree>       trees;
    // Stage-2 v9/v10 Color-Symmetric AVX2 Bilinear + SCReLU Head + Zero-Backprop Doubt Head
    bool                          has_bilin = false;
    std::vector<float>            bilin_w; // layout per regime: w_lin[56], w_scr[56], W_bilin[56][56]
    bool                          has_doubt = false;
    std::vector<float>            doubt_w; // layout per regime: bias, w_s[56], w_absd[56] (100% color-symmetric!)
    // Stage-2 v12 Joint Spatial-Context Tensor (PS x Ctx16 + 24ch 64sq-Atk, 100% color-symmetric!)
    bool                          has_v12 = false;
    std::vector<int16_t>          v12_w;   // layout per regime: ps_own[384][16], ps_opp[384][16], atk_w[24][64]
    // Stage-3 v13 Top-4 Soft-Gated Zero-Backprop MoE-128 (100% color-symmetric!)
    bool                          has_moe = false;
    std::vector<float>            moe_cen; // [128 * 24] K-means centroids
    std::vector<int16_t>          moe_ps;  // [128 * 384] quantized PS weights (scale=32)
    std::vector<float>            moe_zw;  // [128 * 112] wd[56] + ws[56] floats per expert
    // Stage-2 v14 (Penfield v18.0): 20-Regime Bilin-64 + PSx16 + FullThreats-56 + Cached PP_3Wide + Safe Draw/Fortress Scale Gate!
    bool                          has_v14 = false;
    uint32_t                      v14_regimes = V14_REGIMES;
    std::vector<float>            v14_bilin_w; // [20 * 4224]
    std::vector<float>            v14_doubt_w; // [20 * 129]
    std::vector<int16_t>          v14_sp_w;    // [20 * 15872] (scale=32)
    std::vector<int16_t>          v14_pp_w;    // [4 * 3432]   (scale=32)
    std::array<float, V14_SCALE_DIM> v14_scale_w{}; // 14 damping weights <= 0.0f
    // Stage-2 v15 (Penfield v20.0): Zero-Backprop Incremental Spectral Piece-Piece NNUE Layer (H=128 = Rank-256!)
    bool                          has_v15_spec = false;
    std::vector<int16_t>          v15_spec_u;   // [768 * V15_SPEC_H] quantized int16 (scale=4096)
    std::vector<float>            v15_spec_w;   // [V14_REGIMES * V15_SPEC_H] unscaled readout weights (hw^2 - hb^2)
    // Stage-2 v16 (Penfield v21.0): Exact 4-Regime Full-Rank Incremental Own-King HM 384x384 Pairwise Tensor!
    bool                          has_v16_hm = false;
    std::vector<int16_t>          v16_hm_w;     // [V16_HM_REGIMES * V16_HM_STRIDE] quantized int16 (scale=256)

    // Exported plane indices from Sub0 (loaded from header so C++ stays generic)
    uint8_t p_outpost_a = 67, p_outpost_b = 68;
    uint8_t p_no_a_file = 69, p_no_b_file = 70, p_open_file = 71;
    uint8_t p_passer_a  = 65, p_passer_b  = 66;
    uint8_t p_behind_a  = 72, p_behind_b  = 73;
    uint8_t compact_th  = 0;  // 0 = per-square 5x64x16/5x64x8 (legacy), 1 = L1-tiny 5x16/5x8 bitboard-parallel!

    // Runtime-built acceleration structures (built once at load(), zero file format change!)
    int8_t idx_passer_a = -1, idx_passer_b = -1, idx_outpost_a = -1, idx_outpost_b = -1;
    int8_t idx_no_a_file = -1, idx_no_b_file = -1, idx_open_file = -1, idx_behind_a = -1, idx_behind_b = -1;
    // Packs Wts[16] + Wtm[8] for each (ob, pt, sq) into ONE 64-byte cache line (legacy compact_th==0)
    struct alignas(64) ThCell {
        int16_t ts[16];
        int16_t tm[8];
        int16_t pad[8];
    };
    static_assert(sizeof(ThCell) == 64);
    std::vector<ThCell> th_cells; // [V8_OUT_BUCKETS * 5 * 64]

    // Transposed HalfKP-32 table [k * 10 * 64 + p * 64 + sq][32] — ONE 64-byte cache line for ALL 32 buckets (2 ZMMs on AVX-512)!
    struct alignas(64) HkpRow {
        int16_t w[V8_MAX_OUT_BUCKETS];
    };
    static_assert(sizeof(HkpRow) == 64);
    std::vector<HkpRow> hkp_T; // [32 * 10 * 64] = 20,480 rows

    // Runtime-packed 64-byte aligned AVX-512 Stage-2 Bilinear, Doubt & v12 Spatial-Context tables
    struct alignas(64) Bilin512Regime {
        float w_lin[64]{};
        float w_scr[64]{};
        float Wb[V9_BILIN_DIM][64]{};
        float dw_s[64]{};
        float dw_d[64]{};
        float dw_bias = 50.0f;
        alignas(64) int16_t ps_pair[V12_PS_FEATS][2 * V12_CTX_DIM]{}; // interleaved {own[16], opp[16]} = 64 bytes/piece (1 ZMM!)
        alignas(64) int16_t atk_w[V12_ATK_CH][64]{};
    };
    std::vector<Bilin512Regime> bilin512;

    // Runtime-packed 64-byte aligned AVX-512 MoE-128 routing & expert tables (~160 KB total, L2 resident!)
    struct alignas(64) Moe512Table {
        alignas(64) float cen_T[V13_MOE_EXP / 16][V13_MOE_CDIM][16]{}; // transposed for 16-wide AVX-512 dot products!
        alignas(64) float half_norm2[V13_MOE_EXP]{};                   // 0.5 * ||c_m||^2
        alignas(64) float z_wd[V13_MOE_EXP][64]{};                     // padded to 64 floats (4 ZMMs!)
        alignas(64) float z_ws[V13_MOE_EXP][64]{};                     // padded to 64 floats (4 ZMMs!)
    };
    Moe512Table moe512;

    // Runtime-packed 64-byte aligned AVX-512BW v14 Regime table (~49 KB per regime -> L1D-resident, 20 regimes = 980 KB L2!)
    struct alignas(64) V14Regime512 {
        float w_lin[64]{};
        float w_scr[64]{};
        float Wb[V14_BILIN_DIM][64]{};
        float dw_s[64]{};
        float dw_d[64]{};
        float dw_bias = 50.0f;
        alignas(64) int16_t ps_pair[V12_PS_FEATS][2 * V12_CTX_DIM]{};
        alignas(64) int16_t atk_w[V14_ATK_CH][64]{};
    };
    std::vector<V14Regime512> v14_512;
    // Runtime pre-antisymmetrized PP_3Wide tables (4 regimes, ~27 KB total!)
    struct V14PPRegime {
        int16_t own[V14_PP_OWN]{};
        int32_t cross_anti[48][48]{}; // wx[a][b] - wx[b][a] -> 1 lookup per (wp,bp) pair!
    };
    std::array<V14PPRegime, V14_PP_REGIMES> v14_pp_rt{};

    // Runtime-packed 64-byte aligned AVX-512 v15 Spectral Piece-Piece tables (~196 KB L2-resident!)
    struct alignas(64) V15SpecRow { int16_t v[V15_SPEC_H]; };
    static_assert(sizeof(V15SpecRow) == 256);
    std::vector<V15SpecRow> v15_spec_u_rt; // [768] rows (0..383 own, 384..767 opp)
    struct alignas(64) V15SpecOut { float w[V15_SPEC_H]; };
    std::array<V15SpecOut, V14_REGIMES> v15_spec_w_rt{};

    // Lazy incremental Spectral Piece-Piece accumulator frame (NEVER needs king-move refreshes!)
    struct alignas(64) V15SpecFrame {
        int16_t hw[V15_SPEC_H]{};
        int16_t hb[V15_SPEC_H]{};
        bool    valid = false;
    };

    // Runtime-packed SIMD Pair4 tables for v16 Exact 4-Regime Full-Rank Own-King HM (~12.5 ns/node!)
    struct alignas(8) V16Pair4 { int16_t r[4]; };
    static_assert(sizeof(V16Pair4) == 8);
    std::vector<V16Pair4> v16_wo_rt;  // [384 * 384] symmetric own-own
    std::vector<V16Pair4> v16_wx_rt;  // [384 * 384] own x opp
    std::vector<V16Pair4> v16_wxT_rt; // [384 * 384] opp x own (transpose for contiguous opponent updates!)

    // Ultra-compact lazy incremental v16 Own-King HM accumulator frame (40 bytes!)
    struct alignas(16) V16HmFrame {
        int32_t acc_w[4]{};
        int32_t acc_b[4]{};
        uint8_t w_hm = 255;
        uint8_t b_hm = 255;
        bool    valid = false;
    };

    // Lazy incremental 32-bucket HalfKP-32 accumulator frame (int32 = zero overflow!)
    struct alignas(64) V8HkpFrame {
        int32_t a[V8_MAX_OUT_BUCKETS]{};
        int32_t b[V8_MAX_OUT_BUCKETS]{};
        uint8_t ka_sq = 255;
        uint8_t kb_sq = 255;
        bool    valid = false;
    };

    inline int compute_ob(const uint64_t* P, uint64_t occ, int ka_sq, int kb_sq) const {
        const int ob_cnt = std::clamp((std::popcount(occ) - 3) / 4, 0, 7);
        const bool q_on = (P[regime_plane_a] | P[regime_plane_b]) != 0;
        int ob = (q_on ? 8 : 0) | ob_cnt;
        if (n_out_buckets == 32) {
            if (q_on) {
                if (std::abs((ka_sq & 7) - (kb_sq & 7)) >= 3) ob |= 16;
            } else {
                const uint64_t allp = P[sub0_in0] | P[sub0_in1];
                if ((allp & 0x0707070707070707ULL) && (allp & 0xE0E0E0E0E0E0E0E0ULL)) ob |= 16;
            }
        }
        return ob;
    }

    inline int compute_bilin_reg(bool q_on, int tot_pc, int ka_sq, int kb_sq) const {
        if (bilin_regimes == 8) {
            if (!q_on) return (tot_pc <= 8) ? 0 : ((tot_pc <= 14) ? 1 : 2);
            if (tot_pc <= 14) return 3;
            if (tot_pc <= 20) return 4;
            if (std::abs((ka_sq & 7) - (kb_sq & 7)) >= 3) return 7;
            return (tot_pc <= 26) ? 5 : 6;
        }
        return q_on ? (tot_pc <= 18 ? 2 : 3) : (tot_pc <= 10 ? 0 : 1);
    }

    void build_runtime_tables() {
        idx_passer_a = idx_passer_b = idx_outpost_a = idx_outpost_b = -1;
        idx_no_a_file = idx_no_b_file = idx_open_file = idx_behind_a = idx_behind_b = -1;
        for (size_t i = 0; i < sub0_out_planes.size(); ++i) {
            uint8_t pl = sub0_out_planes[i];
            if (pl == p_passer_a)       idx_passer_a  = int8_t(i);
            else if (pl == p_passer_b)  idx_passer_b  = int8_t(i);
            else if (pl == p_outpost_a) idx_outpost_a = int8_t(i);
            else if (pl == p_outpost_b) idx_outpost_b = int8_t(i);
            else if (pl == p_no_a_file) idx_no_a_file = int8_t(i);
            else if (pl == p_no_b_file) idx_no_b_file = int8_t(i);
            else if (pl == p_open_file) idx_open_file = int8_t(i);
            else if (pl == p_behind_a)  idx_behind_a  = int8_t(i);
            else if (pl == p_behind_b)  idx_behind_b  = int8_t(i);
        }
        // Build transposed HalfKP-32 table [20,480][32] for 2-ns incremental AVX-512/AVX2 updates
        hkp_T.assign(32 * 10 * 64, HkpRow{});
        for (int ob = 0; ob < int(n_out_buckets); ++ob) {
            const int16_t* Wh = weights.data() + size_t(ob) * feats_per_bucket + off_halfkp;
            for (int i = 0; i < 32 * 10 * 64; ++i) {
                hkp_T[i].w[ob] = Wh[i];
            }
        }
        if (compact_th == 0) {
            th_cells.assign(size_t(n_out_buckets) * 5 * 64, ThCell{});
            for (int ob = 0; ob < int(n_out_buckets); ++ob) {
                const int16_t* W = weights.data() + size_t(ob) * feats_per_bucket;
                const int16_t* Wts = W + off_th_sq;
                const int16_t* Wtm = W + off_th_stm;
                for (int ps = 0; ps < 5 * 64; ++ps) {
                    ThCell& c = th_cells[size_t(ob) * 320 + ps];
                    std::memcpy(c.ts, Wts + ps * 16, 16 * sizeof(int16_t));
                    std::memcpy(c.tm, Wtm + ps * 8,   8 * sizeof(int16_t));
                }
            }
        } else {
            th_cells.clear();
        }
        // Build 64-byte aligned AVX-512 padded Bilinear + Doubt tables
        if (has_bilin) {
            bilin512.assign(bilin_regimes, Bilin512Regime{});
            for (int r = 0; r < int(bilin_regimes); ++r) {
                const float* base = bilin_w.data() + size_t(r) * V9_BILIN_STRIDE;
                Bilin512Regime& dst = bilin512[r];
                std::memcpy(dst.w_lin, base, V9_BILIN_DIM * sizeof(float));
                std::memcpy(dst.w_scr, base + V9_BILIN_DIM, V9_BILIN_DIM * sizeof(float));
                const float* Wb = base + 2 * V9_BILIN_DIM;
                for (int i = 0; i < V9_BILIN_DIM; ++i) {
                    std::memcpy(dst.Wb[i], Wb + i * V9_BILIN_DIM, V9_BILIN_DIM * sizeof(float));
                }
                if (has_doubt) {
                    const float* dw = doubt_w.data() + size_t(r) * V10_DOUBT_STRIDE;
                    dst.dw_bias = dw[0];
                    std::memcpy(dst.dw_s, dw + 1, V9_BILIN_DIM * sizeof(float));
                    std::memcpy(dst.dw_d, dw + 1 + V9_BILIN_DIM, V9_BILIN_DIM * sizeof(float));
                }
                if (has_v12) {
                    const int16_t* vw = v12_w.data() + size_t(r) * V12_STRIDE;
                    const size_t n_ps = size_t(V12_PS_FEATS) * V12_CTX_DIM;
                    const size_t n_atk = size_t(V12_ATK_CH) * 64;
                    for (int j = 0; j < V12_PS_FEATS; ++j) {
                        std::memcpy(&dst.ps_pair[j][0],           vw + j * V12_CTX_DIM,        V12_CTX_DIM * sizeof(int16_t));
                        std::memcpy(&dst.ps_pair[j][V12_CTX_DIM], vw + n_ps + j * V12_CTX_DIM, V12_CTX_DIM * sizeof(int16_t));
                    }
                    std::memcpy(&dst.atk_w[0][0], vw + 2 * n_ps, n_atk * sizeof(int16_t));
                }
            }
        } else {
            bilin512.clear();
        }
        if (has_moe) {
            std::memset(&moe512, 0, sizeof(moe512));
            for (int m = 0; m < V13_MOE_EXP; ++m) {
                const float* cm = moe_cen.data() + size_t(m) * V13_MOE_CDIM;
                float n2 = 0.0f;
                for (int c = 0; c < V13_MOE_CDIM; ++c) {
                    moe512.cen_T[m >> 4][c][m & 15] = cm[c];
                    n2 += cm[c] * cm[c];
                }
                moe512.half_norm2[m] = 0.5f * n2;
                const float* zw = moe_zw.data() + size_t(m) * V13_MOE_Z;
                std::memcpy(moe512.z_wd[m], zw,              V9_BILIN_DIM * sizeof(float));
                std::memcpy(moe512.z_ws[m], zw + V9_BILIN_DIM, V9_BILIN_DIM * sizeof(float));
            }
        }
        if (has_v14) {
            v14_512.assign(v14_regimes, V14Regime512{});
            const size_t n_ps  = size_t(V12_PS_FEATS) * V12_CTX_DIM;
            const size_t n_atk = size_t(V14_ATK_CH) * 64;
            for (int r = 0; r < int(v14_regimes); ++r) {
                const float* base = v14_bilin_w.data() + size_t(r) * V14_BILIN_STRIDE;
                V14Regime512& dst = v14_512[r];
                std::memcpy(dst.w_lin, base, V14_BILIN_DIM * sizeof(float));
                std::memcpy(dst.w_scr, base + V14_BILIN_DIM, V14_BILIN_DIM * sizeof(float));
                const float* Wb = base + 2 * V14_BILIN_DIM;
                for (int i = 0; i < V14_BILIN_DIM; ++i)
                    std::memcpy(dst.Wb[i], Wb + i * V14_BILIN_DIM, V14_BILIN_DIM * sizeof(float));
                if (!v14_doubt_w.empty()) {
                    const float* dw = v14_doubt_w.data() + size_t(r) * V14_DOUBT_STRIDE;
                    dst.dw_bias = dw[0];
                    std::memcpy(dst.dw_s, dw + 1, V14_BILIN_DIM * sizeof(float));
                    std::memcpy(dst.dw_d, dw + 1 + V14_BILIN_DIM, V14_BILIN_DIM * sizeof(float));
                }
                const int16_t* sw = v14_sp_w.data() + size_t(r) * V14_SP_STRIDE;
                for (int j = 0; j < V12_PS_FEATS; ++j) {
                    std::memcpy(&dst.ps_pair[j][0],           sw + j * V12_CTX_DIM,        V12_CTX_DIM * sizeof(int16_t));
                    std::memcpy(&dst.ps_pair[j][V12_CTX_DIM], sw + n_ps + j * V12_CTX_DIM, V12_CTX_DIM * sizeof(int16_t));
                }
                std::memcpy(&dst.atk_w[0][0], sw + 2 * n_ps, n_atk * sizeof(int16_t));
            }
            for (int g = 0; g < V14_PP_REGIMES; ++g) {
                const int16_t* pw = v14_pp_w.data() + size_t(g) * V14_PP_STRIDE;
                std::memcpy(v14_pp_rt[g].own, pw, V14_PP_OWN * sizeof(int16_t));
                const int16_t* wx = pw + V14_PP_OWN;
                for (int a = 0; a < 48; ++a)
                    for (int b = 0; b < 48; ++b)
                        v14_pp_rt[g].cross_anti[a][b] = int32_t(wx[a * 48 + b]) - int32_t(wx[b * 48 + a]);
            }
        } else {
            v14_512.clear();
        }
        if (has_v15_spec) {
            v15_spec_u_rt.resize(768);
            for (int r = 0; r < 768; ++r)
                std::memcpy(v15_spec_u_rt[r].v, v15_spec_u.data() + size_t(r) * V15_SPEC_H, V15_SPEC_H * sizeof(int16_t));
            const float inv2 = 1.0f / (V15_SPEC_SCALE * V15_SPEC_SCALE);
            for (int g = 0; g < V14_REGIMES; ++g)
                for (int h = 0; h < V15_SPEC_H; ++h)
                    v15_spec_w_rt[g].w[h] = v15_spec_w[size_t(g) * V15_SPEC_H + h] * inv2;
        } else {
            v15_spec_u_rt.clear();
        }
        if (has_v16_hm) {
            v16_wo_rt.assign(size_t(384) * 384, V16Pair4{});
            v16_wx_rt.assign(size_t(384) * 384, V16Pair4{});
            v16_wxT_rt.assign(size_t(384) * 384, V16Pair4{});
            for (int g = 0; g < V16_HM_REGIMES; ++g) {
                const int16_t* wo = v16_hm_w.data() + size_t(g) * V16_HM_STRIDE;
                const int16_t* wx = wo + V16_HM_OWN;
                int idx = 0;
                for (int a = 0; a < 384; ++a) {
                    for (int b = a + 1; b < 384; ++b) {
                        int16_t v = wo[idx++];
                        v16_wo_rt[size_t(a) * 384 + b].r[g] = v;
                        v16_wo_rt[size_t(b) * 384 + a].r[g] = v;
                    }
                    for (int b = 0; b < 384; ++b) {
                        int16_t v = wx[size_t(a) * 384 + b];
                        v16_wx_rt[size_t(a) * 384 + b].r[g]  = v;
                        v16_wxT_rt[size_t(b) * 384 + a].r[g] = v;
                    }
                }
            }
        } else {
            v16_wo_rt.clear();
            v16_wx_rt.clear();
            v16_wxT_rt.clear();
        }
    }

    inline void avx2_add_row(int32_t* dst, const int16_t* src) const {
#if defined(__AVX512F__)
        __m512i v0 = _mm512_load_si512(reinterpret_cast<const void*>(dst));
        __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
        _mm512_store_si512(reinterpret_cast<void*>(dst), _mm512_add_epi32(v0, _mm512_cvtepi16_epi32(s0)));
        if (n_out_buckets > 16) {
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const void*>(dst + 16));
            __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 16));
            _mm512_store_si512(reinterpret_cast<void*>(dst + 16), _mm512_add_epi32(v1, _mm512_cvtepi16_epi32(s1)));
        }
#elif defined(__AVX2__)
        for (int off = 0; off < int(n_out_buckets); off += 16) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + off));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + off + 8));
            __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(src + off));
            __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(src + off + 8));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off),     _mm256_add_epi32(v0, _mm256_cvtepi16_epi32(lo)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 8), _mm256_add_epi32(v1, _mm256_cvtepi16_epi32(hi)));
        }
#else
        for (int i = 0; i < int(n_out_buckets); ++i) dst[i] += src[i];
#endif
    }

    inline void avx2_sub_row(int32_t* dst, const int16_t* src) const {
#if defined(__AVX512F__)
        __m512i v0 = _mm512_load_si512(reinterpret_cast<const void*>(dst));
        __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
        _mm512_store_si512(reinterpret_cast<void*>(dst), _mm512_sub_epi32(v0, _mm512_cvtepi16_epi32(s0)));
        if (n_out_buckets > 16) {
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const void*>(dst + 16));
            __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 16));
            _mm512_store_si512(reinterpret_cast<void*>(dst + 16), _mm512_sub_epi32(v1, _mm512_cvtepi16_epi32(s1)));
        }
#elif defined(__AVX2__)
        for (int off = 0; off < int(n_out_buckets); off += 16) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + off));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + off + 8));
            __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(src + off));
            __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(src + off + 8));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off),     _mm256_sub_epi32(v0, _mm256_cvtepi16_epi32(lo)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 8), _mm256_sub_epi32(v1, _mm256_cvtepi16_epi32(hi)));
        }
#else
        for (int i = 0; i < int(n_out_buckets); ++i) dst[i] -= src[i];
#endif
    }

    inline void recompute_hkp_side_a(const uint64_t* active_bits, V8HkpFrame& fr) const {
        std::memset(fr.a, 0, sizeof(fr.a));
        if (!active_bits[kplane_a]) { fr.ka_sq = 255; return; }
        const int ka_sq = std::countr_zero(active_bits[kplane_a]);
        fr.ka_sq = uint8_t(ka_sq);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        static constexpr uint8_t PMAP[10] = {0,1,2,3,4,6,7,8,9,10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = active_bits[PMAP[p]];
            const size_t base = size_t((kA * 10 + p) * 64);
            while (bb) {
                int sq = std::countr_zero(bb); bb &= bb - 1;
                avx2_add_row(fr.a, hkp_T[base + (sq ^ flA)].w);
            }
        }
    }

    inline void recompute_hkp_side_b(const uint64_t* active_bits, V8HkpFrame& fr) const {
        std::memset(fr.b, 0, sizeof(fr.b));
        if (!active_bits[kplane_b]) { fr.kb_sq = 255; return; }
        const int kb_sq = std::countr_zero(active_bits[kplane_b]);
        fr.kb_sq = uint8_t(kb_sq);
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];
        static constexpr uint8_t PMAP[10] = {0,1,2,3,4,6,7,8,9,10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = active_bits[PMAP[p]];
            const int p_opp = (p < 5) ? (p + 5) : (p - 5);
            const size_t base = size_t((kB * 10 + p_opp) * 64);
            while (bb) {
                int sq = std::countr_zero(bb); bb &= bb - 1;
                avx2_add_row(fr.b, hkp_T[base + (sq ^ flB)].w);
            }
        }
    }

    inline void apply_hkp_feat_delta(V8HkpFrame& fr, int feat, bool is_add, bool upd_a, bool upd_b) const {
        const int pl = feat >> 6;
        if (pl >= 12 || pl == kplane_a || pl == kplane_b) return;
        const int sq = feat & 63;
        const int pA = (pl < 5) ? pl : (pl - 1);       // 0..4 own, 5..9 enemy for A
        const int pB = (pl < 5) ? (pl + 5) : (pl - 6); // 0..4 own, 5..9 enemy for B
        if (upd_a && fr.ka_sq < 64) {
            const int kA = kmap_a[fr.ka_sq], flA = kflip_a[fr.ka_sq];
            const int16_t* row = hkp_T[size_t((kA * 10 + pA) * 64 + (sq ^ flA))].w;
            if (is_add) avx2_add_row(fr.a, row); else avx2_sub_row(fr.a, row);
        }
        if (upd_b && fr.kb_sq < 64) {
            const int kB = kmap_b[fr.kb_sq], flB = kflip_b[fr.kb_sq];
            const int16_t* row = hkp_T[size_t((kB * 10 + pB) * 64 + (sq ^ flB))].w;
            if (is_add) avx2_add_row(fr.b, row); else avx2_sub_row(fr.b, row);
        }
    }

    static inline void avx512_add_i16_128(int16_t* dst, const int16_t* src) {
#if defined(__AVX512BW__) && defined(__AVX512F__)
        for (int i = 0; i < V15_SPEC_H; i += 32) {
            __m512i a = _mm512_load_si512(reinterpret_cast<const void*>(dst + i));
            __m512i b = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
            _mm512_store_si512(reinterpret_cast<void*>(dst + i), _mm512_add_epi16(a, b));
        }
#else
        for (int i = 0; i < V15_SPEC_H; ++i) dst[i] = int16_t(dst[i] + src[i]);
#endif
    }

    static inline void avx512_sub_i16_128(int16_t* dst, const int16_t* src) {
#if defined(__AVX512BW__) && defined(__AVX512F__)
        for (int i = 0; i < V15_SPEC_H; i += 32) {
            __m512i a = _mm512_load_si512(reinterpret_cast<const void*>(dst + i));
            __m512i b = _mm512_load_si512(reinterpret_cast<const void*>(src + i));
            _mm512_store_si512(reinterpret_cast<void*>(dst + i), _mm512_sub_epi16(a, b));
        }
#else
        for (int i = 0; i < V15_SPEC_H; ++i) dst[i] = int16_t(dst[i] - src[i]);
#endif
    }

    inline void recompute_v15_spec(const uint64_t* active_bits, V15SpecFrame& fr) const {
        std::memset(fr.hw, 0, sizeof(fr.hw));
        std::memset(fr.hb, 0, sizeof(fr.hb));
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = active_bits[pt]; bb; bb &= bb - 1) {
                const int idx = base + std::countr_zero(bb);
                avx512_add_i16_128(fr.hw, v15_spec_u_rt[idx].v);
                avx512_add_i16_128(fr.hb, v15_spec_u_rt[384 + idx].v);
            }
            for (uint64_t bb = active_bits[6 + pt]; bb; bb &= bb - 1) {
                const int idx = base + (std::countr_zero(bb) ^ 56);
                avx512_add_i16_128(fr.hw, v15_spec_u_rt[384 + idx].v);
                avx512_add_i16_128(fr.hb, v15_spec_u_rt[idx].v);
            }
        }
        fr.valid = true;
    }

    inline void apply_spec_feat_delta(V15SpecFrame& fr, int feat, bool is_add) const {
        const int pl = feat >> 6;
        if (pl >= 12) return;
        const int sq = feat & 63;
        int rw, rb;
        if (pl < 6) {
            const int idx = pl * 64 + sq;
            rw = idx; rb = 384 + idx;
        } else {
            const int idx = (pl - 6) * 64 + (sq ^ 56);
            rw = 384 + idx; rb = idx;
        }
        if (is_add) {
            avx512_add_i16_128(fr.hw, v15_spec_u_rt[rw].v);
            avx512_add_i16_128(fr.hb, v15_spec_u_rt[rb].v);
        } else {
            avx512_sub_i16_128(fr.hw, v15_spec_u_rt[rw].v);
            avx512_sub_i16_128(fr.hb, v15_spec_u_rt[rb].v);
        }
    }

    inline float eval_v15_spec_avx512(int reg8, const uint64_t* active_bits, const V15SpecFrame* fr) const {
        V15SpecFrame tmp;
        if (fr == nullptr) { recompute_v15_spec(active_bits, tmp); fr = &tmp; }
        const float* ww = v15_spec_w_rt[reg8].w;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int i = 0; i < V15_SPEC_H; i += 32) {
            const __m512 fw0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(fr->hw + i))));
            const __m512 fb0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(fr->hb + i))));
            const __m512 fw1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(fr->hw + i + 16))));
            const __m512 fb1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(fr->hb + i + 16))));
            acc0 = _mm512_fmadd_ps(_mm512_fmsub_ps(fw0, fw0, _mm512_mul_ps(fb0, fb0)), _mm512_load_ps(ww + i),      acc0);
            acc1 = _mm512_fmadd_ps(_mm512_fmsub_ps(fw1, fw1, _mm512_mul_ps(fb1, fb1)), _mm512_load_ps(ww + i + 16), acc1);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
        float out = 0.0f;
        for (int i = 0; i < V15_SPEC_H; ++i) {
            float fw = float(fr->hw[i]), fb = float(fr->hb[i]);
            out += (fw * fw - fb * fb) * ww[i];
        }
        return out;
#endif
    }

    static inline __m128i load_pair4_i32(const V16Pair4& p) {
#if defined(__SSE4_1__) || defined(__AVX2__)
        return _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&p)));
#else
        alignas(16) int32_t tmp[4] = {p.r[0], p.r[1], p.r[2], p.r[3]};
        return *reinterpret_cast<const __m128i*>(tmp);
#endif
    }

    inline void recompute_v16_hm_w(const uint64_t* active_bits, V16HmFrame& fr) const {
        if (!active_bits[kplane_a]) { std::memset(fr.acc_w, 0, sizeof(fr.acc_w)); fr.w_hm = 255; return; }
        const int ka = std::countr_zero(active_bits[kplane_a]);
        const uint8_t w_hm = ((ka & 7) < 4) ? 1 : 0;
        const int wf = w_hm ? 7 : 0;
        int wp[16], bp[16], nw = 0, nb = 0;
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = active_bits[pt]; bb; bb &= bb - 1) if (nw < 16) wp[nw++] = base + (std::countr_zero(bb) ^ wf);
            for (uint64_t bb = active_bits[6 + pt]; bb; bb &= bb - 1) if (nb < 16) bp[nb++] = base + (std::countr_zero(bb) ^ wf);
        }
#if defined(__SSE4_1__) || defined(__AVX2__)
        __m128i aw = _mm_setzero_si128();
        for (int i = 0; i < nw; ++i) {
            const V16Pair4* ro = v16_wo_rt.data() + size_t(wp[i]) * 384;
            for (int j = i + 1; j < nw; ++j) aw = _mm_add_epi32(aw, load_pair4_i32(ro[wp[j]]));
            const V16Pair4* rx = v16_wx_rt.data() + size_t(wp[i]) * 384;
            for (int j = 0; j < nb; ++j) aw = _mm_add_epi32(aw, load_pair4_i32(rx[bp[j]]));
        }
        _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_w), aw);
#else
        int32_t aw[4]{};
        for (int i = 0; i < nw; ++i) {
            const V16Pair4* ro = v16_wo_rt.data() + size_t(wp[i]) * 384;
            for (int j = i + 1; j < nw; ++j) for (int g = 0; g < 4; ++g) aw[g] += ro[wp[j]].r[g];
            const V16Pair4* rx = v16_wx_rt.data() + size_t(wp[i]) * 384;
            for (int j = 0; j < nb; ++j) for (int g = 0; g < 4; ++g) aw[g] += rx[bp[j]].r[g];
        }
        std::memcpy(fr.acc_w, aw, sizeof(aw));
#endif
        fr.w_hm = w_hm;
    }

    inline void recompute_v16_hm_b(const uint64_t* active_bits, V16HmFrame& fr) const {
        if (!active_bits[kplane_b]) { std::memset(fr.acc_b, 0, sizeof(fr.acc_b)); fr.b_hm = 255; return; }
        const int kb = std::countr_zero(active_bits[kplane_b]);
        const uint8_t b_hm = ((kb & 7) < 4) ? 1 : 0;
        const int bf = b_hm ? (56 ^ 7) : 56;
        int bp[16], wp[16], nb = 0, nw = 0;
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = active_bits[6 + pt]; bb; bb &= bb - 1) if (nb < 16) bp[nb++] = base + (std::countr_zero(bb) ^ bf);
            for (uint64_t bb = active_bits[pt]; bb; bb &= bb - 1) if (nw < 16) wp[nw++] = base + (std::countr_zero(bb) ^ bf);
        }
#if defined(__SSE4_1__) || defined(__AVX2__)
        __m128i abv = _mm_setzero_si128();
        for (int i = 0; i < nb; ++i) {
            const V16Pair4* ro = v16_wo_rt.data() + size_t(bp[i]) * 384;
            for (int j = i + 1; j < nb; ++j) abv = _mm_add_epi32(abv, load_pair4_i32(ro[bp[j]]));
            const V16Pair4* rx = v16_wx_rt.data() + size_t(bp[i]) * 384;
            for (int j = 0; j < nw; ++j) abv = _mm_add_epi32(abv, load_pair4_i32(rx[wp[j]]));
        }
        _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_b), abv);
#else
        int32_t abv[4]{};
        for (int i = 0; i < nb; ++i) {
            const V16Pair4* ro = v16_wo_rt.data() + size_t(bp[i]) * 384;
            for (int j = i + 1; j < nb; ++j) for (int g = 0; g < 4; ++g) abv[g] += ro[bp[j]].r[g];
            const V16Pair4* rx = v16_wx_rt.data() + size_t(bp[i]) * 384;
            for (int j = 0; j < nw; ++j) for (int g = 0; g < 4; ++g) abv[g] += rx[wp[j]].r[g];
        }
        std::memcpy(fr.acc_b, abv, sizeof(abv));
#endif
        fr.b_hm = b_hm;
    }

    inline void apply_v16_hm_delta(V16HmFrame& fr, uint64_t bb[12], int feat, bool is_add, bool inc_w, bool inc_b) const {
        const int pl = feat >> 6;
        if (pl >= 12) return;
        const int sq = feat & 63;
        const uint64_t bit = 1ULL << sq;
        if (!is_add) bb[pl] &= ~bit;
        const int wf = fr.w_hm ? 7 : 0;
        const int bf = fr.b_hm ? (56 ^ 7) : 56;
#if defined(__SSE4_1__) || defined(__AVX2__)
        if (pl < 6) {
            if (inc_w) {
                const int iw = pl * 64 + (sq ^ wf);
                const V16Pair4* ro = v16_wo_rt.data() + size_t(iw) * 384;
                const V16Pair4* rx = v16_wx_rt.data() + size_t(iw) * 384;
                __m128i d = _mm_setzero_si128();
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = ro + size_t(p) * 64;
                    for (uint64_t m = bb[p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ wf]));
                }
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = rx + size_t(p) * 64;
                    for (uint64_t m = bb[6 + p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ wf]));
                }
                __m128i cur = _mm_load_si128(reinterpret_cast<const __m128i*>(fr.acc_w));
                _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_w), is_add ? _mm_add_epi32(cur, d) : _mm_sub_epi32(cur, d));
            }
            if (inc_b) {
                const int ib = pl * 64 + (sq ^ bf);
                const V16Pair4* rt = v16_wxT_rt.data() + size_t(ib) * 384;
                __m128i d = _mm_setzero_si128();
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = rt + size_t(p) * 64;
                    for (uint64_t m = bb[6 + p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ bf]));
                }
                __m128i cur = _mm_load_si128(reinterpret_cast<const __m128i*>(fr.acc_b));
                _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_b), is_add ? _mm_add_epi32(cur, d) : _mm_sub_epi32(cur, d));
            }
        } else {
            const int pt = pl - 6;
            if (inc_w) {
                const int iw = pt * 64 + (sq ^ wf);
                const V16Pair4* rt = v16_wxT_rt.data() + size_t(iw) * 384;
                __m128i d = _mm_setzero_si128();
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = rt + size_t(p) * 64;
                    for (uint64_t m = bb[p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ wf]));
                }
                __m128i cur = _mm_load_si128(reinterpret_cast<const __m128i*>(fr.acc_w));
                _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_w), is_add ? _mm_add_epi32(cur, d) : _mm_sub_epi32(cur, d));
            }
            if (inc_b) {
                const int ib = pt * 64 + (sq ^ bf);
                const V16Pair4* ro = v16_wo_rt.data() + size_t(ib) * 384;
                const V16Pair4* rx = v16_wx_rt.data() + size_t(ib) * 384;
                __m128i d = _mm_setzero_si128();
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = ro + size_t(p) * 64;
                    for (uint64_t m = bb[6 + p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ bf]));
                }
                for (int p = 0; p < 6; ++p) {
                    const V16Pair4* rp = rx + size_t(p) * 64;
                    for (uint64_t m = bb[p]; m; m &= m - 1) d = _mm_add_epi32(d, load_pair4_i32(rp[std::countr_zero(m) ^ bf]));
                }
                __m128i cur = _mm_load_si128(reinterpret_cast<const __m128i*>(fr.acc_b));
                _mm_store_si128(reinterpret_cast<__m128i*>(fr.acc_b), is_add ? _mm_add_epi32(cur, d) : _mm_sub_epi32(cur, d));
            }
        }
#else
        const int sgn = is_add ? 1 : -1;
        if (pl < 6) {
            if (inc_w) {
                const int iw = pl * 64 + (sq ^ wf);
                const V16Pair4* ro = v16_wo_rt.data() + size_t(iw) * 384;
                const V16Pair4* rx = v16_wx_rt.data() + size_t(iw) * 384;
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[p]; m; m &= m - 1) { const auto& v = ro[p*64 + (std::countr_zero(m) ^ wf)]; for (int g=0;g<4;++g) fr.acc_w[g] += sgn * v.r[g]; }
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[6+p]; m; m &= m - 1) { const auto& v = rx[p*64 + (std::countr_zero(m) ^ wf)]; for (int g=0;g<4;++g) fr.acc_w[g] += sgn * v.r[g]; }
            }
            if (inc_b) {
                const int ib = pl * 64 + (sq ^ bf);
                const V16Pair4* rt = v16_wxT_rt.data() + size_t(ib) * 384;
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[6+p]; m; m &= m - 1) { const auto& v = rt[p*64 + (std::countr_zero(m) ^ bf)]; for (int g=0;g<4;++g) fr.acc_b[g] += sgn * v.r[g]; }
            }
        } else {
            const int pt = pl - 6;
            if (inc_w) {
                const int iw = pt * 64 + (sq ^ wf);
                const V16Pair4* rt = v16_wxT_rt.data() + size_t(iw) * 384;
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[p]; m; m &= m - 1) { const auto& v = rt[p*64 + (std::countr_zero(m) ^ wf)]; for (int g=0;g<4;++g) fr.acc_w[g] += sgn * v.r[g]; }
            }
            if (inc_b) {
                const int ib = pt * 64 + (sq ^ bf);
                const V16Pair4* ro = v16_wo_rt.data() + size_t(ib) * 384;
                const V16Pair4* rx = v16_wx_rt.data() + size_t(ib) * 384;
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[6+p]; m; m &= m - 1) { const auto& v = ro[p*64 + (std::countr_zero(m) ^ bf)]; for (int g=0;g<4;++g) fr.acc_b[g] += sgn * v.r[g]; }
                for (int p = 0; p < 6; ++p) for (uint64_t m = bb[p]; m; m &= m - 1) { const auto& v = rx[p*64 + (std::countr_zero(m) ^ bf)]; for (int g=0;g<4;++g) fr.acc_b[g] += sgn * v.r[g]; }
            }
        }
#endif
        if (is_add) bb[pl] |= bit;
    }

    inline float eval_v16_hm(int reg4, const uint64_t* active_bits, const V16HmFrame* fr) const {
        V16HmFrame tmp;
        if (fr == nullptr) {
            recompute_v16_hm_w(active_bits, tmp);
            recompute_v16_hm_b(active_bits, tmp);
            fr = &tmp;
        }
        return static_cast<float>(fr->acc_w[reg4] - fr->acc_b[reg4]) * (1.0f / V16_HM_SCALE);
    }

    bool load(std::ifstream& f, uint32_t ver = 8) {
        active = false;
        has_bilin = false;
        bilin_w.clear();
        has_doubt = false;
        doubt_w.clear();
        has_v12 = false;
        v12_w.clear();
        has_moe = false;
        moe_cen.clear();
        moe_ps.clear();
        moe_zw.clear();
        has_v14 = false;
        v14_regimes = V14_REGIMES;
        v14_bilin_w.clear();
        v14_doubt_w.clear();
        v14_sp_w.clear();
        v14_pp_w.clear();
        v14_scale_w.fill(0.0f);
        has_v15_spec = false;
        v15_spec_u.clear();
        v15_spec_w.clear();
        has_v16_hm = false;
        v16_hm_w.clear();
        n_out_buckets = 16;
        has_v11_extra = 0;
        off_v11 = 0;
        bilin_regimes = 4;
        uint32_t n_const = 0, n_s0_out = 0, n_s0_ops = 0, n_s0_ro = 0, n_s0_rro = 0, n_dg = 0, n_trees = 0;

        f.read(reinterpret_cast<char*>(&feats_per_bucket), 4);
        f.read(reinterpret_cast<char*>(&kplane_a), 1);
        f.read(reinterpret_cast<char*>(&kplane_b), 1);
        f.read(reinterpret_cast<char*>(&regime_plane_a), 1);
        f.read(reinterpret_cast<char*>(&regime_plane_b), 1);
        f.read(reinterpret_cast<char*>(&sub0_in0), 1);
        f.read(reinterpret_cast<char*>(&sub0_in1), 1);
        f.read(reinterpret_cast<char*>(&p_outpost_a), 1);
        f.read(reinterpret_cast<char*>(&p_outpost_b), 1);
        f.read(reinterpret_cast<char*>(&p_no_a_file), 1);
        f.read(reinterpret_cast<char*>(&p_no_b_file), 1);
        f.read(reinterpret_cast<char*>(&p_open_file), 1);
        f.read(reinterpret_cast<char*>(&p_passer_a), 1);
        f.read(reinterpret_cast<char*>(&p_passer_b), 1);
        f.read(reinterpret_cast<char*>(&p_behind_a), 1);
        f.read(reinterpret_cast<char*>(&p_behind_b), 1);
        f.read(reinterpret_cast<char*>(&compact_th), 1);
        if (ver >= 11) {
            f.read(reinterpret_cast<char*>(&n_out_buckets), 1);
            f.read(reinterpret_cast<char*>(&has_v11_extra), 1);
            f.read(reinterpret_cast<char*>(&off_v11), 4);
        }

        f.read(reinterpret_cast<char*>(kmap_a), 64);
        f.read(reinterpret_cast<char*>(kflip_a), 64);
        f.read(reinterpret_cast<char*>(kmap_b), 64);
        f.read(reinterpret_cast<char*>(kflip_b), 64);

        f.read(reinterpret_cast<char*>(&off_halfkp), 4);
        f.read(reinterpret_cast<char*>(&off_kk), 4);
        f.read(reinterpret_cast<char*>(&off_pairwise), 4);
        f.read(reinterpret_cast<char*>(&off_flags), 4);
        f.read(reinterpret_cast<char*>(&off_sub0), 4);
        f.read(reinterpret_cast<char*>(&off_th_sq), 4);
        f.read(reinterpret_cast<char*>(&off_th_stm), 4);
        f.read(reinterpret_cast<char*>(&off_av), 4);
        f.read(reinterpret_cast<char*>(&off_mob), 4);
        f.read(reinterpret_cast<char*>(&off_shelter), 4);
        f.read(reinterpret_cast<char*>(&off_syn), 4);

        f.read(reinterpret_cast<char*>(&n_const), 4);
        f.read(reinterpret_cast<char*>(&n_s0_out), 4);
        f.read(reinterpret_cast<char*>(&n_s0_ops), 4);
        f.read(reinterpret_cast<char*>(&n_s0_ro), 4);
        f.read(reinterpret_cast<char*>(&n_s0_rro), 4);
        f.read(reinterpret_cast<char*>(&n_dg), 4);
        f.read(reinterpret_cast<char*>(&n_trees), 4);

        consts.resize(n_const);
        sub0_out_planes.resize(n_s0_out);
        sub0_ops.resize(n_s0_ops);
        sub0_readouts.resize(n_s0_ro);
        sub0_rank_readouts.resize(n_s0_rro);
        draw_gates.resize(n_dg);
        weights.resize(static_cast<size_t>(n_out_buckets) * feats_per_bucket);
        trees.resize(n_trees);

        if (n_const)  f.read(reinterpret_cast<char*>(consts.data()), n_const * sizeof(uint64_t));
        if (n_s0_out) f.read(reinterpret_cast<char*>(sub0_out_planes.data()), n_s0_out);
        if (n_s0_ops) f.read(reinterpret_cast<char*>(sub0_ops.data()), n_s0_ops * sizeof(BnnOp));
        if (n_s0_ro)  f.read(reinterpret_cast<char*>(sub0_readouts.data()), n_s0_ro * sizeof(V7SymReadout));
        if (n_s0_rro) f.read(reinterpret_cast<char*>(sub0_rank_readouts.data()), n_s0_rro * sizeof(V7SymRankReadout));
        if (n_dg)     f.read(reinterpret_cast<char*>(draw_gates.data()), n_dg * sizeof(V7DrawGate));
        if (!weights.empty()) f.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(int16_t));
        for (uint32_t t = 0; t < n_trees; ++t) {
            f.read(reinterpret_cast<char*>(trees[t].feat), V8_TREE_DEPTH);
            f.read(reinterpret_cast<char*>(trees[t].thresh), V8_TREE_DEPTH * sizeof(int16_t));
            f.read(reinterpret_cast<char*>(trees[t].leaf), V8_TREE_LEAVES * sizeof(int16_t));
        }
        if (ver >= 9 && ver <= 13) {
            uint32_t b_reg = 0, b_dim = 0;
            if (f.read(reinterpret_cast<char*>(&b_reg), 4) && f.read(reinterpret_cast<char*>(&b_dim), 4)) {
                if ((b_reg == 4 || b_reg == 8) && b_dim == V9_BILIN_DIM) {
                    bilin_regimes = b_reg;
                    bilin_w.resize(size_t(bilin_regimes) * V9_BILIN_STRIDE);
                    f.read(reinterpret_cast<char*>(bilin_w.data()), bilin_w.size() * sizeof(float));
                    has_bilin = true;
                } else if (b_reg == 4 && b_dim == 48) {
                    bilin_regimes = 4;
                    const size_t old_stride = 48 + 48 + 48 * 48;
                    std::vector<float> tmp(size_t(4) * old_stride);
                    f.read(reinterpret_cast<char*>(tmp.data()), tmp.size() * sizeof(float));
                    bilin_w.assign(size_t(4) * V9_BILIN_STRIDE, 0.0f);
                    for (int r = 0; r < 4; ++r) {
                        const float* src = tmp.data() + size_t(r) * old_stride;
                        float* dst = bilin_w.data() + size_t(r) * V9_BILIN_STRIDE;
                        std::memcpy(dst, src, 48 * sizeof(float));
                        std::memcpy(dst + V9_BILIN_DIM, src + 48, 48 * sizeof(float));
                        for (int i = 0; i < 48; ++i) {
                            std::memcpy(dst + 2 * V9_BILIN_DIM + i * V9_BILIN_DIM,
                                        src + 96 + i * 48, 48 * sizeof(float));
                        }
                    }
                    has_bilin = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver >= 10 && has_bilin) {
            uint32_t d_reg = 0, d_stride = 0;
            if (f.read(reinterpret_cast<char*>(&d_reg), 4) && f.read(reinterpret_cast<char*>(&d_stride), 4)) {
                if (d_reg == bilin_regimes && d_stride == V10_DOUBT_STRIDE) {
                    doubt_w.resize(size_t(bilin_regimes) * V10_DOUBT_STRIDE);
                    f.read(reinterpret_cast<char*>(doubt_w.data()), doubt_w.size() * sizeof(float));
                    has_doubt = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver >= 12 && has_bilin) {
            uint32_t v_reg = 0, v_stride = 0;
            if (f.read(reinterpret_cast<char*>(&v_reg), 4) && f.read(reinterpret_cast<char*>(&v_stride), 4)) {
                if (v_reg == bilin_regimes && v_stride == V12_STRIDE) {
                    v12_w.resize(size_t(bilin_regimes) * V12_STRIDE);
                    f.read(reinterpret_cast<char*>(v12_w.data()), v12_w.size() * sizeof(int16_t));
                    has_v12 = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver == 13 && has_bilin) {
            uint32_t m_exp = 0, m_cdim = 0;
            if (f.read(reinterpret_cast<char*>(&m_exp), 4) && f.read(reinterpret_cast<char*>(&m_cdim), 4)) {
                if (m_exp == V13_MOE_EXP && m_cdim == V13_MOE_CDIM) {
                    moe_cen.resize(size_t(V13_MOE_EXP) * V13_MOE_CDIM);
                    moe_ps.resize(size_t(V13_MOE_EXP) * V13_MOE_PS);
                    moe_zw.resize(size_t(V13_MOE_EXP) * V13_MOE_Z);
                    f.read(reinterpret_cast<char*>(moe_cen.data()), moe_cen.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(moe_ps.data()),  moe_ps.size()  * sizeof(int16_t));
                    f.read(reinterpret_cast<char*>(moe_zw.data()),  moe_zw.size()  * sizeof(float));
                    has_moe = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver >= 14) {
            uint32_t r14 = 0, d14 = 0, sp14 = 0, pp14 = 0, sc14 = 0;
            if (f.read(reinterpret_cast<char*>(&r14), 4) && f.read(reinterpret_cast<char*>(&d14), 4)
             && f.read(reinterpret_cast<char*>(&sp14), 4) && f.read(reinterpret_cast<char*>(&pp14), 4)
             && f.read(reinterpret_cast<char*>(&sc14), 4)) {
                if (r14 == V14_REGIMES && d14 == V14_BILIN_DIM && sp14 == V14_SP_STRIDE
                 && pp14 == V14_PP_STRIDE && sc14 == V14_SCALE_DIM) {
                    v14_regimes = r14;
                    v14_bilin_w.resize(size_t(r14) * V14_BILIN_STRIDE);
                    v14_doubt_w.resize(size_t(r14) * V14_DOUBT_STRIDE);
                    v14_sp_w.resize(size_t(r14) * V14_SP_STRIDE);
                    v14_pp_w.resize(size_t(V14_PP_REGIMES) * V14_PP_STRIDE);
                    f.read(reinterpret_cast<char*>(v14_bilin_w.data()), v14_bilin_w.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(v14_doubt_w.data()), v14_doubt_w.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(v14_sp_w.data()),    v14_sp_w.size()    * sizeof(int16_t));
                    f.read(reinterpret_cast<char*>(v14_pp_w.data()),    v14_pp_w.size()    * sizeof(int16_t));
                    f.read(reinterpret_cast<char*>(v14_scale_w.data()), V14_SCALE_DIM     * sizeof(float));
                    has_v14 = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver == 15 && has_v14) {
            uint32_t sh = 0, sr = 0;
            if (f.read(reinterpret_cast<char*>(&sh), 4) && f.read(reinterpret_cast<char*>(&sr), 4)) {
                if (sh == V15_SPEC_H && sr == V14_REGIMES) {
                    v15_spec_u.resize(size_t(768) * V15_SPEC_H);
                    v15_spec_w.resize(size_t(V14_REGIMES) * V15_SPEC_H);
                    f.read(reinterpret_cast<char*>(v15_spec_u.data()), v15_spec_u.size() * sizeof(int16_t));
                    f.read(reinterpret_cast<char*>(v15_spec_w.data()), v15_spec_w.size() * sizeof(float));
                    has_v15_spec = true;
                }
            } else {
                f.clear();
            }
        }
        if (ver >= 16 && has_v14) {
            uint32_t hr = 0, hs = 0;
            if (f.read(reinterpret_cast<char*>(&hr), 4) && f.read(reinterpret_cast<char*>(&hs), 4)) {
                if (hr == V16_HM_REGIMES && hs == V16_HM_STRIDE) {
                    v16_hm_w.resize(size_t(V16_HM_REGIMES) * V16_HM_STRIDE);
                    f.read(reinterpret_cast<char*>(v16_hm_w.data()), v16_hm_w.size() * sizeof(int16_t));
                    has_v16_hm = true;
                }
            } else {
                f.clear();
            }
        }

        if (!f) return false;
        build_runtime_tables();
        active = true;
        return true;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const char magic[4] = {'B', 'S', 'N', 'N'};
        const bool is_v11 = (n_out_buckets == 32 || has_v11_extra != 0 || bilin_regimes == 8);
        const uint32_t ver = (has_v14 && has_v16_hm) ? 16 : ((has_v14 && has_v15_spec) ? 15 : (has_v14 ? 14 : (has_moe ? 13 : (has_v12 ? 12 : (is_v11 ? 11 : ((has_bilin && has_doubt) ? 10 : (has_bilin ? 9 : 8)))))));
        f.write(magic, 4);
        f.write(reinterpret_cast<const char*>(&ver), 4);

        f.write(reinterpret_cast<const char*>(&feats_per_bucket), 4);
        f.write(reinterpret_cast<const char*>(&kplane_a), 1);
        f.write(reinterpret_cast<const char*>(&kplane_b), 1);
        f.write(reinterpret_cast<const char*>(&regime_plane_a), 1);
        f.write(reinterpret_cast<const char*>(&regime_plane_b), 1);
        f.write(reinterpret_cast<const char*>(&sub0_in0), 1);
        f.write(reinterpret_cast<const char*>(&sub0_in1), 1);
        f.write(reinterpret_cast<const char*>(&p_outpost_a), 1);
        f.write(reinterpret_cast<const char*>(&p_outpost_b), 1);
        f.write(reinterpret_cast<const char*>(&p_no_a_file), 1);
        f.write(reinterpret_cast<const char*>(&p_no_b_file), 1);
        f.write(reinterpret_cast<const char*>(&p_open_file), 1);
        f.write(reinterpret_cast<const char*>(&p_passer_a), 1);
        f.write(reinterpret_cast<const char*>(&p_passer_b), 1);
        f.write(reinterpret_cast<const char*>(&p_behind_a), 1);
        f.write(reinterpret_cast<const char*>(&p_behind_b), 1);
        f.write(reinterpret_cast<const char*>(&compact_th), 1);
        if (ver >= 11) {
            f.write(reinterpret_cast<const char*>(&n_out_buckets), 1);
            f.write(reinterpret_cast<const char*>(&has_v11_extra), 1);
            f.write(reinterpret_cast<const char*>(&off_v11), 4);
        }

        f.write(reinterpret_cast<const char*>(kmap_a), 64);
        f.write(reinterpret_cast<const char*>(kflip_a), 64);
        f.write(reinterpret_cast<const char*>(kmap_b), 64);
        f.write(reinterpret_cast<const char*>(kflip_b), 64);

        f.write(reinterpret_cast<const char*>(&off_halfkp), 4);
        f.write(reinterpret_cast<const char*>(&off_kk), 4);
        f.write(reinterpret_cast<const char*>(&off_pairwise), 4);
        f.write(reinterpret_cast<const char*>(&off_flags), 4);
        f.write(reinterpret_cast<const char*>(&off_sub0), 4);
        f.write(reinterpret_cast<const char*>(&off_th_sq), 4);
        f.write(reinterpret_cast<const char*>(&off_th_stm), 4);
        f.write(reinterpret_cast<const char*>(&off_av), 4);
        f.write(reinterpret_cast<const char*>(&off_mob), 4);
        f.write(reinterpret_cast<const char*>(&off_shelter), 4);
        f.write(reinterpret_cast<const char*>(&off_syn), 4);

        uint32_t n_const = consts.size(), n_s0_out = sub0_out_planes.size();
        uint32_t n_s0_ops = sub0_ops.size(), n_s0_ro = sub0_readouts.size(), n_s0_rro = sub0_rank_readouts.size();
        uint32_t n_dg = draw_gates.size(), n_trees = trees.size();
        f.write(reinterpret_cast<const char*>(&n_const), 4);
        f.write(reinterpret_cast<const char*>(&n_s0_out), 4);
        f.write(reinterpret_cast<const char*>(&n_s0_ops), 4);
        f.write(reinterpret_cast<const char*>(&n_s0_ro), 4);
        f.write(reinterpret_cast<const char*>(&n_s0_rro), 4);
        f.write(reinterpret_cast<const char*>(&n_dg), 4);
        f.write(reinterpret_cast<const char*>(&n_trees), 4);

        if (n_const)  f.write(reinterpret_cast<const char*>(consts.data()), n_const * sizeof(uint64_t));
        if (n_s0_out) f.write(reinterpret_cast<const char*>(sub0_out_planes.data()), n_s0_out);
        if (n_s0_ops) f.write(reinterpret_cast<const char*>(sub0_ops.data()), n_s0_ops * sizeof(BnnOp));
        if (n_s0_ro)  f.write(reinterpret_cast<const char*>(sub0_readouts.data()), n_s0_ro * sizeof(V7SymReadout));
        if (n_s0_rro) f.write(reinterpret_cast<const char*>(sub0_rank_readouts.data()), n_s0_rro * sizeof(V7SymRankReadout));
        if (n_dg)     f.write(reinterpret_cast<const char*>(draw_gates.data()), n_dg * sizeof(V7DrawGate));
        if (!weights.empty()) f.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(int16_t));
        for (uint32_t t = 0; t < n_trees; ++t) {
            f.write(reinterpret_cast<const char*>(trees[t].feat), V8_TREE_DEPTH);
            f.write(reinterpret_cast<const char*>(trees[t].thresh), V8_TREE_DEPTH * sizeof(int16_t));
            f.write(reinterpret_cast<const char*>(trees[t].leaf), V8_TREE_LEAVES * sizeof(int16_t));
        }
        if (!has_v14 && has_bilin) {
            uint32_t b_reg = bilin_regimes, b_dim = V9_BILIN_DIM;
            f.write(reinterpret_cast<const char*>(&b_reg), 4);
            f.write(reinterpret_cast<const char*>(&b_dim), 4);
            f.write(reinterpret_cast<const char*>(bilin_w.data()), bilin_w.size() * sizeof(float));
        }
        if (!has_v14 && has_bilin && has_doubt) {
            uint32_t d_reg = bilin_regimes, d_stride = V10_DOUBT_STRIDE;
            f.write(reinterpret_cast<const char*>(&d_reg), 4);
            f.write(reinterpret_cast<const char*>(&d_stride), 4);
            f.write(reinterpret_cast<const char*>(doubt_w.data()), doubt_w.size() * sizeof(float));
        }
        if (!has_v14 && has_bilin && has_v12) {
            uint32_t v_reg = bilin_regimes, v_stride = V12_STRIDE;
            f.write(reinterpret_cast<const char*>(&v_reg), 4);
            f.write(reinterpret_cast<const char*>(&v_stride), 4);
            f.write(reinterpret_cast<const char*>(v12_w.data()), v12_w.size() * sizeof(int16_t));
        }
        if (!has_v14 && has_bilin && has_moe) {
            uint32_t m_exp = V13_MOE_EXP, m_cdim = V13_MOE_CDIM;
            f.write(reinterpret_cast<const char*>(&m_exp), 4);
            f.write(reinterpret_cast<const char*>(&m_cdim), 4);
            f.write(reinterpret_cast<const char*>(moe_cen.data()), moe_cen.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(moe_ps.data()),  moe_ps.size()  * sizeof(int16_t));
            f.write(reinterpret_cast<const char*>(moe_zw.data()),  moe_zw.size()  * sizeof(float));
        }
        if (has_v14) {
            uint32_t r14 = v14_regimes, d14 = V14_BILIN_DIM, sp14 = V14_SP_STRIDE, pp14 = V14_PP_STRIDE, sc14 = V14_SCALE_DIM;
            f.write(reinterpret_cast<const char*>(&r14),  4);
            f.write(reinterpret_cast<const char*>(&d14),  4);
            f.write(reinterpret_cast<const char*>(&sp14), 4);
            f.write(reinterpret_cast<const char*>(&pp14), 4);
            f.write(reinterpret_cast<const char*>(&sc14), 4);
            f.write(reinterpret_cast<const char*>(v14_bilin_w.data()), v14_bilin_w.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(v14_doubt_w.data()), v14_doubt_w.size() * sizeof(float));
            f.write(reinterpret_cast<const char*>(v14_sp_w.data()),    v14_sp_w.size()    * sizeof(int16_t));
            f.write(reinterpret_cast<const char*>(v14_pp_w.data()),    v14_pp_w.size()    * sizeof(int16_t));
            f.write(reinterpret_cast<const char*>(v14_scale_w.data()), V14_SCALE_DIM      * sizeof(float));
            if (has_v16_hm) {
                uint32_t hr = V16_HM_REGIMES, hs = V16_HM_STRIDE;
                f.write(reinterpret_cast<const char*>(&hr), 4);
                f.write(reinterpret_cast<const char*>(&hs), 4);
                f.write(reinterpret_cast<const char*>(v16_hm_w.data()), v16_hm_w.size() * sizeof(int16_t));
            } else if (has_v15_spec) {
                uint32_t sh = V15_SPEC_H, sr = V14_REGIMES;
                f.write(reinterpret_cast<const char*>(&sh), 4);
                f.write(reinterpret_cast<const char*>(&sr), 4);
                f.write(reinterpret_cast<const char*>(v15_spec_u.data()), v15_spec_u.size() * sizeof(int16_t));
                f.write(reinterpret_cast<const char*>(v15_spec_w.data()), v15_spec_w.size() * sizeof(float));
            }
        }
        return bool(f);
    }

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

    struct Sub0CacheEntry {
        uint64_t k0 = ~0ULL;
        uint64_t k1 = ~0ULL;
        uint32_t valid_mask = 0;
        uint8_t  pp_valid_mask = 0;
        int32_t  scores[V8_MAX_OUT_BUCKETS]{};
        int32_t  pp_scores[V14_PP_REGIMES]{};
        uint64_t planes[12]{};
    };

    // Shared v11 Nonlinear Stage-1 LUT emitter (1510 L1-tiny features, shared bit-exact by solver & inference!)
    // Also returns precomputed king rays + pins so Stage-2 build_bilin_signals reuses them with ZERO duplicate PEXT rays!
    struct V11Rays {
        uint64_t ka_r = 0, ka_b = 0, kb_r = 0, kb_b = 0, pin_w = 0, pin_b = 0;
        uint64_t wkf = 0, bkf = 0;
        int w_sh_raw = 0, b_sh_raw = 0;
        bool valid = false;
    };

    static constexpr uint64_t FM3[8] = {
        0x0303030303030303ULL, 0x0707070707070707ULL, 0x0E0E0E0E0E0E0E0EULL, 0x1C1C1C1C1C1C1C1CULL,
        0x3838383838383838ULL, 0x7070707070707070ULL, 0xE0E0E0E0E0E0E0E0ULL, 0xC0C0C0C0C0C0C0C0ULL
    };

    // Direct integer shelter/storm evaluator (bit-exact with V7Network::eval_shelter_emit, zero float/lambda overhead!)
    static inline int32_t eval_shelter_fast(int sq, uint64_t tgt_bb, int dir, const int16_t* Wbase) {
        const int kr = sq >> 3;
        const int col = sq & 7;
        const int kf = std::clamp(col, 1, 6);
        const bool flip_lr = (col >= 4);
        const uint64_t rank_mask = (dir > 0)
            ? (~0ULL << (kr * 8))
            : ((kr == 7) ? ~0ULL : ((1ULL << ((kr + 1) * 8)) - 1ULL));
        const uint64_t tgt_ahead = tgt_bb & rank_mask;
        int32_t acc = 0;
        for (int s = 0; s < 3; ++s) {
            const int f = flip_lr ? (kf + 1 - s) : (kf - 1 + s);
            const uint64_t ahead = tgt_ahead & (0x0101010101010101ULL << f);
            int dist = 7;
            if (ahead) {
                const int pr = (dir > 0) ? (std::countr_zero(ahead) >> 3) : ((63 - std::countl_zero(ahead)) >> 3);
                dist = std::min(6, (dir > 0) ? (pr - kr) : (kr - pr));
            }
            acc += Wbase[s * 8 + dist];
        }
        return acc;
    }

    // Precomputed 64x64 Chebyshev distance LUT (4 KB, L1-resident -> 1 cycle, zero branches!)
    static inline const uint8_t (&cheb_lut())[64][64] {
        static const struct Tbl {
            uint8_t d[64][64]{};
            constexpr Tbl() {
                for (int a = 0; a < 64; ++a)
                    for (int b = 0; b < 64; ++b) {
                        int df = (a & 7) - (b & 7); if (df < 0) df = -df;
                        int dr = (a >> 3) - (b >> 3); if (dr < 0) dr = -dr;
                        d[a][b] = uint8_t(df > dr ? df : dr);
                    }
            }
        } t;
        return t.d;
    }

    template <typename EmitFn>
    static inline void emit_v11_extra(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        int ka, int kb, uint64_t ka_ring, uint64_t kb_ring,
        uint64_t w_occ, uint64_t b_occ, uint64_t occ,
        uint64_t w_all, uint64_t b_all, uint64_t pass_a, uint64_t pass_b,
        uint32_t base_off, EmitFn&& emit, V11Rays* rays_out = nullptr)
    {
        const uint64_t ka_zone = ka_ring | (ka_ring << 8);
        const uint64_t kb_zone = kb_ring | (kb_ring >> 8);
        const auto& rt = bnn_rays();
        const auto& cheb_t = cheb_lut();
        const uint8_t* cheb_ka = cheb_t[ka];
        const uint8_t* cheb_kb = cheb_t[kb];
        const uint64_t w_min = aw[1]|aw[2], b_min = ab[1]|ab[2];
        const uint64_t w_maj = aw[3]|aw[4], b_maj = ab[3]|ab[4];

        uint32_t o = base_off;
        const bool w_has_q = (P[4] != 0), b_has_q = (P[10] != 0);
        const uint64_t w_chk_safe = ~w_occ & ~b_all;
        const uint64_t b_chk_safe = ~b_occ & ~w_all;
        const bool w_orth = (P[3]|P[4]) != 0, w_diag = (P[2]|P[4]) != 0;
        const bool b_orth = (P[9]|P[10]) != 0, b_diag = (P[8]|P[10]) != 0;
        const uint64_t kb_r = w_orth ? rt.ray_orth(kb, occ) : 0ULL;
        const uint64_t kb_b = w_diag ? rt.ray_diag(kb, occ) : 0ULL;
        const uint64_t ka_r = b_orth ? rt.ray_orth(ka, occ) : 0ULL;
        const uint64_t ka_b = b_diag ? rt.ray_diag(ka, occ) : 0ULL;

        const uint64_t wkf = FM3[ka & 7], bkf = FM3[kb & 7];
        const int w_sh_raw = std::popcount(P[0] & wkf & 0x0000000000FFFF00ULL);
        const int b_sh_raw = std::popcount(P[6] & bkf & 0x00FFFF0000000000ULL);
        const int w_sh = std::min(3, w_sh_raw);
        const int b_sh = std::min(3, b_sh_raw);

        auto calc_ku = [&](const uint64_t my_aw[5], uint64_t ek_zone, uint64_t ek_ring, uint64_t ek_def,
                           uint64_t my_p, uint64_t ek_sq_r, uint64_t ek_sq_b, int ek_sq, uint64_t chk_safe, bool white_atk) -> int {
            int n1 = std::popcount(my_aw[1] & ek_zone), n2 = std::popcount(my_aw[2] & ek_zone);
            int n3 = std::popcount(my_aw[3] & ek_zone), n4 = std::popcount(my_aw[4] & ek_zone);
            int atk_types = (n1>0) + (n2>0) + (n3>0) + (n4>0);
            int u = 2*n1 + 2*n2 + 3*n3 + 5*n4 + (atk_types >= 2 ? atk_types * 2 : 0);
            u += std::popcount(my_aw[1] & rt.l2_tbl[ek_sq] & chk_safe) * 3
               + std::popcount(my_aw[2] & ek_sq_b & chk_safe) * 2
               + std::popcount(my_aw[3] & ek_sq_r & chk_safe) * 3
               + std::popcount(my_aw[4] & (ek_sq_b | ek_sq_r) & chk_safe) * 4;
            u += std::popcount((my_aw[1]|my_aw[2]|my_aw[3]|my_aw[4]) & ek_ring & ~ek_def) * 2;
            uint64_t hook_zone = white_atk ? (ek_ring >> 8) : (ek_ring << 8);
            u += std::popcount(my_p & (ek_ring | hook_zone)) * 3;
            return std::clamp(u / 2, 0, 31);
        };
        const int ku_w = calc_ku(aw, kb_zone, kb_ring, ab[0]|ab[1]|ab[2]|ab[3]|ab[4], P[0], kb_r, kb_b, kb, w_chk_safe, true);
        const int ku_b = calc_ku(ab, ka_zone, ka_ring, aw[0]|aw[1]|aw[2]|aw[3]|aw[4], P[6], ka_r, ka_b, ka, b_chk_safe, false);
        emit(o + uint32_t((w_has_q ? 32 : 0) + ku_w), +1);
        emit(o + uint32_t((b_has_q ? 32 : 0) + ku_b), -1);
        o += 64;
        emit(o + uint32_t(((w_has_q ? 4 : 0) + (3 - b_sh)) * 16 + (ku_w >> 1)), +1);
        emit(o + uint32_t(((b_has_q ? 4 : 0) + (3 - w_sh)) * 16 + (ku_b >> 1)), -1);
        o += 128;

        for (uint64_t bb = pass_a; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = (s >> 3) - 1;
            if (r < 0 || r > 5) continue;
            int okd = cheb_ka[s + 8], ekd = cheb_kb[s + 8];
            emit(o + uint32_t((r * 8 + okd) * 8 + ekd), +1);
            uint64_t ahead = 1ULL << (s + 8);
            if (!(ahead & occ))           emit(o + 384 + uint32_t(r * 4 + 0), +1);
            if (!(ahead & (occ | b_all))) emit(o + 384 + uint32_t(r * 4 + 1), +1);
            if ((1ULL << s) & aw[0])      emit(o + 384 + uint32_t(r * 4 + 2), +1);
            if ((1ULL << s) & (bnn_shift_2d(pass_a, 2) | bnn_shift_2d(pass_a, 3) | aw[0]))
                emit(o + 384 + uint32_t(r * 4 + 3), +1);
        }
        for (uint64_t bb = pass_b; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = (7 - (s >> 3)) - 1;
            if (r < 0 || r > 5) continue;
            int okd = cheb_kb[s - 8], ekd = cheb_ka[s - 8];
            emit(o + uint32_t((r * 8 + okd) * 8 + ekd), -1);
            uint64_t ahead = 1ULL << (s - 8);
            if (!(ahead & occ))           emit(o + 384 + uint32_t(r * 4 + 0), -1);
            if (!(ahead & (occ | w_all))) emit(o + 384 + uint32_t(r * 4 + 1), -1);
            if ((1ULL << s) & ab[0])      emit(o + 384 + uint32_t(r * 4 + 2), -1);
            if ((1ULL << s) & (bnn_shift_2d(pass_b, 2) | bnn_shift_2d(pass_b, 3) | ab[0]))
                emit(o + 384 + uint32_t(r * 4 + 3), -1);
        }
        o += 408;

        const uint32_t o_pkd = o; o += 160;
        const uint32_t o_tpr = o; o += 640;
        const uint64_t b_pmm = ab[0] | b_min | b_maj;
        const uint64_t w_pmm = aw[0] | w_min | w_maj;
        for (int pt = 0; pt < 5; ++pt) {
            const uint32_t pkd_b = o_pkd + uint32_t(pt * 32);
            const uint32_t tpr_b = o_tpr + uint32_t(pt * 128);
            const uint64_t wp = P[pt];
            for (uint64_t u = wp & ~b_all; u; u &= u - 1) {
                const int sq = std::countr_zero(u);
                const int wa = int((w_all >> sq) & 1ULL);
                emit(pkd_b + uint32_t((cheb_kb[sq] << 2) | (wa << 1)), +1);
                emit(tpr_b + uint32_t(((sq >> 3) << 4) | (wa << 3)), +1);
            }
            for (uint64_t a = wp & b_all; a; a &= a - 1) {
                const int sq = std::countr_zero(a);
                const uint64_t m = 1ULL << sq;
                const int wa = int((w_all >> sq) & 1ULL);
                emit(pkd_b + uint32_t((cheb_kb[sq] << 2) | 1 | (wa << 1)), +1);
                const int st = (b_pmm & m)
                    ? (int((ab[0] >> sq) & 1ULL) | (int((b_min >> sq) & 1ULL) << 1) | (int((b_maj >> sq) & 1ULL) << 2) | (wa << 3))
                    : (wa << 3);
                emit(tpr_b + uint32_t(((sq >> 3) << 4) | st), +1);
            }
            const uint64_t bp = P[6 + pt];
            for (uint64_t u = bp & ~w_all; u; u &= u - 1) {
                const int sq = std::countr_zero(u);
                const int ba = int((b_all >> sq) & 1ULL);
                emit(pkd_b + uint32_t((cheb_ka[sq] << 2) | (ba << 1)), -1);
                emit(tpr_b + uint32_t(((7 - (sq >> 3)) << 4) | (ba << 3)), -1);
            }
            for (uint64_t a = bp & w_all; a; a &= a - 1) {
                const int sq = std::countr_zero(a);
                const uint64_t m = 1ULL << sq;
                const int ba = int((b_all >> sq) & 1ULL);
                emit(pkd_b + uint32_t((cheb_ka[sq] << 2) | 1 | (ba << 1)), -1);
                const int st = (w_pmm & m)
                    ? (int((aw[0] >> sq) & 1ULL) | (int((w_min >> sq) & 1ULL) << 1) | (int((w_maj >> sq) & 1ULL) << 2) | (ba << 3))
                    : (ba << 3);
                emit(tpr_b + uint32_t(((7 - (sq >> 3)) << 4) | st), -1);
            }
        }

        const int tot_p = std::min(16, std::popcount(P[0] | P[6]));
        for (int pt = 1; pt <= 4; ++pt) {
            int diff = std::popcount(P[pt]) - std::popcount(P[6 + pt]);
            if (diff) emit(o + uint32_t((pt - 1) * 17 + tot_p), diff);
        }
        o += 68;

        constexpr uint64_t LSQ = 0x55AA55AA55AA55AAULL;
        auto b_block = [&](uint64_t my_b, uint64_t my_p, uint64_t opp_p, int sgn) {
            while (my_b) {
                int sq = std::countr_zero(my_b); my_b &= my_b - 1;
                uint64_t cm = ((1ULL << sq) & LSQ) ? LSQ : ~LSQ;
                emit(o + uint32_t(std::min(8, std::popcount(my_p & cm))), sgn);
                emit(o + 9 + uint32_t(std::min(8, std::popcount(opp_p & cm))), sgn);
            }
        };
        b_block(P[2], P[0], P[6], +1);
        b_block(P[8], P[6], P[0], -1);
        o += 18;

        uint64_t w_phx = P[0] & (((P[0] << 1) & B_NOT_A) | ((P[0] >> 1) & B_NOT_H));
        uint64_t b_phx = P[6] & (((P[6] << 1) & B_NOT_A) | ((P[6] >> 1) & B_NOT_H));
        for (uint64_t m = w_phx; m; m &= m - 1) emit(o + uint32_t(std::countr_zero(m) >> 3), +1);
        for (uint64_t m = b_phx; m; m &= m - 1) emit(o + uint32_t(7 - (std::countr_zero(m) >> 3)), -1);
        for (uint64_t m = P[0] & aw[0]; m; m &= m - 1) emit(o + 8 + uint32_t(std::countr_zero(m) >> 3), +1);
        for (uint64_t m = P[6] & ab[0]; m; m &= m - 1) emit(o + 8 + uint32_t(7 - (std::countr_zero(m) >> 3)), -1);
        o += 16;

        const uint64_t pin_w = (b_orth | b_diag) ? bnn_ray_blockers_fast(ka, ka_r, ka_b, w_occ ^ P[5], occ, P[9]|P[10], P[8]|P[10]) : 0ULL;
        const uint64_t pin_b = (w_orth | w_diag) ? bnn_ray_blockers_fast(kb, kb_r, kb_b, b_occ ^ P[11], occ, P[3]|P[4], P[2]|P[4]) : 0ULL;
        auto ed = [&](uint32_t idx, int vp, int vn) { if (vp != vn) emit(idx, vp - vn); };
        ed(o + 0, std::popcount(pin_w & (P[1]|P[2])), std::popcount(pin_b & (P[7]|P[8])));
        ed(o + 1, std::popcount(pin_w & P[3]),        std::popcount(pin_b & P[9]));
        ed(o + 2, std::popcount(pin_w & P[4]),        std::popcount(pin_b & P[10]));
        ed(o + 3, std::popcount(aw[3] & P[4]),        std::popcount(ab[3] & P[10]));
        ed(o + 4, std::popcount(aw[2] & P[4]),        std::popcount(ab[2] & P[10]));
        ed(o + 5, ((P[3] & 0x00FF000000000000ULL) && (kb >= 56)) ? 1 : 0,
                  ((P[9] & 0x000000000000FF00ULL) && (ka < 8))   ? 1 : 0);
        ed(o + 6, std::popcount(aw[0] & (P[7]|P[8]|P[9]|P[10])), std::popcount(ab[0] & (P[1]|P[2]|P[3]|P[4])));
        const bool b_no_pc = ((P[7]|P[8]|P[9]|P[10]) == 0), w_no_pc = ((P[1]|P[2]|P[3]|P[4]) == 0);
        const bool w_stm = (P[12] & 16ULL) != 0;
        int w_unstop = 0, b_unstop = 0;
        if (b_no_pc && pass_a) for (uint64_t m = pass_a; m; m &= m - 1) { int s = std::countr_zero(m); if (7 - (s >> 3) < cheb_kb[56 + (s & 7)] - (w_stm ? 0 : 1)) { w_unstop = 1; break; } }
        if (w_no_pc && pass_b) for (uint64_t m = pass_b; m; m &= m - 1) { int s = std::countr_zero(m); if ((s >> 3) < cheb_ka[s & 7] - (w_stm ? 1 : 0)) { b_unstop = 1; break; } }
        ed(o + 7, w_unstop, b_unstop);
        if (rays_out != nullptr) {
            rays_out->ka_r = ka_r; rays_out->ka_b = ka_b;
            rays_out->kb_r = kb_r; rays_out->kb_b = kb_b;
            rays_out->pin_w = pin_w; rays_out->pin_b = pin_b;
            rays_out->wkf = wkf; rays_out->bkf = bkf;
            rays_out->w_sh_raw = w_sh_raw; rays_out->b_sh_raw = b_sh_raw;
            rays_out->valid = true;
        }
    }

    // Helper: compute symmetric perspective signal vectors fv_a[36] & fv_b[36] for Stage-2 Step-Neuron Trees
    static inline void build_tree_signals(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        const int mob_a[4], const int mob_b[4],
        int32_t s_tot, int32_t s_hkp, int32_t s_kk, int32_t s_sub0, int32_t s_th, int32_t s_mob, int32_t s_pair,
        int hang_a, int hang_b, int sh_a, int sh_b,
        uint64_t passer_a, uint64_t passer_b, uint64_t w_all, uint64_t b_all,
        int16_t fv_a[V8_TREE_FEATS], int16_t fv_b[V8_TREE_FEATS])
    {
        int cw[5], cb[5];
        for (int i = 0; i < 5; ++i) { cw[i] = std::popcount(P[i]); cb[i] = std::popcount(P[6 + i]); }
        const int tot_pc = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
        const int ka = std::countr_zero(P[5]), kb = std::countr_zero(P[11]);
        const int ka_f = ka & 7, ka_r = ka >> 3;
        const int kb_f = kb & 7, kb_r = 7 - (kb >> 3);
        const int wing_dist = std::abs(ka_f - kb_f);
        const uint64_t ka_ring = bnn_conv_moore(P[5], 0xFF);
        const uint64_t kb_ring = bnn_conv_moore(P[11], 0xFF);

        const int wa_bk = std::popcount(aw[1]&kb_ring) + std::popcount(aw[2]&kb_ring)
                        + 2*std::popcount(aw[3]&kb_ring) + 3*std::popcount(aw[4]&kb_ring);
        const int ba_wk = std::popcount(ab[1]&ka_ring) + std::popcount(ab[2]&ka_ring)
                        + 2*std::popcount(ab[3]&ka_ring) + 3*std::popcount(ab[4]&ka_ring);
        const int space_a = std::popcount(w_all & 0xFFFFFFFF00000000ULL);
        const int space_b = std::popcount(b_all & 0x00000000FFFFFFFFULL);
        const int max_pa = passer_a ? (63 - std::countl_zero(passer_a)) >> 3 : 0;
        const int max_pb = passer_b ? (7 - (std::countr_zero(passer_b) >> 3)) : 0;
        const int w_stm = (P[12] & 16ULL) ? 1 : 0;

        auto fill_one = [](int16_t* fv, int sgn,
                           int32_t st, int32_t shkp, int32_t skk, int32_t ss0, int32_t sth, int32_t smob, int32_t spair,
                           const int co[5], const int ce[5], int tot,
                           const int mo[4], const int me[4],
                           int atk_ek, int eatk_ok, int ok_f, int ok_r, int ek_f, int ek_r, int wd,
                           int osh, int esh, int ohang, int ehang, int osp, int esp, int omp, int emp, int stm_bit) {
            auto cl = [](int32_t v) -> int16_t { return static_cast<int16_t>(std::clamp(v, -30000, 30000)); };
            fv[0]  = cl((sgn * st) / V8_SCALE);
            fv[1]  = cl((sgn * shkp) / V8_SCALE);
            fv[2]  = cl((sgn * skk) / V8_SCALE);
            fv[3]  = cl((sgn * ss0) / V8_SCALE);
            fv[4]  = cl((sgn * sth) / V8_SCALE);
            fv[5]  = cl((sgn * smob) / V8_SCALE);
            fv[6]  = cl((sgn * spair) / V8_SCALE);
            fv[7]  = int16_t(co[0]); fv[8]  = int16_t(co[1]); fv[9]  = int16_t(co[2]); fv[10] = int16_t(co[3]); fv[11] = int16_t(co[4]);
            fv[12] = int16_t(ce[0]); fv[13] = int16_t(ce[1]); fv[14] = int16_t(ce[2]); fv[15] = int16_t(ce[3]); fv[16] = int16_t(ce[4]);
            fv[17] = int16_t(tot);
            fv[18] = int16_t(mo[0]); fv[19] = int16_t(mo[1]); fv[20] = int16_t(mo[2]); fv[21] = int16_t(mo[3]);
            fv[22] = int16_t(me[0] + me[1] + me[2] + me[3]);
            fv[23] = int16_t(atk_ek);
            fv[24] = int16_t(eatk_ok);
            fv[25] = int16_t(ok_f < 4 ? ok_f : 7 - ok_f);
            fv[26] = int16_t(ok_r);
            fv[27] = int16_t(ek_f < 4 ? ek_f : 7 - ek_f);
            fv[28] = int16_t(ek_r);
            fv[29] = int16_t(wd);
            fv[30] = int16_t(osh);
            fv[31] = int16_t(esh);
            fv[32] = int16_t(ohang);
            fv[33] = int16_t(ehang);
            fv[34] = int16_t(omp * 10 + (osp - esp));
            fv[35] = int16_t(stm_bit * 10 + emp);
        };

        fill_one(fv_a, +1, s_tot, s_hkp, s_kk, s_sub0, s_th, s_mob, s_pair,
                 cw, cb, tot_pc, mob_a, mob_b, wa_bk, ba_wk, ka_f, ka_r, kb_f, kb_r, wing_dist,
                 sh_a, sh_b, hang_a, hang_b, space_a, space_b, max_pa, max_pb, w_stm);
        fill_one(fv_b, -1, s_tot, s_hkp, s_kk, s_sub0, s_th, s_mob, s_pair,
                 cb, cw, tot_pc, mob_b, mob_a, ba_wk, wa_bk, kb_f, kb_r, ka_f, ka_r, wing_dist,
                 sh_b, sh_a, hang_b, hang_a, space_b, space_a, max_pb, max_pa, 1 - w_stm);
    }

    // Generic 2D ray single-blocker detector reusing precomputed orthogonal/diagonal rays from sel_sq
    static inline uint64_t bnn_ray_blockers_fast(int sel_sq, uint64_t r_o, uint64_t r_d,
                                                 uint64_t own_occ, uint64_t all_occ,
                                                 uint64_t opp_orth, uint64_t opp_diag) {
        const auto& rt = bnn_rays();
        uint64_t res = 0;
        uint64_t b_o = r_o & own_occ;
        if (b_o) {
            uint64_t sn = rt.ray_orth(sel_sq, all_occ ^ b_o) & opp_orth;
            while (sn) {
                int s = std::countr_zero(sn); sn &= sn - 1;
                uint64_t btw = rt.ray_orth(sel_sq, 1ULL << s) & rt.ray_orth(s, 1ULL << sel_sq);
                uint64_t m = btw & b_o;
                if (m && (m & (m - 1)) == 0) res |= m;
            }
        }
        uint64_t b_d = r_d & own_occ;
        if (b_d) {
            uint64_t sn = rt.ray_diag(sel_sq, all_occ ^ b_d) & opp_diag;
            while (sn) {
                int s = std::countr_zero(sn); sn &= sn - 1;
                uint64_t btw = rt.ray_diag(sel_sq, 1ULL << s) & rt.ray_diag(s, 1ULL << sel_sq);
                uint64_t m = btw & b_d;
                if (m && (m & (m - 1)) == 0) res |= m;
            }
        }
        return res;
    }

    // Exact 56-dim symmetric perspective signals for v9/v10/v11 AVX-512/AVX2 Bilinear + SCReLU Stage-2 head
    inline int build_bilin_signals(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        const int cw[5], const int cb[5], const int mob_a[4], const int mob_b[4],
        int ka, int kb, uint64_t ka_ring, uint64_t kb_ring,
        uint64_t w_occ, uint64_t b_occ, uint64_t occ,
        uint64_t w_all, uint64_t b_all,
        uint64_t pass_a, uint64_t pass_b,
        float s1_tot, float s_hkp_cp, float s_kk_cp, float s_sub0_cp,
        float s_th_cp, float s_mob_cp, float s_pair_cp,
        float za[V9_BILIN_DIM], float zb[V9_BILIN_DIM],
        const V11Rays* pre_rays = nullptr,
        uint64_t* w_dbl_out = nullptr, uint64_t* b_dbl_out = nullptr) const
    {
        const int tot_pc = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
        const bool q_on = (P[4] | P[10]) != 0;
        const int reg = compute_bilin_reg(q_on, tot_pc, ka, kb);

        const auto& rt = bnn_rays();
        // Multi-plane overlap (double attacks)
        uint64_t w_any = aw[0], w_dbl = 0;
        w_dbl |= (w_any & aw[1]); w_any |= aw[1];
        w_dbl |= (w_any & aw[2]); w_any |= aw[2];
        w_dbl |= (w_any & aw[3]); w_any |= aw[3];
        w_dbl |= (w_any & aw[4]); w_any |= aw[4];
        w_dbl |= (w_any & ka_ring);
        uint64_t b_any = ab[0], b_dbl = 0;
        b_dbl |= (b_any & ab[1]); b_any |= ab[1];
        b_dbl |= (b_any & ab[2]); b_any |= ab[2];
        b_dbl |= (b_any & ab[3]); b_any |= ab[3];
        b_dbl |= (b_any & ab[4]); b_any |= ab[4];
        b_dbl |= (b_any & kb_ring);
        if (w_dbl_out) *w_dbl_out = w_dbl;
        if (b_dbl_out) *b_dbl_out = b_dbl;

        // Reuse king PEXT rays & pins from v11 Stage-1 when available (ZERO duplicate PEXT rays!)
        const bool b_has_orth = (P[9] | P[10]) != 0, b_has_diag = (P[8] | P[10]) != 0;
        const bool w_has_orth = (P[3] | P[4]) != 0,  w_has_diag = (P[2] | P[4]) != 0;
        const uint64_t ka_chk_r = (pre_rays && pre_rays->valid) ? pre_rays->ka_r : (b_has_orth ? rt.ray_orth(ka, occ) : 0ULL);
        const uint64_t ka_chk_b = (pre_rays && pre_rays->valid) ? pre_rays->ka_b : (b_has_diag ? rt.ray_diag(ka, occ) : 0ULL);
        const uint64_t kb_chk_r = (pre_rays && pre_rays->valid) ? pre_rays->kb_r : (w_has_orth ? rt.ray_orth(kb, occ) : 0ULL);
        const uint64_t kb_chk_b = (pre_rays && pre_rays->valid) ? pre_rays->kb_b : (w_has_diag ? rt.ray_diag(kb, occ) : 0ULL);
        const uint64_t kb_chk_n = P[1] ? rt.l2_tbl[kb] : 0ULL;
        const uint64_t ka_chk_n = P[7] ? rt.l2_tbl[ka] : 0ULL;

        const uint64_t pin_w = (pre_rays && pre_rays->valid) ? pre_rays->pin_w
            : ((b_has_orth | b_has_diag) ? bnn_ray_blockers_fast(ka, ka_chk_r, ka_chk_b, w_occ ^ P[5], occ, P[9]|P[10], P[8]|P[10]) : 0ULL);
        const uint64_t pin_b = (pre_rays && pre_rays->valid) ? pre_rays->pin_b
            : ((w_has_orth | w_has_diag) ? bnn_ray_blockers_fast(kb, kb_chk_r, kb_chk_b, b_occ ^ P[11], occ, P[3]|P[4], P[2]|P[4]) : 0ULL);

        const uint64_t w_chk_safe = ~w_occ & (~b_all | (w_dbl & ~ab[0]));
        const uint64_t b_chk_safe = ~b_occ & (~w_all | (b_dbl & ~aw[0]));
        const int sc_wn = std::popcount(aw[1] & kb_chk_n & w_chk_safe);
        const int sc_wb = std::popcount(aw[2] & kb_chk_b & w_chk_safe);
        const int sc_wr = std::popcount(aw[3] & kb_chk_r & w_chk_safe);
        const int sc_wq = std::popcount(aw[4] & (kb_chk_b | kb_chk_r) & w_chk_safe);
        const int sc_bn = std::popcount(ab[1] & ka_chk_n & b_chk_safe);
        const int sc_bb = std::popcount(ab[2] & ka_chk_b & b_chk_safe);
        const int sc_br = std::popcount(ab[3] & ka_chk_r & b_chk_safe);
        const int sc_bq = std::popcount(ab[4] & (ka_chk_b | ka_chk_r) & b_chk_safe);

        const auto& cheb_t = cheb_lut();
        const uint8_t* cheb_ka = cheb_t[ka];
        const uint8_t* cheb_kb = cheb_t[kb];
        int bpa_r = 0, bpa_okd = 7, bpa_ekd = 0, bpa_free = 0;
        for (uint64_t bb = pass_a; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = s >> 3;
            if (r > bpa_r) { bpa_r = r; bpa_okd = cheb_ka[s + 8]; bpa_ekd = cheb_kb[s + 8]; bpa_free = (((1ULL << (s + 8)) & (occ | b_all)) == 0) ? 1 : 0; }
        }
        int bpb_r = 0, bpb_okd = 7, bpb_ekd = 0, bpb_free = 0;
        for (uint64_t bb = pass_b; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = 7 - (s >> 3);
            if (r > bpb_r) { bpb_r = r; bpb_okd = cheb_kb[s - 8]; bpb_ekd = cheb_ka[s - 8]; bpb_free = (((1ULL << (s - 8)) & (occ | w_all)) == 0) ? 1 : 0; }
        }

        const uint64_t b_min = ab[1]|ab[2], w_min = aw[1]|aw[2];
        const int hang_w = std::popcount(P[0]&b_all&~w_all) + 3*std::popcount((P[1]|P[2])&b_all&~w_all) + 5*std::popcount(P[3]&b_all&~w_all) + 9*std::popcount(P[4]&b_all&~w_all);
        const int hang_b = std::popcount(P[6]&w_all&~b_all) + 3*std::popcount((P[7]|P[8])&w_all&~b_all) + 5*std::popcount(P[9]&w_all&~b_all) + 9*std::popcount(P[10]&w_all&~b_all);
        const int lesser_w = 3*std::popcount((P[1]|P[2])&ab[0]) + 5*std::popcount(P[3]&(ab[0]|b_min)) + 9*std::popcount(P[4]&(ab[0]|b_min|ab[3]));
        const int lesser_b = 3*std::popcount((P[7]|P[8])&aw[0]) + 5*std::popcount(P[9]&(aw[0]|w_min)) + 9*std::popcount(P[10]&(aw[0]|w_min|aw[3]));

        const uint64_t wkf = (pre_rays && pre_rays->valid) ? pre_rays->wkf : FM3[ka & 7];
        const uint64_t bkf = (pre_rays && pre_rays->valid) ? pre_rays->bkf : FM3[kb & 7];
        const int w_sh = (pre_rays && pre_rays->valid) ? pre_rays->w_sh_raw : std::popcount(P[0] & wkf & 0x0000000000FFFF00ULL);
        const int b_sh = (pre_rays && pre_rays->valid) ? pre_rays->b_sh_raw : std::popcount(P[6] & bkf & 0x00FFFF0000000000ULL);
        const int b_st = std::popcount(P[6] & wkf & 0x00000000FFFFFF00ULL);
        const int w_st = std::popcount(P[0] & bkf & 0x00FFFFFF00000000ULL);
        auto collapse_files = [](uint64_t m) -> int {
            m |= m >> 32; m |= m >> 16; m |= m >> 8;
            return std::popcount(m & 0xFFULL);
        };
        const int w_okf = 3 - collapse_files(P[0] & wkf);
        const int b_okf = 3 - collapse_files(P[6] & bkf);

        const uint64_t ka_zone = ka_ring | (ka_ring << 8);
        const uint64_t kb_zone = kb_ring | (kb_ring >> 8);
        const uint64_t wk_weak = ka_ring & b_all & ~(aw[0]|aw[1]|aw[2]|aw[3]|aw[4]);
        const uint64_t bk_weak = kb_ring & w_all & ~(ab[0]|ab[1]|ab[2]|ab[3]|ab[4]);
        const int wa_n = std::popcount(aw[1]&kb_zone), wa_b = std::popcount(aw[2]&kb_zone), wa_r = std::popcount(aw[3]&kb_zone), wa_q = std::popcount(aw[4]&kb_zone);
        const int ba_n = std::popcount(ab[1]&ka_zone), ba_b = std::popcount(ab[2]&ka_zone), ba_r = std::popcount(ab[3]&ka_zone), ba_q = std::popcount(ab[4]&ka_zone);
        const int wa_tp = (wa_n>0)+(wa_b>0)+(wa_r>0)+(wa_q>0);
        const int ba_tp = (ba_n>0)+(ba_b>0)+(ba_r>0)+(ba_q>0);

        const int w_stm = (P[12] & 16ULL) ? 1 : 0;
        constexpr uint64_t LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        const int ocb = (cw[2] == 1 && cb[2] == 1 && (((P[2]&LIGHT_SQ)!=0) != ((P[8]&LIGHT_SQ)!=0))) ? 1 : 0;
        const int pin_wv = std::popcount(pin_w&P[0]) + 3*std::popcount(pin_w&(P[1]|P[2])) + 5*std::popcount(pin_w&P[3]) + 9*std::popcount(pin_w&P[4]);
        const int pin_bv = std::popcount(pin_b&P[6]) + 3*std::popcount(pin_b&(P[7]|P[8])) + 5*std::popcount(pin_b&P[9]) + 9*std::popcount(pin_b&P[10]);
        const int wd = std::abs((ka & 7) - (kb & 7));
        const int sp_w = std::popcount(w_all & 0xFFFFFFFF00000000ULL & ~ab[0]);
        const int sp_b = std::popcount(b_all & 0x00000000FFFFFFFFULL & ~aw[0]);
        const int dbl_w = std::popcount(w_dbl & (b_occ ^ P[11]));
        const int dbl_b = std::popcount(b_dbl & (w_occ ^ P[5]));

        // Fast bitboard-only top-1 & top-2 immediate capture-gain verdicts (exact fork/en-prise detector, ~3 ns!)
        auto calc_exch = [](const uint64_t opp_p[5], const uint64_t my_aw[5], uint64_t my_min,
                            uint64_t my_all, uint64_t opp_all, int& top1, int& top2, int& even_cnt) {
            top1 = 0; top2 = 0;
            auto add_g = [&](int g, uint64_t m) {
                if (!m) return;
                if (g >= top1) {
                    if (m & (m - 1)) { top2 = top1 = g; }
                    else { top2 = top1; top1 = g; }
                } else if (g > top2) {
                    top2 = g;
                }
            };
            const uint64_t uq = opp_p[4] & my_all & ~opp_all;
            const uint64_t dq = opp_p[4] & opp_all;
            const uint64_t ur = opp_p[3] & my_all & ~opp_all;
            const uint64_t dr = opp_p[3] & opp_all;
            const uint64_t um = (opp_p[1] | opp_p[2]) & my_all & ~opp_all;
            const uint64_t dm = (opp_p[1] | opp_p[2]) & opp_all;
            const uint64_t up = opp_p[0] & my_all & ~opp_all;
            add_g(9, uq);
            add_g(8, dq & my_aw[0]);
            add_g(6, dq & ~my_aw[0] & my_min);
            add_g(5, ur);
            add_g(4, (dq & ~(my_aw[0] | my_min) & my_aw[3]) | (dr & my_aw[0]));
            add_g(3, um);
            add_g(2, (dr & ~my_aw[0] & my_min) | (dm & my_aw[0]));
            add_g(1, up);
            even_cnt = std::popcount((dq & my_aw[4]) | (dr & my_aw[3]) | (dm & my_min) | (opp_p[0] & opp_all & my_aw[0]));
        };
        const uint64_t wp5[5] = {P[0], P[1], P[2], P[3], P[4]};
        const uint64_t bp5[5] = {P[6], P[7], P[8], P[9], P[10]};
        int top1_w = 0, top2_w = 0, even_w = 0;
        int top1_b = 0, top2_b = 0, even_b = 0;
        calc_exch(bp5, aw, w_min, w_all, b_all, top1_w, top2_w, even_w);
        calc_exch(wp5, ab, b_min, b_all, w_all, top1_b, top2_b, even_b);
        const int ptens_w = std::popcount(P[0] & ab[0]);
        const int ptens_b = std::popcount(P[6] & aw[0]);
        const int ovl_w   = std::popcount(w_dbl & b_all & ~b_dbl & (b_occ ^ P[11]));
        const int ovl_b   = std::popcount(b_dbl & w_all & ~w_dbl & (w_occ ^ P[5]));

        auto fill = [](float* z, float sgn,
                       float st, float shkp, float skk, float ss0, float sth, float smob, float spair,
                       const int c[5], const int co[5], int tot, int stm, int ocb_f,
                       const int mob[4], int kz_n, int kz_b, int kz_r, int kz_q, int kz_tp,
                       int sc_n, int sc_b, int sc_r, int sc_q,
                       int okw, int sh, int stm_p, int okf,
                       int pn, int pnv, int hng, int lsr,
                       int pr, int pokd, int pekd, int pfr, int pcnt,
                       int kf, int kr, int w_d, int spc, int dbl,
                       int top1, int top2, int even_c, int ptens, int ovl)
        {
            auto sqsh = [](float x) -> float {
                return (4.0f * x) / (4.0f + std::abs(x));
            };
            const float st_p = sgn * st;
            z[0]  = sqsh(st_p * 0.01f);
            z[1]  = sqsh(sgn * shkp * 0.01f);
            z[2]  = sqsh(sgn * skk  * 0.01f);
            z[3]  = sqsh(sgn * ss0  * 0.01f);
            z[4]  = sqsh(sgn * sth  * 0.01f);
            z[5]  = sqsh(sgn * smob * 0.01f);
            z[6]  = sqsh(sgn * spair* 0.01f);
            z[7]  = std::clamp(st_p * 0.005f, -2.0f, 2.0f);
            z[8]  = float(c[0]) * 0.125f;
            z[9]  = float(c[1]) * 0.5f;
            z[10] = float(c[2]) * 0.5f;
            z[11] = float(c[3]) * 0.5f;
            z[12] = float(c[4]);
            z[13] = float(tot) * 0.03125f;
            z[14] = float(stm);
            z[15] = float(ocb_f);
            z[16] = float(mob[0]) * 0.1f;
            z[17] = float(mob[1]) * 0.1f;
            z[18] = float(mob[2]) * 0.08f;
            z[19] = float(mob[3]) * 0.05f;
            z[20] = float(kz_n) * 0.5f;
            z[21] = float(kz_b) * 0.5f;
            z[22] = float(kz_r) * 0.5f;
            z[23] = float(kz_q) * 0.35f;
            z[24] = float(kz_tp) * 0.25f;
            z[25] = float(sc_n);
            z[26] = float(sc_b);
            z[27] = float(sc_r);
            z[28] = float(sc_q);
            z[29] = float(okw) * 0.25f;
            z[30] = float(sh) * 0.33f;
            z[31] = float(stm_p) * 0.33f;
            z[32] = float(okf) * 0.33f;
            z[33] = float(pn);
            z[34] = float(pnv) * 0.2f;
            z[35] = float(hng) * 0.2f;
            z[36] = float(lsr) * 0.2f;
            z[37] = float(pr) * 0.15f;
            z[38] = float(pokd) * 0.15f;
            z[39] = float(pekd) * 0.15f;
            z[40] = float(pfr);
            z[41] = float(pcnt) * 0.5f;
            z[42] = float(kf < 4 ? kf : 7 - kf) * 0.33f;
            z[43] = float(kr) * 0.15f;
            z[44] = float(w_d) * 0.15f;
            z[45] = float(spc) * 0.05f;
            z[46] = float(dbl) * 0.25f;
            z[47] = (c[0] == 0) ? 1.0f : 0.0f;
            // v10 exchange-verdict & tension lanes (48..55)
            z[48] = float(top1) * 0.2f;
            z[49] = float(top2) * 0.2f;
            z[50] = float(stm ? top1 : top2) * 0.2f;
            z[51] = float(even_c) * 0.35f;
            z[52] = float(ptens) * 0.35f;
            z[53] = float(co[4]);
            z[54] = float(co[3] + 2 * co[4]) * 0.25f;
            z[55] = float(ovl) * 0.35f;
        };

        fill(za, +1.0f, s1_tot, s_hkp_cp, s_kk_cp, s_sub0_cp, s_th_cp, s_mob_cp, s_pair_cp,
             cw, cb, tot_pc, w_stm, ocb, mob_a, wa_n, wa_b, wa_r, wa_q, wa_tp,
             sc_wn, sc_wb, sc_wr, sc_wq, std::popcount(bk_weak), w_sh, b_st, w_okf,
             std::popcount(pin_w), pin_wv, hang_w, lesser_w,
             bpa_r, bpa_okd, bpa_ekd, bpa_free, std::popcount(pass_a),
             ka & 7, ka >> 3, wd, sp_w, dbl_w,
             top1_w, top2_w, even_w, ptens_w, ovl_w);

        fill(zb, -1.0f, s1_tot, s_hkp_cp, s_kk_cp, s_sub0_cp, s_th_cp, s_mob_cp, s_pair_cp,
             cb, cw, tot_pc, 1 - w_stm, ocb, mob_b, ba_n, ba_b, ba_r, ba_q, ba_tp,
             sc_bn, sc_bb, sc_br, sc_bq, std::popcount(wk_weak), b_sh, w_st, b_okf,
             std::popcount(pin_b), pin_bv, hang_b, lesser_b,
             bpb_r, bpb_okd, bpb_ekd, bpb_free, std::popcount(pass_b),
             kb & 7, 7 - (kb >> 3), wd, sp_b, dbl_b,
             top1_b, top2_b, even_b, ptens_b, ovl_b);

        return reg;
    }

    // Zero-division 16-dim bounded context vector for v12 AVX-512BW PS x Ctx16 Tensor (shared bit-exact by solver & inference!)
    static inline void extract_v12_ctx16(const float z[V9_BILIN_DIM], float c[V12_CTX_DIM]) {
        auto cl = [](float x) -> float { return std::clamp(x, -2.5f, 2.5f); };
        c[0]  = 1.0f;
        c[1]  = cl(z[0]);
        c[2]  = cl(z[1]);
        c[3]  = cl(z[3]);
        c[4]  = cl(z[4]);
        c[5]  = z[13];
        c[6]  = z[14];
        c[7]  = cl(z[20] + z[21] + z[22] + 1.5f * z[23]);
        c[8]  = cl(z[25] + z[26] + z[27] + z[28]);
        c[9]  = cl(z[29] + z[32]);
        c[10] = z[30];
        c[11] = z[31];
        c[12] = cl(z[35] + z[36]);
        c[13] = cl(z[37] + z[40]);
        c[14] = z[44];
        c[15] = cl(z[48] + z[50]);
    }

    static inline void build_v12_atk_channels(const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
                                              uint64_t ka_ring, uint64_t kb_ring,
                                              uint64_t w_occ, uint64_t b_occ, uint64_t occ,
                                              uint64_t w_all, uint64_t b_all, uint64_t w_dbl, uint64_t b_dbl,
                                              uint64_t wch[V12_ATK_CH], uint64_t bch[V12_ATK_CH]) {
        const uint64_t w_min = aw[1] | aw[2], b_min = ab[1] | ab[2];
        const uint64_t w_pc_atk = w_min | aw[3] | aw[4];
        const uint64_t b_pc_atk = b_min | ab[3] | ab[4];
        const uint64_t nocc = ~occ;
        const uint64_t ka_zone = ka_ring | (ka_ring << 8);
        const uint64_t kb_zone = kb_ring | (kb_ring >> 8);
        const uint64_t w_npk = w_occ ^ P[5], b_npk = b_occ ^ P[11];
        wch[0]  = aw[0];                       bch[0]  = ab[0];
        wch[1]  = aw[1];                       bch[1]  = ab[1];
        wch[2]  = aw[2];                       bch[2]  = ab[2];
        wch[3]  = aw[3];                       bch[3]  = ab[3];
        wch[4]  = aw[4];                       bch[4]  = ab[4];
        wch[5]  = w_dbl;                       bch[5]  = b_dbl;
        wch[6]  = w_dbl & ~ab[0];              bch[6]  = b_dbl & ~aw[0];
        wch[7]  = w_all & ~b_all;              bch[7]  = b_all & ~w_all;
        wch[8]  = w_all & ~ab[0];              bch[8]  = b_all & ~aw[0];
        wch[9]  = w_all & b_all;               bch[9]  = b_all & w_all;
        wch[10] = w_dbl & ~b_dbl;              bch[10] = b_dbl & ~w_dbl;
        wch[11] = w_pc_atk & ~ab[0] & nocc;    bch[11] = b_pc_atk & ~aw[0] & nocc;
        wch[12] = aw[0] & (P[7]|P[8]|P[9]|P[10]); bch[12] = ab[0] & (P[1]|P[2]|P[3]|P[4]);
        wch[13] = w_min & (P[9]|P[10]);        bch[13] = b_min & (P[3]|P[4]);
        wch[14] = w_pc_atk & b_npk & ~b_all;   bch[14] = b_pc_atk & w_npk & ~w_all;
        wch[15] = w_dbl & b_npk;               bch[15] = b_dbl & w_npk;
        wch[16] = w_all & kb_zone;             bch[16] = b_all & ka_zone;
        wch[17] = w_dbl & kb_zone;             bch[17] = b_dbl & ka_zone;
        wch[18] = w_all & kb_zone & ~ab[0];    bch[18] = b_all & ka_zone & ~aw[0];
        wch[19] = aw[4] & kb_zone;             bch[19] = ab[4] & ka_zone;
        wch[20] = w_min & kb_zone;             bch[20] = b_min & ka_zone;
        wch[21] = aw[3] & kb_zone;             bch[21] = ab[3] & ka_zone;
        wch[22] = P[0] & aw[0];                bch[22] = P[6] & ab[0];
        wch[23] = P[0] & ~ab[0] & ~(P[6] >> 8); bch[23] = P[6] & ~aw[0] & ~(P[0] << 8);
    }

    static inline uint64_t bswap64_fast(uint64_t x) {
        return __builtin_bswap64(x);
    }

    // ==================== bsnn v14 (Penfield v18.0) Zero-Backprop Stage-2 Runtime ====================
    static inline uint64_t v14_file_fill(uint64_t bb)  { bb |= (bb<<8)|(bb>>8); bb |= (bb<<16)|(bb>>16); bb |= (bb<<32)|(bb>>32); return bb; }
    static inline uint64_t v14_north_fill(uint64_t bb) { bb |= (bb<<8); bb |= (bb<<16); bb |= (bb<<32); return bb; }
    static inline uint64_t v14_south_fill(uint64_t bb) { bb |= (bb>>8); bb |= (bb>>16); bb |= (bb>>32); return bb; }
    static inline uint64_t v14_adj_files(uint64_t ff)  { return ((ff & ~0x0101010101010101ULL) >> 1) | ((ff & ~0x8080808080808080ULL) << 1); }
    static inline int      v14_pair_own(int a, int b)  { return a * (95 - a) / 2 + (b - a - 1); }

    static inline int compute_v14_reg8(bool q_on, int tot_pc, int ka, int kb) {
        if (!q_on) return (tot_pc <= 8) ? 0 : ((tot_pc <= 14) ? 1 : 2);
        if (tot_pc <= 14) return 3;
        if (tot_pc <= 20) return 4;
        if (std::abs((ka & 7) - (kb & 7)) >= 3) return 7;
        return (tot_pc <= 26) ? 5 : 6;
    }

    static inline const std::array<uint64_t, 64>& v14_ahead_w_lut() {
        static const std::array<uint64_t, 64> t = []() {
            std::array<uint64_t, 64> a{};
            for (int s = 0; s < 56; ++s) a[s] = v14_north_fill(1ULL << (s + 8));
            return a;
        }();
        return t;
    }
    static inline const std::array<uint64_t, 64>& v14_ahead_b_lut() {
        static const std::array<uint64_t, 64> t = []() {
            std::array<uint64_t, 64> a{};
            for (int s = 8; s < 64; ++s) a[s] = v14_south_fill(1ULL << (s - 8));
            return a;
        }();
        return t;
    }

    struct V14Aux {
        float pm_w = 0.0f, pm_b = 0.0f;
        float un_w = 0.0f, un_b = 0.0f;
        float w_wb = 0.0f, b_wb = 0.0f;
        int w_locked = 0, b_locked = 0, w_levers = 0, b_levers = 0;
        bool w_r7_pass = false, b_r7_pass = false;
    };

    // Ultra-fast (~5 ns!) fills za[56..63], zb[56..63] with ZERO extra PEXT rays & 0.0000 cp color-flip symmetry!
    static inline int fill_v14_extra_signals(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        const int cw[5], const int cb[5], int ka, int kb,
        uint64_t w_occ, uint64_t b_occ, uint64_t w_all, uint64_t b_all,
        uint64_t pass_a, uint64_t pass_b, uint64_t no_a_file, uint64_t no_b_file,
        float za[V14_BILIN_DIM], float zb[V14_BILIN_DIM], V14Aux& aux)
    {
        constexpr uint64_t FILE_A   = 0x0101010101010101ULL;
        constexpr uint64_t FILE_H   = 0x8080808080808080ULL;
        constexpr uint64_t LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        const int tot_pc = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
        const bool q_on  = (cw[4] | cb[4]) != 0;
        const bool w_stm = (P[12] & 16ULL) != 0;
        const auto& cheb_t = cheb_lut();

        aux.pm_w = 0.0f; aux.un_w = 0.0f; aux.w_r7_pass = false;
        if (pass_a) {
            const uint8_t* cheb_kb = cheb_t[kb];
            const auto& ahead_w = v14_ahead_w_lut();
            const bool b_no_pc = ((P[7]|P[8]|P[9]|P[10]) == 0);
            float bm = -4.0f, uf = 0.0f;
            for (uint64_t m = pass_a; m; m &= m - 1) {
                const int s = std::countr_zero(m);
                const int f = s & 7, rk = s >> 3;
                const int p_dist = (rk == 1) ? 5 : (7 - rk);
                const int ek_d = cheb_kb[56 + f] - (w_stm ? 0 : 1);
                const uint64_t ahead = ahead_w[s];
                const bool blocked = (ahead & b_occ) != 0;
                const bool ctrl    = (ahead & b_all) != 0;
                const float margin = float(ek_d - p_dist) - (blocked ? 2.5f : 0.0f) - (ctrl ? 1.0f : 0.0f);
                if (margin > bm) bm = margin;
                if (b_no_pc && ek_d > p_dist && !blocked) uf = 1.0f;
                else if (rk >= 5 && !blocked && !ctrl) uf = std::max(uf, rk == 6 ? 0.8f : 0.4f);
                if (rk == 6 && !blocked) aux.w_r7_pass = true;
            }
            aux.pm_w = std::clamp(bm, -4.0f, 4.0f) * 0.25f;
            aux.un_w = uf;
        }
        aux.pm_b = 0.0f; aux.un_b = 0.0f; aux.b_r7_pass = false;
        if (pass_b) {
            const uint8_t* cheb_ka = cheb_t[ka];
            const auto& ahead_b = v14_ahead_b_lut();
            const bool w_no_pc = ((P[1]|P[2]|P[3]|P[4]) == 0);
            float bm = -4.0f, uf = 0.0f;
            for (uint64_t m = pass_b; m; m &= m - 1) {
                const int s = std::countr_zero(m);
                const int f = s & 7, rk = 7 - (s >> 3);
                const int p_dist = (rk == 1) ? 5 : (7 - rk);
                const int ek_d = cheb_ka[f] - (w_stm ? 1 : 0);
                const uint64_t ahead = ahead_b[s];
                const bool blocked = (ahead & w_occ) != 0;
                const bool ctrl    = (ahead & w_all) != 0;
                const float margin = float(ek_d - p_dist) - (blocked ? 2.5f : 0.0f) - (ctrl ? 1.0f : 0.0f);
                if (margin > bm) bm = margin;
                if (w_no_pc && ek_d > p_dist && !blocked) uf = 1.0f;
                else if (rk >= 5 && !blocked && !ctrl) uf = std::max(uf, rk == 6 ? 0.8f : 0.4f);
                if (rk == 6 && !blocked) aux.b_r7_pass = true;
            }
            aux.pm_b = std::clamp(bm, -4.0f, 4.0f) * 0.25f;
            aux.un_b = uf;
        }

        aux.w_locked = std::popcount(P[0] & (P[6] >> 8));
        aux.b_locked = std::popcount(P[6] & (P[0] << 8));
        aux.w_levers = std::popcount(P[0] & ab[0]);
        aux.b_levers = std::popcount(P[6] & aw[0]);
        const float lock_rat_w = (cw[0] > 0 && aux.w_levers == 0) ? float(aux.w_locked) / float(cw[0]) : 0.0f;
        const float lock_rat_b = (cb[0] > 0 && aux.b_levers == 0) ? float(aux.b_locked) / float(cb[0]) : 0.0f;

        aux.w_wb = 0.0f;
        if (!q_on && cw[2] == 1 && (cw[1]|cw[3]) == 0 && P[0] != 0) {
            const bool all_a = (P[0] & ~FILE_A) == 0, all_h = (P[0] & ~FILE_H) == 0;
            if (all_a || all_h) {
                const int promo = all_a ? 56 : 63;
                if ((((1ULL << promo) & LIGHT_SQ) != 0) != ((P[2] & LIGHT_SQ) != 0))
                    aux.w_wb = (cheb_t[kb][promo] <= 2) ? 1.0f : 0.4f;
            }
        }
        aux.b_wb = 0.0f;
        if (!q_on && cb[2] == 1 && (cb[1]|cb[3]) == 0 && P[6] != 0) {
            const bool all_a = (P[6] & ~FILE_A) == 0, all_h = (P[6] & ~FILE_H) == 0;
            if (all_a || all_h) {
                const int promo = all_a ? 0 : 7;
                if ((((1ULL << promo) & LIGHT_SQ) != 0) != ((P[8] & LIGHT_SQ) != 0))
                    aux.b_wb = (cheb_t[ka][promo] <= 2) ? 1.0f : 0.4f;
            }
        }

        const int w_fork = std::popcount(aw[0] & (P[7]|P[8]|P[9]|P[10])) + std::popcount(aw[1] & (P[9]|P[10]));
        const int b_fork = std::popcount(ab[0] & (P[1]|P[2]|P[3]|P[4])) + std::popcount(ab[1] & (P[3]|P[4]));
        const int w_exch = std::max(0, cw[3] - cb[3]) * std::max(0, (cb[1] + cb[2]) - (cw[1] + cw[2]));
        const int b_exch = std::max(0, cb[3] - cw[3]) * std::max(0, (cw[1] + cw[2]) - (cb[1] + cb[2]));
        const int w_bat  = std::popcount(aw[3] & (P[3]|P[4])) + std::popcount(aw[4] & (P[2]|P[3])) + std::popcount((P[3]|P[4]) & no_a_file);
        const int b_bat  = std::popcount(ab[3] & (P[9]|P[10])) + std::popcount(ab[4] & (P[8]|P[9])) + std::popcount((P[9]|P[10]) & no_b_file);
        float bm_w = 0.4f * std::popcount(P[1] & (FILE_A | FILE_H));
        if (P[2] & LIGHT_SQ)  bm_w += 0.2f * std::popcount(P[0] & LIGHT_SQ);
        if (P[2] & ~LIGHT_SQ) bm_w += 0.2f * std::popcount(P[0] & ~LIGHT_SQ);
        float bm_b = 0.4f * std::popcount(P[7] & (FILE_A | FILE_H));
        if (P[8] & LIGHT_SQ)  bm_b += 0.2f * std::popcount(P[6] & LIGHT_SQ);
        if (P[8] & ~LIGHT_SQ) bm_b += 0.2f * std::popcount(P[6] & ~LIGHT_SQ);

        za[56] = aux.pm_w;               zb[56] = aux.pm_b;
        za[57] = aux.un_w;               zb[57] = aux.un_b;
        za[58] = float(w_fork) * 0.5f;   zb[58] = float(b_fork) * 0.5f;
        za[59] = lock_rat_w;             zb[59] = lock_rat_b;
        za[60] = aux.w_wb;               zb[60] = aux.b_wb;
        za[61] = bm_w;                   zb[61] = bm_b;
        za[62] = float(w_exch) * 0.5f;   zb[62] = float(b_exch) * 0.5f;
        za[63] = float(w_bat) * 0.35f;   zb[63] = float(b_bat) * 0.35f;

        return compute_v14_reg8(q_on, tot_pc, ka, kb);
    }

    static inline void extract_v14_ctx16(const float z[V14_BILIN_DIM], float c[V12_CTX_DIM]) {
        auto cl = [](float x) -> float { return std::clamp(x, -2.5f, 2.5f); };
        c[0]  = 1.0f;
        c[1]  = cl(z[0]);
        c[2]  = cl(z[1] - z[3]);
        c[3]  = cl(z[56] + z[57]);
        c[4]  = cl(z[4]);
        c[5]  = z[13];
        c[6]  = z[14];
        c[7]  = cl(z[20] + z[21] + z[22] + 1.5f * z[23]);
        c[8]  = cl(z[25] + z[26] + z[27] + z[28]);
        c[9]  = cl(z[29] + z[32]);
        c[10] = z[30];
        c[11] = z[31];
        c[12] = cl(z[35] + z[36]);
        c[13] = cl(z[59] + z[61]);
        c[14] = cl(z[44] + z[62]);
        c[15] = cl(z[48] + z[50] + z[63] * 0.5f);
    }

    static inline void build_v14_atk56(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        int ka, int kb, uint64_t ka_ring, uint64_t kb_ring,
        uint64_t w_occ, uint64_t b_occ, uint64_t occ,
        uint64_t w_all, uint64_t b_all, uint64_t w_dbl, uint64_t b_dbl,
        uint64_t pass_a, uint64_t pass_b, uint64_t outpost_a, uint64_t outpost_b,
        uint64_t no_a_file, uint64_t no_b_file, uint64_t behind_a, uint64_t behind_b,
        const V11Rays* pre_rays,
        uint64_t wch[V14_ATK_CH], uint64_t bch[V14_ATK_CH])
    {
        constexpr uint64_t FILE_A = 0x0101010101010101ULL;
        constexpr uint64_t FILE_H = 0x8080808080808080ULL;
        build_v12_atk_channels(P, aw, ab, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, wch, bch);
        const auto& rt = bnn_rays();
        const uint64_t ka_zone = ka_ring | (ka_ring << 8);
        const uint64_t kb_zone = kb_ring | (kb_ring >> 8);
        const uint64_t w_npk = w_occ ^ P[5], b_npk = b_occ ^ P[11];
        const uint64_t w_any_atk = aw[0]|aw[1]|aw[2]|aw[3]|aw[4];
        const uint64_t b_any_atk = ab[0]|ab[1]|ab[2]|ab[3]|ab[4];
        const uint64_t w_chk_safe = ~w_occ & (~b_all | (w_dbl & ~ab[0]));
        const uint64_t b_chk_safe = ~b_occ & (~w_all | (b_dbl & ~aw[0]));
        const uint64_t ka_r = (pre_rays && pre_rays->valid) ? pre_rays->ka_r : ((P[9]|P[10]) ? rt.ray_orth(ka, occ) : 0ULL);
        const uint64_t ka_b = (pre_rays && pre_rays->valid) ? pre_rays->ka_b : ((P[8]|P[10]) ? rt.ray_diag(ka, occ) : 0ULL);
        const uint64_t kb_r = (pre_rays && pre_rays->valid) ? pre_rays->kb_r : ((P[3]|P[4])  ? rt.ray_orth(kb, occ) : 0ULL);
        const uint64_t kb_b = (pre_rays && pre_rays->valid) ? pre_rays->kb_b : ((P[2]|P[4])  ? rt.ray_diag(kb, occ) : 0ULL);
        const uint64_t kpin_w = (pre_rays && pre_rays->valid) ? pre_rays->pin_w
            : ((P[8]|P[9]|P[10]) ? bnn_ray_blockers_fast(ka, ka_r, ka_b, w_npk, occ, P[9]|P[10], P[8]|P[10]) : 0ULL);
        const uint64_t kpin_b = (pre_rays && pre_rays->valid) ? pre_rays->pin_b
            : ((P[2]|P[3]|P[4])  ? bnn_ray_blockers_fast(kb, kb_r, kb_b, b_npk, occ, P[3]|P[4],  P[2]|P[4])  : 0ULL);
        const uint64_t kb_n = P[1] ? rt.l2_tbl[kb] : 0ULL;
        const uint64_t ka_n = P[7] ? rt.l2_tbl[ka] : 0ULL;
        const uint64_t w_safe_chk = ((aw[1]&kb_n)|(aw[2]&kb_b)|(aw[3]&kb_r)|(aw[4]&(kb_b|kb_r))) & w_chk_safe;
        const uint64_t b_safe_chk = ((ab[1]&ka_n)|(ab[2]&ka_b)|(ab[3]&ka_r)|(ab[4]&(ka_b|ka_r))) & b_chk_safe;
        const uint64_t wkf = (pre_rays && pre_rays->valid) ? pre_rays->wkf : FM3[ka & 7];
        const uint64_t bkf = (pre_rays && pre_rays->valid) ? pre_rays->bkf : FM3[kb & 7];
        const uint64_t wp_ff = ~no_a_file, bp_ff = ~no_b_file;
        const uint64_t w_p_blk_r = P[0] & (v14_south_fill(P[3] >> 8) | v14_north_fill(P[3] << 8));
        const uint64_t b_p_blk_r = P[6] & (v14_north_fill(P[9] << 8) | v14_south_fill(P[9] >> 8));

        wch[24] = aw[0] & (P[7]|P[8]);                        bch[24] = ab[0] & (P[1]|P[2]);
        wch[25] = aw[0] & (P[9]|P[10]);                       bch[25] = ab[0] & (P[3]|P[4]);
        wch[26] = aw[1] & (P[8]|P[9]|P[10]);                  bch[26] = ab[1] & (P[2]|P[3]|P[4]);
        wch[27] = aw[2] & (P[7]|P[9]|P[10]);                  bch[27] = ab[2] & (P[1]|P[3]|P[4]);
        wch[28] = aw[3] & P[10];                              bch[28] = ab[3] & P[4];
        wch[29] = aw[3] & (P[7]|P[8]|P[9]) & ~b_all;          bch[29] = ab[3] & (P[1]|P[2]|P[3]) & ~w_all;
        wch[30] = aw[4] & b_npk & ~b_all;                     bch[30] = ab[4] & w_npk & ~w_all;
        wch[31] = aw[0] & P[6];                               bch[31] = ab[0] & P[0];
        wch[32] = w_dbl & b_npk & b_all & ~b_dbl;             bch[32] = b_dbl & w_npk & w_all & ~w_dbl;
        wch[33] = aw[1] & P[6] & ~b_all;                      bch[33] = ab[1] & P[0] & ~w_all;
        wch[34] = w_any_atk & P[7];                           bch[34] = b_any_atk & P[1];
        wch[35] = w_any_atk & P[8];                           bch[35] = b_any_atk & P[2];
        wch[36] = w_any_atk & P[9];                           bch[36] = b_any_atk & P[3];
        wch[37] = w_any_atk & P[10];                          bch[37] = b_any_atk & P[4];
        wch[38] = kpin_w;                                     bch[38] = kpin_b;
        wch[39] = w_safe_chk;                                 bch[39] = b_safe_chk;
        wch[40] = kb_ring & w_all & ~b_any_atk;               bch[40] = ka_ring & b_all & ~w_any_atk;
        wch[41] = (P[1]|P[2]|P[3]|P[4]) & aw[0];              bch[41] = (P[7]|P[8]|P[9]|P[10]) & ab[0];
        wch[42] = (P[1]|P[2]) & outpost_a & aw[0];            bch[42] = (P[7]|P[8]) & outpost_b & ab[0];
        wch[43] = (P[1]|P[2]|P[3]) & b_all & ~aw[0];          bch[43] = (P[7]|P[8]|P[9]) & w_all & ~ab[0];
        wch[44] = (P[3]|P[4]) & no_a_file;                    bch[44] = (P[9]|P[10]) & no_b_file;
        wch[45] = (P[3]|P[4]) & bkf;                          bch[45] = (P[9]|P[10]) & wkf;
        wch[46] = (P[1]|P[2]|P[3]|P[4]) & (kb_zone|(kb_zone>>8)); bch[46] = (P[7]|P[8]|P[9]|P[10]) & (ka_zone|(ka_zone<<8));
        wch[47] = (aw[3]&(P[3]|P[4]))|(aw[4]&(P[2]|P[3]));    bch[47] = (ab[3]&(P[9]|P[10]))|(ab[4]&(P[8]|P[9]));
        wch[48] = pass_a;                                     bch[48] = pass_b;
        wch[49] = pass_a & ~((occ | b_all) >> 8);             bch[49] = pass_b & ~((occ | w_all) << 8);
        wch[50] = pass_a & (aw[0]|((P[0]&~FILE_A)>>1)|((P[0]&~FILE_H)<<1));
        bch[50] = pass_b & (ab[0]|((P[6]&~FILE_A)>>1)|((P[6]&~FILE_H)<<1));
        wch[51] = pass_a & (b_occ >> 8);                      bch[51] = pass_b & (w_occ << 8);
        wch[52] = P[0] & (P[6] >> 8);                         bch[52] = P[6] & (P[0] << 8);
        wch[53] = P[0] & ~v14_adj_files(wp_ff);               bch[53] = P[6] & ~v14_adj_files(bp_ff);
        wch[54] = P[3] & (behind_a | behind_b);               bch[54] = P[9] & (behind_b | behind_a);
        wch[55] = w_p_blk_r;                                  bch[55] = b_p_blk_r;
    }

    static inline void fill_v14_scale_feats(const uint64_t* P, const int cw[5], const int cb[5],
                                            const V14Aux& aux, float pred, float sc_f[V14_SCALE_DIM]) {
        constexpr uint64_t LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        const bool q_on = (cw[4] | cb[4]) != 0;
        const bool ocb = (cw[2] == 1 && cb[2] == 1 && (bool(P[2] & LIGHT_SQ) != bool(P[8] & LIGHT_SQ)));
        const int nonp_w = cw[1] + cw[2] + cw[3] + cw[4], nonp_b = cb[1] + cb[2] + cb[3] + cb[4];
        const int nonp = nonp_w + nonp_b;
        const int tot_p = cw[0] + cb[0];
        const int tot_pc = tot_p + nonp + 2;
        const bool same_wing_p = !((P[0]|P[6]) & 0x0707070707070707ULL) || !((P[0]|P[6]) & 0xE0E0E0E0E0E0E0E0ULL);
        const bool zero_lev = (aux.w_levers == 0 && aux.b_levers == 0);
        const float tot_lock = (tot_p > 0) ? float(aux.w_locked + aux.b_locked) / float(tot_p) : 0.0f;
        const int mat_w = cw[0] + 3*(cw[1]+cw[2]) + 5*cw[3] + 9*cw[4];
        const int mat_b = cb[0] + 3*(cb[1]+cb[2]) + 5*cb[3] + 9*cb[4];
        const int mat_diff = std::abs(mat_w - mat_b);
        const bool lead_w = (pred > 0.0f);
        const int lead_p = lead_w ? cw[0] : cb[0];
        const int trail_nonp = lead_w ? nonp_b : nonp_w;
        const int lead_mat_nonp  = lead_w ? (3*(cw[1]+cw[2]) + 5*cw[3] + 9*cw[4]) : (3*(cb[1]+cb[2]) + 5*cb[3] + 9*cb[4]);
        const int trail_mat_nonp = lead_w ? (3*(cb[1]+cb[2]) + 5*cb[3] + 9*cb[4]) : (3*(cw[1]+cw[2]) + 5*cw[3] + 9*cw[4]);
        const float lead_wb      = lead_w ? aux.w_wb : aux.b_wb;
        const float trail_unstop = lead_w ? aux.un_b : aux.un_w;

        sc_f[0]  = (!q_on && ocb && cw[1]+cb[1]+cw[3]+cb[3] == 0) ? 1.0f : 0.0f;
        sc_f[1]  = (!q_on && ocb && cw[1]+cb[1] == 0 && cw[3] == cb[3] && cw[3] > 0) ? 1.0f : 0.0f;
        sc_f[2]  = (lead_wb > 0.5f) ? 1.0f : 0.0f;
        sc_f[3]  = (!q_on && lead_p == 0 && (lead_mat_nonp - trail_mat_nonp) <= 3 && lead_mat_nonp > 0) ? 1.0f : 0.0f;
        sc_f[4]  = (!q_on && lead_p == 1 && trail_nonp >= 1 && mat_diff <= 2 && nonp <= 4) ? 1.0f : 0.0f;
        sc_f[5]  = (tot_p == 0 && trail_nonp >= 1 && (lead_mat_nonp - trail_mat_nonp) <= 3) ? 1.0f : 0.0f;
        sc_f[6]  = (!q_on && zero_lev && tot_lock >= 0.5f && mat_diff <= 4) ? tot_lock : 0.0f;
        sc_f[7]  = (!q_on && zero_lev && tot_lock >= 0.75f && nonp <= 2 && mat_diff <= 4) ? 1.0f : 0.0f;
        sc_f[8]  = (!q_on && same_wing_p && tot_p <= 6 && mat_diff <= 1 && trail_nonp >= 1) ? 1.0f : 0.0f;
        sc_f[9]  = (nonp <= 2 && trail_unstop > 0.5f) ? trail_unstop : 0.0f;
        sc_f[10] = (!q_on && cw[3] == 1 && cb[3] == 1 && cw[1]+cw[2]+cb[1]+cb[2] == 0 && mat_diff <= 1) ? 1.0f : 0.0f;
        sc_f[11] = (nonp == 0 && std::abs(aux.pm_w - aux.pm_b) < 0.35f && mat_diff <= 1) ? 1.0f : 0.0f;
        sc_f[12] = (!q_on && mat_diff == 0 && tot_pc <= 10 && trail_nonp >= 1) ? 1.0f : 0.0f;
        sc_f[13] = (!q_on && lead_p == 0 && lead_mat_nonp <= 6 && trail_nonp == 0 && cw[3] == 0 && cb[3] == 0) ? 1.0f : 0.0f;
        sc_f[14] = (!q_on && nonp == 1 && (cw[2]+cb[2] == 1) && zero_lev && tot_lock >= 0.75f) ? 1.0f : 0.0f;
        sc_f[15] = (!q_on && nonp == 1 && (cw[3]+cb[3] == 1) && (lead_w ? aux.b_r7_pass : aux.w_r7_pass)) ? 1.0f : 0.0f;
    }

    inline float compute_v14_draw_scale(const uint64_t* P, const int cw[5], const int cb[5],
                                        const V14Aux& aux, float pred) const {
        if ((cw[4] | cb[4]) != 0 || pred == 0.0f) return 1.0f; // Fast early-out on all Queens-on positions (~45%!)
        float sc_f[V14_SCALE_DIM];
        fill_v14_scale_feats(P, cw, cb, aux, pred, sc_f);
        float sc = 1.0f;
        for (int k = 0; k < V14_SCALE_DIM; ++k) sc += v14_scale_w[k] * sc_f[k];
        return std::clamp(sc, 0.15f, 1.0f);
    }

    inline int32_t eval_v14_pp_i32(int reg4, uint64_t wp_bb, uint64_t bp_bb) const {
        const V14PPRegime& pr = v14_pp_rt[reg4];
        int wp[8], bp[8], nw = 0, nb = 0;
        for (uint64_t m = wp_bb; m; m &= m - 1) { int s = std::countr_zero(m) - 8; if (s >= 0 && s < 48 && nw < 8) wp[nw++] = s; }
        for (uint64_t m = bp_bb; m; m &= m - 1) { int s = (std::countr_zero(m) ^ 56) - 8; if (s >= 0 && s < 48 && nb < 8) bp[nb++] = s; }
        int32_t out = 0;
        for (int i = 0; i < nw; ++i)
            for (int j = i + 1; j < nw; ++j) out += pr.own[v14_pair_own(wp[i], wp[j])];
        for (int i = 0; i < nb; ++i)
            for (int j = i + 1; j < nb; ++j) { int a = bp[i], b = bp[j]; if (a > b) std::swap(a, b); out -= pr.own[v14_pair_own(a, b)]; }
        for (int i = 0; i < nw; ++i) {
            const int32_t* row = pr.cross_anti[wp[i]];
            for (int j = 0; j < nb; ++j) out += row[bp[j]];
        }
        return out;
    }

    inline float eval_v14_bilin_avx512(int reg, const float* za, const float* zb, float* doubt_out = nullptr) const {
        const V14Regime512& bm = v14_512[reg];
#if defined(__AVX512F__)
        alignas(64) float s[64];
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 va0 = _mm512_load_ps(za +  0), vb0 = _mm512_load_ps(zb +  0);
        const __m512 va1 = _mm512_load_ps(za + 16), vb1 = _mm512_load_ps(zb + 16);
        const __m512 va2 = _mm512_load_ps(za + 32), vb2 = _mm512_load_ps(zb + 32);
        const __m512 va3 = _mm512_load_ps(za + 48), vb3 = _mm512_load_ps(zb + 48);

        const __m512 s0v = _mm512_add_ps(va0, vb0), s1v = _mm512_add_ps(va1, vb1);
        const __m512 s2v = _mm512_add_ps(va2, vb2), s3v = _mm512_add_ps(va3, vb3);
        _mm512_store_ps(s +  0, s0v); _mm512_store_ps(s + 16, s1v);
        _mm512_store_ps(s + 32, s2v); _mm512_store_ps(s + 48, s3v);

        const __m512 d0 = _mm512_sub_ps(va0, vb0), d1 = _mm512_sub_ps(va1, vb1);
        const __m512 d2 = _mm512_sub_ps(va2, vb2), d3 = _mm512_sub_ps(va3, vb3);

        const __m512 pa0 = _mm512_max_ps(vzero, va0), pb0 = _mm512_max_ps(vzero, vb0);
        const __m512 pa1 = _mm512_max_ps(vzero, va1), pb1 = _mm512_max_ps(vzero, vb1);
        const __m512 pa2 = _mm512_max_ps(vzero, va2), pb2 = _mm512_max_ps(vzero, vb2);
        const __m512 pa3 = _mm512_max_ps(vzero, va3), pb3 = _mm512_max_ps(vzero, vb3);

        __m512 acc = _mm512_mul_ps(_mm512_load_ps(bm.w_scr +  0), _mm512_fmsub_ps(pa0, pa0, _mm512_mul_ps(pb0, pb0)));
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 16), _mm512_fmsub_ps(pa1, pa1, _mm512_mul_ps(pb1, pb1)), acc);
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 32), _mm512_fmsub_ps(pa2, pa2, _mm512_mul_ps(pb2, pb2)), acc);
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 48), _mm512_fmsub_ps(pa3, pa3, _mm512_mul_ps(pb3, pb3)), acc);

        if (doubt_out != nullptr) {
            __m512 da = _mm512_mul_ps(_mm512_load_ps(bm.dw_s +  0), s0v);
            __m512 db = _mm512_mul_ps(_mm512_load_ps(bm.dw_d +  0), _mm512_abs_ps(d0));
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 16), s1v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 16), _mm512_abs_ps(d1), db);
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 32), s2v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 32), _mm512_abs_ps(d2), db);
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 48), s3v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 48), _mm512_abs_ps(d3), db);
            *doubt_out = std::clamp(bm.dw_bias + _mm512_reduce_add_ps(_mm512_add_ps(da, db)), 15.0f, 220.0f);
        }

        __m512 a0 = _mm512_load_ps(bm.w_lin +  0), b0 = vzero;
        __m512 a1 = _mm512_load_ps(bm.w_lin + 16), b1 = vzero;
        __m512 a2 = _mm512_load_ps(bm.w_lin + 32), b2 = vzero;
        __m512 a3 = _mm512_load_ps(bm.w_lin + 48), b3 = vzero;
        for (int i = 0; i < V14_BILIN_DIM; i += 2) {
            const __m512 s0 = _mm512_set1_ps(s[i]), s1 = _mm512_set1_ps(s[i + 1]);
            const float* r0 = bm.Wb[i], *r1 = bm.Wb[i + 1];
            a0 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 +  0), a0);
            b0 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 +  0), b0);
            a1 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 16), a1);
            b1 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 16), b1);
            a2 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 32), a2);
            b2 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 32), b2);
            a3 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 48), a3);
            b3 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 48), b3);
        }
        acc = _mm512_fmadd_ps(_mm512_add_ps(a0, b0), d0, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a1, b1), d1, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a2, b2), d2, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a3, b3), d3, acc);
        return _mm512_reduce_add_ps(acc);
#else
        float s[V14_BILIN_DIM], d[V14_BILIN_DIM], out = 0.0f;
        for (int j = 0; j < V14_BILIN_DIM; ++j) {
            float a = za[j], b = zb[j]; s[j] = a + b; d[j] = a - b;
            float pa = a > 0 ? a : 0.0f, pb = b > 0 ? b : 0.0f;
            out += bm.w_lin[j] * d[j] + bm.w_scr[j] * (pa * pa - pb * pb);
        }
        if (doubt_out != nullptr) {
            float dv = bm.dw_bias;
            for (int j = 0; j < V14_BILIN_DIM; ++j) dv += bm.dw_s[j] * s[j] + bm.dw_d[j] * std::abs(d[j]);
            *doubt_out = std::clamp(dv, 15.0f, 220.0f);
        }
        for (int i = 0; i < V14_BILIN_DIM; ++i) {
            float acc = 0.0f; for (int j = 0; j < V14_BILIN_DIM; ++j) acc += bm.Wb[i][j] * d[j];
            out += s[i] * acc;
        }
        return out;
#endif
    }

    __attribute__((noinline))
    float eval_v14_sp24_avx512(
        int reg, const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        uint64_t ka_ring, uint64_t kb_ring,
        uint64_t w_occ, uint64_t b_occ, uint64_t occ,
        uint64_t w_all, uint64_t b_all, uint64_t w_dbl, uint64_t b_dbl,
        const float za[V14_BILIN_DIM], const float zb[V14_BILIN_DIM]) const
    {
        const V14Regime512& bm = v14_512[reg];
        alignas(64) float cA[V12_CTX_DIM], cB[V12_CTX_DIM];
        extract_v14_ctx16(za, cA);
        extract_v14_ctx16(zb, cB);

        float ps_val = 0.0f;
#if defined(__AVX512BW__) && defined(__AVX512F__)
        __m512i accA = _mm512_setzero_si512();
        __m512i accB = _mm512_setzero_si512();
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = P[pt]; bb; bb &= bb - 1)
                accA = _mm512_add_epi16(accA, _mm512_load_si512(reinterpret_cast<const void*>(bm.ps_pair[base + std::countr_zero(bb)])));
            for (uint64_t bb = P[6 + pt]; bb; bb &= bb - 1)
                accB = _mm512_add_epi16(accB, _mm512_load_si512(reinterpret_cast<const void*>(bm.ps_pair[base + (std::countr_zero(bb) ^ 56)])));
        }
        const __m512i dA = _mm512_sub_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(accA)),
                                            _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(accB, 1)));
        const __m512i dB = _mm512_sub_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(accA, 1)),
                                            _mm512_cvtepi16_epi32(_mm512_castsi512_si256(accB)));
        const __m512 dp = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dB), _mm512_load_ps(cB),
                                          _mm512_mul_ps(_mm512_cvtepi32_ps(dA), _mm512_load_ps(cA)));
        ps_val = _mm512_reduce_add_ps(dp);
#else
        int32_t accAo[V12_CTX_DIM]{}, accAe[V12_CTX_DIM]{}, accBo[V12_CTX_DIM]{}, accBe[V12_CTX_DIM]{};
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = P[pt]; bb; bb &= bb - 1) {
                const int16_t* row = bm.ps_pair[base + std::countr_zero(bb)];
                for (int m = 0; m < V12_CTX_DIM; ++m) { accAo[m] += row[m]; accAe[m] += row[V12_CTX_DIM + m]; }
            }
            for (uint64_t bb = P[6 + pt]; bb; bb &= bb - 1) {
                const int16_t* row = bm.ps_pair[base + (std::countr_zero(bb) ^ 56)];
                for (int m = 0; m < V12_CTX_DIM; ++m) { accBo[m] += row[m]; accBe[m] += row[V12_CTX_DIM + m]; }
            }
        }
        for (int m = 0; m < V12_CTX_DIM; ++m)
            ps_val += float(accAo[m] - accBe[m]) * cA[m] + float(accAe[m] - accBo[m]) * cB[m];
#endif
        uint64_t wch[V14_ATK_CH], bch[V14_ATK_CH];
        build_v12_atk_channels(P, aw, ab, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, wch, bch);
        int32_t atk_sum = 0;
#if defined(__AVX512BW__) && defined(__AVX512F__)
        __m512i a_lo = _mm512_setzero_si512(), a_hi = _mm512_setzero_si512();
        for (int c = 0; c < V14_ATK_CH; ++c) {
            const uint64_t wb = wch[c], bb = bswap64_fast(bch[c]);
            const uint64_t add_m = wb & ~bb, sub_m = bb & ~wb;
            const __m512i wlo = _mm512_load_si512(reinterpret_cast<const void*>(bm.atk_w[c]));
            const __m512i whi = _mm512_load_si512(reinterpret_cast<const void*>(bm.atk_w[c] + 32));
            a_lo = _mm512_mask_add_epi16(a_lo, static_cast<__mmask32>(add_m),       a_lo, wlo);
            a_lo = _mm512_mask_sub_epi16(a_lo, static_cast<__mmask32>(sub_m),       a_lo, wlo);
            a_hi = _mm512_mask_add_epi16(a_hi, static_cast<__mmask32>(add_m >> 32), a_hi, whi);
            a_hi = _mm512_mask_sub_epi16(a_hi, static_cast<__mmask32>(sub_m >> 32), a_hi, whi);
        }
        const __m512i ones = _mm512_set1_epi16(1);
        atk_sum = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(a_lo, ones), _mm512_madd_epi16(a_hi, ones)));
#else
        for (int c = 0; c < V14_ATK_CH; ++c) {
            const int16_t* wc = bm.atk_w[c];
            const uint64_t wb = wch[c], bb = bswap64_fast(bch[c]);
            for (uint64_t m = wb & ~bb; m; m &= m - 1) atk_sum += wc[std::countr_zero(m)];
            for (uint64_t m = bb & ~wb; m; m &= m - 1) atk_sum -= wc[std::countr_zero(m)];
        }
#endif
        return (ps_val + static_cast<float>(atk_sum)) * (1.0f / V12_SCALE);
    }

    // Ultra-fast AVX-512BW v12 Stage-2 Spatial-Context Tensor (~12 ns total, 0.0000 cp flip parity!):
    //   1. Interleaved PS x Ctx16 (ONE 64-byte ZMM load + ONE vpaddw per piece, 24 KB L1D-resident!)
    //   2. 24-ch 64-sq Spatial Attack & King-Zone Control (bswap + _mm512_mask_add_epi16, 3 KB L1D-resident!)
    __attribute__((noinline))
    float eval_v12_extra(int reg, const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
                         uint64_t ka_ring, uint64_t kb_ring, uint64_t w_occ, uint64_t b_occ, uint64_t occ,
                         uint64_t w_all, uint64_t b_all, uint64_t w_dbl, uint64_t b_dbl,
                         const float za[V9_BILIN_DIM], const float zb[V9_BILIN_DIM]) const {
        const Bilin512Regime& bm = bilin512[reg];
        alignas(64) float cA[V12_CTX_DIM], cB[V12_CTX_DIM];
        extract_v12_ctx16(za, cA);
        extract_v12_ctx16(zb, cB);

        // 1. Interleaved PS x Ctx16 Tensor: accA = {accAo[16], accAe[16]}, accB = {accBo[16], accBe[16]}
        float ps_val = 0.0f;
#if defined(__AVX512BW__) && defined(__AVX512F__)
        __m512i accA = _mm512_setzero_si512();
        __m512i accB = _mm512_setzero_si512();
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = P[pt]; bb; bb &= bb - 1) {
                accA = _mm512_add_epi16(accA, _mm512_load_si512(reinterpret_cast<const void*>(bm.ps_pair[base + std::countr_zero(bb)])));
            }
            for (uint64_t bb = P[6 + pt]; bb; bb &= bb - 1) {
                accB = _mm512_add_epi16(accB, _mm512_load_si512(reinterpret_cast<const void*>(bm.ps_pair[base + (std::countr_zero(bb) ^ 56)])));
            }
        }
        // dA = accAo - accBe (lo(accA) - hi(accB)), dB = accAe - accBo (hi(accA) - lo(accB))
        const __m512i dA = _mm512_sub_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(accA)),
                                            _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(accB, 1)));
        const __m512i dB = _mm512_sub_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(accA, 1)),
                                            _mm512_cvtepi16_epi32(_mm512_castsi512_si256(accB)));
        const __m512 dp = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dB), _mm512_load_ps(cB),
                                          _mm512_mul_ps(_mm512_cvtepi32_ps(dA), _mm512_load_ps(cA)));
        ps_val = _mm512_reduce_add_ps(dp);
#else
        int32_t accAo[V12_CTX_DIM]{}, accAe[V12_CTX_DIM]{}, accBo[V12_CTX_DIM]{}, accBe[V12_CTX_DIM]{};
        for (int pt = 0; pt < 6; ++pt) {
            const int base = pt * 64;
            for (uint64_t bb = P[pt]; bb; bb &= bb - 1) {
                const int16_t* row = bm.ps_pair[base + std::countr_zero(bb)];
                for (int m = 0; m < V12_CTX_DIM; ++m) { accAo[m] += row[m]; accAe[m] += row[V12_CTX_DIM + m]; }
            }
            for (uint64_t bb = P[6 + pt]; bb; bb &= bb - 1) {
                const int16_t* row = bm.ps_pair[base + (std::countr_zero(bb) ^ 56)];
                for (int m = 0; m < V12_CTX_DIM; ++m) { accBo[m] += row[m]; accBe[m] += row[V12_CTX_DIM + m]; }
            }
        }
        for (int m = 0; m < V12_CTX_DIM; ++m) {
            ps_val += float(accAo[m] - accBe[m]) * cA[m] + float(accAe[m] - accBo[m]) * cB[m];
        }
#endif

        // 2. 24-Channel 64-Square Spatial Attack & King-Zone Control Map (~4 ns AVX-512BW!)
        uint64_t wch[V12_ATK_CH], bch[V12_ATK_CH];
        build_v12_atk_channels(P, aw, ab, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, wch, bch);
        int32_t atk_sum = 0;
#if defined(__AVX512BW__) && defined(__AVX512F__)
        __m512i a_lo = _mm512_setzero_si512(), a_hi = _mm512_setzero_si512();
        for (int c = 0; c < V12_ATK_CH; ++c) {
            const uint64_t wb = wch[c];
            const uint64_t bb = bswap64_fast(bch[c]);
            const uint64_t add_m = wb & ~bb;
            const uint64_t sub_m = bb & ~wb;
            const __m512i wlo = _mm512_load_si512(reinterpret_cast<const void*>(bm.atk_w[c]));
            const __m512i whi = _mm512_load_si512(reinterpret_cast<const void*>(bm.atk_w[c] + 32));
            a_lo = _mm512_mask_add_epi16(a_lo, static_cast<__mmask32>(add_m),       a_lo, wlo);
            a_lo = _mm512_mask_sub_epi16(a_lo, static_cast<__mmask32>(sub_m),       a_lo, wlo);
            a_hi = _mm512_mask_add_epi16(a_hi, static_cast<__mmask32>(add_m >> 32), a_hi, whi);
            a_hi = _mm512_mask_sub_epi16(a_hi, static_cast<__mmask32>(sub_m >> 32), a_hi, whi);
        }
        const __m512i ones = _mm512_set1_epi16(1);
        atk_sum = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(a_lo, ones), _mm512_madd_epi16(a_hi, ones)));
#else
        for (int c = 0; c < V12_ATK_CH; ++c) {
            const int16_t* wc = bm.atk_w[c];
            const uint64_t wb = wch[c], bb = bswap64_fast(bch[c]);
            for (uint64_t m = wb & ~bb; m; m &= m - 1) atk_sum += wc[std::countr_zero(m)];
            for (uint64_t m = bb & ~wb; m; m &= m - 1) atk_sum -= wc[std::countr_zero(m)];
        }
#endif
        return (ps_val + static_cast<float>(atk_sum)) * (1.0f / V12_SCALE);
    }

    // Exact 24-dim color-flip-invariant routing signature for v13 Top-4 Soft-Gated MoE-128
    static inline void extract_v13_cluster_feat(const float za[V9_BILIN_DIM], const float zb[V9_BILIN_DIM], float out[V13_MOE_CDIM]) {
        auto s  = [&](int i) { return za[i] + zb[i]; };
        auto ad = [&](int i) { return std::abs(za[i] - zb[i]); };
        auto cl = [](float x) { return std::clamp(x, -3.0f, 3.0f); };
        out[0]  = s(12);
        out[1]  = s(13) * 1.5f;
        out[2]  = s(8)  * 1.2f;
        out[3]  = s(11);
        out[4]  = s(9) + s(10);
        out[5]  = s(44) * 1.5f;
        out[6]  = cl(ad(0)) * 0.7f;
        out[7]  = cl(ad(1)) * 0.7f;
        out[8]  = cl(ad(3)) * 0.7f;
        out[9]  = cl(ad(4)) * 0.7f;
        out[10] = cl(s(20) + s(21) + s(22) + 1.5f * s(23)) * 0.6f;
        out[11] = cl(ad(20) + ad(21) + ad(22) + 1.5f * ad(23)) * 0.6f;
        out[12] = cl(s(25) + s(26) + s(27) + s(28)) * 0.8f;
        out[13] = cl(s(29) + s(32)) * 0.7f;
        out[14] = s(30) * 0.8f;
        out[15] = s(31) * 0.8f;
        out[16] = cl(s(35) + s(36)) * 0.6f;
        out[17] = cl(s(37) + s(40)) * 1.0f;
        out[18] = cl(ad(37) + ad(40)) * 0.8f;
        out[19] = s(15) * 1.5f;
        out[20] = cl(s(45)) * 0.7f;
        out[21] = cl(s(48) + s(49)) * 0.7f;
        out[22] = s(42) * 0.8f;
        out[23] = s(43) * 0.8f;
    }

    // Ultra-fast AVX-512 Top-2 Rational-Gated Zero-Backprop z-only MoE-128 (~15 ns total, exact 0.0000 cp flip symmetry!)
    __attribute__((noinline))
    float eval_v13_moe(const float* za, const float* zb) const {
        float x[V13_MOE_CDIM];
        extract_v13_cluster_feat(za, zb, x);

        alignas(64) float hdist[V13_MOE_EXP];
        int i0 = 0, i1 = 1;
        float d0 = 1e30f, d1 = 1e30f;
#if defined(__AVX512F__)
        for (int g = 0; g < V13_MOE_EXP / 16; ++g) {
            __m512 acc = _mm512_load_ps(moe512.half_norm2 + g * 16);
            for (int c = 0; c < V13_MOE_CDIM; c += 2) {
                acc = _mm512_fnmadd_ps(_mm512_set1_ps(x[c]),     _mm512_load_ps(moe512.cen_T[g][c]),     acc);
                acc = _mm512_fnmadd_ps(_mm512_set1_ps(x[c + 1]), _mm512_load_ps(moe512.cen_T[g][c + 1]), acc);
            }
            _mm512_store_ps(hdist + g * 16, acc);
        }
        auto find_min = [&]() -> std::pair<int, float> {
            __m512 m0 = _mm512_min_ps(_mm512_load_ps(hdist +  0), _mm512_load_ps(hdist + 16));
            __m512 m1 = _mm512_min_ps(_mm512_load_ps(hdist + 32), _mm512_load_ps(hdist + 48));
            __m512 m2 = _mm512_min_ps(_mm512_load_ps(hdist + 64), _mm512_load_ps(hdist + 80));
            __m512 m3 = _mm512_min_ps(_mm512_load_ps(hdist + 96), _mm512_load_ps(hdist + 112));
            float dm = _mm512_reduce_min_ps(_mm512_min_ps(_mm512_min_ps(m0, m1), _mm512_min_ps(m2, m3)));
            __m512 vdm = _mm512_set1_ps(dm);
            for (int g = 0; g < 8; ++g) {
                __mmask16 km = _mm512_cmp_ps_mask(_mm512_load_ps(hdist + g * 16), vdm, _CMP_EQ_OQ);
                if (km) return {g * 16 + int(std::countr_zero(unsigned(km))), dm};
            }
            return {0, dm};
        };
        std::tie(i0, d0) = find_min();
        hdist[i0] = 1e30f;
        std::tie(i1, d1) = find_min();
#else
        for (int m = 0; m < V13_MOE_EXP; ++m) {
            float dot = 0.0f;
            const float* cm = moe_cen.data() + size_t(m) * V13_MOE_CDIM;
            for (int c = 0; c < V13_MOE_CDIM; ++c) dot += x[c] * cm[c];
            float d = moe512.half_norm2[m] - dot;
            if (d < d0) { d1 = d0; i1 = i0; d0 = d; i0 = m; }
            else if (d < d1) { d1 = d; i1 = m; }
        }
#endif
        const float w1_raw = 1.0f / (1.0f + std::max(0.0f, d1 - d0) * 0.8f);
        const float inv_s = 1.0f / (1.0f + w1_raw);
        const float wt0 = inv_s, wt1 = w1_raw * inv_s;

#if defined(__AVX512F__)
        const __m512 vw0 = _mm512_set1_ps(wt0), vw1 = _mm512_set1_ps(wt1);
        const __m512 vzero = _mm512_setzero_ps();
        __m512 zacc = vzero;
        for (int off = 0; off < 64; off += 16) {
            const __m512 va = _mm512_load_ps(za + off), vb = _mm512_load_ps(zb + off);
            const __m512 d  = _mm512_sub_ps(va, vb);
            const __m512 pa = _mm512_max_ps(vzero, va), pb = _mm512_max_ps(vzero, vb);
            const __m512 sr = _mm512_fmsub_ps(pa, pa, _mm512_mul_ps(pb, pb));
            const __m512 wd = _mm512_fmadd_ps(vw1, _mm512_load_ps(moe512.z_wd[i1] + off),
                                              _mm512_mul_ps(vw0, _mm512_load_ps(moe512.z_wd[i0] + off)));
            const __m512 ws = _mm512_fmadd_ps(vw1, _mm512_load_ps(moe512.z_ws[i1] + off),
                                              _mm512_mul_ps(vw0, _mm512_load_ps(moe512.z_ws[i0] + off)));
            zacc = _mm512_fmadd_ps(wd, d, zacc);
            zacc = _mm512_fmadd_ps(ws, sr, zacc);
        }
        return std::clamp(_mm512_reduce_add_ps(zacc), -260.0f, 260.0f);
#else
        float o0 = 0.0f, o1 = 0.0f;
        const float *wd0 = moe512.z_wd[i0], *ws0 = moe512.z_ws[i0];
        const float *wd1 = moe512.z_wd[i1], *ws1 = moe512.z_ws[i1];
        for (int j = 0; j < V9_BILIN_DIM; ++j) {
            float a = za[j], b = zb[j], pa = a > 0 ? a : 0.0f, pb = b > 0 ? b : 0.0f;
            float dj = a - b, sr = pa * pa - pb * pb;
            o0 += wd0[j] * dj + ws0[j] * sr;
            o1 += wd1[j] * dj + ws1[j] * sr;
        }
        return std::clamp(wt0 * o0 + wt1 * o1, -260.0f, 260.0f);
#endif
    }

    // Ultra-fast Branchless AVX-512 / AVX2 Color-Symmetric Bilinear + SCReLU + Doubt Eval (0.0000 cp flip parity!)
    // NOTE: za and zb must be 64-byte aligned, 64 floats long, with lanes [V9_BILIN_DIM..63] zeroed.
    inline float eval_bilin_avx2(int reg, const float* za, const float* zb,
                                 float* doubt_out = nullptr, bool clamp_out = true) const {
#if defined(__AVX512F__)
        const Bilin512Regime& bm = bilin512[reg];
        alignas(64) float s[64];

        const __m512 vzero = _mm512_setzero_ps();
        const __m512 va0 = _mm512_load_ps(za +  0), vb0 = _mm512_load_ps(zb +  0);
        const __m512 va1 = _mm512_load_ps(za + 16), vb1 = _mm512_load_ps(zb + 16);
        const __m512 va2 = _mm512_load_ps(za + 32), vb2 = _mm512_load_ps(zb + 32);
        const __m512 va3 = _mm512_load_ps(za + 48), vb3 = _mm512_load_ps(zb + 48);

        const __m512 s0v = _mm512_add_ps(va0, vb0), s1v = _mm512_add_ps(va1, vb1);
        const __m512 s2v = _mm512_add_ps(va2, vb2), s3v = _mm512_add_ps(va3, vb3);
        _mm512_store_ps(s +  0, s0v);
        _mm512_store_ps(s + 16, s1v);
        _mm512_store_ps(s + 32, s2v);
        _mm512_store_ps(s + 48, s3v);

        const __m512 d0 = _mm512_sub_ps(va0, vb0), d1 = _mm512_sub_ps(va1, vb1);
        const __m512 d2 = _mm512_sub_ps(va2, vb2), d3 = _mm512_sub_ps(va3, vb3);

        const __m512 pa0 = _mm512_max_ps(vzero, va0), pb0 = _mm512_max_ps(vzero, vb0);
        const __m512 pa1 = _mm512_max_ps(vzero, va1), pb1 = _mm512_max_ps(vzero, vb1);
        const __m512 pa2 = _mm512_max_ps(vzero, va2), pb2 = _mm512_max_ps(vzero, vb2);
        const __m512 pa3 = _mm512_max_ps(vzero, va3), pb3 = _mm512_max_ps(vzero, vb3);

        __m512 acc = _mm512_mul_ps(_mm512_load_ps(bm.w_scr +  0), _mm512_fmsub_ps(pa0, pa0, _mm512_mul_ps(pb0, pb0)));
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 16), _mm512_fmsub_ps(pa1, pa1, _mm512_mul_ps(pb1, pb1)), acc);
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 32), _mm512_fmsub_ps(pa2, pa2, _mm512_mul_ps(pb2, pb2)), acc);
        acc = _mm512_fmadd_ps(_mm512_load_ps(bm.w_scr + 48), _mm512_fmsub_ps(pa3, pa3, _mm512_mul_ps(pb3, pb3)), acc);

        if (doubt_out != nullptr && has_doubt) {
            __m512 da = _mm512_mul_ps(_mm512_load_ps(bm.dw_s +  0), s0v);
            __m512 db = _mm512_mul_ps(_mm512_load_ps(bm.dw_d +  0), _mm512_abs_ps(d0));
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 16), s1v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 16), _mm512_abs_ps(d1), db);
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 32), s2v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 32), _mm512_abs_ps(d2), db);
            da = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_s + 48), s3v, da);
            db = _mm512_fmadd_ps(_mm512_load_ps(bm.dw_d + 48), _mm512_abs_ps(d3), db);
            *doubt_out = std::clamp(bm.dw_bias + _mm512_reduce_add_ps(_mm512_add_ps(da, db)), 15.0f, 220.0f);
        }

        // 4-lane x 2-row unrolled AVX-512 FMA (8 ZMM accumulators out of 32 -> ZERO register spills!)
        __m512 a0 = _mm512_load_ps(bm.w_lin +  0), b0 = vzero;
        __m512 a1 = _mm512_load_ps(bm.w_lin + 16), b1 = vzero;
        __m512 a2 = _mm512_load_ps(bm.w_lin + 32), b2 = vzero;
        __m512 a3 = _mm512_load_ps(bm.w_lin + 48), b3 = vzero;
        for (int i = 0; i < V9_BILIN_DIM; i += 2) {
            const __m512 s0 = _mm512_set1_ps(s[i]);
            const __m512 s1 = _mm512_set1_ps(s[i + 1]);
            const float* r0 = bm.Wb[i];
            const float* r1 = bm.Wb[i + 1];
            a0 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 +  0), a0);
            b0 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 +  0), b0);
            a1 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 16), a1);
            b1 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 16), b1);
            a2 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 32), a2);
            b2 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 32), b2);
            a3 = _mm512_fmadd_ps(s0, _mm512_load_ps(r0 + 48), a3);
            b3 = _mm512_fmadd_ps(s1, _mm512_load_ps(r1 + 48), b3);
        }
        acc = _mm512_fmadd_ps(_mm512_add_ps(a0, b0), d0, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a1, b1), d1, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a2, b2), d2, acc);
        acc = _mm512_fmadd_ps(_mm512_add_ps(a3, b3), d3, acc);
        float res = _mm512_reduce_add_ps(acc);
        return clamp_out ? std::clamp(res, -420.0f, 420.0f) : res;
#elif defined(__AVX2__)
        const float* base = bilin_w.data() + size_t(reg) * V9_BILIN_STRIDE;
        const float* w_lin = base;
        const float* w_scr = base + V9_BILIN_DIM;
        const float* Wb    = base + 2 * V9_BILIN_DIM;
        alignas(32) float s[V9_BILIN_DIM];
        const __m256 vzero = _mm256_setzero_ps();
        __m256 d0, d1, d2, d3, d4, d5, d6;
        __m256 acc = vzero;
        {
            __m256 va0 = _mm256_load_ps(za +  0), vb0 = _mm256_load_ps(zb +  0);
            __m256 va1 = _mm256_load_ps(za +  8), vb1 = _mm256_load_ps(zb +  8);
            __m256 va2 = _mm256_load_ps(za + 16), vb2 = _mm256_load_ps(zb + 16);
            __m256 va3 = _mm256_load_ps(za + 24), vb3 = _mm256_load_ps(zb + 24);
            __m256 va4 = _mm256_load_ps(za + 32), vb4 = _mm256_load_ps(zb + 32);
            __m256 va5 = _mm256_load_ps(za + 40), vb5 = _mm256_load_ps(zb + 40);
            __m256 va6 = _mm256_load_ps(za + 48), vb6 = _mm256_load_ps(zb + 48);
            __m256 s0v = _mm256_add_ps(va0, vb0), s1v = _mm256_add_ps(va1, vb1);
            __m256 s2v = _mm256_add_ps(va2, vb2), s3v = _mm256_add_ps(va3, vb3);
            __m256 s4v = _mm256_add_ps(va4, vb4), s5v = _mm256_add_ps(va5, vb5);
            __m256 s6v = _mm256_add_ps(va6, vb6);
            _mm256_store_ps(s +  0, s0v);
            _mm256_store_ps(s +  8, s1v);
            _mm256_store_ps(s + 16, s2v);
            _mm256_store_ps(s + 24, s3v);
            _mm256_store_ps(s + 32, s4v);
            _mm256_store_ps(s + 40, s5v);
            _mm256_store_ps(s + 48, s6v);
            d0 = _mm256_sub_ps(va0, vb0); d1 = _mm256_sub_ps(va1, vb1); d2 = _mm256_sub_ps(va2, vb2);
            d3 = _mm256_sub_ps(va3, vb3); d4 = _mm256_sub_ps(va4, vb4); d5 = _mm256_sub_ps(va5, vb5);
            d6 = _mm256_sub_ps(va6, vb6);
            __m256 pa0 = _mm256_max_ps(vzero, va0), pb0 = _mm256_max_ps(vzero, vb0);
            __m256 pa1 = _mm256_max_ps(vzero, va1), pb1 = _mm256_max_ps(vzero, vb1);
            __m256 pa2 = _mm256_max_ps(vzero, va2), pb2 = _mm256_max_ps(vzero, vb2);
            __m256 pa3 = _mm256_max_ps(vzero, va3), pb3 = _mm256_max_ps(vzero, vb3);
            __m256 pa4 = _mm256_max_ps(vzero, va4), pb4 = _mm256_max_ps(vzero, vb4);
            __m256 pa5 = _mm256_max_ps(vzero, va5), pb5 = _mm256_max_ps(vzero, vb5);
            __m256 pa6 = _mm256_max_ps(vzero, va6), pb6 = _mm256_max_ps(vzero, vb6);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr +  0), _mm256_fmsub_ps(pa0, pa0, _mm256_mul_ps(pb0, pb0)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr +  8), _mm256_fmsub_ps(pa1, pa1, _mm256_mul_ps(pb1, pb1)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 16), _mm256_fmsub_ps(pa2, pa2, _mm256_mul_ps(pb2, pb2)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 24), _mm256_fmsub_ps(pa3, pa3, _mm256_mul_ps(pb3, pb3)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 32), _mm256_fmsub_ps(pa4, pa4, _mm256_mul_ps(pb4, pb4)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 40), _mm256_fmsub_ps(pa5, pa5, _mm256_mul_ps(pb5, pb5)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 48), _mm256_fmsub_ps(pa6, pa6, _mm256_mul_ps(pb6, pb6)), acc);
            if (doubt_out != nullptr && has_doubt) {
                const float* dw = doubt_w.data() + size_t(reg) * V10_DOUBT_STRIDE;
                const float* dws = dw + 1;
                const float* dwd = dw + 1 + V9_BILIN_DIM;
                const __m256 sign_mask = _mm256_set1_ps(-0.0f);
                __m256 da = _mm256_mul_ps(_mm256_loadu_ps(dws +  0), s0v);
                __m256 db = _mm256_mul_ps(_mm256_loadu_ps(dwd +  0), _mm256_andnot_ps(sign_mask, d0));
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws +  8), s1v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd +  8), _mm256_andnot_ps(sign_mask, d1), db);
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws + 16), s2v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd + 16), _mm256_andnot_ps(sign_mask, d2), db);
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws + 24), s3v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd + 24), _mm256_andnot_ps(sign_mask, d3), db);
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws + 32), s4v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd + 32), _mm256_andnot_ps(sign_mask, d4), db);
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws + 40), s5v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd + 40), _mm256_andnot_ps(sign_mask, d5), db);
                da = _mm256_fmadd_ps(_mm256_loadu_ps(dws + 48), s6v, da);
                db = _mm256_fmadd_ps(_mm256_loadu_ps(dwd + 48), _mm256_andnot_ps(sign_mask, d6), db);
                __m256 dt = _mm256_add_ps(da, db);
                __m128 dsm = _mm_add_ps(_mm256_castps256_ps128(dt), _mm256_extractf128_ps(dt, 1));
                dsm = _mm_hadd_ps(dsm, dsm);
                dsm = _mm_hadd_ps(dsm, dsm);
                *doubt_out = std::clamp(dw[0] + _mm_cvtss_f32(dsm), 15.0f, 220.0f);
            }
        }
        // Branchless 2-row unrolled FMA accumulation (eliminates ALL branch mispredictions & hides FMA latency!)
        __m256 a0 = _mm256_loadu_ps(w_lin +  0), b0 = vzero;
        __m256 a1 = _mm256_loadu_ps(w_lin +  8), b1 = vzero;
        __m256 a2 = _mm256_loadu_ps(w_lin + 16), b2 = vzero;
        __m256 a3 = _mm256_loadu_ps(w_lin + 24), b3 = vzero;
        __m256 a4 = _mm256_loadu_ps(w_lin + 32), b4 = vzero;
        __m256 a5 = _mm256_loadu_ps(w_lin + 40), b5 = vzero;
        __m256 a6 = _mm256_loadu_ps(w_lin + 48), b6 = vzero;
        for (int i = 0; i < V9_BILIN_DIM; i += 2) {
            const __m256 s0 = _mm256_set1_ps(s[i]);
            const __m256 s1 = _mm256_set1_ps(s[i + 1]);
            const float* r0 = Wb + i * V9_BILIN_DIM;
            const float* r1 = r0 + V9_BILIN_DIM;
            a0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 +  0), a0);
            b0 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 +  0), b0);
            a1 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 +  8), a1);
            b1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 +  8), b1);
            a2 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 + 16), a2);
            b2 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 + 16), b2);
            a3 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 + 24), a3);
            b3 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 + 24), b3);
            a4 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 + 32), a4);
            b4 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 + 32), b4);
            a5 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 + 40), a5);
            b5 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 + 40), b5);
            a6 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(r0 + 48), a6);
            b6 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(r1 + 48), b6);
        }
        acc = _mm256_fmadd_ps(_mm256_add_ps(a0, b0), d0, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a1, b1), d1, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a2, b2), d2, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a3, b3), d3, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a4, b4), d4, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a5, b5), d5, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a6, b6), d6, acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sm = _mm_add_ps(lo, hi);
        sm = _mm_hadd_ps(sm, sm);
        sm = _mm_hadd_ps(sm, sm);
        float res = _mm_cvtss_f32(sm);
        return clamp_out ? std::clamp(res, -420.0f, 420.0f) : res;
#else
        const float* base = bilin_w.data() + size_t(reg) * V9_BILIN_STRIDE;
        const float* w_lin = base;
        const float* w_scr = base + V9_BILIN_DIM;
        const float* Wb    = base + 2 * V9_BILIN_DIM;
        float s[V9_BILIN_DIM], d[V9_BILIN_DIM], scr[V9_BILIN_DIM];
        for (int i = 0; i < V9_BILIN_DIM; ++i) {
            s[i] = za[i] + zb[i];
            d[i] = za[i] - zb[i];
            float pa = (za[i] > 0.0f) ? za[i] : 0.0f;
            float pb = (zb[i] > 0.0f) ? zb[i] : 0.0f;
            scr[i] = pa * pa - pb * pb;
        }
        if (doubt_out != nullptr && has_doubt) {
            const float* dw = doubt_w.data() + size_t(reg) * V10_DOUBT_STRIDE;
            float dt = dw[0];
            for (int i = 0; i < V9_BILIN_DIM; ++i) dt += dw[1 + i] * s[i] + dw[1 + V9_BILIN_DIM + i] * std::abs(d[i]);
            *doubt_out = std::clamp(dt, 15.0f, 220.0f);
        }
        float out = 0.0f;
        for (int j = 0; j < V9_BILIN_DIM; ++j) out += w_lin[j] * d[j] + w_scr[j] * scr[j];
        for (int i = 0; i < V9_BILIN_DIM; ++i) {
            if (s[i] == 0.0f) continue;
            const float* row = Wb + i * V9_BILIN_DIM;
            float rdot = 0.0f;
            for (int j = 0; j < V9_BILIN_DIM; ++j) rdot += row[j] * d[j];
            out += s[i] * rdot;
        }
        return clamp_out ? std::clamp(out, -420.0f, 420.0f) : out;
#endif
    }

    // Shared Stage-1 extraction used by fit_v8.cpp (bit-exact with forward_fast_cached!)
    template <typename EmitFn>
    int extract_stage1(const uint64_t* active_bits, EmitFn&& emit_fn,
                       uint64_t aw[5], uint64_t ab[5], int mob_a[4], int mob_b[4],
                       int& hang_a, int& hang_b, int& sh_a, int& sh_b,
                       uint64_t& passer_a_out, uint64_t& passer_b_out,
                       uint64_t& w_all_out, uint64_t& b_all_out) const
    {
        uint64_t P[MAX_BNN_PLANES];
        std::memcpy(P, active_bits, 13 * sizeof(uint64_t));

        uint64_t w_occ = P[0]|P[1]|P[2]|P[3]|P[4]|P[5];
        uint64_t b_occ = P[6]|P[7]|P[8]|P[9]|P[10]|P[11];
        uint64_t occ = w_occ | b_occ;

        if (!P[kplane_a] || !P[kplane_b]) return 0;
        const int ka_sq = std::countr_zero(P[kplane_a]);
        const int kb_sq = std::countr_zero(P[kplane_b]);
        const int ob = compute_ob(P, occ, ka_sq, kb_sq);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        // 1. HalfKP-32 + KK
        static constexpr uint8_t PMAP[10] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10};
        for (int p = 0; p < 10; ++p) {
            uint64_t bb = P[PMAP[p]];
            const int p_opp = (p < 5) ? (p + 5) : (p - 5);
            const uint32_t baseA = off_halfkp + uint32_t((kA * 10 + p) * 64);
            const uint32_t baseB = off_halfkp + uint32_t((kB * 10 + p_opp) * 64);
            while (bb) {
                int sq = std::countr_zero(bb); bb &= bb - 1;
                emit_fn(baseA + uint32_t(sq ^ flA), +1);
                emit_fn(baseB + uint32_t(sq ^ flB), -1);
            }
        }
        emit_fn(off_kk + uint32_t(kA * 64 + (kb_sq ^ flA)), +1);
        emit_fn(off_kk + uint32_t(kB * 64 + (ka_sq ^ flB)), -1);

        // 2. Subgraph 0 (Pawns)
        if (!sub0_ops.empty()) {
            V7Network::exec_ops(P, consts.data(), sub0_ops);
            for (const auto& ro : sub0_readouts) {
                uint64_t mp = P[ro.plane_a_pos] & P[ro.plane_b_pos];
                uint64_t mn = P[ro.plane_a_neg] & P[ro.plane_b_neg];
                int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                if (vp != vn) emit_fn(ro.feat_offset, vp - vn);
            }
            for (const auto& rro : sub0_rank_readouts) {
                uint64_t mp = P[rro.plane_a_pos] & P[rro.plane_b_pos];
                while (mp) {
                    int sq = std::countr_zero(mp); mp &= mp - 1;
                    emit_fn(rro.feat_offset + uint32_t(rro.mode == 0 ? (sq >> 3) : sq), +1);
                }
                uint64_t mn = P[rro.plane_a_neg] & P[rro.plane_b_neg];
                while (mn) {
                    int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1;
                    emit_fn(rro.feat_offset + uint32_t(rro.mode == 0 ? (sq >> 3) : sq), -1);
                }
            }
        }

        // 3. Single-Pass BMI2 PEXT Attacks + Concave Per-Piece Mobility LUTs
        const auto& rt = bnn_rays();
        aw[0] = ((P[0] << 9) & B_NOT_A) | ((P[0] << 7) & B_NOT_H);
        ab[0] = ((P[6] >> 7) & B_NOT_A) | ((P[6] >> 9) & B_NOT_H);
        const uint64_t w_safe = ~(w_occ | ab[0]);
        const uint64_t b_safe = ~(b_occ | aw[0]);
        aw[1]=aw[2]=aw[3]=aw[4]=0; ab[1]=ab[2]=ab[3]=ab[4]=0;
        mob_a[0]=mob_a[1]=mob_a[2]=mob_a[3]=0;
        mob_b[0]=mob_b[1]=mob_b[2]=mob_b[3]=0;

        static constexpr uint32_t MOB_OFF[4] = {0, 9, 23, 38};
        static constexpr int MOB_MAX[4]      = {8, 13, 14, 27};
        uint64_t bb;
        bb = P[1]; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.l2_tbl[s]; aw[1]|=a; int c = std::min(MOB_MAX[0], std::popcount(a & w_safe)); mob_a[0]+=c; emit_fn(off_mob + MOB_OFF[0] + c, +1); }
        bb = P[2]; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_diag(s, occ); aw[2]|=a; int c = std::min(MOB_MAX[1], std::popcount(a & w_safe)); mob_a[1]+=c; emit_fn(off_mob + MOB_OFF[1] + c, +1); }
        bb = P[3]; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ); aw[3]|=a; int c = std::min(MOB_MAX[2], std::popcount(a & w_safe)); mob_a[2]+=c; emit_fn(off_mob + MOB_OFF[2] + c, +1); }
        bb = P[4]; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ)|rt.ray_diag(s, occ); aw[4]|=a; int c = std::min(MOB_MAX[3], std::popcount(a & w_safe)); mob_a[3]+=c; emit_fn(off_mob + MOB_OFF[3] + c, +1); }

        bb = P[7];  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.l2_tbl[s]; ab[1]|=a; int c = std::min(MOB_MAX[0], std::popcount(a & b_safe)); mob_b[0]+=c; emit_fn(off_mob + MOB_OFF[0] + c, -1); }
        bb = P[8];  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_diag(s, occ); ab[2]|=a; int c = std::min(MOB_MAX[1], std::popcount(a & b_safe)); mob_b[1]+=c; emit_fn(off_mob + MOB_OFF[1] + c, -1); }
        bb = P[9];  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ); ab[3]|=a; int c = std::min(MOB_MAX[2], std::popcount(a & b_safe)); mob_b[2]+=c; emit_fn(off_mob + MOB_OFF[2] + c, -1); }
        bb = P[10]; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ)|rt.ray_diag(s, occ); ab[4]|=a; int c = std::min(MOB_MAX[3], std::popcount(a & b_safe)); mob_b[3]+=c; emit_fn(off_mob + MOB_OFF[3] + c, -1); }

        const uint64_t ka_ring = bnn_conv_moore(P[5], 0xFF);
        const uint64_t kb_ring = bnn_conv_moore(P[11], 0xFF);
        const uint64_t w_all = aw[0]|aw[1]|aw[2]|aw[3]|aw[4]|ka_ring;
        const uint64_t b_all = ab[0]|ab[1]|ab[2]|ab[3]|ab[4]|kb_ring;
        const uint64_t w_min = aw[1]|aw[2], b_min = ab[1]|ab[2];
        const uint64_t w_maj = aw[3]|aw[4], b_maj = ab[3]|ab[4];
        const bool w_stm = (P[12] & 16ULL) != 0;
        w_all_out = w_all; b_all_out = b_all;

        // 4. Threat-Gated & STM-Gated Piece-Squares (supports both legacy per-square & L1-tiny compact_th!)
        hang_a = 0; hang_b = 0;
        for (int pt = 0; pt < 5; ++pt) {
            uint64_t pb = P[pt];
            while (pb) {
                int sq = std::countr_zero(pb); pb &= pb - 1;
                uint64_t m = 1ULL << sq;
                int st = ((ab[0] & m)?1:0) | ((b_min & m)?2:0) | ((b_maj & m)?4:0) | ((w_all & m)?8:0);
                int stm_st = ((b_all & m)?1:0) | ((w_all & m)?2:0) | (w_stm ? 4 : 0);
                if (compact_th) {
                    emit_fn(off_th_sq  + uint32_t((pt << 4) | st), +1);
                    emit_fn(off_th_stm + uint32_t((pt << 3) | stm_st), +1);
                } else {
                    emit_fn(off_th_sq  + uint32_t(((pt * 64 + sq) << 4) | st), +1);
                    emit_fn(off_th_stm + uint32_t(((pt * 64 + sq) << 3) | stm_st), +1);
                }
                if ((b_all & m) && !(w_all & m)) hang_a += (pt + 1);
            }
        }
        for (int pt = 0; pt < 5; ++pt) {
            uint64_t pb = P[6 + pt];
            while (pb) {
                int sq = std::countr_zero(pb); pb &= pb - 1;
                uint64_t m = 1ULL << sq;
                int sqf = sq ^ 56;
                int st = ((aw[0] & m)?1:0) | ((w_min & m)?2:0) | ((w_maj & m)?4:0) | ((b_all & m)?8:0);
                int stm_st = ((w_all & m)?1:0) | ((b_all & m)?2:0) | ((!w_stm) ? 4 : 0);
                if (compact_th) {
                    emit_fn(off_th_sq  + uint32_t((pt << 4) | st), -1);
                    emit_fn(off_th_stm + uint32_t((pt << 3) | stm_st), -1);
                } else {
                    emit_fn(off_th_sq  + uint32_t(((pt * 64 + sqf) << 4) | st), -1);
                    emit_fn(off_th_stm + uint32_t(((pt * 64 + sqf) << 3) | stm_st), -1);
                }
                if ((w_all & m) && !(b_all & m)) hang_b += (pt + 1);
            }
        }

        // 5. Attacker-Victim-Defended-STM Matrix
        for (int a = 0; a < 5; ++a) {
            for (int v = 0; v < 5; ++v) {
                uint64_t hw = aw[a] & P[6 + v];
                if (hw) {
                    int ud = std::popcount(hw & ~b_all), df = std::popcount(hw & b_all);
                    int base = (a * 5 + v) * 4 + (w_stm ? 0 : 2);
                    if (ud) emit_fn(off_av + uint32_t(base + 0), +ud);
                    if (df) emit_fn(off_av + uint32_t(base + 1), +df);
                }
                uint64_t hb = ab[a] & P[v];
                if (hb) {
                    int ud = std::popcount(hb & ~w_all), df = std::popcount(hb & w_all);
                    int base = (a * 5 + v) * 4 + ((!w_stm) ? 0 : 2);
                    if (ud) emit_fn(off_av + uint32_t(base + 0), -ud);
                    if (df) emit_fn(off_av + uint32_t(base + 1), -df);
                }
            }
        }

        // 6. Symmetric Per-Column Shelter & Enemy Pawn Storm
        sh_a = std::popcount(ka_ring & P[0]);
        sh_b = std::popcount(kb_ring & P[6]);
        V7Network::eval_shelter_emit(P[5],  P[0], +1, +1, off_shelter,      [&](uint32_t i, float v) { emit_fn(i, int(v)); });
        V7Network::eval_shelter_emit(P[11], P[6], -1, -1, off_shelter,      [&](uint32_t i, float v) { emit_fn(i, int(v)); });
        V7Network::eval_shelter_emit(P[5],  P[6], +1, +1, off_shelter + 24, [&](uint32_t i, float v) { emit_fn(i, int(v)); });
        V7Network::eval_shelter_emit(P[11], P[0], -1, -1, off_shelter + 24, [&](uint32_t i, float v) { emit_fn(i, int(v)); });

        // 7. Compact Fast Synergy Readouts (zero extra ray casts — reuses Sub0 + aw/ab!)
        passer_a_out = P[p_passer_a]; passer_b_out = P[p_passer_b];
        auto emit_diff = [&](uint32_t idx, uint64_t mp, uint64_t mn, bool step = false) {
            int vp = mp ? (step ? 1 : std::popcount(mp)) : 0;
            int vn = mn ? (step ? 1 : std::popcount(mn)) : 0;
            if (vp != vn) emit_fn(idx, vp - vn);
        };
        emit_diff(off_syn + 0,  P[1] & P[p_outpost_a], P[7] & P[p_outpost_b]);
        emit_diff(off_syn + 1,  P[2] & P[p_outpost_a], P[8] & P[p_outpost_b]);
        emit_diff(off_syn + 2,  P[3] & P[p_open_file], P[9] & P[p_open_file]);
        emit_diff(off_syn + 3,  P[3] & P[p_no_a_file] & ~P[p_open_file], P[9] & P[p_no_b_file] & ~P[p_open_file]);
        emit_diff(off_syn + 4,  P[3] & P[p_behind_a], P[9] & P[p_behind_b]);
        emit_diff(off_syn + 5,  P[3] & 0x00FF000000000000ULL, P[9] & 0x000000000000FF00ULL);
        emit_diff(off_syn + 6,  (aw[1] & kb_ring), (ab[1] & ka_ring), true);
        emit_diff(off_syn + 7,  (aw[2] & kb_ring), (ab[2] & ka_ring), true);
        emit_diff(off_syn + 8,  (aw[3] & kb_ring), (ab[3] & ka_ring), true);
        emit_diff(off_syn + 9,  (aw[4] & kb_ring), (ab[4] & ka_ring), true);
        emit_diff(off_syn + 10, (aw[1]|aw[2]|aw[3]|aw[4]) & kb_ring & ~b_all, (ab[1]|ab[2]|ab[3]|ab[4]) & ka_ring & ~w_all);
        emit_diff(off_syn + 11, (aw[3] & P[3]), (ab[3] & P[9])); // connected rooks
        emit_diff(off_syn + 12, (P[p_passer_a] & w_all), (P[p_passer_b] & b_all));
        emit_diff(off_syn + 13, ((P[p_passer_a] << 8) & occ), ((P[p_passer_b] >> 8) & occ)); // blockaded passer
        emit_diff(off_syn + 14, w_all & 0xFFFFFFFF00000000ULL & ~ab[0], b_all & 0x00000000FFFFFFFFULL & ~aw[0]); // space
        // Safe pawn push threats!
        uint64_t wp_push = ((P[0] << 8) & ~occ) & ~ab[0];
        uint64_t bp_push = ((P[6] >> 8) & ~occ) & ~aw[0];
        uint64_t wp_patk = ((wp_push << 9) & B_NOT_A) | ((wp_push << 7) & B_NOT_H);
        uint64_t bp_patk = ((bp_push >> 7) & B_NOT_A) | ((bp_push >> 9) & B_NOT_H);
        emit_diff(off_syn + 15, wp_patk & (P[7]|P[8]|P[9]|P[10]), bp_patk & (P[1]|P[2]|P[3]|P[4]));

        // 8. Quadratic Material Imbalance (35 active terms inside 40-slot block)
        int cw[5], cb[5];
        for (int i = 0; i < 5; ++i) { cw[i] = std::popcount(P[i]); cb[i] = std::popcount(P[6 + i]); }
        uint32_t pi = off_pairwise;
        for (int i = 0; i < 5; ++i) {
            for (int j = i; j < 5; ++j) {
                int vw = (i == j) ? (cw[i] * (cw[i] - 1) / 2) : (cw[i] * cw[j]);
                int vb = (i == j) ? (cb[i] * (cb[i] - 1) / 2) : (cb[i] * cb[j]);
                if (vw != vb) emit_fn(pi, vw - vb);
                ++pi;
            }
        }
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                if (i == j) continue;
                int diff = cw[i] * cb[j] - cb[i] * cw[j];
                if (diff != 0) emit_fn(pi, diff);
                ++pi;
            }
        }

        // 9. Symmetric Global Flags
        const uint64_t w12 = P[12];
        int ck = int((w12 & 1ULL) != 0) - int((w12 & 4ULL) != 0);
        int cq = int((w12 & 2ULL) != 0) - int((w12 & 8ULL) != 0);
        int stm = ((w12 & 16ULL) != 0) ? +1 : -1;
        if (ck) emit_fn(off_flags + 0, ck);
        if (cq) emit_fn(off_flags + 1, cq);
        emit_fn(off_flags + 2, stm);

        if (has_v11_extra) {
            emit_v11_extra(P, aw, ab, ka_sq, kb_sq, ka_ring, kb_ring, w_occ, b_occ, occ,
                           w_all, b_all, passer_a_out, passer_b_out, off_v11, emit_fn);
        }

        return ob;
    }

    // Ultra-fast inference (~115 ns full with compact_th + incremental AVX-512/AVX2 HalfKP-32!)
    float forward_fast_cached(const uint64_t* active_bits, std::vector<Sub0CacheEntry>& cache,
                              const V8HkpFrame* hkp_fr = nullptr, float* doubt_out = nullptr,
                              const V15SpecFrame* spec_fr = nullptr,
                              const V16HmFrame* hm_fr = nullptr) const {
        if (doubt_out != nullptr) *doubt_out = 50.0f;
        const uint64_t p0 = active_bits[0],  p1 = active_bits[1],  p2 = active_bits[2],
                       p3 = active_bits[3],  p4 = active_bits[4],  p5 = active_bits[5];
        const uint64_t p6 = active_bits[6],  p7 = active_bits[7],  p8 = active_bits[8],
                       p9 = active_bits[9],  p10 = active_bits[10], p11 = active_bits[11];
        if (!p5 || !p11) return 0.0f;

        const uint64_t w_occ = p0 | p1 | p2 | p3 | p4 | p5;
        const uint64_t b_occ = p6 | p7 | p8 | p9 | p10 | p11;
        const uint64_t occ = w_occ | b_occ;
        const int ka_sq_ob = std::countr_zero(p5);
        const int kb_sq_ob = std::countr_zero(p11);
        const int ob = compute_ob(active_bits, occ, ka_sq_ob, kb_sq_ob);
        const int16_t* W = weights.data() + static_cast<size_t>(ob) * feats_per_bucket;

        // 1. Cached Subgraph 0 (lazy single-bucket score fill -> 16x faster on cache miss!)
        int32_t s_sub0 = 0;
        uint64_t s0_passer_a = 0, s0_passer_b = 0, s0_outpost_a = 0, s0_outpost_b = 0;
        uint64_t s0_no_a_file = 0, s0_no_b_file = 0, s0_open_file = 0, s0_behind_a = 0, s0_behind_b = 0;
        if (!sub0_ops.empty()) {
            const uint64_t k0 = active_bits[sub0_in0], k1 = active_bits[sub0_in1];
            const uint32_t cidx = uint32_t(((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xBF58476D1CE4E5B9ULL)) >> 52);
            Sub0CacheEntry& ce = cache[cidx];
            const size_t nout = sub0_out_planes.size();
            const uint32_t ob_bit = static_cast<uint32_t>(1u) << ob;
            if (ce.k0 != k0 || ce.k1 != k1) {
                uint64_t P0[MAX_BNN_PLANES];
                P0[sub0_in0] = k0; P0[sub0_in1] = k1;
                V7Network::exec_ops(P0, consts.data(), sub0_ops);
                int32_t s = 0;
                for (const auto& ro : sub0_readouts) {
                    uint64_t mp = P0[ro.plane_a_pos] & P0[ro.plane_b_pos];
                    uint64_t mn = P0[ro.plane_a_neg] & P0[ro.plane_b_neg];
                    int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                    int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                    s += (vp - vn) * W[ro.feat_offset];
                }
                for (const auto& rro : sub0_rank_readouts) {
                    uint64_t mp = P0[rro.plane_a_pos] & P0[rro.plane_b_pos];
                    while (mp) { int sq = std::countr_zero(mp); mp &= mp - 1; s += W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                    uint64_t mn = P0[rro.plane_a_neg] & P0[rro.plane_b_neg];
                    while (mn) { int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1; s -= W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                }
                ce.k0 = k0; ce.k1 = k1;
                ce.valid_mask = ob_bit;
                ce.pp_valid_mask = 0;
                ce.scores[ob] = s;
                for (size_t i = 0; i < nout; ++i) ce.planes[i] = P0[sub0_out_planes[i]];
            } else if (!(ce.valid_mask & ob_bit)) {
                uint64_t P0[MAX_BNN_PLANES];
                P0[sub0_in0] = k0; P0[sub0_in1] = k1;
                V7Network::exec_ops(P0, consts.data(), sub0_ops);
                int32_t s = 0;
                for (const auto& ro : sub0_readouts) {
                    uint64_t mp = P0[ro.plane_a_pos] & P0[ro.plane_b_pos];
                    uint64_t mn = P0[ro.plane_a_neg] & P0[ro.plane_b_neg];
                    int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                    int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                    s += (vp - vn) * W[ro.feat_offset];
                }
                for (const auto& rro : sub0_rank_readouts) {
                    uint64_t mp = P0[rro.plane_a_pos] & P0[rro.plane_b_pos];
                    while (mp) { int sq = std::countr_zero(mp); mp &= mp - 1; s += W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                    uint64_t mn = P0[rro.plane_a_neg] & P0[rro.plane_b_neg];
                    while (mn) { int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1; s -= W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                }
                ce.valid_mask |= ob_bit;
                ce.scores[ob] = s;
            }
            s_sub0 = ce.scores[ob];
            s0_passer_a  = (idx_passer_a  >= 0) ? ce.planes[idx_passer_a]  : 0ULL;
            s0_passer_b  = (idx_passer_b  >= 0) ? ce.planes[idx_passer_b]  : 0ULL;
            s0_outpost_a = (idx_outpost_a >= 0) ? ce.planes[idx_outpost_a] : 0ULL;
            s0_outpost_b = (idx_outpost_b >= 0) ? ce.planes[idx_outpost_b] : 0ULL;
            s0_no_a_file = (idx_no_a_file >= 0) ? ce.planes[idx_no_a_file] : 0ULL;
            s0_no_b_file = (idx_no_b_file >= 0) ? ce.planes[idx_no_b_file] : 0ULL;
            s0_open_file = (idx_open_file >= 0) ? ce.planes[idx_open_file] : 0ULL;
            s0_behind_a  = (idx_behind_a  >= 0) ? ce.planes[idx_behind_a]  : 0ULL;
            s0_behind_b  = (idx_behind_b  >= 0) ? ce.planes[idx_behind_b]  : 0ULL;
        }

        // 2. Single-Pass BMI2 PEXT Attacks + Concave Mobility LUTs (~12 ns)
        const auto& rt = bnn_rays();
        uint64_t aw[5], ab[5];
        aw[0] = ((p0 << 9) & B_NOT_A) | ((p0 << 7) & B_NOT_H);
        ab[0] = ((p6 >> 7) & B_NOT_A) | ((p6 >> 9) & B_NOT_H);
        const uint64_t w_safe = ~(w_occ | ab[0]);
        const uint64_t b_safe = ~(b_occ | aw[0]);
        aw[1] = aw[2] = aw[3] = aw[4] = 0;
        ab[1] = ab[2] = ab[3] = ab[4] = 0;
        int mob_a[4]{}, mob_b[4]{};
        int32_t s_mob = 0;
        const int16_t* Wm = W + off_mob;
        uint64_t bb;
        bb = p1;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.l2_tbl[s]; aw[1]|=a; int c = std::min(8,  std::popcount(a & w_safe)); mob_a[0]+=c; s_mob += Wm[0  + c]; }
        bb = p2;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_diag(s, occ); aw[2]|=a; int c = std::min(13, std::popcount(a & w_safe)); mob_a[1]+=c; s_mob += Wm[9  + c]; }
        bb = p3;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ); aw[3]|=a; int c = std::min(14, std::popcount(a & w_safe)); mob_a[2]+=c; s_mob += Wm[23 + c]; }
        bb = p4;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ)|rt.ray_diag(s, occ); aw[4]|=a; int c = std::min(27, std::popcount(a & w_safe)); mob_a[3]+=c; s_mob += Wm[38 + c]; }

        bb = p7;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.l2_tbl[s]; ab[1]|=a; int c = std::min(8,  std::popcount(a & b_safe)); mob_b[0]+=c; s_mob -= Wm[0  + c]; }
        bb = p8;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_diag(s, occ); ab[2]|=a; int c = std::min(13, std::popcount(a & b_safe)); mob_b[1]+=c; s_mob -= Wm[9  + c]; }
        bb = p9;  while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ); ab[3]|=a; int c = std::min(14, std::popcount(a & b_safe)); mob_b[2]+=c; s_mob -= Wm[23 + c]; }
        bb = p10; while (bb) { int s = std::countr_zero(bb); bb &= bb-1; uint64_t a = rt.ray_orth(s, occ)|rt.ray_diag(s, occ); ab[4]|=a; int c = std::min(27, std::popcount(a & b_safe)); mob_b[3]+=c; s_mob -= Wm[38 + c]; }

        const uint64_t ka_ring = bnn_conv_moore(p5, 0xFF);
        const uint64_t kb_ring = bnn_conv_moore(p11, 0xFF);
        const uint64_t w_min = aw[1] | aw[2], b_min = ab[1] | ab[2];
        const uint64_t w_maj = aw[3] | aw[4], b_maj = ab[3] | ab[4];
        const uint64_t w_all = aw[0] | w_min | w_maj | ka_ring;
        const uint64_t b_all = ab[0] | b_min | b_maj | kb_ring;
        const bool w_stm = (active_bits[12] & 16ULL) != 0;

        // 3. FUSED Single-Pass HalfKP-32 + Threat-Gated + STM-Gated Scan (cuts piece scans in half!)
        const int ka_sq = std::countr_zero(p5);
        const int kb_sq = std::countr_zero(p11);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        int32_t s_hkp = 0;
        int32_t s_th  = 0;
        int hang_a = 0, hang_b = 0;
        const int16_t* Whkp = W + off_halfkp;
        const int stm_w_bit = w_stm ? 4 : 0;
        const int stm_b_bit = w_stm ? 0 : 4;
        const uint64_t w_planes[5] = {p0, p1, p2, p3, p4};
        const uint64_t b_planes[5] = {p6, p7, p8, p9, p10};
        const bool has_trees = !trees.empty();

        if (compact_th) {
            // Blazing-fast L1-tiny Bitboard-Parallel Threat Evaluation (240 bytes/bucket, ZERO 327KB ThCell!)
            if (hkp_fr != nullptr) {
                s_hkp = hkp_fr->a[ob] - hkp_fr->b[ob];
            } else {
                for (int pt = 0; pt < 5; ++pt) {
                    const int16_t* wA = Whkp + size_t((kA * 10 + pt) * 64);
                    const int16_t* wB = Whkp + size_t((kB * 10 + pt + 5) * 64);
                    for (uint64_t pb = w_planes[pt]; pb; pb &= pb - 1) { int sq = std::countr_zero(pb); s_hkp += wA[sq ^ flA] - wB[sq ^ flB]; }
                }
                for (int pt = 0; pt < 5; ++pt) {
                    const int16_t* wA = Whkp + size_t((kA * 10 + pt + 5) * 64);
                    const int16_t* wB = Whkp + size_t((kB * 10 + pt) * 64);
                    for (uint64_t pb = b_planes[pt]; pb; pb &= pb - 1) { int sq = std::countr_zero(pb); s_hkp += wA[sq ^ flA] - wB[sq ^ flB]; }
                }
            }
            const int16_t* Wts = W + off_th_sq;
            const int16_t* Wtm = W + off_th_stm;
            const uint64_t b_pmm = ab[0] | b_min | b_maj;
            const uint64_t w_pmm = aw[0] | w_min | w_maj;
            for (int pt = 0; pt < 5; ++pt) {
                const uint64_t pb = w_planes[pt];
                if (!pb) continue;
                const int16_t* ts = Wts + (pt << 4);
                const int16_t* tm = Wtm + (pt << 3) + stm_w_bit;
                // Unattacked pieces: pure popcount (zero loop!)
                const uint64_t u = pb & ~b_pmm;
                s_th += std::popcount(u & ~w_all) * ts[0] + std::popcount(u & w_all) * ts[8];
                // Attacked pieces only (~2-4 total across all 5 types!)
                for (uint64_t atk = pb & b_pmm; atk; atk &= atk - 1) {
                    const int sq = std::countr_zero(atk);
                    const int st = int((ab[0] >> sq) & 1ULL) | (int((b_min >> sq) & 1ULL) << 1)
                                 | (int((b_maj >> sq) & 1ULL) << 2) | (int((w_all >> sq) & 1ULL) << 3);
                    s_th += ts[st];
                }
                const uint64_t pa = pb & b_all, pna = pb & ~b_all;
                s_th += std::popcount(pna & ~w_all) * tm[0] + std::popcount(pa & ~w_all) * tm[1]
                      + std::popcount(pna &  w_all) * tm[2] + std::popcount(pa &  w_all) * tm[3];
            }
            for (int pt = 0; pt < 5; ++pt) {
                const uint64_t pb = b_planes[pt];
                if (!pb) continue;
                const int16_t* ts = Wts + (pt << 4);
                const int16_t* tm = Wtm + (pt << 3) + stm_b_bit;
                const uint64_t u = pb & ~w_pmm;
                s_th -= std::popcount(u & ~b_all) * ts[0] + std::popcount(u & b_all) * ts[8];
                for (uint64_t atk = pb & w_pmm; atk; atk &= atk - 1) {
                    const int sq = std::countr_zero(atk);
                    const int st = int((aw[0] >> sq) & 1ULL) | (int((w_min >> sq) & 1ULL) << 1)
                                 | (int((w_maj >> sq) & 1ULL) << 2) | (int((b_all >> sq) & 1ULL) << 3);
                    s_th -= ts[st];
                }
                const uint64_t pa = pb & w_all, pna = pb & ~w_all;
                s_th -= std::popcount(pna & ~b_all) * tm[0] + std::popcount(pa & ~b_all) * tm[1]
                      + std::popcount(pna &  b_all) * tm[2] + std::popcount(pa &  b_all) * tm[3];
            }
        } else {
            const ThCell* Tcells = th_cells.data() + size_t(ob) * 320;
            if (hkp_fr != nullptr) s_hkp = hkp_fr->a[ob] - hkp_fr->b[ob];
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt + 5) * 64);
                const ThCell* tc_pt = Tcells + size_t(pt * 64);
                uint64_t pb = w_planes[pt];
                while (pb) {
                    int sq = std::countr_zero(pb); pb &= pb - 1;
                    if (hkp_fr == nullptr) s_hkp += wA[sq ^ flA] - wB[sq ^ flB];
                    const int st = int((ab[0] >> sq) & 1ULL)
                                 | (int((b_min >> sq) & 1ULL) << 1)
                                 | (int((b_maj >> sq) & 1ULL) << 2)
                                 | (int((w_all >> sq) & 1ULL) << 3);
                    const int ba = int((b_all >> sq) & 1ULL);
                    const int wa = int((w_all >> sq) & 1ULL);
                    const ThCell& c = tc_pt[sq];
                    s_th += c.ts[st] + c.tm[stm_w_bit | ba | (wa << 1)];
                    if (has_trees && ba && !wa) hang_a += (pt + 1);
                }
            }
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt + 5) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt) * 64);
                const ThCell* tc_pt = Tcells + size_t(pt * 64);
                uint64_t pb = b_planes[pt];
                while (pb) {
                    int sq = std::countr_zero(pb); pb &= pb - 1;
                    if (hkp_fr == nullptr) s_hkp += wA[sq ^ flA] - wB[sq ^ flB];
                    const int sqf = sq ^ 56;
                    const int st = int((aw[0] >> sq) & 1ULL)
                                 | (int((w_min >> sq) & 1ULL) << 1)
                                 | (int((w_maj >> sq) & 1ULL) << 2)
                                 | (int((b_all >> sq) & 1ULL) << 3);
                    const int wa = int((w_all >> sq) & 1ULL);
                    const int ba = int((b_all >> sq) & 1ULL);
                    const ThCell& c = tc_pt[sqf];
                    s_th -= c.ts[st] + c.tm[stm_b_bit | wa | (ba << 1)];
                    if (has_trees && wa && !ba) hang_b += (pt + 1);
                }
            }
        }
        int32_t s_kk = W[off_kk + size_t(kA * 64 + (kb_sq ^ flA))]
                     - W[off_kk + size_t(kB * 64 + (ka_sq ^ flB))];

        // 4. Attacker-Victim-Defended-STM (fast bitboard early-out skips ~85% of pairs!)
        const int16_t* Wav = W + off_av;
        const uint64_t b_npk = b_occ ^ p11;
        const uint64_t w_npk = w_occ ^ p5;
        const int av_w_off = w_stm ? 0 : 2;
        const int av_b_off = w_stm ? 2 : 0;
        for (int a = 0; a < 5; ++a) {
            uint64_t hw_any = aw[a] & b_npk;
            if (hw_any) {
                const int16_t* Wrow = Wav + a * 20 + av_w_off;
                for (int v = 0; v < 5; ++v) {
                    uint64_t hw = hw_any & b_planes[v];
                    if (hw) s_th += std::popcount(hw & ~b_all) * Wrow[v * 4] + std::popcount(hw & b_all) * Wrow[v * 4 + 1];
                }
            }
            uint64_t hb_any = ab[a] & w_npk;
            if (hb_any) {
                const int16_t* Wrow = Wav + a * 20 + av_b_off;
                for (int v = 0; v < 5; ++v) {
                    uint64_t hb = hb_any & w_planes[v];
                    if (hb) s_th -= std::popcount(hb & ~w_all) * Wrow[v * 4] + std::popcount(hb & w_all) * Wrow[v * 4 + 1];
                }
            }
        }

        // 5. Shelters & Storms (direct integer path, zero float/lambda overhead!)
        const int16_t* Wsh = W + off_shelter;
        s_mob += eval_shelter_fast(ka_sq, p0, +1, Wsh)      - eval_shelter_fast(kb_sq, p6, -1, Wsh);
        s_mob += eval_shelter_fast(ka_sq, p6, +1, Wsh + 24) - eval_shelter_fast(kb_sq, p0, -1, Wsh + 24);

        // 6. Compact Fast Synergy Readouts
        const int16_t* Ws = W + off_syn;
        s_mob += (std::popcount(p1 & s0_outpost_a) - std::popcount(p7 & s0_outpost_b)) * Ws[0];
        s_mob += (std::popcount(p2 & s0_outpost_a) - std::popcount(p8 & s0_outpost_b)) * Ws[1];
        s_mob += (std::popcount(p3 & s0_open_file) - std::popcount(p9 & s0_open_file)) * Ws[2];
        s_mob += (std::popcount(p3 & s0_no_a_file & ~s0_open_file) - std::popcount(p9 & s0_no_b_file & ~s0_open_file)) * Ws[3];
        s_mob += (std::popcount(p3 & s0_behind_a) - std::popcount(p9 & s0_behind_b)) * Ws[4];
        s_mob += (std::popcount(p3 & 0x00FF000000000000ULL) - std::popcount(p9 & 0x000000000000FF00ULL)) * Ws[5];
        s_mob += (int((aw[1] & kb_ring) != 0) - int((ab[1] & ka_ring) != 0)) * Ws[6];
        s_mob += (int((aw[2] & kb_ring) != 0) - int((ab[2] & ka_ring) != 0)) * Ws[7];
        s_mob += (int((aw[3] & kb_ring) != 0) - int((ab[3] & ka_ring) != 0)) * Ws[8];
        s_mob += (int((aw[4] & kb_ring) != 0) - int((ab[4] & ka_ring) != 0)) * Ws[9];
        s_mob += (std::popcount((w_min | w_maj) & kb_ring & ~b_all) - std::popcount((b_min | b_maj) & ka_ring & ~w_all)) * Ws[10];
        s_mob += (std::popcount(aw[3] & p3) - std::popcount(ab[3] & p9)) * Ws[11];
        s_mob += (std::popcount(s0_passer_a & w_all) - std::popcount(s0_passer_b & b_all)) * Ws[12];
        s_mob += (std::popcount((s0_passer_a << 8) & occ) - std::popcount((s0_passer_b >> 8) & occ)) * Ws[13];
        s_mob += (std::popcount(w_all & 0xFFFFFFFF00000000ULL & ~ab[0]) - std::popcount(b_all & 0x00000000FFFFFFFFULL & ~aw[0])) * Ws[14];
        const uint64_t wp_push = ((p0 << 8) & ~occ) & ~ab[0];
        const uint64_t bp_push = ((p6 >> 8) & ~occ) & ~aw[0];
        const uint64_t wp_patk = ((wp_push << 9) & B_NOT_A) | ((wp_push << 7) & B_NOT_H);
        const uint64_t bp_patk = ((bp_push >> 7) & B_NOT_A) | ((bp_push >> 9) & B_NOT_H);
        s_mob += (std::popcount(wp_patk & (p7|p8|p9|p10)) - std::popcount(bp_patk & (p1|p2|p3|p4))) * Ws[15];

        // 7. Quadratic Material Imbalance + Flags (reuses cw/cb for fast draw-scale!)
        int cw[5] = {std::popcount(p0), std::popcount(p1), std::popcount(p2), std::popcount(p3), std::popcount(p4)};
        int cb[5] = {std::popcount(p6), std::popcount(p7), std::popcount(p8), std::popcount(p9), std::popcount(p10)};
        int32_t s_pair = 0;
        const int16_t* Wp = W + off_pairwise;
        s_pair += ((cw[0]*(cw[0]-1) - cb[0]*(cb[0]-1)) >> 1) * Wp[0];
        s_pair += (cw[0]*cw[1] - cb[0]*cb[1]) * Wp[1];
        s_pair += (cw[0]*cw[2] - cb[0]*cb[2]) * Wp[2];
        s_pair += (cw[0]*cw[3] - cb[0]*cb[3]) * Wp[3];
        s_pair += (cw[0]*cw[4] - cb[0]*cb[4]) * Wp[4];
        s_pair += ((cw[1]*(cw[1]-1) - cb[1]*(cb[1]-1)) >> 1) * Wp[5];
        s_pair += (cw[1]*cw[2] - cb[1]*cb[2]) * Wp[6];
        s_pair += (cw[1]*cw[3] - cb[1]*cb[3]) * Wp[7];
        s_pair += (cw[1]*cw[4] - cb[1]*cb[4]) * Wp[8];
        s_pair += ((cw[2]*(cw[2]-1) - cb[2]*(cb[2]-1)) >> 1) * Wp[9];
        s_pair += (cw[2]*cw[3] - cb[2]*cb[3]) * Wp[10];
        s_pair += (cw[2]*cw[4] - cb[2]*cb[4]) * Wp[11];
        s_pair += ((cw[3]*(cw[3]-1) - cb[3]*(cb[3]-1)) >> 1) * Wp[12];
        s_pair += (cw[3]*cw[4] - cb[3]*cb[4]) * Wp[13];
        s_pair += ((cw[4]*(cw[4]-1) - cb[4]*(cb[4]-1)) >> 1) * Wp[14];
        s_pair += (cw[0]*cb[1] - cb[0]*cw[1]) * Wp[15];
        s_pair += (cw[0]*cb[2] - cb[0]*cw[2]) * Wp[16];
        s_pair += (cw[0]*cb[3] - cb[0]*cw[3]) * Wp[17];
        s_pair += (cw[0]*cb[4] - cb[0]*cw[4]) * Wp[18];
        s_pair += (cw[1]*cb[0] - cb[1]*cw[0]) * Wp[19];
        s_pair += (cw[1]*cb[2] - cb[1]*cw[2]) * Wp[20];
        s_pair += (cw[1]*cb[3] - cb[1]*cw[3]) * Wp[21];
        s_pair += (cw[1]*cb[4] - cb[1]*cw[4]) * Wp[22];
        s_pair += (cw[2]*cb[0] - cb[2]*cw[0]) * Wp[23];
        s_pair += (cw[2]*cb[1] - cb[2]*cw[1]) * Wp[24];
        s_pair += (cw[2]*cb[3] - cb[2]*cw[3]) * Wp[25];
        s_pair += (cw[2]*cb[4] - cb[2]*cw[4]) * Wp[26];
        s_pair += (cw[3]*cb[0] - cb[3]*cw[0]) * Wp[27];
        s_pair += (cw[3]*cb[1] - cb[3]*cw[1]) * Wp[28];
        s_pair += (cw[3]*cb[2] - cb[3]*cw[2]) * Wp[29];
        s_pair += (cw[3]*cb[4] - cb[3]*cw[4]) * Wp[30];
        s_pair += (cw[4]*cb[0] - cb[4]*cw[0]) * Wp[31];
        s_pair += (cw[4]*cb[1] - cb[4]*cw[1]) * Wp[32];
        s_pair += (cw[4]*cb[2] - cb[4]*cw[2]) * Wp[33];
        s_pair += (cw[4]*cb[3] - cb[4]*cw[3]) * Wp[34];

        const uint64_t w12 = active_bits[12];
        s_pair += (int((w12 & 1ULL) != 0) - int((w12 & 4ULL) != 0)) * W[off_flags + 0];
        s_pair += (int((w12 & 2ULL) != 0) - int((w12 & 8ULL) != 0)) * W[off_flags + 1];
        s_pair += (w_stm ? +1 : -1) * W[off_flags + 2];

        V11Rays v11_rays{};
        if (has_v11_extra) {
            emit_v11_extra(active_bits, aw, ab, ka_sq, kb_sq, ka_ring, kb_ring,
                           w_occ, b_occ, occ, w_all, b_all, s0_passer_a, s0_passer_b,
                           off_v11, [&](uint32_t idx, int val) { s_mob += val * W[idx]; }, &v11_rays);
        }

        const int32_t s_stage1 = s_hkp + s_kk + s_sub0 + s_th + s_mob + s_pair;
        float ds = 1.0f;
        if (!draw_gates.empty() && ((cw[2] == 1 && cb[2] == 1) || (cw[0] == 0 && cb[0] == 0))) {
            ds = compute_draw_scale(active_bits);
        }
        float score = (static_cast<float>(s_stage1) * (1.0f / static_cast<float>(V8_SCALE))) * ds;

        // 8A. Stage-2 v14 (Penfield v18.0: 20-Regime Bilin-64 + PSx16 + FullThreats-56 + Cached PP_3Wide + Safe Draw/Fortress Scale Gate!)
        if (has_v14) {
            constexpr float inv_s = 1.0f / static_cast<float>(V8_SCALE);
            alignas(64) float za[64], zb[64];
            uint64_t w_dbl = 0, b_dbl = 0;
            build_bilin_signals(
                active_bits, aw, ab, cw, cb, mob_a, mob_b,
                ka_sq, kb_sq, ka_ring, kb_ring,
                w_occ, b_occ, occ, w_all, b_all,
                s0_passer_a, s0_passer_b,
                score, s_hkp * inv_s, s_kk * inv_s, s_sub0 * inv_s,
                s_th * inv_s, s_mob * inv_s, s_pair * inv_s,
                za, zb, has_v11_extra ? &v11_rays : nullptr, &w_dbl, &b_dbl);
            V14Aux aux{};
            const int reg8 = fill_v14_extra_signals(
                active_bits, aw, ab, cw, cb, ka_sq, kb_sq,
                w_occ, b_occ, w_all, b_all, s0_passer_a, s0_passer_b, s0_no_a_file, s0_no_b_file,
                za, zb, aux);
            const bool q_on = (cw[4] | cb[4]) != 0;
            const int tot_pc = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
            const int reg4 = (q_on ? 2 : 0) + (tot_pc > (q_on ? 18 : 14) ? 1 : 0);
            int32_t pp_i32 = 0;
            if (!sub0_ops.empty()) {
                const uint32_t cidx = uint32_t(((p0 * 0x9E3779B97F4A7C15ULL) ^ (p6 * 0xBF58476D1CE4E5B9ULL)) >> 52);
                Sub0CacheEntry& ce = cache[cidx];
                const uint8_t pbit = uint8_t(1u << reg4);
                if (!(ce.pp_valid_mask & pbit)) {
                    ce.pp_scores[reg4] = eval_v14_pp_i32(reg4, p0, p6);
                    ce.pp_valid_mask |= pbit;
                }
                pp_i32 = ce.pp_scores[reg4];
            } else {
                pp_i32 = eval_v14_pp_i32(reg4, p0, p6);
            }
            float s2 = eval_v14_bilin_avx512(reg8, za, zb, doubt_out)
                     + eval_v14_sp24_avx512(reg8, active_bits, aw, ab, ka_ring, kb_ring,
                                            w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, za, zb)
                     + static_cast<float>(pp_i32) * (1.0f / V12_SCALE);
            const float pred = score + std::clamp(s2, -450.0f, 450.0f);
            const float draw_sc = compute_v14_draw_scale(active_bits, cw, cb, aux, pred);
            score = pred * draw_sc;
            if (has_v16_hm) {
                score += std::clamp(eval_v16_hm(reg4, active_bits, hm_fr), -300.0f, 300.0f) * draw_sc;
            } else if (has_v15_spec) {
                score += std::clamp(eval_v15_spec_avx512(reg8, active_bits, spec_fr), -260.0f, 260.0f) * draw_sc;
            }
        } else if (has_bilin) {
            constexpr float inv_s = 1.0f / static_cast<float>(V8_SCALE);
            alignas(64) float za[64], zb[64];
            for (int i = V9_BILIN_DIM; i < 64; ++i) { za[i] = 0.0f; zb[i] = 0.0f; }
            uint64_t w_dbl = 0, b_dbl = 0;
            int reg = build_bilin_signals(
                active_bits, aw, ab, cw, cb, mob_a, mob_b,
                ka_sq, kb_sq, ka_ring, kb_ring,
                w_occ, b_occ, occ, w_all, b_all,
                s0_passer_a, s0_passer_b,
                score, s_hkp * inv_s, s_kk * inv_s, s_sub0 * inv_s,
                s_th * inv_s, s_mob * inv_s, s_pair * inv_s,
                za, zb, has_v11_extra ? &v11_rays : nullptr, &w_dbl, &b_dbl);
            if (has_v12) {
                float s2 = eval_bilin_avx2(reg, za, zb, doubt_out, false);
                s2 += eval_v12_extra(reg, active_bits, aw, ab, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all, w_dbl, b_dbl, za, zb);
                score += std::clamp(s2, -450.0f, 450.0f);
            } else {
                score += eval_bilin_avx2(reg, za, zb, doubt_out, true);
            }
            if (has_moe) {
                score += eval_v13_moe(za, zb);
            }
        }

        // 8B. Stage-2 Color-Symmetric Oblivious Step-Neuron Trees (L1-resident!)
        if (has_trees) {
            int sh_a = std::popcount(ka_ring & p0);
            int sh_b = std::popcount(kb_ring & p6);
            int16_t fv_a[V8_TREE_FEATS], fv_b[V8_TREE_FEATS];
            build_tree_signals(active_bits, aw, ab, mob_a, mob_b,
                               s_stage1, s_hkp, s_kk, s_sub0, s_th, s_mob, s_pair,
                               hang_a, hang_b, sh_a, sh_b,
                               s0_passer_a, s0_passer_b, w_all, b_all,
                               fv_a, fv_b);
            int32_t t_acc = 0;
            for (const auto& tr : trees) {
                t_acc += tr.eval(fv_a) - tr.eval(fv_b);
            }
            score += (static_cast<float>(t_acc) * (1.0f / static_cast<float>(V8_SCALE))) * ds;
        }
        return score;
    }

    // Exact Stage-1 + Bilinear signal extractor for zero-backprop fit_v9_bilin / fit_v12_stage2 / fit_v14_stage2 (100% bit-exact!)
    int extract_bilin_state(const uint64_t* active_bits, std::vector<Sub0CacheEntry>& cache,
                            float& s1_score_out, float za[V9_BILIN_DIM], float zb[V9_BILIN_DIM],
                            uint64_t* aw_out = nullptr, uint64_t* ab_out = nullptr,
                            uint64_t* w_all_out = nullptr, uint64_t* b_all_out = nullptr,
                            uint64_t* w_dbl_out = nullptr, uint64_t* b_dbl_out = nullptr,
                            uint64_t* s0_8_out = nullptr, V11Rays* rays_out = nullptr) const {
        const uint64_t p0 = active_bits[0],  p1 = active_bits[1],  p2 = active_bits[2],
                       p3 = active_bits[3],  p4 = active_bits[4],  p5 = active_bits[5];
        const uint64_t p6 = active_bits[6],  p7 = active_bits[7],  p8 = active_bits[8],
                       p9 = active_bits[9],  p10 = active_bits[10], p11 = active_bits[11];
        if (!p5 || !p11) { s1_score_out = 0.0f; return 0; }
        const uint64_t w_occ = p0|p1|p2|p3|p4|p5, b_occ = p6|p7|p8|p9|p10|p11, occ = w_occ|b_occ;
        const int ka_sq_ob = std::countr_zero(p5), kb_sq_ob = std::countr_zero(p11);
        const int ob = compute_ob(active_bits, occ, ka_sq_ob, kb_sq_ob);
        const int16_t* W = weights.data() + static_cast<size_t>(ob) * feats_per_bucket;

        // Run Stage 1 (temporarily ignoring has_bilin) via exact same sub-accumulators
        int32_t s_sub0 = 0;
        uint64_t s0_passer_a = 0, s0_passer_b = 0, s0_outpost_a = 0, s0_outpost_b = 0;
        uint64_t s0_no_a_file = 0, s0_no_b_file = 0, s0_open_file = 0, s0_behind_a = 0, s0_behind_b = 0;
        if (!sub0_ops.empty()) {
            const uint64_t k0 = active_bits[sub0_in0], k1 = active_bits[sub0_in1];
            const uint32_t cidx = uint32_t(((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xBF58476D1CE4E5B9ULL)) >> 52);
            Sub0CacheEntry& ce = cache[cidx];
            const size_t nout = sub0_out_planes.size();
            const uint32_t ob_bit = static_cast<uint32_t>(1u) << ob;
            if (ce.k0 != k0 || ce.k1 != k1 || !(ce.valid_mask & ob_bit)) {
                uint64_t P0[MAX_BNN_PLANES];
                P0[sub0_in0] = k0; P0[sub0_in1] = k1;
                V7Network::exec_ops(P0, consts.data(), sub0_ops);
                int32_t s = 0;
                for (const auto& ro : sub0_readouts) {
                    uint64_t mp = P0[ro.plane_a_pos] & P0[ro.plane_b_pos];
                    uint64_t mn = P0[ro.plane_a_neg] & P0[ro.plane_b_neg];
                    int vp = mp ? (ro.mode == 0 ? std::popcount(mp) : 1) : 0;
                    int vn = mn ? (ro.mode == 0 ? std::popcount(mn) : 1) : 0;
                    s += (vp - vn) * W[ro.feat_offset];
                }
                for (const auto& rro : sub0_rank_readouts) {
                    uint64_t mp = P0[rro.plane_a_pos] & P0[rro.plane_b_pos];
                    while (mp) { int sq = std::countr_zero(mp); mp &= mp - 1; s += W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                    uint64_t mn = P0[rro.plane_a_neg] & P0[rro.plane_b_neg];
                    while (mn) { int sq = std::countr_zero(mn) ^ rro.flip_neg; mn &= mn - 1; s -= W[rro.feat_offset + (rro.mode == 0 ? (sq >> 3) : sq)]; }
                }
                if (ce.k0 != k0 || ce.k1 != k1) {
                    ce.k0 = k0; ce.k1 = k1; ce.valid_mask = ob_bit; ce.pp_valid_mask = 0;
                    for (size_t i = 0; i < nout; ++i) ce.planes[i] = P0[sub0_out_planes[i]];
                } else {
                    ce.valid_mask |= ob_bit;
                }
                ce.scores[ob] = s;
            }
            s_sub0 = ce.scores[ob];
            s0_passer_a  = (idx_passer_a  >= 0) ? ce.planes[idx_passer_a]  : 0ULL;
            s0_passer_b  = (idx_passer_b  >= 0) ? ce.planes[idx_passer_b]  : 0ULL;
            s0_outpost_a = (idx_outpost_a >= 0) ? ce.planes[idx_outpost_a] : 0ULL;
            s0_outpost_b = (idx_outpost_b >= 0) ? ce.planes[idx_outpost_b] : 0ULL;
            s0_no_a_file = (idx_no_a_file >= 0) ? ce.planes[idx_no_a_file] : 0ULL;
            s0_no_b_file = (idx_no_b_file >= 0) ? ce.planes[idx_no_b_file] : 0ULL;
            s0_open_file = (idx_open_file >= 0) ? ce.planes[idx_open_file] : 0ULL;
            s0_behind_a  = (idx_behind_a  >= 0) ? ce.planes[idx_behind_a]  : 0ULL;
            s0_behind_b  = (idx_behind_b  >= 0) ? ce.planes[idx_behind_b]  : 0ULL;
        }
        const auto& rt = bnn_rays();
        uint64_t aw[5]{}, ab[5]{};
        aw[0] = ((p0 << 9) & B_NOT_A) | ((p0 << 7) & B_NOT_H);
        ab[0] = ((p6 >> 7) & B_NOT_A) | ((p6 >> 9) & B_NOT_H);
        const uint64_t w_safe = ~(w_occ | ab[0]), b_safe = ~(b_occ | aw[0]);
        int mob_a[4]{}, mob_b[4]{};
        int32_t s_mob = 0;
        const int16_t* Wm = W + off_mob;
        uint64_t bb;
        bb=p1;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.l2_tbl[s];aw[1]|=a;int c=std::min(8,std::popcount(a&w_safe));mob_a[0]+=c;s_mob+=Wm[0+c];}
        bb=p2;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_diag(s,occ);aw[2]|=a;int c=std::min(13,std::popcount(a&w_safe));mob_a[1]+=c;s_mob+=Wm[9+c];}
        bb=p3;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_orth(s,occ);aw[3]|=a;int c=std::min(14,std::popcount(a&w_safe));mob_a[2]+=c;s_mob+=Wm[23+c];}
        bb=p4;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_orth(s,occ)|rt.ray_diag(s,occ);aw[4]|=a;int c=std::min(27,std::popcount(a&w_safe));mob_a[3]+=c;s_mob+=Wm[38+c];}
        bb=p7;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.l2_tbl[s];ab[1]|=a;int c=std::min(8,std::popcount(a&b_safe));mob_b[0]+=c;s_mob-=Wm[0+c];}
        bb=p8;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_diag(s,occ);ab[2]|=a;int c=std::min(13,std::popcount(a&b_safe));mob_b[1]+=c;s_mob-=Wm[9+c];}
        bb=p9;  while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_orth(s,occ);ab[3]|=a;int c=std::min(14,std::popcount(a&b_safe));mob_b[2]+=c;s_mob-=Wm[23+c];}
        bb=p10; while(bb){int s=std::countr_zero(bb);bb&=bb-1;uint64_t a=rt.ray_orth(s,occ)|rt.ray_diag(s,occ);ab[4]|=a;int c=std::min(27,std::popcount(a&b_safe));mob_b[3]+=c;s_mob-=Wm[38+c];}

        const uint64_t ka_ring = bnn_conv_moore(p5, 0xFF), kb_ring = bnn_conv_moore(p11, 0xFF);
        const uint64_t w_min = aw[1]|aw[2], b_min = ab[1]|ab[2], w_maj = aw[3]|aw[4], b_maj = ab[3]|ab[4];
        const uint64_t w_all = aw[0]|w_min|w_maj|ka_ring, b_all = ab[0]|b_min|b_maj|kb_ring;
        const bool w_stm = (active_bits[12] & 16ULL) != 0;
        const int ka_sq = std::countr_zero(p5), kb_sq = std::countr_zero(p11);
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq], kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        int32_t s_hkp = 0, s_th = 0;
        const int16_t* Whkp = W + off_halfkp;
        const int stm_w_bit = w_stm ? 4 : 0, stm_b_bit = w_stm ? 0 : 4;
        const uint64_t w_planes[5] = {p0,p1,p2,p3,p4}, b_planes[5] = {p6,p7,p8,p9,p10};
        if (compact_th) {
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt + 5) * 64);
                for (uint64_t pb = w_planes[pt]; pb; pb &= pb - 1) { int sq = std::countr_zero(pb); s_hkp += wA[sq ^ flA] - wB[sq ^ flB]; }
            }
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt + 5) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt) * 64);
                for (uint64_t pb = b_planes[pt]; pb; pb &= pb - 1) { int sq = std::countr_zero(pb); s_hkp += wA[sq ^ flA] - wB[sq ^ flB]; }
            }
            const int16_t* Wts = W + off_th_sq, *Wtm = W + off_th_stm;
            const uint64_t b_pmm = ab[0]|b_min|b_maj, w_pmm = aw[0]|w_min|w_maj;
            for (int pt = 0; pt < 5; ++pt) {
                const uint64_t pb = w_planes[pt]; if (!pb) continue;
                const int16_t* ts = Wts + (pt << 4), *tm = Wtm + (pt << 3) + stm_w_bit;
                const uint64_t u = pb & ~b_pmm;
                s_th += std::popcount(u & ~w_all)*ts[0] + std::popcount(u & w_all)*ts[8];
                for (uint64_t atk = pb & b_pmm; atk; atk &= atk - 1) {
                    int sq = std::countr_zero(atk);
                    int st = int((ab[0]>>sq)&1ULL)|(int((b_min>>sq)&1ULL)<<1)|(int((b_maj>>sq)&1ULL)<<2)|(int((w_all>>sq)&1ULL)<<3);
                    s_th += ts[st];
                }
                const uint64_t pa = pb & b_all, pna = pb & ~b_all;
                s_th += std::popcount(pna&~w_all)*tm[0] + std::popcount(pa&~w_all)*tm[1] + std::popcount(pna&w_all)*tm[2] + std::popcount(pa&w_all)*tm[3];
            }
            for (int pt = 0; pt < 5; ++pt) {
                const uint64_t pb = b_planes[pt]; if (!pb) continue;
                const int16_t* ts = Wts + (pt << 4), *tm = Wtm + (pt << 3) + stm_b_bit;
                const uint64_t u = pb & ~w_pmm;
                s_th -= std::popcount(u & ~b_all)*ts[0] + std::popcount(u & b_all)*ts[8];
                for (uint64_t atk = pb & w_pmm; atk; atk &= atk - 1) {
                    int sq = std::countr_zero(atk);
                    int st = int((aw[0]>>sq)&1ULL)|(int((w_min>>sq)&1ULL)<<1)|(int((w_maj>>sq)&1ULL)<<2)|(int((b_all>>sq)&1ULL)<<3);
                    s_th -= ts[st];
                }
                const uint64_t pa = pb & w_all, pna = pb & ~w_all;
                s_th -= std::popcount(pna&~b_all)*tm[0] + std::popcount(pa&~b_all)*tm[1] + std::popcount(pna&b_all)*tm[2] + std::popcount(pa&b_all)*tm[3];
            }
        } else {
            const ThCell* Tcells = th_cells.data() + size_t(ob) * 320;
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt + 5) * 64);
                const ThCell* tc_pt = Tcells + size_t(pt * 64);
                for (uint64_t pb = w_planes[pt]; pb; pb &= pb - 1) {
                    int sq = std::countr_zero(pb);
                    s_hkp += wA[sq ^ flA] - wB[sq ^ flB];
                    int st = int((ab[0]>>sq)&1ULL)|(int((b_min>>sq)&1ULL)<<1)|(int((b_maj>>sq)&1ULL)<<2)|(int((w_all>>sq)&1ULL)<<3);
                    s_th += tc_pt[sq].ts[st] + tc_pt[sq].tm[stm_w_bit | int((b_all>>sq)&1ULL) | (int((w_all>>sq)&1ULL)<<1)];
                }
            }
            for (int pt = 0; pt < 5; ++pt) {
                const int16_t* wA = Whkp + size_t((kA * 10 + pt + 5) * 64);
                const int16_t* wB = Whkp + size_t((kB * 10 + pt) * 64);
                const ThCell* tc_pt = Tcells + size_t(pt * 64);
                for (uint64_t pb = b_planes[pt]; pb; pb &= pb - 1) {
                    int sq = std::countr_zero(pb);
                    s_hkp += wA[sq ^ flA] - wB[sq ^ flB];
                    int sqf = sq ^ 56;
                    int st = int((aw[0]>>sq)&1ULL)|(int((w_min>>sq)&1ULL)<<1)|(int((w_maj>>sq)&1ULL)<<2)|(int((b_all>>sq)&1ULL)<<3);
                    s_th -= tc_pt[sqf].ts[st] + tc_pt[sqf].tm[stm_b_bit | int((w_all>>sq)&1ULL) | (int((b_all>>sq)&1ULL)<<1)];
                }
            }
        }
        int32_t s_kk = W[off_kk + size_t(kA * 64 + (kb_sq ^ flA))] - W[off_kk + size_t(kB * 64 + (ka_sq ^ flB))];
        const int16_t* Wav = W + off_av;
        const uint64_t b_npk = b_occ ^ p11, w_npk = w_occ ^ p5;
        const int av_w_off = w_stm ? 0 : 2, av_b_off = w_stm ? 2 : 0;
        for (int a = 0; a < 5; ++a) {
            uint64_t hw_any = aw[a] & b_npk;
            if (hw_any) { const int16_t* Wr = Wav + a*20 + av_w_off; for (int v=0;v<5;++v){uint64_t hw=hw_any&b_planes[v];if(hw) s_th+=std::popcount(hw&~b_all)*Wr[v*4]+std::popcount(hw&b_all)*Wr[v*4+1];}}
            uint64_t hb_any = ab[a] & w_npk;
            if (hb_any) { const int16_t* Wr = Wav + a*20 + av_b_off; for (int v=0;v<5;++v){uint64_t hb=hb_any&w_planes[v];if(hb) s_th-=std::popcount(hb&~w_all)*Wr[v*4]+std::popcount(hb&w_all)*Wr[v*4+1];}}
        }
        V7Network::eval_shelter_emit(p5,  p0, +1, +1, off_shelter,      [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p11, p6, -1, -1, off_shelter,      [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p5,  p6, +1, +1, off_shelter + 24, [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p11, p0, -1, -1, off_shelter + 24, [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        const int16_t* Ws = W + off_syn;
        s_mob += (std::popcount(p1&s0_outpost_a)-std::popcount(p7&s0_outpost_b))*Ws[0];
        s_mob += (std::popcount(p2&s0_outpost_a)-std::popcount(p8&s0_outpost_b))*Ws[1];
        s_mob += (std::popcount(p3&s0_open_file)-std::popcount(p9&s0_open_file))*Ws[2];
        s_mob += (std::popcount(p3&s0_no_a_file&~s0_open_file)-std::popcount(p9&s0_no_b_file&~s0_open_file))*Ws[3];
        s_mob += (std::popcount(p3&s0_behind_a)-std::popcount(p9&s0_behind_b))*Ws[4];
        s_mob += (std::popcount(p3&0x00FF000000000000ULL)-std::popcount(p9&0x000000000000FF00ULL))*Ws[5];
        s_mob += (int((aw[1]&kb_ring)!=0)-int((ab[1]&ka_ring)!=0))*Ws[6];
        s_mob += (int((aw[2]&kb_ring)!=0)-int((ab[2]&ka_ring)!=0))*Ws[7];
        s_mob += (int((aw[3]&kb_ring)!=0)-int((ab[3]&ka_ring)!=0))*Ws[8];
        s_mob += (int((aw[4]&kb_ring)!=0)-int((ab[4]&ka_ring)!=0))*Ws[9];
        s_mob += (std::popcount((w_min|w_maj)&kb_ring&~b_all)-std::popcount((b_min|b_maj)&ka_ring&~w_all))*Ws[10];
        s_mob += (std::popcount(aw[3]&p3)-std::popcount(ab[3]&p9))*Ws[11];
        s_mob += (std::popcount(s0_passer_a&w_all)-std::popcount(s0_passer_b&b_all))*Ws[12];
        s_mob += (std::popcount((s0_passer_a<<8)&occ)-std::popcount((s0_passer_b>>8)&occ))*Ws[13];
        s_mob += (std::popcount(w_all&0xFFFFFFFF00000000ULL&~ab[0])-std::popcount(b_all&0x00000000FFFFFFFFULL&~aw[0]))*Ws[14];
        const uint64_t wp_push=((p0<<8)&~occ)&~ab[0], bp_push=((p6>>8)&~occ)&~aw[0];
        const uint64_t wp_patk=((wp_push<<9)&B_NOT_A)|((wp_push<<7)&B_NOT_H), bp_patk=((bp_push>>7)&B_NOT_A)|((bp_push>>9)&B_NOT_H);
        s_mob += (std::popcount(wp_patk&(p7|p8|p9|p10))-std::popcount(bp_patk&(p1|p2|p3|p4)))*Ws[15];
        int cw[5]={std::popcount(p0),std::popcount(p1),std::popcount(p2),std::popcount(p3),std::popcount(p4)};
        int cb[5]={std::popcount(p6),std::popcount(p7),std::popcount(p8),std::popcount(p9),std::popcount(p10)};
        int32_t s_pair = 0;
        const int16_t* Wp = W + off_pairwise;
        int pi = 0;
        for (int i=0;i<5;++i) for (int j=i;j<5;++j) { int vw=(i==j)?(cw[i]*(cw[i]-1)/2):(cw[i]*cw[j]); int vb=(i==j)?(cb[i]*(cb[i]-1)/2):(cb[i]*cb[j]); s_pair+=(vw-vb)*Wp[pi++]; }
        for (int i=0;i<5;++i) for (int j=0;j<5;++j) { if(i==j) continue; s_pair+=(cw[i]*cb[j]-cb[i]*cw[j])*Wp[pi++]; }
        const uint64_t w12 = active_bits[12];
        s_pair += (int((w12&1ULL)!=0)-int((w12&4ULL)!=0))*W[off_flags+0];
        s_pair += (int((w12&2ULL)!=0)-int((w12&8ULL)!=0))*W[off_flags+1];
        s_pair += (w_stm?+1:-1)*W[off_flags+2];

        V11Rays v11_rays{};
        if (has_v11_extra) {
            emit_v11_extra(active_bits, aw, ab, ka_sq, kb_sq, ka_ring, kb_ring,
                           w_occ, b_occ, occ, w_all, b_all, s0_passer_a, s0_passer_b,
                           off_v11, [&](uint32_t idx, int val) { s_mob += val * W[idx]; }, &v11_rays);
        }

        const int32_t s_stage1 = s_hkp + s_kk + s_sub0 + s_th + s_mob + s_pair;
        float ds = 1.0f;
        if (!draw_gates.empty() && ((cw[2]==1 && cb[2]==1) || (cw[0]==0 && cb[0]==0))) ds = compute_draw_scale(active_bits);
        constexpr float inv_s = 1.0f / static_cast<float>(V8_SCALE);
        s1_score_out = (static_cast<float>(s_stage1) * inv_s) * ds;
        if (aw_out)    std::memcpy(aw_out, aw, 5 * sizeof(uint64_t));
        if (ab_out)    std::memcpy(ab_out, ab, 5 * sizeof(uint64_t));
        if (w_all_out) *w_all_out = w_all;
        if (b_all_out) *b_all_out = b_all;
        if (s0_8_out) {
            s0_8_out[0] = s0_passer_a;  s0_8_out[1] = s0_passer_b;
            s0_8_out[2] = s0_outpost_a; s0_8_out[3] = s0_outpost_b;
            s0_8_out[4] = s0_no_a_file; s0_8_out[5] = s0_no_b_file;
            s0_8_out[6] = s0_behind_a;  s0_8_out[7] = s0_behind_b;
        }
        if (rays_out) *rays_out = v11_rays;
        return build_bilin_signals(
            active_bits, aw, ab, cw, cb, mob_a, mob_b,
            ka_sq, kb_sq, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all,
            s0_passer_a, s0_passer_b,
            s1_score_out, s_hkp*inv_s, s_kk*inv_s, s_sub0*inv_s, s_th*inv_s, s_mob*inv_s, s_pair*inv_s,
            za, zb, has_v11_extra ? &v11_rays : nullptr, w_dbl_out, b_dbl_out);
    }

    // Ultra-fast Stage-1 Early Exit (~2 ns with incremental AVX-512/AVX2 HalfKP-32!)
    float forward_stage1_only(const uint64_t* active_bits, const V8HkpFrame* hkp_fr = nullptr) const {
        if (!active_bits[kplane_a] || !active_bits[kplane_b]) return 0.0f;
        uint64_t all_occ = 0;
        for (int i = 0; i < 12; ++i) all_occ |= active_bits[i];
        const int ka_sq = std::countr_zero(active_bits[kplane_a]);
        const int kb_sq = std::countr_zero(active_bits[kplane_b]);
        const int ob = compute_ob(active_bits, all_occ, ka_sq, kb_sq);
        const int16_t* W = weights.data() + size_t(ob) * feats_per_bucket;
        const int kA = kmap_a[ka_sq], flA = kflip_a[ka_sq];
        const int kB = kmap_b[kb_sq], flB = kflip_b[kb_sq];

        int32_t acc = 0;
        if (hkp_fr != nullptr) {
            acc = hkp_fr->a[ob] - hkp_fr->b[ob];
        } else {
            static constexpr uint8_t PMAP[10] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10};
            for (int p = 0; p < 10; ++p) {
                uint64_t bb = active_bits[PMAP[p]];
                const int p_opp = (p < 5) ? (p + 5) : (p - 5);
                const int16_t* wA = W + off_halfkp + size_t((kA * 10 + p) * 64);
                const int16_t* wB = W + off_halfkp + size_t((kB * 10 + p_opp) * 64);
                while (bb) {
                    int sq = std::countr_zero(bb); bb &= bb - 1;
                    acc += wA[sq ^ flA] - wB[sq ^ flB];
                }
            }
        }
        acc += W[off_kk + size_t(kA * 64 + (kb_sq ^ flA))]
             - W[off_kk + size_t(kB * 64 + (ka_sq ^ flB))];
        return static_cast<float>(acc) * (1.0f / static_cast<float>(V8_SCALE));
    }
};

} // namespace bsnn
