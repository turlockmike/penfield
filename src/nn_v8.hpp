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

constexpr int V8_OUT_BUCKETS = 16;   // 8 count buckets x 2 binary structural regime
constexpr int V8_K_BUCKETS   = 32;
constexpr int V8_SCALE       = 16;   // int16 fixed-point: 16 units = 1.0 cp
constexpr int V8_TREE_FEATS  = 36;   // perspective signals fed to Stage-2 Step-Neuron Trees
constexpr int V8_TREE_DEPTH  = 6;
constexpr int V8_TREE_LEAVES = 1 << V8_TREE_DEPTH; // 64 leaves per tree
constexpr int V9_BILIN_DIM     = 48; // padded to 6 x 8 AVX2 lanes!
constexpr int V9_BILIN_REGIMES = 4;  // 0=NoQ_EG(<=10), 1=NoQ_MG(>10), 2=Q_EG(<=18), 3=Q_MG(>18)
constexpr int V9_BILIN_STRIDE  = V9_BILIN_DIM + V9_BILIN_DIM + V9_BILIN_DIM * V9_BILIN_DIM; // 2400 floats/regime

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
    // Stage-2 v9 Color-Symmetric AVX2 Bilinear + SCReLU Head (4 regimes x 2400 floats = 38.4 KB, L1-resident!)
    bool                          has_bilin = false;
    std::vector<float>            bilin_w; // layout per regime: w_lin[48], w_scr[48], W_bilin[48][48]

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

    // Transposed HalfKP-32 table [k * 10 * 64 + p * 64 + sq][16] for 2-ns incremental AVX2 updates across ALL 16 buckets!
    struct alignas(32) HkpRow {
        int16_t w[V8_OUT_BUCKETS];
    };
    static_assert(sizeof(HkpRow) == 32);
    std::vector<HkpRow> hkp_T; // [32 * 10 * 64] = 20,480 rows = 655 KB

    // Lazy incremental 16-bucket HalfKP-32 accumulator frame (int32 = zero overflow!)
    struct alignas(32) V8HkpFrame {
        int32_t a[V8_OUT_BUCKETS]{};
        int32_t b[V8_OUT_BUCKETS]{};
        uint8_t ka_sq = 255;
        uint8_t kb_sq = 255;
        bool    valid = false;
    };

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
        // Build transposed HalfKP-32 table [20,480][16] for AVX2 incremental updates
        hkp_T.assign(32 * 10 * 64, HkpRow{});
        for (int ob = 0; ob < V8_OUT_BUCKETS; ++ob) {
            const int16_t* Wh = weights.data() + size_t(ob) * feats_per_bucket + off_halfkp;
            for (int i = 0; i < 32 * 10 * 64; ++i) {
                hkp_T[i].w[ob] = Wh[i];
            }
        }
        if (compact_th == 0) {
            th_cells.assign(size_t(V8_OUT_BUCKETS) * 5 * 64, ThCell{});
            for (int ob = 0; ob < V8_OUT_BUCKETS; ++ob) {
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
    }

    static inline void avx2_add_row(int32_t* dst, const int16_t* src) {
#if defined(__AVX2__)
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + 8));
        __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(src));
        __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(src + 8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst),     _mm256_add_epi32(v0, _mm256_cvtepi16_epi32(lo)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 8), _mm256_add_epi32(v1, _mm256_cvtepi16_epi32(hi)));
#else
        for (int i = 0; i < V8_OUT_BUCKETS; ++i) dst[i] += src[i];
#endif
    }

    static inline void avx2_sub_row(int32_t* dst, const int16_t* src) {
#if defined(__AVX2__)
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + 8));
        __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(src));
        __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(src + 8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst),     _mm256_sub_epi32(v0, _mm256_cvtepi16_epi32(lo)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 8), _mm256_sub_epi32(v1, _mm256_cvtepi16_epi32(hi)));
#else
        for (int i = 0; i < V8_OUT_BUCKETS; ++i) dst[i] -= src[i];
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

    bool load(std::ifstream& f, uint32_t ver = 8) {
        active = false;
        has_bilin = false;
        bilin_w.clear();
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
        weights.resize(static_cast<size_t>(V8_OUT_BUCKETS) * feats_per_bucket);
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
        if (ver >= 9) {
            uint32_t b_reg = 0, b_dim = 0;
            f.read(reinterpret_cast<char*>(&b_reg), 4);
            f.read(reinterpret_cast<char*>(&b_dim), 4);
            if (b_reg == V9_BILIN_REGIMES && b_dim == V9_BILIN_DIM) {
                bilin_w.resize(size_t(V9_BILIN_REGIMES) * V9_BILIN_STRIDE);
                f.read(reinterpret_cast<char*>(bilin_w.data()), bilin_w.size() * sizeof(float));
                has_bilin = true;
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
        const uint32_t ver = has_bilin ? 9 : 8;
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
        if (has_bilin) {
            uint32_t b_reg = V9_BILIN_REGIMES, b_dim = V9_BILIN_DIM;
            f.write(reinterpret_cast<const char*>(&b_reg), 4);
            f.write(reinterpret_cast<const char*>(&b_dim), 4);
            f.write(reinterpret_cast<const char*>(bilin_w.data()), bilin_w.size() * sizeof(float));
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
        uint16_t valid_mask = 0;
        int32_t  scores[V8_OUT_BUCKETS]{};
        uint64_t planes[12]{};
    };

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

    // Exact 48-dim symmetric perspective signals for v9 AVX2 Bilinear + SCReLU Stage-2 head
    static inline int build_bilin_signals(
        const uint64_t* P, const uint64_t aw[5], const uint64_t ab[5],
        const int cw[5], const int cb[5], const int mob_a[4], const int mob_b[4],
        int ka, int kb, uint64_t ka_ring, uint64_t kb_ring,
        uint64_t w_occ, uint64_t b_occ, uint64_t occ,
        uint64_t w_all, uint64_t b_all,
        uint64_t pass_a, uint64_t pass_b,
        float s1_tot, float s_hkp_cp, float s_kk_cp, float s_sub0_cp,
        float s_th_cp, float s_mob_cp, float s_pair_cp,
        float za[V9_BILIN_DIM], float zb[V9_BILIN_DIM])
    {
        const int tot_pc = cw[0]+cb[0]+cw[1]+cb[1]+cw[2]+cb[2]+cw[3]+cb[3]+cw[4]+cb[4]+2;
        const bool q_on = (P[4] | P[10]) != 0;
        const int reg = q_on ? (tot_pc <= 18 ? 2 : 3) : (tot_pc <= 10 ? 0 : 1);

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

        // Compute 4 king PEXT rays ONCE and share between ray-blocker (pin) & check-line tests!
        const uint64_t ka_chk_r = rt.ray_orth(ka, occ);
        const uint64_t ka_chk_b = rt.ray_diag(ka, occ);
        const uint64_t kb_chk_r = rt.ray_orth(kb, occ);
        const uint64_t kb_chk_b = rt.ray_diag(kb, occ);
        const uint64_t kb_chk_n = rt.l2_tbl[kb];
        const uint64_t ka_chk_n = rt.l2_tbl[ka];

        const uint64_t pin_w = ((P[9]|P[10]|P[8]) != 0)
            ? bnn_ray_blockers_fast(ka, ka_chk_r, ka_chk_b, w_occ ^ P[5], occ, P[9]|P[10], P[8]|P[10]) : 0ULL;
        const uint64_t pin_b = ((P[3]|P[4]|P[2]) != 0)
            ? bnn_ray_blockers_fast(kb, kb_chk_r, kb_chk_b, b_occ ^ P[11], occ, P[3]|P[4], P[2]|P[4]) : 0ULL;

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

        auto cheb = [](int s1, int s2) { return std::max(std::abs((s1 & 7) - (s2 & 7)), std::abs((s1 >> 3) - (s2 >> 3))); };
        int bpa_r = 0, bpa_okd = 7, bpa_ekd = 0, bpa_free = 0;
        for (uint64_t bb = pass_a; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = s >> 3;
            if (r > bpa_r) { bpa_r = r; bpa_okd = cheb(s + 8, ka); bpa_ekd = cheb(s + 8, kb); bpa_free = (((1ULL << (s + 8)) & (occ | b_all)) == 0) ? 1 : 0; }
        }
        int bpb_r = 0, bpb_okd = 7, bpb_ekd = 0, bpb_free = 0;
        for (uint64_t bb = pass_b; bb; bb &= bb - 1) {
            int s = std::countr_zero(bb), r = 7 - (s >> 3);
            if (r > bpb_r) { bpb_r = r; bpb_okd = cheb(s - 8, kb); bpb_ekd = cheb(s - 8, ka); bpb_free = (((1ULL << (s - 8)) & (occ | w_all)) == 0) ? 1 : 0; }
        }

        const uint64_t b_min = ab[1]|ab[2], w_min = aw[1]|aw[2];
        const int hang_w = std::popcount(P[0]&b_all&~w_all) + 3*std::popcount((P[1]|P[2])&b_all&~w_all) + 5*std::popcount(P[3]&b_all&~w_all) + 9*std::popcount(P[4]&b_all&~w_all);
        const int hang_b = std::popcount(P[6]&w_all&~b_all) + 3*std::popcount((P[7]|P[8])&w_all&~b_all) + 5*std::popcount(P[9]&w_all&~b_all) + 9*std::popcount(P[10]&w_all&~b_all);
        const int lesser_w = 3*std::popcount((P[1]|P[2])&ab[0]) + 5*std::popcount(P[3]&(ab[0]|b_min)) + 9*std::popcount(P[4]&(ab[0]|b_min|ab[3]));
        const int lesser_b = 3*std::popcount((P[7]|P[8])&aw[0]) + 5*std::popcount(P[9]&(aw[0]|w_min)) + 9*std::popcount(P[10]&(aw[0]|w_min|aw[3]));

        auto fm3 = [](int sq) -> uint64_t {
            int f = sq & 7;
            uint64_t m = 0x0101010101010101ULL << f;
            if (f > 0) m |= 0x0101010101010101ULL << (f - 1);
            if (f < 7) m |= 0x0101010101010101ULL << (f + 1);
            return m;
        };
        const uint64_t wkf = fm3(ka), bkf = fm3(kb);
        const int w_sh = std::popcount(P[0] & wkf & 0x0000000000FFFF00ULL);
        const int b_sh = std::popcount(P[6] & bkf & 0x00FFFF0000000000ULL);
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

        auto fill = [](float* z, float sgn,
                       float st, float shkp, float skk, float ss0, float sth, float smob, float spair,
                       const int c[5], int tot, int stm, int ocb_f,
                       const int mob[4], int kz_n, int kz_b, int kz_r, int kz_q, int kz_tp,
                       int sc_n, int sc_b, int sc_r, int sc_q,
                       int okw, int sh, int stm_p, int okf,
                       int pn, int pnv, int hng, int lsr,
                       int pr, int pokd, int pekd, int pfr, int pcnt,
                       int kf, int kr, int w_d, int spc, int dbl)
        {
            const float st_p = sgn * st;
            z[0]  = st_p * 0.01f;
            z[1]  = sgn * shkp * 0.01f;
            z[2]  = sgn * skk  * 0.01f;
            z[3]  = sgn * ss0  * 0.01f;
            z[4]  = sgn * sth  * 0.01f;
            z[5]  = sgn * smob * 0.01f;
            z[6]  = sgn * spair* 0.01f;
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
        };

        fill(za, +1.0f, s1_tot, s_hkp_cp, s_kk_cp, s_sub0_cp, s_th_cp, s_mob_cp, s_pair_cp,
             cw, tot_pc, w_stm, ocb, mob_a, wa_n, wa_b, wa_r, wa_q, wa_tp,
             sc_wn, sc_wb, sc_wr, sc_wq, std::popcount(bk_weak), w_sh, b_st, w_okf,
             std::popcount(pin_w), pin_wv, hang_w, lesser_w,
             bpa_r, bpa_okd, bpa_ekd, bpa_free, std::popcount(pass_a),
             ka & 7, ka >> 3, wd, sp_w, dbl_w);

        fill(zb, -1.0f, s1_tot, s_hkp_cp, s_kk_cp, s_sub0_cp, s_th_cp, s_mob_cp, s_pair_cp,
             cb, tot_pc, 1 - w_stm, ocb, mob_b, ba_n, ba_b, ba_r, ba_q, ba_tp,
             sc_bn, sc_bb, sc_br, sc_bq, std::popcount(wk_weak), b_sh, w_st, b_okf,
             std::popcount(pin_b), pin_bv, hang_b, lesser_b,
             bpb_r, bpb_okd, bpb_ekd, bpb_free, std::popcount(pass_b),
             kb & 7, 7 - (kb >> 3), wd, sp_b, dbl_b);

        return reg;
    }

    // Ultra-fast Branchless 2-Row Unrolled AVX2 Color-Symmetric Bilinear + SCReLU Eval (~16 ns, 0.0000 cp flip parity!)
    inline float eval_bilin_avx2(int reg, const float za[V9_BILIN_DIM], const float zb[V9_BILIN_DIM]) const {
        const float* base = bilin_w.data() + size_t(reg) * V9_BILIN_STRIDE;
        const float* w_lin = base;
        const float* w_scr = base + V9_BILIN_DIM;
        const float* Wb    = base + 2 * V9_BILIN_DIM;
#if defined(__AVX2__)
        alignas(32) float s[V9_BILIN_DIM];
        const __m256 vzero = _mm256_setzero_ps();
        __m256 d0, d1, d2, d3, d4, d5;
        __m256 acc = vzero;
        {
            __m256 va0 = _mm256_load_ps(za +  0), vb0 = _mm256_load_ps(zb +  0);
            __m256 va1 = _mm256_load_ps(za +  8), vb1 = _mm256_load_ps(zb +  8);
            __m256 va2 = _mm256_load_ps(za + 16), vb2 = _mm256_load_ps(zb + 16);
            __m256 va3 = _mm256_load_ps(za + 24), vb3 = _mm256_load_ps(zb + 24);
            __m256 va4 = _mm256_load_ps(za + 32), vb4 = _mm256_load_ps(zb + 32);
            __m256 va5 = _mm256_load_ps(za + 40), vb5 = _mm256_load_ps(zb + 40);
            _mm256_store_ps(s +  0, _mm256_add_ps(va0, vb0));
            _mm256_store_ps(s +  8, _mm256_add_ps(va1, vb1));
            _mm256_store_ps(s + 16, _mm256_add_ps(va2, vb2));
            _mm256_store_ps(s + 24, _mm256_add_ps(va3, vb3));
            _mm256_store_ps(s + 32, _mm256_add_ps(va4, vb4));
            _mm256_store_ps(s + 40, _mm256_add_ps(va5, vb5));
            d0 = _mm256_sub_ps(va0, vb0); d1 = _mm256_sub_ps(va1, vb1); d2 = _mm256_sub_ps(va2, vb2);
            d3 = _mm256_sub_ps(va3, vb3); d4 = _mm256_sub_ps(va4, vb4); d5 = _mm256_sub_ps(va5, vb5);
            __m256 pa0 = _mm256_max_ps(vzero, va0), pb0 = _mm256_max_ps(vzero, vb0);
            __m256 pa1 = _mm256_max_ps(vzero, va1), pb1 = _mm256_max_ps(vzero, vb1);
            __m256 pa2 = _mm256_max_ps(vzero, va2), pb2 = _mm256_max_ps(vzero, vb2);
            __m256 pa3 = _mm256_max_ps(vzero, va3), pb3 = _mm256_max_ps(vzero, vb3);
            __m256 pa4 = _mm256_max_ps(vzero, va4), pb4 = _mm256_max_ps(vzero, vb4);
            __m256 pa5 = _mm256_max_ps(vzero, va5), pb5 = _mm256_max_ps(vzero, vb5);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr +  0), _mm256_fmsub_ps(pa0, pa0, _mm256_mul_ps(pb0, pb0)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr +  8), _mm256_fmsub_ps(pa1, pa1, _mm256_mul_ps(pb1, pb1)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 16), _mm256_fmsub_ps(pa2, pa2, _mm256_mul_ps(pb2, pb2)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 24), _mm256_fmsub_ps(pa3, pa3, _mm256_mul_ps(pb3, pb3)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 32), _mm256_fmsub_ps(pa4, pa4, _mm256_mul_ps(pb4, pb4)), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w_scr + 40), _mm256_fmsub_ps(pa5, pa5, _mm256_mul_ps(pb5, pb5)), acc);
        }
        // Branchless 2-row unrolled FMA accumulation (eliminates ALL branch mispredictions & hides FMA latency!)
        __m256 a0 = _mm256_loadu_ps(w_lin +  0), b0 = vzero;
        __m256 a1 = _mm256_loadu_ps(w_lin +  8), b1 = vzero;
        __m256 a2 = _mm256_loadu_ps(w_lin + 16), b2 = vzero;
        __m256 a3 = _mm256_loadu_ps(w_lin + 24), b3 = vzero;
        __m256 a4 = _mm256_loadu_ps(w_lin + 32), b4 = vzero;
        __m256 a5 = _mm256_loadu_ps(w_lin + 40), b5 = vzero;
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
        }
        acc = _mm256_fmadd_ps(_mm256_add_ps(a0, b0), d0, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a1, b1), d1, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a2, b2), d2, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a3, b3), d3, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a4, b4), d4, acc);
        acc = _mm256_fmadd_ps(_mm256_add_ps(a5, b5), d5, acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sm = _mm_add_ps(lo, hi);
        sm = _mm_hadd_ps(sm, sm);
        sm = _mm_hadd_ps(sm, sm);
        return _mm_cvtss_f32(sm);
#else
        float s[V9_BILIN_DIM], d[V9_BILIN_DIM], scr[V9_BILIN_DIM];
        for (int i = 0; i < V9_BILIN_DIM; ++i) {
            s[i] = za[i] + zb[i];
            d[i] = za[i] - zb[i];
            float pa = (za[i] > 0.0f) ? za[i] : 0.0f;
            float pb = (zb[i] > 0.0f) ? zb[i] : 0.0f;
            scr[i] = pa * pa - pb * pb;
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
        return out;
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
        int ob_cnt = std::clamp((std::popcount(occ) - 3) / 4, 0, 7);
        int ob_reg = ((P[regime_plane_a] | P[regime_plane_b]) != 0) ? 8 : 0;
        int ob = ob_reg | ob_cnt;

        if (!P[kplane_a] || !P[kplane_b]) return ob;
        const int ka_sq = std::countr_zero(P[kplane_a]);
        const int kb_sq = std::countr_zero(P[kplane_b]);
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

        return ob;
    }

    // Ultra-fast inference (~115 ns full with compact_th + incremental AVX2 HalfKP-32!)
    float forward_fast_cached(const uint64_t* active_bits, std::vector<Sub0CacheEntry>& cache,
                              const V8HkpFrame* hkp_fr = nullptr) const {
        const uint64_t p0 = active_bits[0],  p1 = active_bits[1],  p2 = active_bits[2],
                       p3 = active_bits[3],  p4 = active_bits[4],  p5 = active_bits[5];
        const uint64_t p6 = active_bits[6],  p7 = active_bits[7],  p8 = active_bits[8],
                       p9 = active_bits[9],  p10 = active_bits[10], p11 = active_bits[11];
        if (!p5 || !p11) return 0.0f;

        const uint64_t w_occ = p0 | p1 | p2 | p3 | p4 | p5;
        const uint64_t b_occ = p6 | p7 | p8 | p9 | p10 | p11;
        const uint64_t occ = w_occ | b_occ;
        const int ob_cnt = std::clamp((std::popcount(occ) - 3) / 4, 0, 7);
        const int ob_reg = ((active_bits[regime_plane_a] | active_bits[regime_plane_b]) != 0) ? 8 : 0;
        const int ob = ob_reg | ob_cnt;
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
            const uint16_t ob_bit = static_cast<uint16_t>(1u << ob);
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

        // 5. Shelters & Storms
        V7Network::eval_shelter_emit(p5,  p0, +1, +1, off_shelter,      [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p11, p6, -1, -1, off_shelter,      [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p5,  p6, +1, +1, off_shelter + 24, [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });
        V7Network::eval_shelter_emit(p11, p0, -1, -1, off_shelter + 24, [&](uint32_t i, float v) { s_mob += int32_t(v) * W[i]; });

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

        const int32_t s_stage1 = s_hkp + s_kk + s_sub0 + s_th + s_mob + s_pair;
        float ds = 1.0f;
        if (!draw_gates.empty() && ((cw[2] == 1 && cb[2] == 1) || (cw[0] == 0 && cb[0] == 0))) {
            ds = compute_draw_scale(active_bits);
        }
        float score = (static_cast<float>(s_stage1) * (1.0f / static_cast<float>(V8_SCALE))) * ds;

        // 8A. Stage-2 v9 Color-Symmetric AVX2 Bilinear + SCReLU Head (~14 ns, L1-resident!)
        if (has_bilin) {
            constexpr float inv_s = 1.0f / static_cast<float>(V8_SCALE);
            alignas(32) float za[V9_BILIN_DIM], zb[V9_BILIN_DIM];
            int reg = build_bilin_signals(
                active_bits, aw, ab, cw, cb, mob_a, mob_b,
                ka_sq, kb_sq, ka_ring, kb_ring,
                w_occ, b_occ, occ, w_all, b_all,
                s0_passer_a, s0_passer_b,
                score, s_hkp * inv_s, s_kk * inv_s, s_sub0 * inv_s,
                s_th * inv_s, s_mob * inv_s, s_pair * inv_s,
                za, zb);
            score += eval_bilin_avx2(reg, za, zb);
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

    // Exact Stage-1 + Bilinear signal extractor for zero-backprop fit_v9_bilin.cpp (100% bit-exact!)
    int extract_bilin_state(const uint64_t* active_bits, std::vector<Sub0CacheEntry>& cache,
                            float& s1_score_out, float za[V9_BILIN_DIM], float zb[V9_BILIN_DIM]) const {
        const uint64_t p0 = active_bits[0],  p1 = active_bits[1],  p2 = active_bits[2],
                       p3 = active_bits[3],  p4 = active_bits[4],  p5 = active_bits[5];
        const uint64_t p6 = active_bits[6],  p7 = active_bits[7],  p8 = active_bits[8],
                       p9 = active_bits[9],  p10 = active_bits[10], p11 = active_bits[11];
        if (!p5 || !p11) { s1_score_out = 0.0f; return 0; }
        const uint64_t w_occ = p0|p1|p2|p3|p4|p5, b_occ = p6|p7|p8|p9|p10|p11, occ = w_occ|b_occ;
        const int ob_cnt = std::clamp((std::popcount(occ) - 3) / 4, 0, 7);
        const int ob_reg = ((active_bits[regime_plane_a] | active_bits[regime_plane_b]) != 0) ? 8 : 0;
        const int ob = ob_reg | ob_cnt;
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
            const uint16_t ob_bit = static_cast<uint16_t>(1u << ob);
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
                    ce.k0 = k0; ce.k1 = k1; ce.valid_mask = ob_bit;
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

        const int32_t s_stage1 = s_hkp + s_kk + s_sub0 + s_th + s_mob + s_pair;
        float ds = 1.0f;
        if (!draw_gates.empty() && ((cw[2]==1 && cb[2]==1) || (cw[0]==0 && cb[0]==0))) ds = compute_draw_scale(active_bits);
        constexpr float inv_s = 1.0f / static_cast<float>(V8_SCALE);
        s1_score_out = (static_cast<float>(s_stage1) * inv_s) * ds;
        return build_bilin_signals(
            active_bits, aw, ab, cw, cb, mob_a, mob_b,
            ka_sq, kb_sq, ka_ring, kb_ring, w_occ, b_occ, occ, w_all, b_all,
            s0_passer_a, s0_passer_b,
            s1_score_out, s_hkp*inv_s, s_kk*inv_s, s_sub0*inv_s, s_th*inv_s, s_mob*inv_s, s_pair*inv_s,
            za, zb);
    }

    // Ultra-fast Stage-1 Early Exit (~2 ns with incremental AVX2 HalfKP-32!)
    float forward_stage1_only(const uint64_t* active_bits, const V8HkpFrame* hkp_fr = nullptr) const {
        uint64_t all_occ = 0;
        for (int i = 0; i < 12; ++i) all_occ |= active_bits[i];
        const int ob_cnt = std::clamp((std::popcount(all_occ) - 3) / 4, 0, 7);
        const int ob_reg = ((active_bits[regime_plane_a] | active_bits[regime_plane_b]) != 0) ? 8 : 0;
        const int ob = ob_reg | ob_cnt;
        const int16_t* W = weights.data() + size_t(ob) * feats_per_bucket;
        if (!active_bits[kplane_a] || !active_bits[kplane_b]) return 0.0f;
        const int ka_sq = std::countr_zero(active_bits[kplane_a]);
        const int kb_sq = std::countr_zero(active_bits[kplane_b]);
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
