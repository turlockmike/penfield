#pragma once
// ============================================================================
// Brain-Surgery Neural Network Inference Engine v6 (Multi-Pass Binary Conv + Spiking)
// ----------------------------------------------------------------------------
// ZERO chess rules, ZERO piece-square tables, ZERO heuristics in this file.
// Format bsnn v5:
//   - Stage-1 Early-Exit Cascaded Head (~4 ns, skips full pass when outside window)
//   - Dual-precision Layer 1 CSC (Bank A int32 + Bank B int8 AVX2 movemask spiking)
//   - Multi-Pass 1-Bit Binary Dilated-Conv Block (64 x 64-bit planes = 512B stack):
//       * OP_OR, OP_AND, OP_ANDNOT, OP_NOT, OP_CONST, OP_SHIFT (24 2D shifts),
//         OP_PROP_0..7 (3-pass Kogge-Stone 1-bit dilated conv, strides 1/2/4!)
//       * Popcount binary inner-product readouts (linear + ClampQuadReLU groups)
//   - Layer 2 Sparse/Spiking/Skip-Gated GLU + Layer 3 Dual Scalar Readout
// ============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bsnn {

constexpr uint8_t ACT_IDENTITY   = 0;
constexpr uint8_t ACT_STEP       = 1;
constexpr uint8_t ACT_RELU       = 2;
constexpr uint8_t ACT_CLIP01     = 3;
constexpr uint8_t ACT_CLAMP_QUAD = 4;
constexpr uint8_t ACT_ASYM_LIN   = 5;

constexpr int INIT_STACK_DEPTH = 256;
constexpr int MAX_INPUT_WORDS  = 16;
constexpr int MAX_BNN_PLANES   = 80;

// Pure generic 1-bit 2D Binary Conv opcodes (loaded from brain.bsnn v5)
enum BnnOpcode : uint8_t {
    BNN_OR         = 0,  // P[dst] = P[a] | P[b]
    BNN_AND        = 1,  // P[dst] = P[a] & P[b]
    BNN_ANDNOT     = 2,  // P[dst] = P[a] & ~P[b]
    BNN_NOT        = 3,  // P[dst] = ~P[a]
    BNN_CONST      = 4,  // P[dst] = const_masks[a]
    BNN_SHIFT      = 5,  // P[dst] = shift_2d(P[a], shift_id=b)
    BNN_CONV_MOORE = 6,  // P[dst] = OR_{k in mask b} shift_2d(P[a], k) for k in 0..7
    BNN_CONV_L2    = 7,  // P[dst] = OR_{k in mask b} shift_2d(P[a], 8+k) for k in 0..7
    BNN_PROP_N     = 8,  // 3-pass dilated binary conv along +rank
    BNN_PROP_S     = 9,  // -rank
    BNN_PROP_E     = 10, // +file
    BNN_PROP_W     = 11, // -file
    BNN_PROP_NE    = 12, // +rank, +file
    BNN_PROP_NW    = 13, // +rank, -file
    BNN_PROP_SE    = 14, // -rank, +file
    BNN_PROP_SW    = 15, // -rank, -file
    BNN_PROP_ORTH  = 16, // N | S | E | W dilated conv in 1 op
    BNN_PROP_DIAG  = 17, // NE | NW | SE | SW dilated conv in 1 op
    BNN_PROP_ALL8  = 18, // ORTH | DIAG dilated conv in 1 op
    BNN_OR_ACC     = 19, // P[dst] |= P[a] | P[b]
    BNN_HALF_ADD   = 20, // Carry-save 1-bit counter: P[dst] |= (P[a] & P[b]); P[a] |= P[b]
    BNN_PROP_NS    = 21, // N | S axial dilated conv in 1 op
    BNN_PROP_EW    = 22, // E | W axial dilated conv in 1 op
    BNN_PROP_D1    = 23, // NE | SW diagonal axial dilated conv in 1 op
    BNN_PROP_D2    = 24, // NW | SE diagonal axial dilated conv in 1 op
};

struct BnnOp {
    uint8_t op;
    uint8_t dst;
    uint8_t a;
    uint8_t b;
};
static_assert(sizeof(BnnOp) == 4);

struct BnnReadout {
    uint8_t plane_a;
    uint8_t plane_b;
    uint8_t mode; // 0=popcount, 1=step(popcount>=1)
    uint8_t pad;
    float weight_mg;
    float weight_eg;
};
static_assert(sizeof(BnnReadout) == 12);

struct BnnWeightedReadout {
    uint8_t plane_a;
    uint8_t plane_b;
    uint8_t pad0;
    uint8_t pad1;
    float w_mg[64];
    float w_eg[64];
};
static_assert(sizeof(BnnWeightedReadout) == 516);

struct BnnQuadTerm {
    uint8_t plane_a;
    uint8_t plane_b;
    uint8_t mode; // 0=popcount, 1=step(popcount>=1)
    uint8_t pad;
    float weight;
};
static_assert(sizeof(BnnQuadTerm) == 8);

struct BnnQuadGroup {
    uint16_t term_start;
    uint16_t term_end;
    int16_t  gate_l1;    // optional L1 neuron multiplier (-1 = ungated, >=0 = h1[gate_l1])
    uint16_t pad;
    float bias;
    float out_weight;
    float cap;
};

constexpr uint64_t B_NOT_A  = 0xFEFEFEFEFEFEFEFEULL;
constexpr uint64_t B_NOT_H  = 0x7F7F7F7F7F7F7F7FULL;
constexpr uint64_t B_NOT_AB = 0xFCFCFCFCFCFCFCFCULL;
constexpr uint64_t B_NOT_GH = 0x3F3F3F3F3F3F3F3FULL;

// Generic 2D fixed-offset shifts on an 8x8 binary plane (16 offsets: 8 compass + 8 knight-offset)
inline uint64_t bnn_shift_2d(uint64_t x, uint8_t sid) {
    switch (sid) {
        case 0:  return x << 8;                  // ( +1,  0) N
        case 1:  return x >> 8;                  // ( -1,  0) S
        case 2:  return (x << 1) & B_NOT_A;      // (  0, +1) E
        case 3:  return (x >> 1) & B_NOT_H;      // (  0, -1) W
        case 4:  return (x << 9) & B_NOT_A;      // ( +1, +1) NE
        case 5:  return (x << 7) & B_NOT_H;      // ( +1, -1) NW
        case 6:  return (x >> 7) & B_NOT_A;      // ( -1, +1) SE
        case 7:  return (x >> 9) & B_NOT_H;      // ( -1, -1) SW
        // 2x1 / 1x2 offsets (8..15)
        case 8:  return (x << 17) & B_NOT_A;     // (+2, +1)
        case 9:  return (x << 15) & B_NOT_H;     // (+2, -1)
        case 10: return (x << 10) & B_NOT_AB;    // (+1, +2)
        case 11: return (x << 6)  & B_NOT_GH;    // (+1, -2)
        case 12: return (x >> 6)  & B_NOT_AB;    // (-1, +2)
        case 13: return (x >> 10) & B_NOT_GH;    // (-1, -2)
        case 14: return (x >> 15) & B_NOT_A;     // (-2, +1)
        case 15: return (x >> 17) & B_NOT_H;     // (-2, -1)
        default: return 0ULL;
    }
}

inline uint64_t bnn_conv_moore(uint64_t x, uint8_t mask) {
    if (!x) return 0ULL;
    if (mask == 0xFF) {
        uint64_t h = ((x << 1) & B_NOT_A) | ((x >> 1) & B_NOT_H);
        uint64_t s = x | h;
        return h | (s << 8) | (s >> 8);
    }
    if (mask == 0x30) return ((x << 9) & B_NOT_A) | ((x << 7) & B_NOT_H);
    if (mask == 0xC0) return ((x >> 7) & B_NOT_A) | ((x >> 9) & B_NOT_H);
    uint64_t out = 0ULL;
    for (uint8_t k = 0; k < 8; ++k) {
        if (mask & (1u << k)) out |= bnn_shift_2d(x, k);
    }
    return out;
}

inline uint64_t bnn_conv_l2(uint64_t x, uint8_t mask) {
    if (!x) return 0ULL;
    if (mask == 0xFF) {
        uint64_t l1 = (x >> 1) & B_NOT_H;
        uint64_t l2 = (x >> 2) & B_NOT_GH;
        uint64_t r1 = (x << 1) & B_NOT_A;
        uint64_t r2 = (x << 2) & B_NOT_AB;
        uint64_t h1 = l1 | r1;
        uint64_t h2 = l2 | r2;
        return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
    }
    uint64_t out = 0ULL;
    for (uint8_t k = 0; k < 8; ++k) {
        if (mask & (1u << k)) out |= bnn_shift_2d(x, static_cast<uint8_t>(8 + k));
    }
    return out;
}

inline uint64_t bnn_prop_ns(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
    uint64_t out = 0ULL;
    { uint64_t g = g0, p = empty; g |= p & (g << 8); p &= (p << 8); g |= p & (g << 16); p &= (p << 16); g |= p & (g << 32); out |= (g << 8); }
    { uint64_t g = g0, p = empty; g |= p & (g >> 8); p &= (p >> 8); g |= p & (g >> 16); p &= (p >> 16); g |= p & (g >> 32); out |= (g >> 8); }
    return out;
}

inline uint64_t bnn_prop_ew(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
    uint64_t out = 0ULL;
    { uint64_t g = g0, p = empty & B_NOT_A; g |= p & (g << 1); p &= (p << 1); g |= p & (g << 2); p &= (p << 2); g |= p & (g << 4); out |= (g << 1) & B_NOT_A; }
    { uint64_t g = g0, p = empty & B_NOT_H; g |= p & (g >> 1); p &= (p >> 1); g |= p & (g >> 2); p &= (p >> 2); g |= p & (g >> 4); out |= (g >> 1) & B_NOT_H; }
    return out;
}

inline uint64_t bnn_prop_d1(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
    uint64_t out = 0ULL;
    { uint64_t g = g0, p = empty & B_NOT_A; g |= p & (g << 9); p &= (p << 9); g |= p & (g << 18); p &= (p << 18); g |= p & (g << 36); out |= (g << 9) & B_NOT_A; }
    { uint64_t g = g0, p = empty & B_NOT_H; g |= p & (g >> 9); p &= (p >> 9); g |= p & (g >> 18); p &= (p >> 18); g |= p & (g >> 36); out |= (g >> 9) & B_NOT_H; }
    return out;
}

inline uint64_t bnn_prop_d2(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
    uint64_t out = 0ULL;
    { uint64_t g = g0, p = empty & B_NOT_H; g |= p & (g << 7); p &= (p << 7); g |= p & (g << 14); p &= (p << 14); g |= p & (g << 28); out |= (g << 7) & B_NOT_H; }
    { uint64_t g = g0, p = empty & B_NOT_A; g |= p & (g >> 7); p &= (p >> 7); g |= p & (g >> 14); p &= (p >> 14); g |= p & (g >> 28); out |= (g >> 7) & B_NOT_A; }
    return out;
}

// Generic 8x8 2D grid single-bit orthogonal/diagonal ray-cast accelerator (BMI2 PEXT).
// 100% generic grid geometry (zero chess rules); bit-exact identical to Kogge-Stone propagation!
struct BnnRayTables {
    uint64_t orth_mask[64]{};
    uint64_t diag_mask[64]{};
    uint32_t orth_off[64]{};
    uint32_t diag_off[64]{};
    std::vector<uint64_t> orth_tbl;
    std::vector<uint64_t> diag_tbl;
    uint64_t l2_tbl[64]{};

    static inline uint64_t slow_orth(int sq, uint64_t occ) {
        int r = sq >> 3, f = sq & 7;
        uint64_t a = 0;
        for (int nr = r + 1; nr < 8; ++nr) { uint64_t b = 1ULL << (nr * 8 + f); a |= b; if (occ & b) break; }
        for (int nr = r - 1; nr >= 0; --nr) { uint64_t b = 1ULL << (nr * 8 + f); a |= b; if (occ & b) break; }
        for (int nf = f + 1; nf < 8; ++nf) { uint64_t b = 1ULL << (r * 8 + nf); a |= b; if (occ & b) break; }
        for (int nf = f - 1; nf >= 0; --nf) { uint64_t b = 1ULL << (r * 8 + nf); a |= b; if (occ & b) break; }
        return a;
    }

    static inline uint64_t slow_diag(int sq, uint64_t occ) {
        int r = sq >> 3, f = sq & 7;
        uint64_t a = 0;
        for (int nr = r + 1, nf = f + 1; nr < 8 && nf < 8; ++nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
        for (int nr = r + 1, nf = f - 1; nr < 8 && nf >= 0; ++nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
        for (int nr = r - 1, nf = f + 1; nr >= 0 && nf < 8; --nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
        for (int nr = r - 1, nf = f - 1; nr >= 0 && nf >= 0; --nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
        return a;
    }

    BnnRayTables() {
        for (int sq = 0; sq < 64; ++sq) {
            l2_tbl[sq] = bnn_conv_l2(1ULL << sq, 0xFF);
        }
#if defined(__BMI2__)
        uint32_t oo = 0, dd = 0;
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, f = sq & 7;
            uint64_t om = 0, dm = 0;
            for (int nr = r + 1; nr < 7; ++nr) om |= (1ULL << (nr * 8 + f));
            for (int nr = r - 1; nr > 0; --nr) om |= (1ULL << (nr * 8 + f));
            for (int nf = f + 1; nf < 7; ++nf) om |= (1ULL << (r * 8 + nf));
            for (int nf = f - 1; nf > 0; --nf) om |= (1ULL << (r * 8 + nf));
            orth_mask[sq] = om; orth_off[sq] = oo; oo += (1U << std::popcount(om));

            for (int nr = r + 1, nf = f + 1; nr < 7 && nf < 7; ++nr, ++nf) dm |= (1ULL << (nr * 8 + nf));
            for (int nr = r + 1, nf = f - 1; nr < 7 && nf > 0; ++nr, --nf) dm |= (1ULL << (nr * 8 + nf));
            for (int nr = r - 1, nf = f + 1; nr > 0 && nf < 7; --nr, ++nf) dm |= (1ULL << (nr * 8 + nf));
            for (int nr = r - 1, nf = f - 1; nr > 0 && nf > 0; --nr, --nf) dm |= (1ULL << (nr * 8 + nf));
            diag_mask[sq] = dm; diag_off[sq] = dd; dd += (1U << std::popcount(dm));
        }
        orth_tbl.resize(oo);
        diag_tbl.resize(dd);
        for (int sq = 0; sq < 64; ++sq) {
            uint64_t m = orth_mask[sq], sub = 0;
            do { orth_tbl[orth_off[sq] + _pext_u64(sub, m)] = slow_orth(sq, sub); sub = (sub - m) & m; } while (sub);
            m = diag_mask[sq]; sub = 0;
            do { diag_tbl[diag_off[sq] + _pext_u64(sub, m)] = slow_diag(sq, sub); sub = (sub - m) & m; } while (sub);
        }
#endif
    }

    inline uint64_t ray_orth(int sq, uint64_t occ) const {
#if defined(__BMI2__)
        return orth_tbl[orth_off[sq] + _pext_u64(occ, orth_mask[sq])];
#else
        return slow_orth(sq, occ);
#endif
    }

    inline uint64_t ray_diag(int sq, uint64_t occ) const {
#if defined(__BMI2__)
        return diag_tbl[diag_off[sq] + _pext_u64(occ, diag_mask[sq])];
#else
        return slow_diag(sq, occ);
#endif
    }
};

inline const BnnRayTables& bnn_rays() {
    static const BnnRayTables t;
    return t;
}

inline uint64_t bnn_prop_orth(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
#if defined(__BMI2__)
    const auto& rt = bnn_rays();
    const uint64_t occ = ~empty;
    uint64_t out = 0ULL;
    while (g0) {
        int sq = std::countr_zero(g0);
        g0 &= g0 - 1;
        out |= rt.ray_orth(sq, occ);
    }
    return out;
#else
    return bnn_prop_ns(g0, empty) | bnn_prop_ew(g0, empty);
#endif
}

inline uint64_t bnn_prop_diag(uint64_t g0, uint64_t empty) {
    if (!g0) return 0ULL;
#if defined(__BMI2__)
    const auto& rt = bnn_rays();
    const uint64_t occ = ~empty;
    uint64_t out = 0ULL;
    while (g0) {
        int sq = std::countr_zero(g0);
        g0 &= g0 - 1;
        out |= rt.ray_diag(sq, occ);
    }
    return out;
#else
    return bnn_prop_d1(g0, empty) | bnn_prop_d2(g0, empty);
#endif
}

// 3-pass Kogge-Stone 1-bit dilated Step-GLU conv propagation (strides 1, 2, 4)
inline uint64_t bnn_dilated_prop(uint64_t g, uint64_t empty, uint8_t op) {
    if (!g) return 0ULL;
    switch (op) {
        case BNN_PROP_N: {
            uint64_t p = empty;
            g |= p & (g << 8);  p &= (p << 8);
            g |= p & (g << 16); p &= (p << 16);
            g |= p & (g << 32);
            return g << 8;
        }
        case BNN_PROP_S: {
            uint64_t p = empty;
            g |= p & (g >> 8);  p &= (p >> 8);
            g |= p & (g >> 16); p &= (p >> 16);
            g |= p & (g >> 32);
            return g >> 8;
        }
        case BNN_PROP_E: {
            uint64_t p = empty & B_NOT_A;
            g |= p & (g << 1); p &= (p << 1);
            g |= p & (g << 2); p &= (p << 2);
            g |= p & (g << 4);
            return (g << 1) & B_NOT_A;
        }
        case BNN_PROP_W: {
            uint64_t p = empty & B_NOT_H;
            g |= p & (g >> 1); p &= (p >> 1);
            g |= p & (g >> 2); p &= (p >> 2);
            g |= p & (g >> 4);
            return (g >> 1) & B_NOT_H;
        }
        case BNN_PROP_NE: {
            uint64_t p = empty & B_NOT_A;
            g |= p & (g << 9);  p &= (p << 9);
            g |= p & (g << 18); p &= (p << 18);
            g |= p & (g << 36);
            return (g << 9) & B_NOT_A;
        }
        case BNN_PROP_NW: {
            uint64_t p = empty & B_NOT_H;
            g |= p & (g << 7);  p &= (p << 7);
            g |= p & (g << 14); p &= (p << 14);
            g |= p & (g << 28);
            return (g << 7) & B_NOT_H;
        }
        case BNN_PROP_SE: {
            uint64_t p = empty & B_NOT_A;
            g |= p & (g >> 7);  p &= (p >> 7);
            g |= p & (g >> 14); p &= (p >> 14);
            g |= p & (g >> 28);
            return (g >> 7) & B_NOT_A;
        }
        case BNN_PROP_SW: {
            uint64_t p = empty & B_NOT_H;
            g |= p & (g >> 9);  p &= (p >> 9);
            g |= p & (g >> 18); p &= (p >> 18);
            g |= p & (g >> 36);
            return (g >> 9) & B_NOT_H;
        }
        default: return 0ULL;
    }
}

inline float apply_act_f(float z, uint8_t act) {
    switch (act) {
        case ACT_IDENTITY:   return z;
        case ACT_STEP:       return (z >= -1e-6f) ? 1.0f : 0.0f;
        case ACT_RELU:       return (z > 0.0f) ? z : 0.0f;
        case ACT_CLIP01:     return (z <= 0.0f) ? 0.0f : (z >= 1.0f ? 1.0f : z);
        case ACT_CLAMP_QUAD: {
            if (z <= 0.0f) return 0.0f;
            float sq = z * z;
            return (sq > 100.0f) ? 100.0f : sq;
        }
        case ACT_ASYM_LIN:   return (z >= 0.0f) ? z : (2.0f * z);
        default: return z;
    }
}

} // namespace bsnn
#include "nn_v7.hpp"
#include "nn_v8.hpp"
namespace bsnn {

struct NetworkWeights {
    uint32_t version = 5;
    uint32_t num_inputs = 0;
    uint32_t h1_i32 = 0;
    uint32_t h1_i8  = 0;
    uint32_t h1 = 0;
    uint32_t h2 = 0;
    int32_t fixed_scale = 256;
    float inv_scale = 1.0f / 256.0f;
    float l3_bias = 0.0f;

    // Layer 1 Bank A (int32)
    std::vector<uint8_t>  l1_i32_acts;
    std::vector<int32_t>  l1_i32_biases;
    std::vector<uint32_t> csc32_col_ptr;
    std::vector<uint16_t> csc32_row_idx;
    std::vector<int32_t>  csc32_vals;

    // Layer 1 Bank B (int8)
    std::vector<uint8_t>  l1_i8_acts;
    std::vector<int8_t>   l1_i8_biases;
    std::vector<uint32_t> csc8_col_ptr;
    std::vector<uint16_t> csc8_row_idx;
    std::vector<int8_t>   csc8_vals;

    // Layer 2 & 3
    std::vector<uint8_t>  l2_act_a;
    std::vector<uint8_t>  l2_act_b;
    std::vector<float>    l2_bias_a;
    std::vector<float>    l2_bias_b;
    std::vector<float>    l3_weights;
    std::vector<float>    l3_scale_weights;
    std::vector<int16_t>  l2_gate_input;

    std::vector<uint32_t> wa_row_ptr;
    std::vector<uint16_t> wa_col_idx;
    std::vector<float>    wa_vals;

    std::vector<uint32_t> wb_row_ptr;
    std::vector<uint16_t> wb_col_idx;
    std::vector<float>    wb_vals;

    // Multi-Pass 1-Bit Binary Dilated-Conv Block (bsnn v5/v6)
    std::vector<uint64_t>           bnn_consts;
    std::vector<BnnOp>              bnn_ops;
    std::vector<BnnReadout>         bnn_readouts;
    std::vector<BnnWeightedReadout> bnn_wreadouts;
    std::vector<BnnQuadTerm>        bnn_quad_terms;
    std::vector<BnnQuadGroup>       bnn_quad_groups;

    // Generic Input-Subset Cached Subgraph 0 (bsnn v6: exact 2-plane key memoization!)
    uint8_t                         sub0_in0 = 0;
    uint8_t                         sub0_in1 = 0;
    std::vector<uint8_t>            sub0_out_planes;
    std::vector<BnnOp>              sub0_ops;
    std::vector<BnnReadout>         sub0_readouts;
    std::vector<BnnWeightedReadout> sub0_wreadouts;

    // Scaled-Up Non-Differentiable Multi-Bucket Networks (bsnn v7 / v8)
    V7Network v7;
    V8Network v8;
    inline bool is_fast_bit_net() const { return v7.active || v8.active; }

    // Pre-indexed generic sparsity acceleration tables
    std::vector<uint32_t> always_l2;
    std::vector<uint32_t> scale_l2;
    std::vector<uint32_t> gated_l2_ptr;
    std::vector<uint32_t> gated_l2_idx;
    uint64_t has_gated_mask[MAX_INPUT_WORDS]{};

    std::vector<uint32_t> step_l2_ptr;
    std::vector<uint32_t> step_l2_idx;

    std::vector<uint32_t> fast_col_ptr;
    std::vector<uint8_t>  fast_row_idx;
    std::vector<int32_t>  fast_vals;
    float fast_w0[4]{};
    float fast_w1[4]{};
    uint8_t fast_acts[4]{};
    int32_t fast_biases[4]{};
    bool has_fast_head = false;

    std::vector<uint32_t> wide_l2_units;
    std::vector<float>    wide_wa_dense;
    uint32_t i8_step_wide_end = 0;
    uint32_t i8_wide_limit = 0;
    bool tail_i8_all_step = false;
    uint32_t h1_i8_padded = 0;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        char magic[4];
        f.read(magic, 4);
        if (!f || std::memcmp(magic, "BSNN", 4) != 0) return false;

        f.read(reinterpret_cast<char*>(&version), 4);
        v7.active = false;
        v8.active = false;
        if (version == 7) {
            f.read(reinterpret_cast<char*>(&num_inputs), 4);
            h1_i32 = h1_i8 = h1 = h2 = h1_i8_padded = 0;
            has_fast_head = true;
            return v7.load(f);
        }
        if (version >= 8 && version <= 16) {
            num_inputs = 773;
            h1_i32 = h1_i8 = h1 = h2 = h1_i8_padded = 0;
            has_fast_head = true;
            return v8.load(f, version);
        }
        if (version < 3 || version > 6) return false;

        f.read(reinterpret_cast<char*>(&num_inputs), 4);
        f.read(reinterpret_cast<char*>(&h1_i32), 4);
        f.read(reinterpret_cast<char*>(&h1_i8), 4);
        f.read(reinterpret_cast<char*>(&h2), 4);
        f.read(reinterpret_cast<char*>(&fixed_scale), 4);
        f.read(reinterpret_cast<char*>(&l3_bias), 4);
        h1 = h1_i32 + h1_i8;
        h1_i8_padded = (h1_i8 + 31U) & ~31U;
        inv_scale = 1.0f / static_cast<float>(fixed_scale);

        l1_i32_acts.resize(h1_i32);
        l1_i32_biases.resize(h1_i32);
        csc32_col_ptr.resize(num_inputs + 1);
        f.read(reinterpret_cast<char*>(l1_i32_acts.data()), h1_i32 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l1_i32_biases.data()), h1_i32 * sizeof(int32_t));
        f.read(reinterpret_cast<char*>(csc32_col_ptr.data()), (num_inputs + 1) * sizeof(uint32_t));
        uint32_t nnz32 = csc32_col_ptr[num_inputs];
        csc32_row_idx.resize(nnz32);
        csc32_vals.resize(nnz32);
        if (nnz32 > 0) {
            f.read(reinterpret_cast<char*>(csc32_row_idx.data()), nnz32 * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(csc32_vals.data()), nnz32 * sizeof(int32_t));
        }

        l1_i8_acts.resize(h1_i8);
        l1_i8_biases.resize(h1_i8);
        csc8_col_ptr.resize(num_inputs + 1);
        f.read(reinterpret_cast<char*>(l1_i8_acts.data()), h1_i8 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l1_i8_biases.data()), h1_i8 * sizeof(int8_t));
        f.read(reinterpret_cast<char*>(csc8_col_ptr.data()), (num_inputs + 1) * sizeof(uint32_t));
        uint32_t nnz8 = csc8_col_ptr[num_inputs];
        csc8_row_idx.resize(nnz8);
        csc8_vals.resize(nnz8);
        if (nnz8 > 0) {
            f.read(reinterpret_cast<char*>(csc8_row_idx.data()), nnz8 * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(csc8_vals.data()), nnz8 * sizeof(int8_t));
        }

        l2_act_a.resize(h2);
        l2_act_b.resize(h2);
        l2_bias_a.resize(h2);
        l2_bias_b.resize(h2);
        l3_weights.resize(h2);
        l3_scale_weights.assign(h2, 0.0f);
        l2_gate_input.resize(h2);
        f.read(reinterpret_cast<char*>(l2_act_a.data()), h2 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l2_act_b.data()), h2 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l2_bias_a.data()), h2 * sizeof(float));
        f.read(reinterpret_cast<char*>(l2_bias_b.data()), h2 * sizeof(float));
        f.read(reinterpret_cast<char*>(l3_weights.data()), h2 * sizeof(float));
        if (version >= 4) {
            f.read(reinterpret_cast<char*>(l3_scale_weights.data()), h2 * sizeof(float));
        }
        f.read(reinterpret_cast<char*>(l2_gate_input.data()), h2 * sizeof(int16_t));

        wa_row_ptr.resize(h2 + 1);
        f.read(reinterpret_cast<char*>(wa_row_ptr.data()), (h2 + 1) * sizeof(uint32_t));
        uint32_t nnz2a = wa_row_ptr[h2];
        wa_col_idx.resize(nnz2a);
        wa_vals.resize(nnz2a);
        if (nnz2a > 0) {
            f.read(reinterpret_cast<char*>(wa_col_idx.data()), nnz2a * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(wa_vals.data()), nnz2a * sizeof(float));
        }

        wb_row_ptr.resize(h2 + 1);
        f.read(reinterpret_cast<char*>(wb_row_ptr.data()), (h2 + 1) * sizeof(uint32_t));
        uint32_t nnz2b = wb_row_ptr[h2];
        wb_col_idx.resize(nnz2b);
        wb_vals.resize(nnz2b);
        if (nnz2b > 0) {
            f.read(reinterpret_cast<char*>(wb_col_idx.data()), nnz2b * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(wb_vals.data()), nnz2b * sizeof(float));
        }

        bnn_consts.clear();
        bnn_ops.clear();
        bnn_readouts.clear();
        bnn_wreadouts.clear();
        bnn_quad_terms.clear();
        bnn_quad_groups.clear();
        sub0_out_planes.clear();
        sub0_ops.clear();
        sub0_readouts.clear();
        sub0_wreadouts.clear();
        if (version >= 5) {
            uint32_t n_const = 0, n_ops = 0, n_ro = 0, n_qt = 0, n_qg = 0;
            f.read(reinterpret_cast<char*>(&n_const), 4);
            f.read(reinterpret_cast<char*>(&n_ops), 4);
            f.read(reinterpret_cast<char*>(&n_ro), 4);
            f.read(reinterpret_cast<char*>(&n_qt), 4);
            f.read(reinterpret_cast<char*>(&n_qg), 4);
            bnn_consts.resize(n_const);
            bnn_ops.resize(n_ops);
            bnn_readouts.resize(n_ro);
            bnn_quad_terms.resize(n_qt);
            bnn_quad_groups.resize(n_qg);
            if (n_const) f.read(reinterpret_cast<char*>(bnn_consts.data()), n_const * sizeof(uint64_t));
            if (n_ops)   f.read(reinterpret_cast<char*>(bnn_ops.data()), n_ops * sizeof(BnnOp));
            if (n_ro)    f.read(reinterpret_cast<char*>(bnn_readouts.data()), n_ro * sizeof(BnnReadout));
            if (n_qt)    f.read(reinterpret_cast<char*>(bnn_quad_terms.data()), n_qt * sizeof(BnnQuadTerm));
            if (n_qg)    f.read(reinterpret_cast<char*>(bnn_quad_groups.data()), n_qg * sizeof(BnnQuadGroup));
        }
        if (version >= 6) {
            uint8_t n_out = 0, pad0 = 0;
            uint32_t n_s0_ops = 0, n_s0_ro = 0, n_s0_wro = 0, n_bnn_wro = 0;
            f.read(reinterpret_cast<char*>(&sub0_in0), 1);
            f.read(reinterpret_cast<char*>(&sub0_in1), 1);
            f.read(reinterpret_cast<char*>(&n_out), 1);
            f.read(reinterpret_cast<char*>(&pad0), 1);
            f.read(reinterpret_cast<char*>(&n_s0_ops), 4);
            f.read(reinterpret_cast<char*>(&n_s0_ro), 4);
            f.read(reinterpret_cast<char*>(&n_s0_wro), 4);
            f.read(reinterpret_cast<char*>(&n_bnn_wro), 4);
            sub0_out_planes.resize(n_out);
            sub0_ops.resize(n_s0_ops);
            sub0_readouts.resize(n_s0_ro);
            sub0_wreadouts.resize(n_s0_wro);
            bnn_wreadouts.resize(n_bnn_wro);
            if (n_out)     f.read(reinterpret_cast<char*>(sub0_out_planes.data()), n_out * sizeof(uint8_t));
            if (n_s0_ops)  f.read(reinterpret_cast<char*>(sub0_ops.data()), n_s0_ops * sizeof(BnnOp));
            if (n_s0_ro)   f.read(reinterpret_cast<char*>(sub0_readouts.data()), n_s0_ro * sizeof(BnnReadout));
            if (n_s0_wro)  f.read(reinterpret_cast<char*>(sub0_wreadouts.data()), n_s0_wro * sizeof(BnnWeightedReadout));
            if (n_bnn_wro) f.read(reinterpret_cast<char*>(bnn_wreadouts.data()), n_bnn_wro * sizeof(BnnWeightedReadout));
        }

        if (!f) return false;
        build_dispatch_tables();
        return true;
    }

    void build_dispatch_tables() {
        always_l2.clear();
        scale_l2.clear();
        wide_l2_units.clear();
        std::memset(has_gated_mask, 0, sizeof(has_gated_mask));

        for (uint32_t j = 0; j < h2; ++j) {
            if (l3_scale_weights[j] == 0.0f && l2_gate_input[j] < 0) {
                uint32_t fanin = wa_row_ptr[j + 1] - wa_row_ptr[j];
                if ((j < 2 || fanin > 64) && wide_l2_units.size() < 4) {
                    wide_l2_units.push_back(j);
                }
            }
        }

        const size_t nw = wide_l2_units.size();
        wide_wa_dense.assign(static_cast<size_t>(h1) * nw, 0.0f);
        i8_wide_limit = 0;
        for (size_t wi = 0; wi < nw; ++wi) {
            uint32_t j = wide_l2_units[wi];
            for (uint32_t k = wa_row_ptr[j]; k < wa_row_ptr[j + 1]; ++k) {
                uint16_t col = wa_col_idx[k];
                wide_wa_dense[static_cast<size_t>(col) * nw + wi] = wa_vals[k];
                if (col >= h1_i32) {
                    uint32_t local = col - h1_i32 + 1;
                    if (local > i8_wide_limit) i8_wide_limit = local;
                }
            }
        }

        i8_step_wide_end = 0;
        while (i8_step_wide_end < h1_i8 && l1_i8_acts[i8_step_wide_end] == ACT_STEP) {
            if (i8_step_wide_end >= i8_wide_limit) break;
            ++i8_step_wide_end;
        }

        tail_i8_all_step = (i8_wide_limit < h1_i8);
        for (uint32_t i = i8_wide_limit; i < h1_i8; ++i) {
            if (l1_i8_acts[i] != ACT_STEP) {
                tail_i8_all_step = false;
                break;
            }
        }

        std::vector<std::vector<uint32_t>> by_in(num_inputs);
        std::vector<std::vector<uint32_t>> by_step(i8_step_wide_end);

        for (uint32_t j = 0; j < h2; ++j) {
            if (std::find(wide_l2_units.begin(), wide_l2_units.end(), j) != wide_l2_units.end()) continue;
            if (l3_scale_weights[j] != 0.0f) {
                scale_l2.push_back(j);
                continue;
            }
            uint32_t ws = wa_row_ptr[j], we = wa_row_ptr[j + 1];
            if (l2_gate_input[j] < 0 && (we - ws) == 1 && l2_bias_a[j] == 0.0f
                && wa_vals[ws] == 1.0f && l2_act_a[j] == ACT_IDENTITY) {
                uint16_t col = wa_col_idx[ws];
                if (col >= h1_i32 && (col - h1_i32) < i8_step_wide_end) {
                    by_step[col - h1_i32].push_back(j);
                    continue;
                }
            }
            int16_t g = l2_gate_input[j];
            if (g >= 0 && static_cast<uint32_t>(g) < num_inputs) {
                by_in[g].push_back(j);
                has_gated_mask[g >> 6] |= (1ULL << (g & 63));
            } else {
                always_l2.push_back(j);
            }
        }

        step_l2_ptr.assign(i8_step_wide_end + 1, 0);
        step_l2_idx.clear();
        for (uint32_t s = 0; s < i8_step_wide_end; ++s) {
            for (uint32_t j : by_step[s]) step_l2_idx.push_back(j);
            step_l2_ptr[s + 1] = static_cast<uint32_t>(step_l2_idx.size());
        }

        gated_l2_ptr.assign(num_inputs + 1, 0);
        gated_l2_idx.clear();
        for (uint32_t f = 0; f < num_inputs; ++f) {
            for (uint32_t j : by_in[f]) gated_l2_idx.push_back(j);
            gated_l2_ptr[f + 1] = static_cast<uint32_t>(gated_l2_idx.size());
        }

        has_fast_head = (h1_i32 >= 4 && wide_l2_units.size() == 2);
        if (has_fast_head) {
            for (int r = 0; r < 4; ++r) {
                fast_acts[r] = l1_i32_acts[r];
                fast_biases[r] = l1_i32_biases[r];
                fast_w0[r] = wide_wa_dense[r * 2];
                fast_w1[r] = wide_wa_dense[r * 2 + 1];
            }
            fast_col_ptr.assign(num_inputs + 1, 0);
            fast_row_idx.clear();
            fast_vals.clear();
            for (uint32_t f = 0; f < num_inputs; ++f) {
                for (uint32_t k = csc32_col_ptr[f]; k < csc32_col_ptr[f + 1]; ++k) {
                    if (csc32_row_idx[k] < 4) {
                        fast_row_idx.push_back(static_cast<uint8_t>(csc32_row_idx[k]));
                        fast_vals.push_back(csc32_vals[k]);
                    }
                }
                fast_col_ptr[f + 1] = static_cast<uint32_t>(fast_row_idx.size());
            }
        }
    }
};

struct LazyFrame {
    bool computed = false;
    uint8_t n_add = 0;
    uint8_t n_sub = 0;
    int16_t added[10]{};
    int16_t removed[10]{};
    int32_t fast_acc[4]{};
};

class Evaluator {
public:
    static constexpr uint32_t SUB0_CACHE_SIZE = 4096;
    struct Sub0CacheEntry {
        uint64_t k0 = ~0ULL;
        uint64_t k1 = ~0ULL;
        float mg = 0.0f;
        float eg = 0.0f;
        uint64_t planes[12]{};
    };

    const NetworkWeights* net = nullptr;
    std::vector<int32_t> acc32_stack;
    std::vector<int8_t>  acc8_stack;
    std::vector<LazyFrame> frames;
    std::vector<float> h1_buf;
    std::vector<Sub0CacheEntry> sub0_cache;
    std::vector<V7Network::Sub0CacheEntry> v7_cache;
    std::vector<V8Network::Sub0CacheEntry> v8_cache;
    mutable std::vector<V8Network::V8HkpFrame> v8_hkp;
    mutable std::vector<V8Network::V15SpecFrame> v15_spec;
    mutable std::vector<V8Network::V16HmFrame> v16_hm;
    uint64_t active_bits[MAX_INPUT_WORDS]{};
    int num_words = 0;
    int sp = 0;
    int capacity = 0;

    void init(const NetworkWeights* weights) {
        net = weights;
        capacity = INIT_STACK_DEPTH;
        if (net->is_fast_bit_net()) {
            frames.assign(capacity, LazyFrame{});
            if (net->v7.active) v7_cache.assign(SUB0_CACHE_SIZE, V7Network::Sub0CacheEntry{});
            if (net->v8.active) {
                v8_cache.assign(SUB0_CACHE_SIZE, V8Network::Sub0CacheEntry{});
                v8_hkp.assign(capacity, V8Network::V8HkpFrame{});
                if (net->v8.has_v15_spec) v15_spec.assign(capacity, V8Network::V15SpecFrame{});
                else v15_spec.clear();
                if (net->v8.has_v16_hm) v16_hm.assign(capacity, V8Network::V16HmFrame{});
                else v16_hm.clear();
            }
            num_words = static_cast<int>((net->num_inputs + 63) / 64);
            reset_empty();
            return;
        }
        acc32_stack.assign(static_cast<size_t>(capacity) * net->h1_i32, 0);
        acc8_stack.assign(static_cast<size_t>(capacity) * net->h1_i8_padded, -1);
        frames.assign(capacity, LazyFrame{});
        h1_buf.assign(net->h1, 0.0f);
        sub0_cache.assign(SUB0_CACHE_SIZE, Sub0CacheEntry{});
        num_words = static_cast<int>((net->num_inputs + 63) / 64);
        reset_empty();
    }

    void reset_empty() {
        sp = 0;
        std::memset(active_bits, 0, sizeof(active_bits));
        frames[0].computed = true;
        frames[0].n_add = 0;
        frames[0].n_sub = 0;
        if (net->is_fast_bit_net()) {
            if (!v8_hkp.empty()) v8_hkp[0].valid = false;
            if (!v15_spec.empty()) v15_spec[0].valid = false;
            if (!v16_hm.empty()) v16_hm[0].valid = false;
            return;
        }
        std::memcpy(acc32_stack.data(), net->l1_i32_biases.data(), net->h1_i32 * sizeof(int32_t));
        std::memset(acc8_stack.data(), -1, net->h1_i8_padded * sizeof(int8_t));
        std::memcpy(acc8_stack.data(), net->l1_i8_biases.data(), net->h1_i8 * sizeof(int8_t));
        if (net->has_fast_head) {
            std::memcpy(frames[0].fast_acc, net->fast_biases, 4 * sizeof(int32_t));
        }
    }

    inline void push() {
        if (sp + 2 >= capacity) {
            capacity *= 2;
            if (!net->is_fast_bit_net()) {
                acc32_stack.resize(static_cast<size_t>(capacity) * net->h1_i32);
                acc8_stack.resize(static_cast<size_t>(capacity) * net->h1_i8_padded, -1);
            } else if (net->v8.active) {
                v8_hkp.resize(capacity);
                if (!v15_spec.empty()) v15_spec.resize(capacity);
                if (!v16_hm.empty()) v16_hm.resize(capacity);
            }
            frames.resize(capacity);
        }
        if (net->is_fast_bit_net()) {
            ++sp;
            frames[sp].n_add = 0;
            frames[sp].n_sub = 0;
            if (!v8_hkp.empty()) v8_hkp[sp].valid = false;
            if (!v15_spec.empty()) v15_spec[sp].valid = false;
            if (!v16_hm.empty()) v16_hm[sp].valid = false;
            return;
        }
        const int32_t* prev_fast = frames[sp].fast_acc;
        ++sp;
        frames[sp].computed = false;
        frames[sp].n_add = 0;
        frames[sp].n_sub = 0;
        std::memcpy(frames[sp].fast_acc, prev_fast, 4 * sizeof(int32_t));
    }

    inline void pop() {
        const LazyFrame& fr = frames[sp];
        for (uint8_t i = 0; i < fr.n_add; ++i) {
            int f = fr.added[i];
            active_bits[f >> 6] &= ~(1ULL << (f & 63));
        }
        for (uint8_t i = 0; i < fr.n_sub; ++i) {
            int f = fr.removed[i];
            active_bits[f >> 6] |= (1ULL << (f & 63));
        }
        --sp;
    }

    inline void add_feature(int feat) {
        active_bits[feat >> 6] |= (1ULL << (feat & 63));
        if (net->is_fast_bit_net()) {
            if (sp > 0) frames[sp].added[frames[sp].n_add++] = static_cast<int16_t>(feat);
            else {
                if (!v8_hkp.empty()) v8_hkp[0].valid = false;
                if (!v15_spec.empty()) v15_spec[0].valid = false;
                if (!v16_hm.empty()) v16_hm[0].valid = false;
            }
            return;
        }
        if (net->has_fast_head) {
            int32_t* fa = frames[sp].fast_acc;
            const uint32_t s = net->fast_col_ptr[feat], e = net->fast_col_ptr[feat + 1];
            const uint8_t* rows = net->fast_row_idx.data();
            const int32_t* vals = net->fast_vals.data();
            for (uint32_t k = s; k < e; ++k) fa[rows[k]] += vals[k];
        }
        if (frames[sp].computed) {
            apply_add(acc32_stack.data() + static_cast<size_t>(sp) * net->h1_i32,
                      acc8_stack.data()  + static_cast<size_t>(sp) * net->h1_i8_padded, feat);
        } else {
            frames[sp].added[frames[sp].n_add++] = static_cast<int16_t>(feat);
        }
    }

    inline void sub_feature(int feat) {
        active_bits[feat >> 6] &= ~(1ULL << (feat & 63));
        if (net->is_fast_bit_net()) {
            if (sp > 0) frames[sp].removed[frames[sp].n_sub++] = static_cast<int16_t>(feat);
            else {
                if (!v8_hkp.empty()) v8_hkp[0].valid = false;
                if (!v15_spec.empty()) v15_spec[0].valid = false;
                if (!v16_hm.empty()) v16_hm[0].valid = false;
            }
            return;
        }
        if (net->has_fast_head) {
            int32_t* fa = frames[sp].fast_acc;
            const uint32_t s = net->fast_col_ptr[feat], e = net->fast_col_ptr[feat + 1];
            const uint8_t* rows = net->fast_row_idx.data();
            const int32_t* vals = net->fast_vals.data();
            for (uint32_t k = s; k < e; ++k) fa[rows[k]] -= vals[k];
        }
        if (frames[sp].computed) {
            apply_sub(acc32_stack.data() + static_cast<size_t>(sp) * net->h1_i32,
                      acc8_stack.data()  + static_cast<size_t>(sp) * net->h1_i8_padded, feat);
        } else {
            frames[sp].removed[frames[sp].n_sub++] = static_cast<int16_t>(feat);
        }
    }

    inline const V8Network::V8HkpFrame* materialize_v8_hkp() const {
        if (v8_hkp[sp].valid) return &v8_hkp[sp];
        const auto& v = net->v8;
        int base = sp;
        while (base > 0 && !v8_hkp[base].valid) --base;
        if (!v8_hkp[base].valid) {
            // Recompute directly at sp from active_bits (base == 0 root init!)
            v.recompute_hkp_side_a(active_bits, v8_hkp[sp]);
            v.recompute_hkp_side_b(active_bits, v8_hkp[sp]);
            v8_hkp[sp].valid = true;
            return &v8_hkp[sp];
        }
        // Check if either king plane changed anywhere between base+1 .. sp
        bool king_a_moved = false, king_b_moved = false;
        const int ka_lo = v.kplane_a << 6, ka_hi = ka_lo + 64;
        const int kb_lo = v.kplane_b << 6, kb_hi = kb_lo + 64;
        for (int p = base + 1; p <= sp; ++p) {
            const LazyFrame& fr = frames[p];
            for (uint8_t i = 0; i < fr.n_add; ++i) {
                int f = fr.added[i];
                if (f >= ka_lo && f < ka_hi) king_a_moved = true;
                else if (f >= kb_lo && f < kb_hi) king_b_moved = true;
            }
            for (uint8_t i = 0; i < fr.n_sub; ++i) {
                int f = fr.removed[i];
                if (f >= ka_lo && f < ka_hi) king_a_moved = true;
                else if (f >= kb_lo && f < kb_hi) king_b_moved = true;
            }
        }
        // Copy parent frame to sp (only updating non-moved king side incrementally!)
        V8Network::V8HkpFrame& dst = v8_hkp[sp];
        dst = v8_hkp[base];
        const bool inc_a = !king_a_moved;
        const bool inc_b = !king_b_moved;
        if (inc_a || inc_b) {
            const bool cache_mid = (inc_a && inc_b);
            for (int p = base + 1; p <= sp; ++p) {
                const LazyFrame& fr = frames[p];
                for (uint8_t i = 0; i < fr.n_sub; ++i) v.apply_hkp_feat_delta(dst, fr.removed[i], false, inc_a, inc_b);
                for (uint8_t i = 0; i < fr.n_add; ++i) v.apply_hkp_feat_delta(dst, fr.added[i],   true,  inc_a, inc_b);
                if (cache_mid && p < sp) {
                    v8_hkp[p] = dst;
                    v8_hkp[p].valid = true;
                }
            }
        }
        if (king_a_moved) v.recompute_hkp_side_a(active_bits, dst);
        if (king_b_moved) v.recompute_hkp_side_b(active_bits, dst);
        dst.valid = true;
        return &dst;
    }

    inline const V8Network::V15SpecFrame* materialize_v15_spec() const {
        if (v15_spec.empty()) return nullptr;
        if (v15_spec[sp].valid) return &v15_spec[sp];
        const auto& v = net->v8;
        int base = sp;
        while (base > 0 && !v15_spec[base].valid) --base;
        if (!v15_spec[base].valid) {
            v.recompute_v15_spec(active_bits, v15_spec[sp]);
            return &v15_spec[sp];
        }
        V8Network::V15SpecFrame& dst = v15_spec[sp];
        dst = v15_spec[base];
        for (int p = base + 1; p <= sp; ++p) {
            const LazyFrame& fr = frames[p];
            for (uint8_t i = 0; i < fr.n_sub; ++i) v.apply_spec_feat_delta(dst, fr.removed[i], false);
            for (uint8_t i = 0; i < fr.n_add; ++i) v.apply_spec_feat_delta(dst, fr.added[i],   true);
        }
        dst.valid = true;
        return &dst;
    }

    inline const V8Network::V16HmFrame* materialize_v16_hm() const {
        if (v16_hm.empty()) return nullptr;
        if (v16_hm[sp].valid) return &v16_hm[sp];
        const auto& v = net->v8;
        int base = sp;
        while (base > 0 && !v16_hm[base].valid) --base;
        if (!v16_hm[base].valid || (sp - base) > 3 || !active_bits[v.kplane_a] || !active_bits[v.kplane_b]) {
            v.recompute_v16_hm_w(active_bits, v16_hm[sp]);
            v.recompute_v16_hm_b(active_bits, v16_hm[sp]);
            v16_hm[sp].valid = true;
            return &v16_hm[sp];
        }
        const uint8_t cur_whm = ((std::countr_zero(active_bits[v.kplane_a]) & 7) < 4) ? 1 : 0;
        const uint8_t cur_bhm = ((std::countr_zero(active_bits[v.kplane_b]) & 7) < 4) ? 1 : 0;
        V8Network::V16HmFrame& dst = v16_hm[sp];
        dst = v16_hm[base];
        const bool inc_w = (cur_whm == dst.w_hm);
        const bool inc_b = (cur_bhm == dst.b_hm);
        if (inc_w || inc_b) {
            uint64_t bb[12];
            std::memcpy(bb, active_bits, 12 * sizeof(uint64_t));
            for (int p = sp; p > base; --p) {
                const LazyFrame& fr = frames[p];
                for (uint8_t i = 0; i < fr.n_add; ++i) { int f = fr.added[i];   if ((f >> 6) < 12) bb[f >> 6] &= ~(1ULL << (f & 63)); }
                for (uint8_t i = 0; i < fr.n_sub; ++i) { int f = fr.removed[i]; if ((f >> 6) < 12) bb[f >> 6] |=  (1ULL << (f & 63)); }
            }
            const bool cache_mid = (inc_w && inc_b);
            for (int p = base + 1; p <= sp; ++p) {
                const LazyFrame& fr = frames[p];
                for (uint8_t i = 0; i < fr.n_sub; ++i) v.apply_v16_hm_delta(dst, bb, fr.removed[i], false, inc_w, inc_b);
                for (uint8_t i = 0; i < fr.n_add; ++i) v.apply_v16_hm_delta(dst, bb, fr.added[i],   true,  inc_w, inc_b);
                if (cache_mid && p < sp && bb[v.kplane_a] && bb[v.kplane_b]) {
                    const uint8_t p_whm = ((std::countr_zero(bb[v.kplane_a]) & 7) < 4) ? 1 : 0;
                    const uint8_t p_bhm = ((std::countr_zero(bb[v.kplane_b]) & 7) < 4) ? 1 : 0;
                    if (p_whm == dst.w_hm && p_bhm == dst.b_hm) {
                        v16_hm[p] = dst;
                        v16_hm[p].valid = true;
                    }
                }
            }
        }
        if (!inc_w) v.recompute_v16_hm_w(active_bits, dst);
        if (!inc_b) v.recompute_v16_hm_b(active_bits, dst);
        dst.valid = true;
        return &dst;
    }

    inline float forward_fast() const {
        if (net->v8.active) return net->v8.forward_stage1_only(active_bits, materialize_v8_hkp());
        if (net->v7.active) return net->v7.forward_stage1_only(active_bits);
        const int32_t* fa = frames[sp].fast_acc;
        const float inv_s = net->inv_scale;
        const int32_t fs = net->fixed_scale;
        float h[4];
        for (int r = 0; r < 4; ++r) {
            int32_t q = fa[r];
            uint8_t a = net->fast_acts[r];
            if (a == ACT_IDENTITY) h[r] = static_cast<float>(q) * inv_s;
            else if (a == ACT_CLIP01) h[r] = (q <= 0) ? 0.0f : (q >= fs ? 1.0f : static_cast<float>(q) * inv_s);
            else if (a == ACT_STEP) h[r] = (q >= 0) ? 1.0f : 0.0f;
            else h[r] = (q > 0) ? (static_cast<float>(q) * inv_s) : 0.0f;
        }
        uint32_t j0 = net->wide_l2_units[0];
        uint32_t j1 = net->wide_l2_units[1];
        float u0 = net->l2_bias_a[j0] + net->fast_w0[0]*h[0] + net->fast_w0[1]*h[1] + net->fast_w0[2]*h[2] + net->fast_w0[3]*h[3];
        float u1 = net->l2_bias_a[j1] + net->fast_w1[0]*h[0] + net->fast_w1[1]*h[1] + net->fast_w1[2]*h[2] + net->fast_w1[3]*h[3];

        float v0 = net->l2_bias_b[j0];
        for (uint32_t k = net->wb_row_ptr[j0]; k < net->wb_row_ptr[j0 + 1]; ++k) {
            uint16_t c = net->wb_col_idx[k];
            if (c < 4) v0 += net->wb_vals[k] * h[c];
        }
        float v1 = net->l2_bias_b[j1];
        for (uint32_t k = net->wb_row_ptr[j1]; k < net->wb_row_ptr[j1 + 1]; ++k) {
            uint16_t c = net->wb_col_idx[k];
            if (c < 4) v1 += net->wb_vals[k] * h[c];
        }
        return net->l3_bias + net->l3_weights[j0] * (u0 * v0) + net->l3_weights[j1] * (u1 * v1);
    }

    inline void apply_add(int32_t* a32, int8_t* a8, int feat) const {
        {
            const uint32_t s = net->csc32_col_ptr[feat], e = net->csc32_col_ptr[feat + 1];
            const uint16_t* rows = net->csc32_row_idx.data();
            const int32_t*  vals = net->csc32_vals.data();
            for (uint32_t k = s; k < e; ++k) a32[rows[k]] += vals[k];
        }
        {
            const uint32_t s = net->csc8_col_ptr[feat], e = net->csc8_col_ptr[feat + 1];
            const uint16_t* rows = net->csc8_row_idx.data();
            const int8_t*   vals = net->csc8_vals.data();
            for (uint32_t k = s; k < e; ++k) a8[rows[k]] = static_cast<int8_t>(a8[rows[k]] + vals[k]);
        }
    }

    inline void apply_sub(int32_t* a32, int8_t* a8, int feat) const {
        {
            const uint32_t s = net->csc32_col_ptr[feat], e = net->csc32_col_ptr[feat + 1];
            const uint16_t* rows = net->csc32_row_idx.data();
            const int32_t*  vals = net->csc32_vals.data();
            for (uint32_t k = s; k < e; ++k) a32[rows[k]] -= vals[k];
        }
        {
            const uint32_t s = net->csc8_col_ptr[feat], e = net->csc8_col_ptr[feat + 1];
            const uint16_t* rows = net->csc8_row_idx.data();
            const int8_t*   vals = net->csc8_vals.data();
            for (uint32_t k = s; k < e; ++k) a8[rows[k]] = static_cast<int8_t>(a8[rows[k]] - vals[k]);
        }
    }

    inline void materialize() {
        if (frames[sp].computed) return;
        int base = sp - 1;
        while (base > 0 && !frames[base].computed) --base;

        const size_t n32 = net->h1_i32;
        const size_t n8p = net->h1_i8_padded;
        for (int p = base + 1; p <= sp; ++p) {
            int32_t* c32 = acc32_stack.data() + static_cast<size_t>(p) * n32;
            int8_t*  c8  = acc8_stack.data()  + static_cast<size_t>(p) * n8p;
            std::memcpy(c32, acc32_stack.data() + static_cast<size_t>(p - 1) * n32, n32 * sizeof(int32_t));
            std::memcpy(c8,  acc8_stack.data()  + static_cast<size_t>(p - 1) * n8p, n8p * sizeof(int8_t));
            const LazyFrame& fr = frames[p];
            for (uint8_t i = 0; i < fr.n_sub; ++i) apply_sub(c32, c8, fr.removed[i]);
            for (uint8_t i = 0; i < fr.n_add; ++i) apply_add(c32, c8, fr.added[i]);
            frames[p].computed = true;
        }
    }

    inline float read_h1(uint16_t col, const float* h1p, const int8_t* a8,
                         uint32_t n32, uint32_t step_end_g, uint32_t tail_start) const {
        if (col < n32) return h1p[col];
        if (col < step_end_g || col >= tail_start) {
            return (a8[col - n32] >= 0) ? 1.0f : 0.0f;
        }
        return h1p[col];
    }

    inline float eval_l2_right_only(uint32_t j, const float* h1p, const int8_t* a8,
                                    uint32_t n32, uint32_t step_end_g, uint32_t tail_start) const {
        const uint32_t wb_s = net->wb_row_ptr[j], wb_e = net->wb_row_ptr[j + 1];
        float v = net->l2_bias_b[j];
        if (wb_s < wb_e) {
            const uint16_t* wb_col = net->wb_col_idx.data();
            const float*    wb_val = net->wb_vals.data();
            for (uint32_t k = wb_s; k < wb_e; ++k) {
                v += wb_val[k] * read_h1(wb_col[k], h1p, a8, n32, step_end_g, tail_start);
            }
        }
        uint8_t act_b = net->l2_act_b[j];
        return (act_b == ACT_IDENTITY) ? v : apply_act_f(v, act_b);
    }

    inline float eval_l2_raw(uint32_t j, const float* h1p, const int8_t* a8,
                             uint32_t n32, uint32_t step_end_g, uint32_t tail_start) const {
        const uint32_t* wa_ptr = net->wa_row_ptr.data();
        const uint16_t* wa_col = net->wa_col_idx.data();
        const float*    wa_val = net->wa_vals.data();

        float u = net->l2_bias_a[j];
        for (uint32_t k = wa_ptr[j]; k < wa_ptr[j + 1]; ++k) {
            u += wa_val[k] * read_h1(wa_col[k], h1p, a8, n32, step_end_g, tail_start);
        }
        uint8_t act_a = net->l2_act_a[j];
        float au = (act_a == ACT_IDENTITY) ? u : apply_act_f(u, act_a);
        if (au == 0.0f) return 0.0f;

        return au * eval_l2_right_only(j, h1p, a8, n32, step_end_g, tail_start);
    }

    float forward_with_doubt(int& doubt_out) {
        if (net->v8.active) {
            float d = 50.0f;
            float sc = net->v8.forward_fast_cached(active_bits, v8_cache, materialize_v8_hkp(), &d,
                                                   net->v8.has_v15_spec ? materialize_v15_spec() : nullptr,
                                                   net->v8.has_v16_hm ? materialize_v16_hm() : nullptr);
            doubt_out = static_cast<int>(std::lround(d));
            return sc;
        }
        doubt_out = 50;
        return forward();
    }

    float forward() {
        if (net->v8.active) return net->v8.forward_fast_cached(active_bits, v8_cache, materialize_v8_hkp(), nullptr,
                                                               net->v8.has_v15_spec ? materialize_v15_spec() : nullptr,
                                                               net->v8.has_v16_hm ? materialize_v16_hm() : nullptr);
        if (net->v7.active) return net->v7.forward_fast_cached(active_bits, v7_cache);
        materialize();

        const uint32_t n32 = net->h1_i32;
        const uint32_t n8  = net->h1_i8;
        const float inv_s = net->inv_scale;
        const int32_t fixed_s = net->fixed_scale;
        const int32_t* a32 = acc32_stack.data() + static_cast<size_t>(sp) * n32;
        const int8_t*  a8  = acc8_stack.data()  + static_cast<size_t>(sp) * net->h1_i8_padded;
        float* h1p = h1_buf.data();

        const size_t nw = net->wide_l2_units.size();
        float u0 = (nw >= 1) ? net->l2_bias_a[net->wide_l2_units[0]] : 0.0f;
        float u1 = (nw >= 2) ? net->l2_bias_a[net->wide_l2_units[1]] : 0.0f;
        const float* wd = net->wide_wa_dense.data();

        // 1. Bank A (int32 high-precision neurons)
        const uint8_t* acts32 = net->l1_i32_acts.data();
        for (uint32_t i = 0; i < n32; ++i) {
            const uint8_t a = acts32[i];
            const int32_t q = a32[i];
            float val = 0.0f;
            if (a == ACT_IDENTITY) val = static_cast<float>(q) * inv_s;
            else if (a == ACT_STEP) val = (q >= 0) ? 1.0f : 0.0f;
            else if (a == ACT_RELU) val = (q > 0) ? (static_cast<float>(q) * inv_s) : 0.0f;
            else if (a == ACT_CLIP01) val = (q <= 0) ? 0.0f : (q >= fixed_s ? 1.0f : static_cast<float>(q) * inv_s);
            else if (a == ACT_CLAMP_QUAD && q > 0) {
                float z = static_cast<float>(q) * inv_s;
                float sq = z * z;
                val = (sq > 100.0f) ? 100.0f : sq;
            }
            h1p[i] = val;
            if (nw == 2 && val != 0.0f) {
                u0 += wd[i * 2] * val;
                u1 += wd[i * 2 + 1] * val;
            }
        }

        // 2B. Bank B ReLU middle bank
        const uint32_t step_end = net->i8_step_wide_end;
        const uint32_t lim8 = net->tail_i8_all_step ? net->i8_wide_limit : n8;
        const uint8_t* acts8 = net->l1_i8_acts.data();
        const float* wd8 = wd + static_cast<size_t>(n32) * nw;
        float* h1p8 = h1p + n32;
        for (uint32_t k = step_end; k < lim8; ++k) {
            const int8_t q = a8[k];
            if (acts8[k] == ACT_STEP) {
                if (q >= 0) {
                    h1p8[k] = 1.0f;
                    if (nw == 2) { u0 += wd8[k * 2]; u1 += wd8[k * 2 + 1]; }
                } else {
                    h1p8[k] = 0.0f;
                }
            } else {
                if (q > 0) {
                    float val = static_cast<float>(q);
                    h1p8[k] = val;
                    if (nw == 2) { u0 += wd8[k * 2] * val; u1 += wd8[k * 2 + 1] * val; }
                } else {
                    h1p8[k] = 0.0f;
                }
            }
        }

        const uint32_t step_end_g = n32 + step_end;
        const uint32_t tail_start = net->tail_i8_all_step ? (n32 + lim8) : net->h1;
        float total = net->l3_bias;

        // 2A. AVX2 _mm256_movemask_epi8 Event-Driven Spiking Pass over Bank-B Step prefix
        const uint32_t* sptr = net->step_l2_ptr.data();
        const uint32_t* sidx = net->step_l2_idx.data();
        const float* w3 = net->l3_weights.data();
        uint32_t i = 0;
#if defined(__AVX2__)
        if (nw == 2) {
            for (; i + 32 <= step_end; i += 32) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a8 + i));
                uint32_t fired = ~static_cast<uint32_t>(_mm256_movemask_epi8(v));
                while (fired) {
                    uint32_t bit = static_cast<uint32_t>(std::countr_zero(fired));
                    fired &= fired - 1;
                    uint32_t idx = i + bit;
                    u0 += wd8[idx * 2];
                    u1 += wd8[idx * 2 + 1];
                    for (uint32_t e = sptr[idx]; e < sptr[idx + 1]; ++e) {
                        uint32_t j = sidx[e];
                        total += w3[j] * eval_l2_right_only(j, h1p, a8, n32, step_end_g, tail_start);
                    }
                }
            }
        }
#endif
        for (; i < step_end; ++i) {
            if (a8[i] >= 0) {
                if (nw == 2) { u0 += wd8[i * 2]; u1 += wd8[i * 2 + 1]; }
                for (uint32_t e = sptr[i]; e < sptr[i + 1]; ++e) {
                    uint32_t j = sidx[e];
                    total += w3[j] * eval_l2_right_only(j, h1p, a8, n32, step_end_g, tail_start);
                }
            }
        }

        // 2C. Multi-Pass 1-Bit Binary Dilated-Conv Block (bsnn v5/v6!)
        // Input planes P[0..11] are directly active_bits[0..11] (zero packing cost!)
        if (!net->bnn_ops.empty() || !net->sub0_ops.empty()) {
            uint64_t P[MAX_BNN_PLANES];
            std::memcpy(P, active_bits, 12 * sizeof(uint64_t));
            const uint64_t* consts = net->bnn_consts.data();

            auto exec_ops = [&](const std::vector<BnnOp>& ops) {
                for (const BnnOp& op : ops) {
                    switch (op.op) {
                        case BNN_OR:         P[op.dst] = P[op.a] | P[op.b]; break;
                        case BNN_AND:        P[op.dst] = P[op.a] & P[op.b]; break;
                        case BNN_ANDNOT:     P[op.dst] = P[op.a] & ~P[op.b]; break;
                        case BNN_NOT:        P[op.dst] = ~P[op.a]; break;
                        case BNN_CONST:      P[op.dst] = consts[op.a]; break;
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
                        default:
                            P[op.dst] = bnn_dilated_prop(P[op.a], P[op.b], op.op);
                            break;
                    }
                }
            };

            // Subgraph 0: Exact 2-Plane Input-Subset Memoized Binary Conv (~90% cache hit!)
            if (!net->sub0_ops.empty()) {
                const uint64_t k0 = P[net->sub0_in0];
                const uint64_t k1 = P[net->sub0_in1];
                const uint32_t idx = static_cast<uint32_t>(
                    ((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 * 0xBF58476D1CE4E5B9ULL)) >> 52);
                Sub0CacheEntry& ce = sub0_cache[idx];
                const size_t nout = net->sub0_out_planes.size();
                if (ce.k0 != k0 || ce.k1 != k1) {
                    exec_ops(net->sub0_ops);
                    float s0_mg = 0.0f, s0_eg = 0.0f;
                    for (const BnnReadout& ro : net->sub0_readouts) {
                        uint64_t m = P[ro.plane_a] & P[ro.plane_b];
                        if (m) {
                            float val = (ro.mode == 0) ? static_cast<float>(std::popcount(m)) : 1.0f;
                            s0_mg += ro.weight_mg * val;
                            s0_eg += ro.weight_eg * val;
                        }
                    }
                    for (const BnnWeightedReadout& wr : net->sub0_wreadouts) {
                        uint64_t m = P[wr.plane_a] & P[wr.plane_b];
                        while (m) {
                            int sq = std::countr_zero(m);
                            m &= m - 1;
                            s0_mg += wr.w_mg[sq];
                            s0_eg += wr.w_eg[sq];
                        }
                    }
                    ce.k0 = k0;
                    ce.k1 = k1;
                    ce.mg = s0_mg;
                    ce.eg = s0_eg;
                    for (size_t pi = 0; pi < nout; ++pi) {
                        ce.planes[pi] = P[net->sub0_out_planes[pi]];
                    }
                } else {
                    for (size_t pi = 0; pi < nout; ++pi) {
                        P[net->sub0_out_planes[pi]] = ce.planes[pi];
                    }
                }
                u0 += ce.mg;
                u1 += ce.eg;
            }

            // Subgraph 1: Full Multi-Pass Relational Binary Dilated-Conv
            exec_ops(net->bnn_ops);
            for (const BnnReadout& ro : net->bnn_readouts) {
                uint64_t m = P[ro.plane_a] & P[ro.plane_b];
                if (m) {
                    float val = (ro.mode == 0) ? static_cast<float>(std::popcount(m)) : 1.0f;
                    u0 += ro.weight_mg * val;
                    u1 += ro.weight_eg * val;
                }
            }
            for (const BnnWeightedReadout& wr : net->bnn_wreadouts) {
                uint64_t m = P[wr.plane_a] & P[wr.plane_b];
                while (m) {
                    int sq = std::countr_zero(m);
                    m &= m - 1;
                    u0 += wr.w_mg[sq];
                    u1 += wr.w_eg[sq];
                }
            }
            const BnnQuadTerm* qterms = net->bnn_quad_terms.data();
            for (const BnnQuadGroup& qg : net->bnn_quad_groups) {
                float gate = 1.0f;
                if (qg.gate_l1 >= 0) {
                    gate = read_h1(static_cast<uint16_t>(qg.gate_l1), h1p, a8, n32, step_end_g, tail_start);
                    if (gate == 0.0f) continue;
                }
                float z = qg.bias;
                for (uint16_t t = qg.term_start; t < qg.term_end; ++t) {
                    const BnnQuadTerm& qt = qterms[t];
                    uint64_t m = P[qt.plane_a] & P[qt.plane_b];
                    if (m) {
                        float val = (qt.mode == 0) ? static_cast<float>(std::popcount(m)) : 1.0f;
                        z += qt.weight * val;
                    }
                }
                if (z > 0.0f) {
                    float sq = z * z;
                    if (sq > qg.cap) sq = qg.cap;
                    total += gate * qg.out_weight * sq;
                }
            }
        }

        // 3. Finish wide L2 units (MG & EG tapered totals)
        const uint32_t* wb_ptr = net->wb_row_ptr.data();
        const uint16_t* wb_col = net->wb_col_idx.data();
        const float*    wb_val = net->wb_vals.data();
        float wide_u[2] = {u0, u1};
        for (size_t wi = 0; wi < std::min<size_t>(nw, 2); ++wi) {
            uint32_t j = net->wide_l2_units[wi];
            float au = (net->l2_act_a[j] == ACT_IDENTITY) ? wide_u[wi] : apply_act_f(wide_u[wi], net->l2_act_a[j]);
            if (au == 0.0f) continue;
            float v = net->l2_bias_b[j];
            for (uint32_t k = wb_ptr[j]; k < wb_ptr[j + 1]; ++k) {
                v += wb_val[k] * read_h1(wb_col[k], h1p, a8, n32, step_end_g, tail_start);
            }
            float av = (net->l2_act_b[j] == ACT_IDENTITY) ? v : apply_act_f(v, net->l2_act_b[j]);
            total += w3[j] * (au * av);
        }

        // 4. Tiny unconditional always-evaluated L2 set
        for (uint32_t j : net->always_l2) {
            total += w3[j] * eval_l2_raw(j, h1p, a8, n32, step_end_g, tail_start);
        }

        // 5. Input-skip-gated L2 units (masked by has_gated_mask)
        if (!net->gated_l2_idx.empty()) {
            const uint32_t* gptr = net->gated_l2_ptr.data();
            const uint32_t* gidx = net->gated_l2_idx.data();
            for (int w = 0; w < num_words; ++w) {
                uint64_t mask = active_bits[w] & net->has_gated_mask[w];
                const uint32_t base = static_cast<uint32_t>(w) << 6;
                while (mask) {
                    uint32_t feat = base + static_cast<uint32_t>(std::countr_zero(mask));
                    mask &= mask - 1;
                    for (uint32_t k = gptr[feat]; k < gptr[feat + 1]; ++k) {
                        uint32_t j = gidx[k];
                        total += w3[j] * eval_l2_raw(j, h1p, a8, n32, step_end_g, tail_start);
                    }
                }
            }
        }

        // 6. Layer 3 Scalar Damping Gate
        if (!net->scale_l2.empty()) {
            float damp = 0.0f;
            for (uint32_t j : net->scale_l2) {
                damp += net->l3_scale_weights[j] * eval_l2_raw(j, h1p, a8, n32, step_end_g, tail_start);
            }
            if (damp > 0.0f) {
                if (damp > 0.75f) damp = 0.75f;
                total *= (1.0f - damp);
            }
        }

        return total;
    }

    float forward_cold(const std::vector<int>& active_features) const {
        Evaluator tmp;
        tmp.init(net);
        for (int feat : active_features) tmp.add_feature(feat);
        return tmp.forward();
    }

    bool verify_exact(const std::vector<int>& active_features) {
        if (net->is_fast_bit_net()) {
            uint64_t exp_bits[MAX_INPUT_WORDS]{};
            for (int feat : active_features) exp_bits[feat >> 6] |= (1ULL << (feat & 63));
            for (int w = 0; w < num_words; ++w)
                if (active_bits[w] != exp_bits[w]) return false;
            if (net->v8.active) {
                const auto* fr = materialize_v8_hkp();
                V8Network::V8HkpFrame ref{};
                net->v8.recompute_hkp_side_a(active_bits, ref);
                net->v8.recompute_hkp_side_b(active_bits, ref);
                for (int ob = 0; ob < int(net->v8.n_out_buckets); ++ob) {
                    if (fr->a[ob] != ref.a[ob] || fr->b[ob] != ref.b[ob]) return false;
                }
                if (net->v8.has_v15_spec) {
                    const auto* sfr = materialize_v15_spec();
                    V8Network::V15SpecFrame sref{};
                    net->v8.recompute_v15_spec(active_bits, sref);
                    for (int h = 0; h < V15_SPEC_H; ++h) {
                        if (sfr->hw[h] != sref.hw[h] || sfr->hb[h] != sref.hb[h]) return false;
                    }
                }
                if (net->v8.has_v16_hm) {
                    const auto* hfr = materialize_v16_hm();
                    V8Network::V16HmFrame href{};
                    net->v8.recompute_v16_hm_w(active_bits, href);
                    net->v8.recompute_v16_hm_b(active_bits, href);
                    for (int g = 0; g < V16_HM_REGIMES; ++g) {
                        if (hfr->acc_w[g] != href.acc_w[g] || hfr->acc_b[g] != href.acc_b[g]) return false;
                    }
                }
            }
            return true;
        }
        materialize();
        std::vector<int32_t> exp32 = net->l1_i32_biases;
        std::vector<int8_t>  exp8  = net->l1_i8_biases;
        uint64_t exp_bits[MAX_INPUT_WORDS]{};
        for (int feat : active_features) {
            exp_bits[feat >> 6] |= (1ULL << (feat & 63));
            for (uint32_t k = net->csc32_col_ptr[feat]; k < net->csc32_col_ptr[feat + 1]; ++k)
                exp32[net->csc32_row_idx[k]] += net->csc32_vals[k];
            for (uint32_t k = net->csc8_col_ptr[feat]; k < net->csc8_col_ptr[feat + 1]; ++k)
                exp8[net->csc8_row_idx[k]] = static_cast<int8_t>(exp8[net->csc8_row_idx[k]] + net->csc8_vals[k]);
        }
        for (int w = 0; w < num_words; ++w)
            if (active_bits[w] != exp_bits[w]) return false;
        const int32_t* c32 = acc32_stack.data() + static_cast<size_t>(sp) * net->h1_i32;
        const int8_t*  c8  = acc8_stack.data()  + static_cast<size_t>(sp) * net->h1_i8_padded;
        for (uint32_t i = 0; i < net->h1_i32; ++i) if (c32[i] != exp32[i]) return false;
        for (uint32_t i = 0; i < net->h1_i8;  ++i) if (c8[i]  != exp8[i])  return false;
        return true;
    }
};

} // namespace bsnn
