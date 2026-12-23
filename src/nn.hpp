#pragma once
// ============================================================================
// Brain-Surgery Neural Network Inference Engine v2 (Pure Generic Tensor Ops)
// ----------------------------------------------------------------------------
// ZERO chess rules, ZERO piece-square tables, ZERO heuristics in this file.
// Supports bsnn v1 and v2 binary formats:
//   - Lazy Dirty-Delta Accumulator Stack (skips NN work on cutoffs/illegals!)
//   - Generic 773-bit Active Input Bitset for O(active_inputs) skip-gated GLU
//   - Exact int32 fixed-point Layer 1 CSC (zero incremental drift!)
//   - Heterogeneous per-neuron activations + sparse CSR GLU Layer 2 + L3 head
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

namespace bsnn {

constexpr uint8_t ACT_IDENTITY   = 0;
constexpr uint8_t ACT_STEP       = 1;
constexpr uint8_t ACT_RELU       = 2;
constexpr uint8_t ACT_CLIP01     = 3;
constexpr uint8_t ACT_CLAMP_QUAD = 4;

constexpr int INIT_STACK_DEPTH = 256;
constexpr int MAX_INPUT_WORDS  = 16; // up to 1024 binary inputs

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
        default: return z;
    }
}

struct NetworkWeights {
    uint32_t version = 1;
    uint32_t num_inputs = 0;
    uint32_t h1 = 0;
    uint32_t h2 = 0;
    int32_t fixed_scale = 256;
    float inv_scale = 1.0f / 256.0f;
    float l3_bias = 0.0f;

    // Layer 1 (CSC)
    std::vector<uint8_t>  l1_acts;
    std::vector<int32_t>  l1_biases_q;
    std::vector<uint32_t> csc_col_ptr;
    std::vector<uint16_t> csc_row_idx;
    std::vector<int32_t>  csc_vals_q;

    // Layer 2 (Sparse CSR for W2a, W2b) + optional skip_gate_input (v2)
    std::vector<uint8_t>  l2_act_a;
    std::vector<uint8_t>  l2_act_b;
    std::vector<float>    l2_bias_a;
    std::vector<float>    l2_bias_b;
    std::vector<float>    l3_weights;
    std::vector<int16_t>  l2_gate_input; // -1 = always evaluated, >=0 = skip-gated by x[gate_input]

    std::vector<uint32_t> wa_row_ptr;
    std::vector<uint16_t> wa_col_idx;
    std::vector<float>    wa_vals;

    std::vector<uint32_t> wb_row_ptr;
    std::vector<uint16_t> wb_col_idx;
    std::vector<float>    wb_vals;

    // Pre-indexed dispatch tables built at load time (purely generic sparsity acceleration!)
    std::vector<uint32_t> always_l2;         // Layer-2 units with gate_input == -1
    std::vector<uint32_t> gated_l2_ptr;      // CSR by input feature -> Layer-2 units gated by that input
    std::vector<uint32_t> gated_l2_idx;

    // Fast dense fused rows for any wide-fan-in Layer-2 units (e.g., rows 0 & 1 when fan-in > 64)
    // Purely a dense cache of wa_vals[j] for fast zero-skipping during Layer-1 activation!
    std::vector<uint32_t> wide_l2_units;     // indices of wide always_l2 units
    std::vector<uint8_t>  is_wide_l2;        // 1 if handled via fused L1 pass
    std::vector<float>    wide_wa_dense;     // [h1 * num_wide] (transposed for cache locality!)

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        char magic[4];
        f.read(magic, 4);
        if (!f || std::memcmp(magic, "BSNN", 4) != 0) return false;

        f.read(reinterpret_cast<char*>(&version), 4);
        if (version != 1 && version != 2) return false;

        f.read(reinterpret_cast<char*>(&num_inputs), 4);
        f.read(reinterpret_cast<char*>(&h1), 4);
        f.read(reinterpret_cast<char*>(&h2), 4);
        f.read(reinterpret_cast<char*>(&fixed_scale), 4);
        f.read(reinterpret_cast<char*>(&l3_bias), 4);
        inv_scale = 1.0f / static_cast<float>(fixed_scale);

        l1_acts.resize(h1);
        l1_biases_q.resize(h1);
        csc_col_ptr.resize(num_inputs + 1);
        f.read(reinterpret_cast<char*>(l1_acts.data()), h1 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l1_biases_q.data()), h1 * sizeof(int32_t));
        f.read(reinterpret_cast<char*>(csc_col_ptr.data()), (num_inputs + 1) * sizeof(uint32_t));

        uint32_t nnz1 = csc_col_ptr[num_inputs];
        csc_row_idx.resize(nnz1);
        csc_vals_q.resize(nnz1);
        if (nnz1 > 0) {
            f.read(reinterpret_cast<char*>(csc_row_idx.data()), nnz1 * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(csc_vals_q.data()), nnz1 * sizeof(int32_t));
        }

        l2_act_a.resize(h2);
        l2_act_b.resize(h2);
        l2_bias_a.resize(h2);
        l2_bias_b.resize(h2);
        l3_weights.resize(h2);
        f.read(reinterpret_cast<char*>(l2_act_a.data()), h2 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l2_act_b.data()), h2 * sizeof(uint8_t));
        f.read(reinterpret_cast<char*>(l2_bias_a.data()), h2 * sizeof(float));
        f.read(reinterpret_cast<char*>(l2_bias_b.data()), h2 * sizeof(float));
        f.read(reinterpret_cast<char*>(l3_weights.data()), h2 * sizeof(float));

        l2_gate_input.assign(h2, -1);
        if (version >= 2) {
            f.read(reinterpret_cast<char*>(l2_gate_input.data()), h2 * sizeof(int16_t));
        }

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

        if (!f) return false;
        build_dispatch_tables();
        return true;
    }

    void build_dispatch_tables() {
        always_l2.clear();
        wide_l2_units.clear();
        is_wide_l2.assign(h2, 0);

        std::vector<std::vector<uint32_t>> by_in(num_inputs);
        for (uint32_t j = 0; j < h2; ++j) {
            int16_t g = l2_gate_input[j];
            if (g >= 0 && static_cast<uint32_t>(g) < num_inputs) {
                by_in[g].push_back(j);
            } else {
                uint32_t fanin = wa_row_ptr[j + 1] - wa_row_ptr[j];
                if (fanin > 64 && wide_l2_units.size() < 4) {
                    wide_l2_units.push_back(j);
                    is_wide_l2[j] = 1;
                } else {
                    always_l2.push_back(j);
                }
            }
        }

        gated_l2_ptr.assign(num_inputs + 1, 0);
        gated_l2_idx.clear();
        for (uint32_t f = 0; f < num_inputs; ++f) {
            for (uint32_t j : by_in[f]) gated_l2_idx.push_back(j);
            gated_l2_ptr[f + 1] = static_cast<uint32_t>(gated_l2_idx.size());
        }

        // Build cache-friendly dense rows for wide_l2_units (typically MG_TOTAL and EG_TOTAL!)
        const size_t nw = wide_l2_units.size();
        wide_wa_dense.assign(static_cast<size_t>(h1) * nw, 0.0f);
        for (size_t wi = 0; wi < nw; ++wi) {
            uint32_t j = wide_l2_units[wi];
            for (uint32_t k = wa_row_ptr[j]; k < wa_row_ptr[j + 1]; ++k) {
                wide_wa_dense[static_cast<size_t>(wa_col_idx[k]) * nw + wi] = wa_vals[k];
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
};

class Evaluator {
public:
    const NetworkWeights* net = nullptr;
    std::vector<int32_t> acc_stack; // flat [capacity * h1]
    std::vector<LazyFrame> frames;
    std::vector<float> h1_buf;
    uint64_t active_bits[MAX_INPUT_WORDS]{};
    int num_words = 0;
    int sp = 0;
    int capacity = 0;

    void init(const NetworkWeights* weights) {
        net = weights;
        capacity = INIT_STACK_DEPTH;
        acc_stack.assign(static_cast<size_t>(capacity) * net->h1, 0);
        frames.assign(capacity, LazyFrame{});
        h1_buf.assign(net->h1, 0.0f);
        num_words = static_cast<int>((net->num_inputs + 63) / 64);
        reset_empty();
    }

    void reset_empty() {
        sp = 0;
        std::memset(active_bits, 0, sizeof(active_bits));
        std::memcpy(acc_stack.data(), net->l1_biases_q.data(), net->h1 * sizeof(int32_t));
        frames[0].computed = true;
        frames[0].n_add = 0;
        frames[0].n_sub = 0;
    }

    inline void push() {
        if (sp + 2 >= capacity) {
            capacity *= 2;
            acc_stack.resize(static_cast<size_t>(capacity) * net->h1);
            frames.resize(capacity);
        }
        ++sp;
        frames[sp].computed = false;
        frames[sp].n_add = 0;
        frames[sp].n_sub = 0;
    }

    inline void pop() {
        // Undo active_bits tracked on this frame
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

    // Immediate feature add at root (sp == 0) or lazy record inside search
    inline void add_feature(int feat) {
        active_bits[feat >> 6] |= (1ULL << (feat & 63));
        if (frames[sp].computed) {
            apply_add(acc_stack.data() + static_cast<size_t>(sp) * net->h1, feat);
        } else {
            frames[sp].added[frames[sp].n_add++] = static_cast<int16_t>(feat);
        }
    }

    inline void sub_feature(int feat) {
        active_bits[feat >> 6] &= ~(1ULL << (feat & 63));
        if (frames[sp].computed) {
            apply_sub(acc_stack.data() + static_cast<size_t>(sp) * net->h1, feat);
        } else {
            frames[sp].removed[frames[sp].n_sub++] = static_cast<int16_t>(feat);
        }
    }

    inline void apply_add(int32_t* acc, int feat) const {
        const uint32_t start = net->csc_col_ptr[feat];
        const uint32_t end   = net->csc_col_ptr[feat + 1];
        const uint16_t* rows = net->csc_row_idx.data();
        const int32_t*  vals = net->csc_vals_q.data();
        for (uint32_t k = start; k < end; ++k) {
            acc[rows[k]] += vals[k];
        }
    }

    inline void apply_sub(int32_t* acc, int feat) const {
        const uint32_t start = net->csc_col_ptr[feat];
        const uint32_t end   = net->csc_col_ptr[feat + 1];
        const uint16_t* rows = net->csc_row_idx.data();
        const int32_t*  vals = net->csc_vals_q.data();
        for (uint32_t k = start; k < end; ++k) {
            acc[rows[k]] -= vals[k];
        }
    }

    // Lazily materialize accumulator from nearest computed ancestor
    inline void materialize() {
        if (frames[sp].computed) return;
        int base = sp - 1;
        while (base > 0 && !frames[base].computed) --base;

        const size_t h1 = net->h1;
        for (int p = base + 1; p <= sp; ++p) {
            const int32_t* prev = acc_stack.data() + static_cast<size_t>(p - 1) * h1;
            int32_t* curr       = acc_stack.data() + static_cast<size_t>(p) * h1;
            std::memcpy(curr, prev, h1 * sizeof(int32_t));
            const LazyFrame& fr = frames[p];
            for (uint8_t i = 0; i < fr.n_sub; ++i) apply_sub(curr, fr.removed[i]);
            for (uint8_t i = 0; i < fr.n_add; ++i) apply_add(curr, fr.added[i]);
            frames[p].computed = true;
        }
    }

    inline float eval_l2_unit(uint32_t j, const float* h1p) const {
        const uint32_t* wa_ptr = net->wa_row_ptr.data();
        const uint16_t* wa_col = net->wa_col_idx.data();
        const float*    wa_val = net->wa_vals.data();

        float u = net->l2_bias_a[j];
        for (uint32_t k = wa_ptr[j]; k < wa_ptr[j + 1]; ++k) {
            u += wa_val[k] * h1p[wa_col[k]];
        }
        float au = (net->l2_act_a[j] == ACT_IDENTITY) ? u : apply_act_f(u, net->l2_act_a[j]);
        if (au == 0.0f) return 0.0f;

        const uint32_t* wb_ptr = net->wb_row_ptr.data();
        const uint16_t* wb_col = net->wb_col_idx.data();
        const float*    wb_val = net->wb_vals.data();

        float v = net->l2_bias_b[j];
        for (uint32_t k = wb_ptr[j]; k < wb_ptr[j + 1]; ++k) {
            v += wb_val[k] * h1p[wb_col[k]];
        }
        float av = (net->l2_act_b[j] == ACT_IDENTITY) ? v : apply_act_f(v, net->l2_act_b[j]);
        return net->l3_weights[j] * (au * av);
    }

    // Pure forward pass -> scalar output
    float forward() {
        materialize();

        const uint32_t h1 = net->h1;
        const float inv_s = net->inv_scale;
        const int32_t fixed_s = net->fixed_scale;
        const int32_t* acc = acc_stack.data() + static_cast<size_t>(sp) * h1;
        const uint8_t* acts = net->l1_acts.data();
        float* h1p = h1_buf.data();

        const size_t nw = net->wide_l2_units.size();
        float wide_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t wi = 0; wi < nw; ++wi) {
            wide_u[wi] = net->l2_bias_a[net->wide_l2_units[wi]];
        }
        const float* wd = net->wide_wa_dense.data();

        // Layer 1 heterogeneous activations fused with zero-skipping wide L2 accumulation!
        if (nw == 2) {
            float u0 = wide_u[0];
            float u1 = wide_u[1];
            for (uint32_t i = 0; i < h1; ++i) {
                const uint8_t a = acts[i];
                const int32_t q = acc[i];
                if (a == ACT_STEP) {
                    if (q >= 0) {
                        h1p[i] = 1.0f;
                        u0 += wd[i * 2];
                        u1 += wd[i * 2 + 1];
                    } else {
                        h1p[i] = 0.0f;
                    }
                } else if (a == ACT_IDENTITY) {
                    float val = static_cast<float>(q) * inv_s;
                    h1p[i] = val;
                    u0 += wd[i * 2] * val;
                    u1 += wd[i * 2 + 1] * val;
                } else if (a == ACT_RELU) {
                    if (q > 0) {
                        float val = static_cast<float>(q) * inv_s;
                        h1p[i] = val;
                        u0 += wd[i * 2] * val;
                        u1 += wd[i * 2 + 1] * val;
                    } else {
                        h1p[i] = 0.0f;
                    }
                } else if (a == ACT_CLIP01) {
                    float val = (q <= 0) ? 0.0f : (q >= fixed_s ? 1.0f : static_cast<float>(q) * inv_s);
                    h1p[i] = val;
                    if (val != 0.0f) {
                        u0 += wd[i * 2] * val;
                        u1 += wd[i * 2 + 1] * val;
                    }
                } else { // ACT_CLAMP_QUAD
                    if (q <= 0) {
                        h1p[i] = 0.0f;
                    } else {
                        float z = static_cast<float>(q) * inv_s;
                        float sq = z * z;
                        float val = (sq > 100.0f) ? 100.0f : sq;
                        h1p[i] = val;
                        u0 += wd[i * 2] * val;
                        u1 += wd[i * 2 + 1] * val;
                    }
                }
            }
            wide_u[0] = u0;
            wide_u[1] = u1;
        } else {
            for (uint32_t i = 0; i < h1; ++i) {
                const uint8_t a = acts[i];
                const int32_t q = acc[i];
                float val = 0.0f;
                if (a == ACT_STEP) val = (q >= 0) ? 1.0f : 0.0f;
                else if (a == ACT_IDENTITY) val = static_cast<float>(q) * inv_s;
                else if (a == ACT_RELU) val = (q > 0) ? (static_cast<float>(q) * inv_s) : 0.0f;
                else if (a == ACT_CLIP01) val = (q <= 0) ? 0.0f : (q >= fixed_s ? 1.0f : static_cast<float>(q) * inv_s);
                else if (q > 0) {
                    float z = static_cast<float>(q) * inv_s;
                    float sq = z * z;
                    val = (sq > 100.0f) ? 100.0f : sq;
                }
                h1p[i] = val;
                if (val != 0.0f) {
                    for (size_t wi = 0; wi < nw; ++wi) {
                        wide_u[wi] += wd[static_cast<size_t>(i) * nw + wi] * val;
                    }
                }
            }
        }

        float total = net->l3_bias;

        // Finish wide L2 units (compute their v gate and multiply)
        const uint32_t* wb_ptr = net->wb_row_ptr.data();
        const uint16_t* wb_col = net->wb_col_idx.data();
        const float*    wb_val = net->wb_vals.data();
        for (size_t wi = 0; wi < nw; ++wi) {
            uint32_t j = net->wide_l2_units[wi];
            float u = wide_u[wi];
            float au = (net->l2_act_a[j] == ACT_IDENTITY) ? u : apply_act_f(u, net->l2_act_a[j]);
            if (au == 0.0f) continue;
            float v = net->l2_bias_b[j];
            for (uint32_t k = wb_ptr[j]; k < wb_ptr[j + 1]; ++k) {
                v += wb_val[k] * h1p[wb_col[k]];
            }
            float av = (net->l2_act_b[j] == ACT_IDENTITY) ? v : apply_act_f(v, net->l2_act_b[j]);
            total += net->l3_weights[j] * (au * av);
        }

        // Sparse always-evaluated L2 units
        for (uint32_t j : net->always_l2) {
            total += eval_l2_unit(j, h1p);
        }

        // Input-skip-gated L2 units: ONLY iterate active binary inputs!
        if (!net->gated_l2_idx.empty()) {
            const uint32_t* gptr = net->gated_l2_ptr.data();
            const uint32_t* gidx = net->gated_l2_idx.data();
            for (int w = 0; w < num_words; ++w) {
                uint64_t mask = active_bits[w];
                const uint32_t base = static_cast<uint32_t>(w) << 6;
                while (mask) {
                    uint32_t feat = base + static_cast<uint32_t>(std::countr_zero(mask));
                    mask &= mask - 1;
                    for (uint32_t k = gptr[feat]; k < gptr[feat + 1]; ++k) {
                        total += eval_l2_unit(gidx[k], h1p);
                    }
                }
            }
        }

        return total;
    }

    // Cold full forward pass from scratch (for unit-testing bit-exactness!)
    float forward_cold(const std::vector<int>& active_features) const {
        Evaluator tmp;
        tmp.init(net);
        for (int feat : active_features) {
            tmp.add_feature(feat);
        }
        return tmp.forward();
    }

    bool verify_exact(const std::vector<int>& active_features) {
        materialize();
        std::vector<int32_t> expected = net->l1_biases_q;
        uint64_t exp_bits[MAX_INPUT_WORDS]{};
        for (int feat : active_features) {
            exp_bits[feat >> 6] |= (1ULL << (feat & 63));
            for (uint32_t k = net->csc_col_ptr[feat]; k < net->csc_col_ptr[feat + 1]; ++k) {
                expected[net->csc_row_idx[k]] += net->csc_vals_q[k];
            }
        }
        for (int w = 0; w < num_words; ++w) {
            if (active_bits[w] != exp_bits[w]) return false;
        }
        const int32_t* cur = acc_stack.data() + static_cast<size_t>(sp) * net->h1;
        for (uint32_t i = 0; i < net->h1; ++i) {
            if (cur[i] != expected[i]) return false;
        }
        return true;
    }
};

} // namespace bsnn
