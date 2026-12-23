#pragma once
// ============================================================================
// Brain-Surgery Neural Network Inference Engine (Pure Generic Tensor Forward)
// ----------------------------------------------------------------------------
// ZERO chess rules, ZERO piece-square tables, ZERO heuristics in this file.
// Executes a 3-layer sparse-input heterogeneous-activation Gated MLP:
//   Layer 1: z1 = W1 * x + b1   (int32 fixed-point CSC incremental accumulator)
//            h1[i] = act1[i](z1[i] / fixed_scale)
//   Layer 2: u = W2a * h1 + b2a (float32 sparse CSR)
//            v = W2b * h1 + b2b (float32 sparse CSR)
//            h2[j] = act2a[j](u[j]) * act2b[j](v[j])
//   Layer 3: y = b3 + dot(w3, h2)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bsnn {

constexpr uint8_t ACT_IDENTITY   = 0;
constexpr uint8_t ACT_STEP       = 1;
constexpr uint8_t ACT_RELU       = 2;
constexpr uint8_t ACT_CLIP01     = 3;
constexpr uint8_t ACT_CLAMP_QUAD = 4;

constexpr int MAX_STACK_DEPTH = 160;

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

    // Layer 2 (CSR for W2a, W2b) + Layer 3 linear weights
    std::vector<uint8_t>  l2_act_a;
    std::vector<uint8_t>  l2_act_b;
    std::vector<float>    l2_bias_a;
    std::vector<float>    l2_bias_b;
    std::vector<float>    l3_weights;

    std::vector<uint32_t> wa_row_ptr;
    std::vector<uint16_t> wa_col_idx;
    std::vector<float>    wa_vals;

    std::vector<uint32_t> wb_row_ptr;
    std::vector<uint16_t> wb_col_idx;
    std::vector<float>    wb_vals;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        char magic[4];
        f.read(magic, 4);
        if (!f || std::memcmp(magic, "BSNN", 4) != 0) return false;

        uint32_t version = 0;
        f.read(reinterpret_cast<char*>(&version), 4);
        if (version != 1) return false;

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

        return static_cast<bool>(f);
    }
};

class Evaluator {
public:
    const NetworkWeights* net = nullptr;
    std::vector<int32_t> acc_stack; // flat [MAX_STACK_DEPTH * h1]
    std::vector<float>   h1_buf;
    int sp = 0;

    void init(const NetworkWeights* weights) {
        net = weights;
        acc_stack.assign(static_cast<size_t>(MAX_STACK_DEPTH) * net->h1, 0);
        h1_buf.assign(net->h1, 0.0f);
        sp = 0;
        reset_empty();
    }

    void reset_empty() {
        sp = 0;
        std::memcpy(acc_stack.data(), net->l1_biases_q.data(), net->h1 * sizeof(int32_t));
    }

    inline void push() {
        const size_t h1 = net->h1;
        if (static_cast<size_t>(sp + 2) * h1 > acc_stack.size()) {
            acc_stack.resize(acc_stack.size() * 2);
        }
        int32_t* prev = acc_stack.data() + static_cast<size_t>(sp) * h1;
        ++sp;
        int32_t* curr = acc_stack.data() + static_cast<size_t>(sp) * h1;
        std::memcpy(curr, prev, h1 * sizeof(int32_t));
    }

    inline void pop() {
        --sp;
    }

    inline void add_feature(int feat) {
        int32_t* acc = acc_stack.data() + static_cast<size_t>(sp) * net->h1;
        const uint32_t start = net->csc_col_ptr[feat];
        const uint32_t end   = net->csc_col_ptr[feat + 1];
        const uint16_t* rows = net->csc_row_idx.data();
        const int32_t*  vals = net->csc_vals_q.data();
        for (uint32_t k = start; k < end; ++k) {
            acc[rows[k]] += vals[k];
        }
    }

    inline void sub_feature(int feat) {
        int32_t* acc = acc_stack.data() + static_cast<size_t>(sp) * net->h1;
        const uint32_t start = net->csc_col_ptr[feat];
        const uint32_t end   = net->csc_col_ptr[feat + 1];
        const uint16_t* rows = net->csc_row_idx.data();
        const int32_t*  vals = net->csc_vals_q.data();
        for (uint32_t k = start; k < end; ++k) {
            acc[rows[k]] -= vals[k];
        }
    }

    // Pure forward pass from current Layer-1 accumulator -> scalar output
    float forward() {
        const uint32_t h1 = net->h1;
        const uint32_t h2 = net->h2;
        const float inv_s = net->inv_scale;
        const int32_t* acc = acc_stack.data() + static_cast<size_t>(sp) * h1;
        const uint8_t* acts = net->l1_acts.data();
        float* h1p = h1_buf.data();

        // Layer 1 heterogeneous activations
        for (uint32_t i = 0; i < h1; ++i) {
            const uint8_t a = acts[i];
            const int32_t q = acc[i];
            if (a == ACT_STEP) {
                h1p[i] = (q >= 0) ? 1.0f : 0.0f;
            } else if (a == ACT_IDENTITY) {
                h1p[i] = static_cast<float>(q) * inv_s;
            } else if (a == ACT_RELU) {
                h1p[i] = (q > 0) ? (static_cast<float>(q) * inv_s) : 0.0f;
            } else if (a == ACT_CLIP01) {
                if (q <= 0) h1p[i] = 0.0f;
                else if (q >= net->fixed_scale) h1p[i] = 1.0f;
                else h1p[i] = static_cast<float>(q) * inv_s;
            } else { // ACT_CLAMP_QUAD
                if (q <= 0) {
                    h1p[i] = 0.0f;
                } else {
                    float z = static_cast<float>(q) * inv_s;
                    float sq = z * z;
                    h1p[i] = (sq > 100.0f) ? 100.0f : sq;
                }
            }
        }

        // Layer 2 (Sparse GLU) + Layer 3 (Linear Readout)
        float total = net->l3_bias;
        const uint32_t* wa_ptr = net->wa_row_ptr.data();
        const uint16_t* wa_col = net->wa_col_idx.data();
        const float*    wa_val = net->wa_vals.data();

        const uint32_t* wb_ptr = net->wb_row_ptr.data();
        const uint16_t* wb_col = net->wb_col_idx.data();
        const float*    wb_val = net->wb_vals.data();

        const float* ba = net->l2_bias_a.data();
        const float* bb = net->l2_bias_b.data();
        const uint8_t* aa = net->l2_act_a.data();
        const uint8_t* ab = net->l2_act_b.data();
        const float* w3 = net->l3_weights.data();

        for (uint32_t j = 0; j < h2; ++j) {
            float u = ba[j];
            for (uint32_t k = wa_ptr[j]; k < wa_ptr[j + 1]; ++k) {
                u += wa_val[k] * h1p[wa_col[k]];
            }
            float au = (aa[j] == ACT_IDENTITY) ? u : apply_act_f(u, aa[j]);
            if (au == 0.0f) continue; // Exact short-circuit when gate is 0!

            float v = bb[j];
            for (uint32_t k = wb_ptr[j]; k < wb_ptr[j + 1]; ++k) {
                v += wb_val[k] * h1p[wb_col[k]];
            }
            float av = (ab[j] == ACT_IDENTITY) ? v : apply_act_f(v, ab[j]);
            total += w3[j] * (au * av);
        }

        return total;
    }

    // Cold full forward pass from scratch (for unit-testing bit-exactness of incremental updates!)
    float forward_cold(const std::vector<int>& active_features) const {
        std::vector<int32_t> acc = net->l1_biases_q;
        for (int feat : active_features) {
            for (uint32_t k = net->csc_col_ptr[feat]; k < net->csc_col_ptr[feat + 1]; ++k) {
                acc[net->csc_row_idx[k]] += net->csc_vals_q[k];
            }
        }
        Evaluator tmp;
        tmp.init(net);
        std::memcpy(tmp.acc_stack.data(), acc.data(), net->h1 * sizeof(int32_t));
        return tmp.forward();
    }

    // Verify incremental accumulator equals cold accumulator bit-for-bit
    bool verify_exact(const std::vector<int>& active_features) const {
        std::vector<int32_t> expected = net->l1_biases_q;
        for (int feat : active_features) {
            for (uint32_t k = net->csc_col_ptr[feat]; k < net->csc_col_ptr[feat + 1]; ++k) {
                expected[net->csc_row_idx[k]] += net->csc_vals_q[k];
            }
        }
        const int32_t* cur = acc_stack.data() + static_cast<size_t>(sp) * net->h1;
        for (uint32_t i = 0; i < net->h1; ++i) {
            if (cur[i] != expected[i]) return false;
        }
        return true;
    }
};

} // namespace bsnn
