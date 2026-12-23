#!/usr/bin/env python3
"""
Brain-Surgery Chess Neural Network Builder (build_brain.py)
-----------------------------------------------------------
Constructs a 3-layer sparse-input, heterogeneous-activation, Gated Linear Unit (GLU)
neural network for chess evaluation 100% BY HAND — zero training data, zero gradients,
zero backprop, zero classical eval code in the inference engine.

Architecture:
  Input x in R^773:
    [0..767]   : One-hot (color * 6 + piece_type) * 64 + sq
                 color: 0=White, 1=Black
                 piece_type: 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
                 sq: rank*8 + file (a1=0 .. h8=63)
    [768..771] : Castling rights (WK, WQ, BK, BQ)
    [772]      : Side to move (1.0 = White, 0.0 = Black)

  Layer 1 (Incrementally Updatable Fixed-Point Affine, scale=256):
    z1 = W1 @ x + b1  (exact int32 accumulation -> zero incremental drift!)
    h1[i] = act1[i](z1[i] / 256.0)
    where act1[i] in {IDENTITY, STEP, RELU, CLIP01, CLAMP_QUAD_RELU}

  Layer 2 (Sparse Gated Linear Unit / Bilinear Layer):
    u = W2a @ h1 + b2a
    v = W2b @ h1 + b2b
    h2[j] = act2a[j](u[j]) * act2b[j](v[j])

  Layer 3 (Linear Output Head -> White-POV centipawns):
    eval_cp = b3 + dot(w3, h2)
"""

import os
import struct
import json
from collections import defaultdict

FIXED_SCALE = 256

# Activation enum (must match src/nn.hpp)
ACT_IDENTITY = 0
ACT_STEP = 1          # 1.0 if z >= 0 else 0.0 (exact on int32 acc >= 0 in L1!)
ACT_RELU = 2          # max(0, z)
ACT_CLIP01 = 3        # min(1, max(0, z))
ACT_CLAMP_QUAD = 4    # min(100, max(0, z)^2)

ACT_NAMES = {
    ACT_IDENTITY: "Identity",
    ACT_STEP: "Step",
    ACT_RELU: "ReLU",
    ACT_CLIP01: "Clip01",
    ACT_CLAMP_QUAD: "ClampQuadReLU",
}

WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5

NUM_INPUTS = 773
FEAT_WK_CASTLE = 768
FEAT_WQ_CASTLE = 769
FEAT_BK_CASTLE = 770
FEAT_BQ_CASTLE = 771
FEAT_STM = 772


def feat_idx(color: int, pt: int, sq: int) -> int:
    return (color * 6 + pt) * 64 + sq


def flip_sq(sq: int) -> int:
    """Mirror square vertically (rank r -> 7-r) for Black."""
    return sq ^ 56


def sq_rf(r: int, f: int) -> int:
    return r * 8 + f


def is_light_sq(sq: int) -> bool:
    r, f = divmod(sq, 8)
    return ((r + f) & 1) == 1


# ============================================================================
# Calibrated Material & Piece-Square Tables (White POV, rank 8 at top -> rank 1 at bottom)
# Based on PeSTO / classic grandmaster positional tables
# ============================================================================
MG_MATERIAL = [82, 337, 365, 477, 1025, 0]
EG_MATERIAL = [94, 281, 297, 512, 936, 0]

# Tables written in human board order (rank 8 down to rank 1, file a..h)
def from_visual_table(tbl):
    """Convert visual rank-8-to-1 table to LERF sq=rank*8+file indexing (rank 0=rank 1)."""
    out = [0] * 64
    for r_vis in range(8):
        r = 7 - r_vis
        for f in range(8):
            out[r * 8 + f] = tbl[r_vis * 8 + f]
    return out

MG_PAWN_PST = from_visual_table([
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
])

EG_PAWN_PST = from_visual_table([
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
])

MG_KNIGHT_PST = from_visual_table([
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
])

EG_KNIGHT_PST = from_visual_table([
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
])

MG_BISHOP_PST = from_visual_table([
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
])

EG_BISHOP_PST = from_visual_table([
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
])

MG_ROOK_PST = from_visual_table([
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
])

EG_ROOK_PST = from_visual_table([
     13, 10, 18, 15, 12,  12,   8,   5,
     11, 13, 13, 11, -3,   3,   8,   3,
      7,  7,  7,  5,  4,  -3,  -5,  -3,
      4,  3, 13,  1,  2,   1,  -1,   2,
      3,  5,  8,  4, -5,  -6,  -8, -11,
     -4,  0, -5, -1, -7, -12,  -8, -16,
     -6, -6,  0,  2, -9,  -9, -11,  -3,
     -9,  2,  3, -1, -5, -13,   4, -20,
])

MG_QUEEN_PST = from_visual_table([
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
])

EG_QUEEN_PST = from_visual_table([
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
])

MG_KING_PST = from_visual_table([
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
])

EG_KING_PST = from_visual_table([
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
])

MG_PSTS = [MG_PAWN_PST, MG_KNIGHT_PST, MG_BISHOP_PST, MG_ROOK_PST, MG_QUEEN_PST, MG_KING_PST]
EG_PSTS = [EG_PAWN_PST, EG_KNIGHT_PST, EG_BISHOP_PST, EG_ROOK_PST, EG_QUEEN_PST, EG_KING_PST]


# ============================================================================
# Graph Builder for Brain-Surgery NN
# ============================================================================
class BrainBuilder:
    def __init__(self):
        self.l1_names = []
        self.l1_acts = []
        self.l1_biases = []          # float (will be quantized to int32 * FIXED_SCALE)
        self.l1_weights = []         # list of dict[input_idx -> float]

        self.l2_names = []
        self.l2_act_a = []
        self.l2_act_b = []
        self.l2_bias_a = []
        self.l2_bias_b = []
        self.l2_wa = []              # list of dict[l1_idx -> float]
        self.l2_wb = []              # list of dict[l1_idx -> float]
        self.l3_weights = []         # float per l2 unit
        self.l3_bias = 0.0

    def add_l1(self, name: str, act: int, bias: float, weights: dict) -> int:
        idx = len(self.l1_names)
        self.l1_names.append(name)
        self.l1_acts.append(act)
        self.l1_biases.append(float(bias))
        # Filter zeros
        clean_w = {int(k): float(v) for k, v in weights.items() if abs(v) > 1e-12}
        self.l1_weights.append(clean_w)
        return idx

    def add_l2_glu(self, name: str, wa: dict, ba: float, act_a: int,
                   wb: dict, bb: float, act_b: int, out_weight: float) -> int:
        idx = len(self.l2_names)
        self.l2_names.append(name)
        self.l2_wa.append({int(k): float(v) for k, v in wa.items() if abs(v) > 1e-12})
        self.l2_bias_a.append(float(ba))
        self.l2_act_a.append(act_a)
        self.l2_wb.append({int(k): float(v) for k, v in wb.items() if abs(v) > 1e-12})
        self.l2_bias_b.append(float(bb))
        self.l2_act_b.append(act_b)
        self.l3_weights.append(float(out_weight))
        return idx

    def export_binary(self, path: str):
        """
        Binary format (.bsnn):
          Magic: b'BSNN' (4 bytes)
          Version: uint32 (1)
          num_inputs: uint32 (773)
          h1: uint32
          h2: uint32
          fixed_scale: int32 (256)
          l3_bias: float32

          --- Layer 1 (CSC by input feature for O(nnz_per_feature) incremental updates) ---
          l1_acts: uint8[h1]
          l1_biases_q: int32[h1]
          csc_col_ptr: uint32[num_inputs + 1]
          csc_row_idx: uint16[nnz1]
          csc_vals_q: int32[nnz1]

          --- Layer 2 (Sparse CSR for W2a and W2b) ---
          l2_act_a: uint8[h2]
          l2_act_b: uint8[h2]
          l2_bias_a: float32[h2]
          l2_bias_b: float32[h2]
          l3_weights: float32[h2]

          wa_row_ptr: uint32[h2 + 1]
          wa_col_idx: uint16[nnz2a]
          wa_vals: float32[nnz2a]

          wb_row_ptr: uint32[h2 + 1]
          wb_col_idx: uint16[nnz2b]
          wb_vals: float32[nnz2b]
        """
        h1 = len(self.l1_names)
        h2 = len(self.l2_names)

        # Build CSC for W1
        cols = [[] for _ in range(NUM_INPUTS)]
        for row_idx, wdict in enumerate(self.l1_weights):
            for col_idx, val in wdict.items():
                q = int(round(val * FIXED_SCALE))
                if q != 0:
                    cols[col_idx].append((row_idx, q))
        for c in cols:
            c.sort(key=lambda x: x[0])

        csc_col_ptr = [0]
        csc_row_idx = []
        csc_vals_q = []
        for c in cols:
            for r, q in c:
                csc_row_idx.append(r)
                csc_vals_q.append(q)
            csc_col_ptr.append(len(csc_row_idx))

        l1_biases_q = [int(round(b * FIXED_SCALE)) for b in self.l1_biases]

        # Build CSR for W2a and W2b
        def build_csr(w_list):
            row_ptr = [0]
            col_idx = []
            vals = []
            for wdict in w_list:
                for k in sorted(wdict.keys()):
                    col_idx.append(k)
                    vals.append(wdict[k])
                row_ptr.append(len(col_idx))
            return row_ptr, col_idx, vals

        wa_ptr, wa_col, wa_val = build_csr(self.l2_wa)
        wb_ptr, wb_col, wb_val = build_csr(self.l2_wb)

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"BSNN")
            f.write(struct.pack("<IIIIif", 1, NUM_INPUTS, h1, h2, FIXED_SCALE, self.l3_bias))
            f.write(struct.pack(f"<{h1}B", *self.l1_acts))
            f.write(struct.pack(f"<{h1}i", *l1_biases_q))
            f.write(struct.pack(f"<{NUM_INPUTS + 1}I", *csc_col_ptr))
            if csc_row_idx:
                f.write(struct.pack(f"<{len(csc_row_idx)}H", *csc_row_idx))
                f.write(struct.pack(f"<{len(csc_vals_q)}i", *csc_vals_q))

            f.write(struct.pack(f"<{h2}B", *self.l2_act_a))
            f.write(struct.pack(f"<{h2}B", *self.l2_act_b))
            f.write(struct.pack(f"<{h2}f", *self.l2_bias_a))
            f.write(struct.pack(f"<{h2}f", *self.l2_bias_b))
            f.write(struct.pack(f"<{h2}f", *self.l3_weights))

            f.write(struct.pack(f"<{h2 + 1}I", *wa_ptr))
            if wa_col:
                f.write(struct.pack(f"<{len(wa_col)}H", *wa_col))
                f.write(struct.pack(f"<{len(wa_val)}f", *wa_val))

            f.write(struct.pack(f"<{h2 + 1}I", *wb_ptr))
            if wb_col:
                f.write(struct.pack(f"<{len(wb_col)}H", *wb_col))
                f.write(struct.pack(f"<{len(wb_val)}f", *wb_val))

        stats = {
            "num_inputs": NUM_INPUTS,
            "h1": h1,
            "h2": h2,
            "nnz_w1": len(csc_row_idx),
            "nnz_w2a": len(wa_col),
            "nnz_w2b": len(wb_col),
            "avg_nnz_per_input": len(csc_row_idx) / NUM_INPUTS,
            "file_bytes": os.path.getsize(path),
        }
        return stats

    def forward_debug(self, active_features: list):
        """Reference Python forward pass matching exact C++ int32-L1 semantics."""
        h1 = len(self.l1_names)
        active_set = set(active_features)
        h1_out = [0.0] * h1
        for i in range(h1):
            acc_q = int(round(self.l1_biases[i] * FIXED_SCALE))
            wdict = self.l1_weights[i]
            for f in active_set:
                if f in wdict:
                    acc_q += int(round(wdict[f] * FIXED_SCALE))
            act = self.l1_acts[i]
            if act == ACT_STEP:
                h1_out[i] = 1.0 if acc_q >= 0 else 0.0
            else:
                z = acc_q / float(FIXED_SCALE)
                if act == ACT_IDENTITY:
                    h1_out[i] = z
                elif act == ACT_RELU:
                    h1_out[i] = max(0.0, z)
                elif act == ACT_CLIP01:
                    h1_out[i] = min(1.0, max(0.0, z))
                elif act == ACT_CLAMP_QUAD:
                    r = max(0.0, z)
                    h1_out[i] = min(100.0, r * r)

        def apply_act_f(val, act):
            if act == ACT_IDENTITY:
                return val
            if act == ACT_STEP:
                return 1.0 if val >= -1e-6 else 0.0
            if act == ACT_RELU:
                return max(0.0, val)
            if act == ACT_CLIP01:
                return min(1.0, max(0.0, val))
            if act == ACT_CLAMP_QUAD:
                r = max(0.0, val)
                return min(100.0, r * r)
            return val

        h2 = len(self.l2_names)
        h2_out = [0.0] * h2
        total = self.l3_bias
        for j in range(h2):
            u = self.l2_bias_a[j] + sum(w * h1_out[k] for k, w in self.l2_wa[j].items())
            v = self.l2_bias_b[j] + sum(w * h1_out[k] for k, w in self.l2_wb[j].items())
            val = apply_act_f(u, self.l2_act_a[j]) * apply_act_f(v, self.l2_act_b[j])
            h2_out[j] = val
            total += self.l3_weights[j] * val

        return total, h1_out, h2_out


def build_chess_brain() -> BrainBuilder:
    bb = BrainBuilder()

    # Collect Layer-1 neurons that route linearly into MG_TOTAL and EG_TOTAL
    mg_linear = defaultdict(float)
    eg_linear = defaultdict(float)

    # ========================================================================
    # BANK 1: Material + Piece-Square Tables (2 linear neurons)
    # ========================================================================
    w_mg = {}
    w_eg = {}
    for pt in range(6):
        for sq in range(64):
            mg_val = MG_MATERIAL[pt] + MG_PSTS[pt][sq]
            eg_val = EG_MATERIAL[pt] + EG_PSTS[pt][sq]
            w_mg[feat_idx(WHITE, pt, sq)] = mg_val
            w_eg[feat_idx(WHITE, pt, sq)] = eg_val
            bsq = flip_sq(sq)
            w_mg[feat_idx(BLACK, pt, bsq)] = -mg_val
            w_eg[feat_idx(BLACK, pt, bsq)] = -eg_val

    # Small castling right preservation bonus in MG
    w_mg[FEAT_WK_CASTLE] = 10.0
    w_mg[FEAT_WQ_CASTLE] = 8.0
    w_mg[FEAT_BK_CASTLE] = -10.0
    w_mg[FEAT_BQ_CASTLE] = -8.0

    n_mg_base = bb.add_l1("MG_BASE", ACT_IDENTITY, 0.0, w_mg)
    n_eg_base = bb.add_l1("EG_BASE", ACT_IDENTITY, 0.0, w_eg)
    mg_linear[n_mg_base] += 1.0
    eg_linear[n_eg_base] += 1.0

    # ========================================================================
    # BANK 2: Exact Tapered Game Phase (1 Clip01 neuron) & Tempo (1 Identity neuron)
    # ========================================================================
    # Phase weights: N=1, B=1, R=2, Q=4; total starting phase = 24
    # Note: 1/24 * 256 = 10.6667 -> let's use exact phase/24! Wait: 256/24 is not integer;
    # instead keep PHASE in integer units [0..24] and divide by 24 in Layer 2!
    # Wait: Clip01 clamps at 1.0! If we want exact Clip01 with int32 scale=256:
    # 10/256 * 24 = 240/256, close; OR use weights 11/256 for N/B, 21/256 for R, 43/256 for Q:
    # 4*11 + 4*11 + 4*21 + 2*43 = 44 + 44 + 84 + 86 = 258/256 -> Clip01 clamps at 1.000!
    # Even cleaner: N/B = 1/24 (11/256), R = 2/24 (21/256), Q = 4/24 (43/256) -> max error < 0.008!
    w_phase = {}
    phase_inc = {KNIGHT: 1.0 / 24.0, BISHOP: 1.0 / 24.0, ROOK: 2.0 / 24.0, QUEEN: 4.0 / 24.0}
    for c in (WHITE, BLACK):
        for pt, pw in phase_inc.items():
            for sq in range(64):
                w_phase[feat_idx(c, pt, sq)] = pw
    n_phase = bb.add_l1("PHASE", ACT_CLIP01, 0.0, w_phase)

    # Tempo: +1 if White to move, -1 if Black to move
    n_tempo = bb.add_l1("TEMPO_SIGN", ACT_IDENTITY, -1.0, {FEAT_STM: 2.0})
    mg_linear[n_tempo] += 12.0
    eg_linear[n_tempo] += 8.0

    # ========================================================================
    # BANK 3: Exact Passed Pawns + Blocked Passed Pawns (192 Step neurons)
    # ========================================================================
    passer_mg_by_rank = [0, 5, 10, 20, 38, 68, 115, 0]
    passer_eg_by_rank = [0, 12, 22, 44, 80, 138, 225, 0]

    passer_w = {}   # sq -> l1_idx
    passer_b = {}   # sq -> l1_idx

    # White passed pawns (ranks 1..6, i.e. rank 2..7 in chess notation)
    for r in range(1, 7):
        for f in range(8):
            sq = sq_rf(r, f)
            w = {feat_idx(WHITE, PAWN, sq): 1.0}
            for r2 in range(r + 1, 7):
                for df in (-1, 0, 1):
                    f2 = f + df
                    if 0 <= f2 < 8:
                        w[feat_idx(BLACK, PAWN, sq_rf(r2, f2))] = -1.0
            n_p = bb.add_l1(f"PASSER_W_{sq}", ACT_STEP, -1.0, w)
            passer_w[sq] = n_p
            mg_linear[n_p] += passer_mg_by_rank[r]
            eg_linear[n_p] += passer_eg_by_rank[r]

            # Blocked passed pawn: White pawn on sq, no enemy frontspan pawns,
            # AND a Black piece (N, B, R, Q, K) sits directly on sq+8!
            w_blk = dict(w)
            front_sq = sq_rf(r + 1, f)
            for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
                w_blk[feat_idx(BLACK, pt, front_sq)] = 1.0
            n_blk = bb.add_l1(f"BLK_PASSER_W_{sq}", ACT_STEP, -2.0, w_blk)
            mg_linear[n_blk] -= 0.35 * passer_mg_by_rank[r]
            eg_linear[n_blk] -= 0.40 * passer_eg_by_rank[r]

    # Black passed pawns (ranks 6 down to 1, i.e. rank 7..2)
    for r in range(1, 7):
        rel_r = 7 - r  # Black's advancement rank (1..6)
        for f in range(8):
            sq = sq_rf(r, f)
            w = {feat_idx(BLACK, PAWN, sq): 1.0}
            for r2 in range(1, r):
                for df in (-1, 0, 1):
                    f2 = f + df
                    if 0 <= f2 < 8:
                        w[feat_idx(WHITE, PAWN, sq_rf(r2, f2))] = -1.0
            n_p = bb.add_l1(f"PASSER_B_{sq}", ACT_STEP, -1.0, w)
            passer_b[sq] = n_p
            mg_linear[n_p] -= passer_mg_by_rank[rel_r]
            eg_linear[n_p] -= passer_eg_by_rank[rel_r]

            # Blocked passed pawn for Black (White piece on sq-8)
            w_blk = dict(w)
            front_sq = sq_rf(r - 1, f)
            for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
                w_blk[feat_idx(WHITE, pt, front_sq)] = 1.0
            n_blk = bb.add_l1(f"BLK_PASSER_B_{sq}", ACT_STEP, -2.0, w_blk)
            mg_linear[n_blk] += 0.35 * passer_mg_by_rank[rel_r]
            eg_linear[n_blk] += 0.40 * passer_eg_by_rank[rel_r]

    # ========================================================================
    # BANK 4: Exact Pawn Structure (Doubled, Isolated, Defended, Phalanx)
    # ========================================================================
    # Doubled pawns: ReLU(count_on_file - 1) -> exact count of excess pawns
    for f in range(8):
        ww = {feat_idx(WHITE, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        n_dw = bb.add_l1(f"DOUBLED_W_{f}", ACT_RELU, -1.0, ww)
        mg_linear[n_dw] -= 12.0
        eg_linear[n_dw] -= 22.0

        wb = {feat_idx(BLACK, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        n_db = bb.add_l1(f"DOUBLED_B_{f}", ACT_RELU, -1.0, wb)
        mg_linear[n_db] += 12.0
        eg_linear[n_db] += 22.0

    # Isolated pawns: ReLU(sum(own pawns on f) - 8 * sum(own pawns on f-1, f+1))
    # Returns exact count of isolated pawns on file f!
    for f in range(8):
        ww = {feat_idx(WHITE, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        wb = {feat_idx(BLACK, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        for df in (-1, 1):
            nf = f + df
            if 0 <= nf < 8:
                for r in range(1, 7):
                    ww[feat_idx(WHITE, PAWN, sq_rf(r, nf))] = -8.0
                    wb[feat_idx(BLACK, PAWN, sq_rf(r, nf))] = -8.0
        n_iw = bb.add_l1(f"ISO_W_{f}", ACT_RELU, 0.0, ww)
        n_ib = bb.add_l1(f"ISO_B_{f}", ACT_RELU, 0.0, wb)
        mg_linear[n_iw] -= 13.0
        eg_linear[n_iw] -= 17.0
        mg_linear[n_ib] += 13.0
        eg_linear[n_ib] += 17.0

    # Defended pawns (pawn chains): Step(2 * pawn[sq] + pawn[behind-left] + pawn[behind-right] - 3)
    def_mg_by_rank = [0, 0, 5, 10, 14, 18, 22, 0]
    def_eg_by_rank = [0, 0, 4, 7, 11, 16, 22, 0]
    for r in range(2, 7):
        for f in range(8):
            sq = sq_rf(r, f)
            ww = {feat_idx(WHITE, PAWN, sq): 2.0}
            if f > 0:
                ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1))] = 1.0
            if f < 7:
                ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1))] = 1.0
            n_defw = bb.add_l1(f"DEF_PAWN_W_{sq}", ACT_STEP, -3.0, ww)
            mg_linear[n_defw] += def_mg_by_rank[r]
            eg_linear[n_defw] += def_eg_by_rank[r]

    for r in range(1, 6):
        rel_r = 7 - r
        for f in range(8):
            sq = sq_rf(r, f)
            wb = {feat_idx(BLACK, PAWN, sq): 2.0}
            if f > 0:
                wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f - 1))] = 1.0
            if f < 7:
                wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f + 1))] = 1.0
            n_defb = bb.add_l1(f"DEF_PAWN_B_{sq}", ACT_STEP, -3.0, wb)
            mg_linear[n_defb] -= def_mg_by_rank[rel_r]
            eg_linear[n_defb] -= def_eg_by_rank[rel_r]

    # Phalanx pawns (side-by-side pawns on ranks 3..6)
    phalanx_mg = [0, 0, 6, 12, 16, 20, 0, 0]
    phalanx_eg = [0, 0, 5, 10, 16, 24, 0, 0]
    for r in range(2, 6):
        for f in range(7):
            ww = {
                feat_idx(WHITE, PAWN, sq_rf(r, f)): 1.0,
                feat_idx(WHITE, PAWN, sq_rf(r, f + 1)): 1.0,
            }
            n_pw = bb.add_l1(f"PHALANX_W_{r}_{f}", ACT_STEP, -2.0, ww)
            mg_linear[n_pw] += phalanx_mg[r]
            eg_linear[n_pw] += phalanx_eg[r]

            br = 7 - r
            wb = {
                feat_idx(BLACK, PAWN, sq_rf(br, f)): 1.0,
                feat_idx(BLACK, PAWN, sq_rf(br, f + 1)): 1.0,
            }
            n_pb = bb.add_l1(f"PHALANX_B_{br}_{f}", ACT_STEP, -2.0, wb)
            mg_linear[n_pb] -= phalanx_mg[r]
            eg_linear[n_pb] -= phalanx_eg[r]

    # ========================================================================
    # BANK 5: Piece Synergies, Imbalances, Rooks on Open Files, Outposts
    # ========================================================================
    # Bishop Pair
    n_bp_w = bb.add_l1("BISHOP_PAIR_W", ACT_STEP, -2.0,
                       {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64)})
    n_bp_b = bb.add_l1("BISHOP_PAIR_B", ACT_STEP, -2.0,
                       {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64)})
    mg_linear[n_bp_w] += 32.0
    eg_linear[n_bp_w] += 52.0
    mg_linear[n_bp_b] -= 32.0
    eg_linear[n_bp_b] -= 52.0

    # Bad Bishop (friendly pawns on same square color as own bishop -> GLU in Layer 2)
    n_w_lb = bb.add_l1("W_LIGHT_BISHOP", ACT_STEP, -1.0,
                       {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64) if is_light_sq(sq)})
    n_w_db = bb.add_l1("W_DARK_BISHOP", ACT_STEP, -1.0,
                       {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64) if not is_light_sq(sq)})
    n_b_lb = bb.add_l1("B_LIGHT_BISHOP", ACT_STEP, -1.0,
                       {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64) if is_light_sq(sq)})
    n_b_db = bb.add_l1("B_DARK_BISHOP", ACT_STEP, -1.0,
                       {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64) if not is_light_sq(sq)})

    # Weight central pawns slightly more for bad-bishop blocking
    def pawn_color_weights(color, light):
        w = {}
        for sq in range(8, 56):
            if is_light_sq(sq) == light:
                f = sq & 7
                w[feat_idx(color, PAWN, sq)] = 1.5 if 2 <= f <= 5 else 0.75
        return w

    n_wp_light = bb.add_l1("W_PAWNS_LIGHT", ACT_IDENTITY, -3.5, pawn_color_weights(WHITE, True))
    n_wp_dark = bb.add_l1("W_PAWNS_DARK", ACT_IDENTITY, -3.5, pawn_color_weights(WHITE, False))
    n_bp_light = bb.add_l1("B_PAWNS_LIGHT", ACT_IDENTITY, -3.5, pawn_color_weights(BLACK, True))
    n_bp_dark = bb.add_l1("B_PAWNS_DARK", ACT_IDENTITY, -3.5, pawn_color_weights(BLACK, False))

    # Kaufman Pawn-Count Imbalance: Knights love closed (many pawns), Rooks love open (few pawns)
    w_tot_pawns = {}
    for c in (WHITE, BLACK):
        for sq in range(8, 56):
            w_tot_pawns[feat_idx(c, PAWN, sq)] = 1.0
    n_tot_pawns = bb.add_l1("TOTAL_PAWNS_CENTERED", ACT_IDENTITY, -10.0, w_tot_pawns)

    n_knight_diff = bb.add_l1("KNIGHT_DIFF", ACT_IDENTITY, 0.0, {
        **{feat_idx(WHITE, KNIGHT, sq): 1.0 for sq in range(64)},
        **{feat_idx(BLACK, KNIGHT, sq): -1.0 for sq in range(64)},
    })
    n_rook_diff = bb.add_l1("ROOK_DIFF", ACT_IDENTITY, 0.0, {
        **{feat_idx(WHITE, ROOK, sq): 1.0 for sq in range(64)},
        **{feat_idx(BLACK, ROOK, sq): -1.0 for sq in range(64)},
    })

    # Rooks on Semi-Open and Full-Open Files (ReLU counts 1 or 2 rooks automatically!)
    for f in range(8):
        # White semi-open: ReLU(sum(W_R on f) - 10 * sum(W_P on f))
        w_so = {feat_idx(WHITE, ROOK, sq_rf(r, f)): 1.0 for r in range(8)}
        for r in range(1, 7):
            w_so[feat_idx(WHITE, PAWN, sq_rf(r, f))] = -10.0
        n_rso_w = bb.add_l1(f"ROOK_SEMIOPEN_W_{f}", ACT_RELU, 0.0, w_so)
        mg_linear[n_rso_w] += 15.0
        eg_linear[n_rso_w] += 10.0

        # White full-open (additive bonus on top of semi-open!)
        w_fo = dict(w_so)
        for r in range(1, 7):
            w_fo[feat_idx(BLACK, PAWN, sq_rf(r, f))] = -10.0
        n_rfo_w = bb.add_l1(f"ROOK_OPEN_W_{f}", ACT_RELU, 0.0, w_fo)
        mg_linear[n_rfo_w] += 16.0
        eg_linear[n_rfo_w] += 10.0

        # Black semi-open & full-open
        b_so = {feat_idx(BLACK, ROOK, sq_rf(r, f)): 1.0 for r in range(8)}
        for r in range(1, 7):
            b_so[feat_idx(BLACK, PAWN, sq_rf(r, f))] = -10.0
        n_rso_b = bb.add_l1(f"ROOK_SEMIOPEN_B_{f}", ACT_RELU, 0.0, b_so)
        mg_linear[n_rso_b] -= 15.0
        eg_linear[n_rso_b] -= 10.0

        b_fo = dict(b_so)
        for r in range(1, 7):
            b_fo[feat_idx(WHITE, PAWN, sq_rf(r, f))] = -10.0
        n_rfo_b = bb.add_l1(f"ROOK_OPEN_B_{f}", ACT_RELU, 0.0, b_fo)
        mg_linear[n_rfo_b] -= 16.0
        eg_linear[n_rfo_b] -= 10.0

    # Rook on 7th rank with targets (enemy king on 8th or enemy pawns on 7th) -> GLU
    n_w_r7 = bb.add_l1("W_ROOK_7TH", ACT_IDENTITY, 0.0,
                       {feat_idx(WHITE, ROOK, sq_rf(6, f)): 1.0 for f in range(8)})
    n_b_tgt78 = bb.add_l1("B_TARGET_78", ACT_STEP, -1.0, {
        **{feat_idx(BLACK, KING, sq_rf(7, f)): 1.0 for f in range(8)},
        **{feat_idx(BLACK, PAWN, sq_rf(6, f)): 1.0 for f in range(8)},
    })
    n_b_r2 = bb.add_l1("B_ROOK_2ND", ACT_IDENTITY, 0.0,
                       {feat_idx(BLACK, ROOK, sq_rf(1, f)): 1.0 for f in range(8)})
    n_w_tgt12 = bb.add_l1("W_TARGET_12", ACT_STEP, -1.0, {
        **{feat_idx(WHITE, KING, sq_rf(0, f)): 1.0 for f in range(8)},
        **{feat_idx(WHITE, PAWN, sq_rf(1, f)): 1.0 for f in range(8)},
    })

    # Exact Knight Outposts (ranks 4..6, files b..g -> 18 squares per color)
    # Step(10 * N[sq] + sum(defending own pawns) - 10 * sum(enemy pawns on adj files ahead) - 11)
    for r in range(3, 6):  # ranks 4, 5, 6 (0-indexed 3, 4, 5)
        for f in range(1, 7):  # files b..g
            sq = sq_rf(r, f)
            w = {feat_idx(WHITE, KNIGHT, sq): 10.0}
            w[feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1))] = 1.0
            w[feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1))] = 1.0
            for r2 in range(r + 1, 7):
                w[feat_idx(BLACK, PAWN, sq_rf(r2, f - 1))] = -10.0
                w[feat_idx(BLACK, PAWN, sq_rf(r2, f + 1))] = -10.0
            n_ow = bb.add_l1(f"OUTPOST_W_{sq}", ACT_STEP, -11.0, w)
            central = (2 <= f <= 5) and (r >= 4)
            mg_linear[n_ow] += 30.0 if central else 20.0
            eg_linear[n_ow] += 18.0 if central else 12.0

            # Symmetric Black outpost (ranks 5, 4, 3 -> 0-indexed 4, 3, 2)
            br = 7 - r
            bsq = sq_rf(br, f)
            wb = {feat_idx(BLACK, KNIGHT, bsq): 10.0}
            wb[feat_idx(BLACK, PAWN, sq_rf(br + 1, f - 1))] = 1.0
            wb[feat_idx(BLACK, PAWN, sq_rf(br + 1, f + 1))] = 1.0
            for r2 in range(1, br):
                wb[feat_idx(WHITE, PAWN, sq_rf(r2, f - 1))] = -10.0
                wb[feat_idx(WHITE, PAWN, sq_rf(r2, f + 1))] = -10.0
            n_ob = bb.add_l1(f"OUTPOST_B_{bsq}", ACT_STEP, -11.0, wb)
            mg_linear[n_ob] -= 30.0 if central else 20.0
            eg_linear[n_ob] -= 18.0 if central else 12.0

    # Long Diagonal Bishop Openness (Fianchetto synergy -> GLU in Layer 2)
    diag1 = [sq_rf(i, i) for i in range(8)]          # a1-h8
    diag2 = [sq_rf(i, 7 - i) for i in range(8)]      # h1-a8
    n_wb_d1 = bb.add_l1("W_B_DIAG1", ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, s): 1.0 for s in diag1})
    n_wb_d2 = bb.add_l1("W_B_DIAG2", ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, s): 1.0 for s in diag2})
    n_bb_d1 = bb.add_l1("B_B_DIAG1", ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, s): 1.0 for s in diag1})
    n_bb_d2 = bb.add_l1("B_B_DIAG2", ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, s): 1.0 for s in diag2})

    def diag_open_weights(diag):
        w = {}
        for s in diag[1:7]:  # inner 6 squares
            w[feat_idx(WHITE, PAWN, s)] = -1.0
            w[feat_idx(BLACK, PAWN, s)] = -1.0
        return w
    n_d1_open = bb.add_l1("DIAG1_OPEN", ACT_IDENTITY, 3.0, diag_open_weights(diag1))
    n_d2_open = bb.add_l1("DIAG2_OPEN", ACT_IDENTITY, 3.0, diag_open_weights(diag2))

    # ========================================================================
    # BANK 6: King Safety — Conditional Danger Triggers + Shield + QuadReLU Attack!
    # ========================================================================
    # Danger trigger fires 1 iff King is in zone AND enemy has Queen OR >= 2 Rooks
    def add_king_danger_trigger(name, k_color, k_squares):
        e_color = 1 - k_color
        w = {feat_idx(k_color, KING, s): 10.0 for s in k_squares}
        for sq in range(64):
            w[feat_idx(e_color, QUEEN, sq)] = 2.0
            w[feat_idx(e_color, ROOK, sq)] = 1.0
        return bb.add_l1(name, ACT_STEP, -12.0, w)

    wk_ks_sqs = [sq_rf(r, f) for r in (0, 1) for f in (5, 6, 7)]
    wk_qs_sqs = [sq_rf(r, f) for r in (0, 1) for f in (0, 1, 2)]
    wk_ct_sqs = [sq_rf(r, f) for r in (0, 1, 2) for f in (3, 4)]

    bk_ks_sqs = [sq_rf(r, f) for r in (6, 7) for f in (5, 6, 7)]
    bk_qs_sqs = [sq_rf(r, f) for r in (6, 7) for f in (0, 1, 2)]
    bk_ct_sqs = [sq_rf(r, f) for r in (5, 6, 7) for f in (3, 4)]

    n_wk_ks_trig = add_king_danger_trigger("WK_KS_DANGER_TRIG", WHITE, wk_ks_sqs)
    n_wk_qs_trig = add_king_danger_trigger("WK_QS_DANGER_TRIG", WHITE, wk_qs_sqs)
    n_wk_ct_trig = add_king_danger_trigger("WK_CT_DANGER_TRIG", WHITE, wk_ct_sqs)

    n_bk_ks_trig = add_king_danger_trigger("BK_KS_DANGER_TRIG", BLACK, bk_ks_sqs)
    n_bk_qs_trig = add_king_danger_trigger("BK_QS_DANGER_TRIG", BLACK, bk_qs_sqs)
    n_bk_ct_trig = add_king_danger_trigger("BK_CT_DANGER_TRIG", BLACK, bk_ct_sqs)

    # Pawn shields & enemy pawn storms
    def add_wing_shield(name, color, files):
        e_color = 1 - color
        w = {}
        r2 = 1 if color == WHITE else 6
        r3 = 2 if color == WHITE else 5
        r4 = 3 if color == WHITE else 4
        for f in files:
            w[feat_idx(color, PAWN, sq_rf(r2, f))] = 14.0
            w[feat_idx(color, PAWN, sq_rf(r3, f))] = 8.0
            # Enemy pawn storm close to king
            w[feat_idx(e_color, PAWN, sq_rf(r3, f))] = -14.0
            w[feat_idx(e_color, PAWN, sq_rf(r4, f))] = -8.0
        # Baseline: ideal shield is 3 * 14 = 42 -> center at -35 so missing shield hurts!
        return bb.add_l1(name, ACT_IDENTITY, -32.0, w)

    n_w_ks_shield = add_wing_shield("W_KS_SHIELD", WHITE, (5, 6, 7))
    n_w_qs_shield = add_wing_shield("W_QS_SHIELD", WHITE, (0, 1, 2))
    n_b_ks_shield = add_wing_shield("B_KS_SHIELD", BLACK, (5, 6, 7))
    n_b_qs_shield = add_wing_shield("B_QS_SHIELD", BLACK, (0, 1, 2))

    # Center king shelter (penalizes missing d/e pawns + being uncastled)
    def add_center_shelter(name, color):
        w = {}
        r2 = 1 if color == WHITE else 6
        r3 = 2 if color == WHITE else 5
        for f in (3, 4):
            w[feat_idx(color, PAWN, sq_rf(r2, f))] = 14.0
            w[feat_idx(color, PAWN, sq_rf(r3, f))] = 7.0
        # Slight discount if castling rights still exist
        if color == WHITE:
            w[FEAT_WK_CASTLE] = 10.0
            w[FEAT_WQ_CASTLE] = 6.0
        else:
            w[FEAT_BK_CASTLE] = 10.0
            w[FEAT_BQ_CASTLE] = 6.0
        return bb.add_l1(name, ACT_IDENTITY, -40.0, w)

    n_w_ct_shield = add_center_shelter("W_CT_SHELTER", WHITE)
    n_b_ct_shield = add_center_shelter("B_CT_SHELTER", BLACK)

    # Superlinear (QuadReLU) King-Zone Attack Pressure!
    # Counts enemy attackers positioned in/aiming at king zone + missing shield pawns
    def add_king_attack_pressure(name, defender_color, files):
        attacker = 1 - defender_color
        w = {}
        # Attack zone ranks: ranks 1..5 for White king, ranks 4..8 for Black king
        zone_ranks = range(0, 5) if defender_color == WHITE else range(3, 8)
        # Extended files (adjacent file too, e.g. e-file attacks kingside)
        ext_files = sorted(set(f + df for f in files for df in (-1, 0, 1) if 0 <= f + df < 8))

        piece_atk_w = {KNIGHT: 2.2, BISHOP: 2.0, ROOK: 2.6, QUEEN: 4.5}
        for r in zone_ranks:
            # Closer to defender's back rank = higher danger
            prox = 1.0 if (r <= 2 if defender_color == WHITE else r >= 5) else 0.7
            for f in ext_files:
                in_core = f in files
                f_mult = 1.0 if in_core else 0.65
                sq = sq_rf(r, f)
                for pt, pw in piece_atk_w.items():
                    w[feat_idx(attacker, pt, sq)] = pw * prox * f_mult

        # Missing defender shield pawns amplify the attack!
        r2 = 1 if defender_color == WHITE else 6
        r3 = 2 if defender_color == WHITE else 5
        for f in files:
            w[feat_idx(defender_color, PAWN, sq_rf(r2, f))] = -1.0
            w[feat_idx(defender_color, PAWN, sq_rf(r3, f))] = -0.5

        # Bias: 3 intact shield pawns (-3.0) + bias (-0.5) = -3.5 baseline.
        # Lone attacker won't fire; Q+N with a missing shield pawn fires strongly!
        return bb.add_l1(name, ACT_CLAMP_QUAD, -0.5, w)

    n_b_atk_ks = add_king_attack_pressure("B_ATK_WKS", WHITE, (5, 6, 7))
    n_b_atk_qs = add_king_attack_pressure("B_ATK_WQS", WHITE, (0, 1, 2))
    n_b_atk_ct = add_king_attack_pressure("B_ATK_WCT", WHITE, (3, 4))

    n_w_atk_ks = add_king_attack_pressure("W_ATK_BKS", BLACK, (5, 6, 7))
    n_w_atk_qs = add_king_attack_pressure("W_ATK_BQS", BLACK, (0, 1, 2))
    n_w_atk_ct = add_king_attack_pressure("W_ATK_BCT", BLACK, (3, 4))

    # ========================================================================
    # BANK 7: Tactical / Positional Traps & Blocked Pieces (Step neurons)
    # ========================================================================
    # Blocked central d2/e2 (and d7/e7) pawns by own pieces
    for f, fname in ((3, "d"), (4, "e")):
        ww = {feat_idx(WHITE, PAWN, sq_rf(1, f)): 1.0}
        for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
            ww[feat_idx(WHITE, pt, sq_rf(2, f))] = 1.0
        n_blk_w = bb.add_l1(f"BLK_CTR_W_{fname}", ACT_STEP, -2.0, ww)
        mg_linear[n_blk_w] -= 32.0

        wb = {feat_idx(BLACK, PAWN, sq_rf(6, f)): 1.0}
        for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
            wb[feat_idx(BLACK, pt, sq_rf(5, f))] = 1.0
        n_blk_b = bb.add_l1(f"BLK_CTR_B_{fname}", ACT_STEP, -2.0, wb)
        mg_linear[n_blk_b] += 32.0

    # Trapped Bishops on a7/h7 (White) and a2/h2 (Black)
    for bsq, psq, tag in (
        (sq_rf(6, 0), sq_rf(5, 1), "W_a7"),
        (sq_rf(6, 7), sq_rf(5, 6), "W_h7"),
    ):
        n_tr = bb.add_l1(f"TRAPPED_B_{tag}", ACT_STEP, -2.0, {
            feat_idx(WHITE, BISHOP, bsq): 1.0,
            feat_idx(BLACK, PAWN, psq): 1.0,
        })
        mg_linear[n_tr] -= 110.0
        eg_linear[n_tr] -= 80.0

    for bsq, psq, tag in (
        (sq_rf(1, 0), sq_rf(2, 1), "B_a2"),
        (sq_rf(1, 7), sq_rf(2, 6), "B_h2"),
    ):
        n_tr = bb.add_l1(f"TRAPPED_B_{tag}", ACT_STEP, -2.0, {
            feat_idx(BLACK, BISHOP, bsq): 1.0,
            feat_idx(WHITE, PAWN, psq): 1.0,
        })
        mg_linear[n_tr] += 110.0
        eg_linear[n_tr] += 80.0

    # Trapped Rook in corner (King moved to f1/g1 blocking h1/g1 rook with no kingside castling)
    n_tr_rw_k = bb.add_l1("TRAPPED_ROOK_WK", ACT_STEP, -2.0, {
        feat_idx(WHITE, KING, sq_rf(0, 5)): 1.0,
        feat_idx(WHITE, KING, sq_rf(0, 6)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 7)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 6)): 1.0,
        FEAT_WK_CASTLE: -2.0,
    })
    n_tr_rw_q = bb.add_l1("TRAPPED_ROOK_WQ", ACT_STEP, -2.0, {
        feat_idx(WHITE, KING, sq_rf(0, 2)): 1.0,
        feat_idx(WHITE, KING, sq_rf(0, 1)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 0)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 1)): 1.0,
        FEAT_WQ_CASTLE: -2.0,
    })
    n_tr_rb_k = bb.add_l1("TRAPPED_ROOK_BK", ACT_STEP, -2.0, {
        feat_idx(BLACK, KING, sq_rf(7, 5)): 1.0,
        feat_idx(BLACK, KING, sq_rf(7, 6)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 7)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 6)): 1.0,
        FEAT_BK_CASTLE: -2.0,
    })
    n_tr_rb_q = bb.add_l1("TRAPPED_ROOK_BQ", ACT_STEP, -2.0, {
        feat_idx(BLACK, KING, sq_rf(7, 2)): 1.0,
        feat_idx(BLACK, KING, sq_rf(7, 1)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 0)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 1)): 1.0,
        FEAT_BQ_CASTLE: -2.0,
    })
    mg_linear[n_tr_rw_k] -= 45.0
    mg_linear[n_tr_rw_q] -= 45.0
    mg_linear[n_tr_rb_k] += 45.0
    mg_linear[n_tr_rb_q] += 45.0

    # ========================================================================
    # BANK 8: King File Distances (for Passed-Pawn King Proximity) + Mop-Up Circuits!
    # ========================================================================
    wk_fdist = []
    bk_fdist = []
    for f in range(8):
        ww = {feat_idx(WHITE, KING, sq_rf(r, kf)): float(abs(kf - f))
              for r in range(8) for kf in range(8)}
        wb = {feat_idx(BLACK, KING, sq_rf(r, kf)): float(abs(kf - f))
              for r in range(8) for kf in range(8)}
        wk_fdist.append(bb.add_l1(f"WK_FDIST_{f}", ACT_IDENTITY, 0.0, ww))
        bk_fdist.append(bb.add_l1(f"BK_FDIST_{f}", ACT_IDENTITY, 0.0, wb))

    # Mop-Up Triggers: fires 1 iff winning side has Q or R AND losing side has NO pieces (only K + maybe P)
    w_mop_trig_w = {feat_idx(WHITE, pt, sq): 1.0 for pt in (ROOK, QUEEN) for sq in range(64)}
    for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
        for sq in range(64):
            w_mop_trig_w[feat_idx(BLACK, pt, sq)] = -10.0
    n_w_mop_trig = bb.add_l1("W_MOPUP_TRIG", ACT_STEP, -1.0, w_mop_trig_w)

    b_mop_trig_w = {feat_idx(BLACK, pt, sq): 1.0 for pt in (ROOK, QUEEN) for sq in range(64)}
    for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
        for sq in range(64):
            b_mop_trig_w[feat_idx(WHITE, pt, sq)] = -10.0
    n_b_mop_trig = bb.add_l1("B_MOPUP_TRIG", ACT_STEP, -1.0, b_mop_trig_w)

    # Center Manhattan distance of each King (0 at d4/e4/d5/e5, 6 at corners a1/h1/a8/h8)
    def king_center_dist(color):
        w = {}
        for r in range(8):
            dr = max(3 - r, r - 4)
            for f in range(8):
                df = max(3 - f, f - 4)
                w[feat_idx(color, KING, sq_rf(r, f))] = float(dr + df)
        return w

    n_wk_cdist = bb.add_l1("WK_CENTER_DIST", ACT_IDENTITY, 0.0, king_center_dist(WHITE))
    n_bk_cdist = bb.add_l1("BK_CENTER_DIST", ACT_IDENTITY, 0.0, king_center_dist(BLACK))

    # Exact King-to-King Manhattan distance via |a - b| = ReLU(a - b) + ReLU(b - a)!
    w_kx_pos = {feat_idx(WHITE, KING, sq): float(sq & 7) for sq in range(64)}
    w_kx_pos.update({feat_idx(BLACK, KING, sq): -float(sq & 7) for sq in range(64)})
    w_kx_neg = {k: -v for k, v in w_kx_pos.items()}

    w_ky_pos = {feat_idx(WHITE, KING, sq): float(sq >> 3) for sq in range(64)}
    w_ky_pos.update({feat_idx(BLACK, KING, sq): -float(sq >> 3) for sq in range(64)})
    w_ky_neg = {k: -v for k, v in w_ky_pos.items()}

    n_kx_pos = bb.add_l1("KX_POS", ACT_RELU, 0.0, w_kx_pos)
    n_kx_neg = bb.add_l1("KX_NEG", ACT_RELU, 0.0, w_kx_neg)
    n_ky_pos = bb.add_l1("KY_POS", ACT_RELU, 0.0, w_ky_pos)
    n_ky_neg = bb.add_l1("KY_NEG", ACT_RELU, 0.0, w_ky_neg)

    # ========================================================================
    # LAYER 2: Sparse Gated Linear Units (GLU) + Layer 3 Linear Head
    # ========================================================================
    # 1. Tapered Middlegame & Endgame Totals
    bb.add_l2_glu("TAPER_MG",
                  mg_linear, 0.0, ACT_IDENTITY,
                  {n_phase: 1.0}, 0.0, ACT_IDENTITY,
                  out_weight=1.0)
    bb.add_l2_glu("TAPER_EG",
                  eg_linear, 0.0, ACT_IDENTITY,
                  {n_phase: -1.0}, 1.0, ACT_IDENTITY,
                  out_weight=1.0)

    # 2. Conditional King Safety: Pawn Shield & Center Shelter
    bb.add_l2_glu("KS_W_SHIELD", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_ks_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("QS_W_SHIELD", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_qs_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("CT_W_SHIELD", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_ct_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)

    bb.add_l2_glu("KS_B_SHIELD", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_ks_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)
    bb.add_l2_glu("QS_B_SHIELD", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_qs_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)
    bb.add_l2_glu("CT_B_SHIELD", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_ct_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)

    # 3. Superlinear Quadratic King-Zone Attacks (gated by King zone + danger!)
    bb.add_l2_glu("ATK_W_KS", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.2)
    bb.add_l2_glu("ATK_W_QS", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.2)
    bb.add_l2_glu("ATK_W_CT", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.5)

    bb.add_l2_glu("ATK_B_KS", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.2)
    bb.add_l2_glu("ATK_B_QS", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.2)
    bb.add_l2_glu("ATK_B_CT", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.5)

    # 4. Bad Bishop (same-color pawns obstructing own bishop)
    bb.add_l2_glu("BAD_B_WL", {n_w_lb: 1.0}, 0.0, ACT_IDENTITY,
                  {n_wp_light: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("BAD_B_WD", {n_w_db: 1.0}, 0.0, ACT_IDENTITY,
                  {n_wp_dark: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("BAD_B_BL", {n_b_lb: 1.0}, 0.0, ACT_IDENTITY,
                  {n_bp_light: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("BAD_B_BD", {n_b_db: 1.0}, 0.0, ACT_IDENTITY,
                  {n_bp_dark: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)

    # 5. Kaufman Pawn-Count Imbalances (Knights in closed, Rooks in open)
    bb.add_l2_glu("KNIGHT_PAWN_IMB", {n_knight_diff: 1.0}, 0.0, ACT_IDENTITY,
                  {n_tot_pawns: 1.0}, 0.0, ACT_IDENTITY, out_weight=3.0)
    bb.add_l2_glu("ROOK_PAWN_IMB", {n_rook_diff: 1.0}, 0.0, ACT_IDENTITY,
                  {n_tot_pawns: 1.0}, 0.0, ACT_IDENTITY, out_weight=-3.5)

    # 6. Rook on 7th with Targets
    bb.add_l2_glu("ROOK7_W", {n_w_r7: 1.0}, 0.0, ACT_IDENTITY,
                  {n_b_tgt78: 1.0}, 0.0, ACT_IDENTITY, out_weight=28.0)
    bb.add_l2_glu("ROOK7_B", {n_b_r2: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_tgt12: 1.0}, 0.0, ACT_IDENTITY, out_weight=-28.0)

    # 7. Fianchetto Long-Diagonal Openness
    bb.add_l2_glu("FIO_W_D1", {n_wb_d1: 1.0}, 0.0, ACT_IDENTITY,
                  {n_d1_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("FIO_W_D2", {n_wb_d2: 1.0}, 0.0, ACT_IDENTITY,
                  {n_d2_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("FIO_B_D1", {n_bb_d1: 1.0}, 0.0, ACT_IDENTITY,
                  {n_d1_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("FIO_B_D2", {n_bb_d2: 1.0}, 0.0, ACT_IDENTITY,
                  {n_d2_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)

    # 8. Connected Passed Pawns (exact AND gates in GLU!)
    conn_passer_bonus = [0, 0, 8, 16, 28, 45, 70, 0]
    for r in range(2, 7):
        for f in range(7):
            sq = sq_rf(r, f)
            adj = {}
            for dr in (-1, 0, 1):
                if 1 <= r + dr <= 6:
                    adj[passer_w[sq_rf(r + dr, f + 1)]] = 1.0
            bb.add_l2_glu(f"CONN_PASS_W_{sq}",
                          {passer_w[sq]: 1.0}, 0.0, ACT_IDENTITY,
                          adj, 0.0, ACT_CLIP01,
                          out_weight=conn_passer_bonus[r])

            br = 7 - r
            bsq = sq_rf(br, f)
            adj_b = {}
            for dr in (-1, 0, 1):
                if 1 <= br + dr <= 6:
                    adj_b[passer_b[sq_rf(br + dr, f + 1)]] = 1.0
            bb.add_l2_glu(f"CONN_PASS_B_{bsq}",
                          {passer_b[bsq]: 1.0}, 0.0, ACT_IDENTITY,
                          adj_b, 0.0, ACT_CLIP01,
                          out_weight=-conn_passer_bonus[r])

    # 9. King Proximity to Advanced Passed Pawns (per file!)
    # Bonus when enemy king is farther from the passer's file than our king
    rank_prox_w = [0, 0, 0, 0.3, 0.6, 1.0, 1.4, 0]
    for f in range(8):
        wp_file = {passer_w[sq_rf(r, f)]: rank_prox_w[r] for r in range(3, 7)}
        bb.add_l2_glu(f"PASS_KPROX_W_{f}",
                      wp_file, 0.0, ACT_IDENTITY,
                      {bk_fdist[f]: 1.0, wk_fdist[f]: -0.6}, 0.0, ACT_IDENTITY,
                      out_weight=7.0)

        bp_file = {passer_b[sq_rf(r, f)]: rank_prox_w[7 - r] for r in range(1, 5)}
        bb.add_l2_glu(f"PASS_KPROX_B_{f}",
                      bp_file, 0.0, ACT_IDENTITY,
                      {wk_fdist[f]: 1.0, bk_fdist[f]: -0.6}, 0.0, ACT_IDENTITY,
                      out_weight=-7.0)

    # 10. Winning Endgame Mop-Up (push lone enemy king to corner + bring own king close)
    bb.add_l2_glu("MOPUP_W",
                  {n_w_mop_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_bk_cdist: 14.0, n_kx_pos: -7.0, n_kx_neg: -7.0, n_ky_pos: -7.0, n_ky_neg: -7.0},
                  90.0, ACT_IDENTITY,
                  out_weight=1.0)
    bb.add_l2_glu("MOPUP_B",
                  {n_b_mop_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_wk_cdist: 14.0, n_kx_pos: -7.0, n_kx_neg: -7.0, n_ky_pos: -7.0, n_ky_neg: -7.0},
                  90.0, ACT_IDENTITY,
                  out_weight=-1.0)

    return bb


def fen_to_features(fen: str) -> list:
    import chess
    board = chess.Board(fen)
    feats = []
    pt_map = {
        chess.PAWN: PAWN,
        chess.KNIGHT: KNIGHT,
        chess.BISHOP: BISHOP,
        chess.ROOK: ROOK,
        chess.QUEEN: QUEEN,
        chess.KING: KING,
    }
    for sq, piece in board.piece_map().items():
        c = WHITE if piece.color == chess.WHITE else BLACK
        feats.append(feat_idx(c, pt_map[piece.piece_type], sq))
    if board.has_kingside_castling_rights(chess.WHITE):
        feats.append(FEAT_WK_CASTLE)
    if board.has_queenside_castling_rights(chess.WHITE):
        feats.append(FEAT_WQ_CASTLE)
    if board.has_kingside_castling_rights(chess.BLACK):
        feats.append(FEAT_BK_CASTLE)
    if board.has_queenside_castling_rights(chess.BLACK):
        feats.append(FEAT_BQ_CASTLE)
    if board.turn == chess.WHITE:
        feats.append(FEAT_STM)
    return feats


def run_circuit_unit_tests(bb: BrainBuilder):
    """Verify every hand-wired neural circuit fires with 100% mathematical accuracy."""
    name_to_l1 = {n: i for i, n in enumerate(bb.l1_names)}
    name_to_l2 = {n: i for i, n in enumerate(bb.l2_names)}

    def eval_fen(fen):
        feats = fen_to_features(fen)
        return bb.forward_debug(feats)

    # 1. Starting position symmetry: White-to-move should equal +tempo (~+12cp)
    sc_w, h1_w, _ = eval_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    sc_b, h1_b, _ = eval_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert abs(sc_w + sc_b) < 1e-3, f"Symmetry broken: W={sc_w}, B={sc_b}"
    assert abs(sc_w - 12.0) < 1.0, f"Unexpected startpos eval: {sc_w}"
    assert h1_w[name_to_l1["PHASE"]] == 1.0, "Startpos phase should be 1.0"
    assert h1_w[name_to_l1["BISHOP_PAIR_W"]] == 1.0
    assert h1_w[name_to_l1["BISHOP_PAIR_B"]] == 1.0
    print(f"[PASS] Startpos symmetry: W={sc_w:+.2f}cp, B={sc_b:+.2f}cp, phase={h1_w[name_to_l1['PHASE']]:.3f}")

    # 2. Exact Passed Pawn + Connected Passers + Blocked Passer
    # White pawns on d5, e5 (both passed, connected!), Black pawn on h7, Black knight blocking e6?
    fen_pass = "4k3/7p/4n3/3PP3/8/8/8/4K3 w - - 0 1"
    sc_p, h1_p, h2_p = eval_fen(fen_pass)
    d5, e5, h7 = sq_rf(4, 3), sq_rf(4, 4), sq_rf(6, 7)
    assert h1_p[name_to_l1[f"PASSER_W_{d5}"]] == 1.0
    assert h1_p[name_to_l1[f"PASSER_W_{e5}"]] == 1.0
    assert h1_p[name_to_l1[f"BLK_PASSER_W_{d5}"]] == 0.0
    assert h1_p[name_to_l1[f"BLK_PASSER_W_{e5}"]] == 1.0  # blocked by Black knight on e6!
    assert h1_p[name_to_l1[f"PASSER_B_{h7}"]] == 1.0
    assert h2_p[name_to_l2[f"CONN_PASS_W_{d5}"]] == 1.0  # connected passer GLU!
    print(f"[PASS] Passed/Blocked/Connected Passer circuits verified (eval={sc_p:+.1f}cp)")

    # 3. Exact Knight Outpost detector
    # White knight on d5 defended by e4 pawn; Black has pawns on a7, b7, g7 (none on c/e ahead of d5!)
    fen_out = "4k3/pp4p1/8/3N4/4P3/8/8/4K3 w - - 0 1"
    _, h1_o1, _ = eval_fen(fen_out)
    assert h1_o1[name_to_l1[f"OUTPOST_W_{d5}"]] == 1.0, "d5 should be an exact outpost!"
    # Now put a Black pawn on c6 -> can chase d5 knight -> NOT an outpost!
    fen_no_out = "4k3/pp4p1/2p5/3N4/4P3/8/8/4K3 w - - 0 1"
    _, h1_o2, _ = eval_fen(fen_no_out)
    assert h1_o2[name_to_l1[f"OUTPOST_W_{d5}"]] == 0.0, "d5 should NOT be an outpost with Black c6 pawn!"
    print("[PASS] Exact Knight Outpost circuit verified (fires without c6 pawn, shuts off with c6 pawn)")

    # 4. Isolated & Doubled pawns
    fen_pawns = "4k3/8/8/8/2P5/2P5/6PP/4K3 w - - 0 1"  # Doubled + isolated on c-file (2 pawns), healthy g2+h2
    _, h1_ps, _ = eval_fen(fen_pawns)
    assert h1_ps[name_to_l1["DOUBLED_W_2"]] == 1.0
    assert h1_ps[name_to_l1["ISO_W_2"]] == 2.0  # Both c3 and c4 are isolated!
    assert h1_ps[name_to_l1["ISO_W_6"]] == 0.0
    assert h1_ps[name_to_l1["ISO_W_7"]] == 0.0
    print("[PASS] Isolated (exact count=2) & Doubled (excess=1) pawn circuits verified")

    # 5. Rook on Open vs Semi-Open vs Closed file
    fen_rook = "4k3/p7/8/8/8/8/1P6/RRR1K3 w - - 0 1"
    # a-file: Black pawn only -> White semi-open = 1, full-open = 0
    # b-file: White pawn -> semi-open = 0, full-open = 0
    # c-file: no pawns -> semi-open = 1, full-open = 1
    _, h1_r, _ = eval_fen(fen_rook)
    assert h1_r[name_to_l1["ROOK_SEMIOPEN_W_0"]] == 1.0 and h1_r[name_to_l1["ROOK_OPEN_W_0"]] == 0.0
    assert h1_r[name_to_l1["ROOK_SEMIOPEN_W_1"]] == 0.0 and h1_r[name_to_l1["ROOK_OPEN_W_1"]] == 0.0
    assert h1_r[name_to_l1["ROOK_SEMIOPEN_W_2"]] == 1.0 and h1_r[name_to_l1["ROOK_OPEN_W_2"]] == 1.0
    print("[PASS] Rook open / semi-open / closed file circuits verified")

    # 6. Quadratic King-Zone Attack + Mop-Up Endgame
    # White king on g1, missing g2 pawn, Black Q+N+R piling on kingside!
    fen_atk = "6k1/5ppp/8/8/8/5nq1/5P1P/5RK1 w - - 0 1"
    sc_atk, h1_atk, h2_atk = eval_fen(fen_atk)
    assert h1_atk[name_to_l1["WK_KS_DANGER_TRIG"]] == 1.0
    assert h1_atk[name_to_l1["B_ATK_WKS"]] > 5.0
    print(f"[PASS] Quadratic King-Zone Attack triggered: QuadReLU={h1_atk[name_to_l1['B_ATK_WKS']]:.2f}, eval={sc_atk:+.1f}cp")

    # KQ vs K mop-up: cornering Black king on a8 vs e5
    sc_corner, h1_c, _ = eval_fen("k7/8/1K6/8/8/8/8/7Q w - - 0 1")
    sc_center, _, _ = eval_fen("8/8/8/4k3/8/8/8/K6Q w - - 0 1")
    assert h1_c[name_to_l1["W_MOPUP_TRIG"]] == 1.0
    assert sc_corner > sc_center + 80.0, f"Mop-up failed: corner={sc_corner}, center={sc_center}"
    print(f"[PASS] Mop-Up circuit verified: cornered={sc_corner:+.1f}cp vs center={sc_center:+.1f}cp")


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    bb = build_chess_brain()
    bin_path = os.path.join(out_dir, "brain.bsnn")
    stats = bb.export_binary(bin_path)

    print("=== Brain-Surgery NN Built ===")
    for k, v in stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    # Count activation types in Layer 1
    act_counts = defaultdict(int)
    for a in bb.l1_acts:
        act_counts[ACT_NAMES[a]] += 1
    print("  Layer 1 activations:", dict(act_counts))

    # Run unit tests
    run_circuit_unit_tests(bb)

    # Save readable architecture metadata
    meta_path = os.path.join(out_dir, "brain_meta.json")
    with open(meta_path, "w") as f:
        json.dump({
            "stats": stats,
            "l1_activations": dict(act_counts),
            "l1_neurons": bb.l1_names,
            "l2_glu_units": bb.l2_names,
        }, f, indent=2)
    print(f"Exported {bin_path} and {meta_path}")


if __name__ == "__main__":
    main()
