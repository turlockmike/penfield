#!/usr/bin/env python3
"""
Brain-Surgery Chess Neural Network Builder v3.0 (build_brain.py)
----------------------------------------------------------------
Ultra-lean, L1-cache-resident, dual-precision (int32 + int8) hand-wired
neural network (~850 bytes/ply!) with ZERO training data and ZERO backprop.

Brain Surgery v3.0 Circuits (bsnn binary format v3):
  - Tapered Material & Piece-Square Tables (exact Clip01 PHASE GLU)
  - Exact Passed Pawns, Blocked Passers, Connected Passers, Protected Passers,
    King Proximity to Passers, and Pawn-Endgame Unstoppable Passers!
  - Exact Doubled, Isolated, Defended (Chain), and Phalanx Pawns
  - Exact Bishop Pair, Bad Bishop, Kaufman Pawn-Count Imbalances, Fianchetto Diagonals
  - Exact Rooks on Open/Semi-Open Files, Rook on 7th with Targets, Doubled/Connected Rooks
  - Exact Knight Outposts
  - Exact Safe-Square Neurons (W_SAFE / B_SAFE):
      * Calibrated Exact Safe Knight Mobility (concave AsymLin)
      * Local Boxed-In Bishop/Rook Activity (adjacent safe squares, zero CLEAR cost!)
      * Middlegame Central Space Control (gated by PHASE)
  - Calibrated Pawn Threats on Enemy Pieces
  - Conditional King Safety: Pawn Shield, Enemy Pawn Storm, Open King-Wing Files,
    Long-Range Rook/Queen File Aiming, and ClampQuadReLU Superlinear Attack Curves
  - Tactical Traps (blocked d2/e2, trapped a7/h7 bishop, stranded corner rook)
  - Exact Winning Endgame Mop-Up (cornering + ReLU King-King Manhattan distance)
"""

import os
import struct
import json
from collections import defaultdict

FIXED_SCALE = 256

ACT_IDENTITY   = 0
ACT_STEP       = 1
ACT_RELU       = 2
ACT_CLIP01     = 3
ACT_CLAMP_QUAD = 4
ACT_ASYM_LIN   = 5  # z if z >= 0 else 2.0 * z

ACT_NAMES = {
    ACT_IDENTITY: "Identity",
    ACT_STEP: "Step",
    ACT_RELU: "ReLU",
    ACT_CLIP01: "Clip01",
    ACT_CLAMP_QUAD: "ClampQuadReLU",
    ACT_ASYM_LIN: "AsymLin",
}

WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5

NUM_INPUTS = 773
FEAT_WK_CASTLE = 768
FEAT_WQ_CASTLE = 769
FEAT_BK_CASTLE = 770
FEAT_BQ_CASTLE = 771
FEAT_STM       = 772


def feat_idx(color: int, pt: int, sq: int) -> int:
    return (color * 6 + pt) * 64 + sq


def flip_sq(sq: int) -> int:
    return sq ^ 56


def sq_rf(r: int, f: int) -> int:
    return r * 8 + f


def is_light_sq(sq: int) -> bool:
    r, f = divmod(sq, 8)
    return ((r + f) & 1) == 1


MG_MATERIAL = [82, 337, 365, 477, 1025, 0]
EG_MATERIAL = [94, 281, 297, 512, 936, 0]


def from_visual_table(tbl):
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
      0,   0,   0,   0,   0,   0,  0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,  0,   0,
])

MG_KNIGHT_PST = from_visual_table([
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,   -16,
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


class BrainBuilder:
    def __init__(self):
        self.l1_names = []
        self.l1_acts = []
        self.l1_biases = []
        self.l1_weights = []

        self.l2_names = []
        self.l2_act_a = []
        self.l2_act_b = []
        self.l2_bias_a = []
        self.l2_bias_b = []
        self.l2_wa = []
        self.l2_wb = []
        self.l2_gate_input = []
        self.l3_weights = []
        self.l3_scale_weights = []
        self.l3_bias = 0.0

    def add_l1(self, name: str, act: int, bias: float, weights: dict) -> int:
        idx = len(self.l1_names)
        self.l1_names.append(name)
        self.l1_acts.append(act)
        self.l1_biases.append(float(bias))
        clean_w = {int(k): float(v) for k, v in weights.items() if abs(v) > 1e-12}
        self.l1_weights.append(clean_w)
        return idx

    def add_l2_glu(self, name: str, wa: dict, ba: float, act_a: int,
                   wb: dict, bb: float, act_b: int, out_weight: float,
                   gate_input: int = -1, scale_weight: float = 0.0) -> int:
        idx = len(self.l2_names)
        self.l2_names.append(name)
        self.l2_wa.append({int(k): float(v) for k, v in wa.items() if abs(v) > 1e-12})
        self.l2_bias_a.append(float(ba))
        self.l2_act_a.append(act_a)
        self.l2_wb.append({int(k): float(v) for k, v in wb.items() if abs(v) > 1e-12})
        self.l2_bias_b.append(float(bb))
        self.l2_act_b.append(act_b)
        self.l2_gate_input.append(int(gate_input))
        self.l3_weights.append(float(out_weight))
        self.l3_scale_weights.append(float(scale_weight))
        return idx

    def export_binary(self, path: str):
        h1_orig = len(self.l1_names)
        h2 = len(self.l2_names)

        # Identify neurons referenced by wide L2 units OR acting as single-Step spiking triggers!
        wide_used = set()
        step_trigger_used = set()
        for j in range(h2):
            if self.l3_scale_weights[j] == 0.0 and self.l2_gate_input[j] < 0:
                if len(self.l2_wa[j]) > 64:
                    wide_used.update(self.l2_wa[j].keys())
                elif (len(self.l2_wa[j]) == 1 and self.l2_bias_a[j] == 0.0
                      and self.l2_act_a[j] == ACT_IDENTITY):
                    k, v = next(iter(self.l2_wa[j].items()))
                    if v == 1.0 and self.l1_acts[k] == ACT_STEP:
                        step_trigger_used.add(k)

        bank_a = []
        bank_b_step_head = [] # pure Step used by wide L2 OR spiking L2 triggers -> AVX2 movemask!
        bank_b_relu_head = [] # ReLU used by wide L2
        bank_b_tail = []      # pure Step NOT used by wide/spiking -> zero-write direct read!

        for i in range(h1_orig):
            act = self.l1_acts[i]
            b = self.l1_biases[i]
            wdict = self.l1_weights[i]

            is_int_exact = (abs(b - round(b)) < 1e-9) and all(abs(v - round(v)) < 1e-9 for v in wdict.values())
            pos_vals = sorted([v for v in wdict.values() if v > 0], reverse=True)[:16]
            neg_vals = sorted([v for v in wdict.values() if v < 0])[:16]
            max_mag = max(abs(b + sum(pos_vals)), abs(b + sum(neg_vals)), abs(b))

            if act in (ACT_STEP, ACT_RELU) and is_int_exact and max_mag <= 115:
                if (i in wide_used or i in step_trigger_used) and act == ACT_STEP:
                    bank_b_step_head.append(i)
                elif act == ACT_STEP:
                    bank_b_tail.append(i)
                else:
                    bank_b_relu_head.append(i)
            else:
                bank_a.append(i)

        bank_b_all = bank_b_step_head + bank_b_relu_head + bank_b_tail
        new_order = bank_a + bank_b_all
        old_to_new = {old: new for new, old in enumerate(new_order)}
        h1_i32 = len(bank_a)
        h1_i8  = len(bank_b_all)

        cols32 = [[] for _ in range(NUM_INPUTS)]
        l1_i32_acts = []
        l1_i32_biases = []
        for new_r, old_i in enumerate(bank_a):
            l1_i32_acts.append(self.l1_acts[old_i])
            l1_i32_biases.append(int(round(self.l1_biases[old_i] * FIXED_SCALE)))
            for col_idx, val in self.l1_weights[old_i].items():
                q = int(round(val * FIXED_SCALE))
                if q != 0:
                    cols32[col_idx].append((new_r, q))

        csc32_ptr = [0]
        csc32_row, csc32_val = [], []
        for c in cols32:
            c.sort(key=lambda x: x[0])
            for r, q in c:
                csc32_row.append(r)
                csc32_val.append(q)
            csc32_ptr.append(len(csc32_row))

        cols8 = [[] for _ in range(NUM_INPUTS)]
        l1_i8_acts = []
        l1_i8_biases = []
        for local_r, old_i in enumerate(bank_b_all):
            l1_i8_acts.append(self.l1_acts[old_i])
            bq = int(round(self.l1_biases[old_i]))
            assert -128 <= bq <= 127
            l1_i8_biases.append(bq)
            for col_idx, val in self.l1_weights[old_i].items():
                q = int(round(val))
                assert -128 <= q <= 127
                if q != 0:
                    cols8[col_idx].append((local_r, q))

        csc8_ptr = [0]
        csc8_row, csc8_val = [], []
        for c in cols8:
            c.sort(key=lambda x: x[0])
            for r, q in c:
                csc8_row.append(r)
                csc8_val.append(q)
            csc8_ptr.append(len(csc8_row))

        def build_csr(w_list):
            row_ptr, col_idx, vals = [0], [], []
            for wdict in w_list:
                for k, v in sorted((old_to_new[k], v) for k, v in wdict.items()):
                    col_idx.append(k)
                    vals.append(v)
                row_ptr.append(len(col_idx))
            return row_ptr, col_idx, vals

        wa_ptr, wa_col, wa_val = build_csr(self.l2_wa)
        wb_ptr, wb_col, wb_val = build_csr(self.l2_wb)

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"BSNN")
            f.write(struct.pack("<IIIIIif", 4, NUM_INPUTS, h1_i32, h1_i8, h2, FIXED_SCALE, self.l3_bias))
            f.write(struct.pack(f"<{h1_i32}B", *l1_i32_acts))
            f.write(struct.pack(f"<{h1_i32}i", *l1_i32_biases))
            f.write(struct.pack(f"<{NUM_INPUTS + 1}I", *csc32_ptr))
            if csc32_row:
                f.write(struct.pack(f"<{len(csc32_row)}H", *csc32_row))
                f.write(struct.pack(f"<{len(csc32_val)}i", *csc32_val))
            f.write(struct.pack(f"<{h1_i8}B", *l1_i8_acts))
            f.write(struct.pack(f"<{h1_i8}b", *l1_i8_biases))
            f.write(struct.pack(f"<{NUM_INPUTS + 1}I", *csc8_ptr))
            if csc8_row:
                f.write(struct.pack(f"<{len(csc8_row)}H", *csc8_row))
                f.write(struct.pack(f"<{len(csc8_val)}b", *csc8_val))
            f.write(struct.pack(f"<{h2}B", *self.l2_act_a))
            f.write(struct.pack(f"<{h2}B", *self.l2_act_b))
            f.write(struct.pack(f"<{h2}f", *self.l2_bias_a))
            f.write(struct.pack(f"<{h2}f", *self.l2_bias_b))
            f.write(struct.pack(f"<{h2}f", *self.l3_weights))
            f.write(struct.pack(f"<{h2}f", *self.l3_scale_weights))
            f.write(struct.pack(f"<{h2}h", *self.l2_gate_input))
            f.write(struct.pack(f"<{h2 + 1}I", *wa_ptr))
            if wa_col:
                f.write(struct.pack(f"<{len(wa_col)}H", *wa_col))
                f.write(struct.pack(f"<{len(wa_val)}f", *wa_val))
            f.write(struct.pack(f"<{h2 + 1}I", *wb_ptr))
            if wb_col:
                f.write(struct.pack(f"<{len(wb_col)}H", *wb_col))
                f.write(struct.pack(f"<{len(wb_val)}f", *wb_val))

        return {
            "version": 4,
            "num_inputs": NUM_INPUTS,
            "h1_i32": h1_i32,
            "h1_i8": h1_i8,
            "h1_i8_avx2_step": len(bank_b_step_head),
            "h1_i8_tail_step": len(bank_b_tail),
            "l1_frame_bytes": h1_i32 * 4 + h1_i8,
            "h2": h2,
            "h2_always": sum(1 for g, sw in zip(self.l2_gate_input, self.l3_scale_weights) if g < 0 and sw == 0.0),
            "h2_skip_gated": sum(1 for g in self.l2_gate_input if g >= 0),
            "h2_scale_gates": sum(1 for sw in self.l3_scale_weights if sw != 0.0),
            "nnz_w1_i32": len(csc32_row),
            "nnz_w1_i8": len(csc8_row),
            "avg_nnz_per_input": (len(csc32_row) + len(csc8_row)) / NUM_INPUTS,
            "nnz_w2a": len(wa_col),
            "nnz_w2b": len(wb_col),
            "file_bytes": os.path.getsize(path),
        }

    def forward_debug(self, active_features: list):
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
                if act == ACT_IDENTITY: h1_out[i] = z
                elif act == ACT_RELU: h1_out[i] = max(0.0, z)
                elif act == ACT_CLIP01: h1_out[i] = min(1.0, max(0.0, z))
                elif act == ACT_CLAMP_QUAD:
                    r = max(0.0, z)
                    h1_out[i] = min(100.0, r * r)

        def apply_act_f(val, act):
            if act == ACT_IDENTITY: return val
            if act == ACT_STEP: return 1.0 if val >= -1e-6 else 0.0
            if act == ACT_RELU: return max(0.0, val)
            if act == ACT_CLIP01: return min(1.0, max(0.0, val))
            if act == ACT_CLAMP_QUAD:
                r = max(0.0, val)
                return min(100.0, r * r)
            if act == ACT_ASYM_LIN:
                return val if val >= 0.0 else 2.0 * val
            return val

        h2 = len(self.l2_names)
        h2_out = [0.0] * h2
        total = self.l3_bias
        damp = 0.0
        for j in range(h2):
            g = self.l2_gate_input[j]
            if g >= 0 and g not in active_set:
                continue
            u = self.l2_bias_a[j] + sum(w * h1_out[k] for k, w in self.l2_wa[j].items())
            au = apply_act_f(u, self.l2_act_a[j])
            if au == 0.0:
                continue
            v = self.l2_bias_b[j] + sum(w * h1_out[k] for k, w in self.l2_wb[j].items())
            val = au * apply_act_f(v, self.l2_act_b[j])
            h2_out[j] = val
            if self.l3_scale_weights[j] != 0.0:
                damp += self.l3_scale_weights[j] * val
            else:
                total += self.l3_weights[j] * val

        if damp > 0.0:
            total *= (1.0 - min(0.75, damp))

        return total, h1_out, h2_out


def build_chess_brain() -> BrainBuilder:
    bb = BrainBuilder()
    mg_linear = defaultdict(float)
    eg_linear = defaultdict(float)

    # ========================================================================
    # BANK 1: Material + Piece-Square Tables
    # ========================================================================
    w_mg, w_eg = {}, {}
    for pt in range(6):
        for sq in range(64):
            mg_val = MG_MATERIAL[pt] + MG_PSTS[pt][sq]
            eg_val = EG_MATERIAL[pt] + EG_PSTS[pt][sq]
            w_mg[feat_idx(WHITE, pt, sq)] = mg_val
            w_eg[feat_idx(WHITE, pt, sq)] = eg_val
            bsq = flip_sq(sq)
            w_mg[feat_idx(BLACK, pt, bsq)] = -mg_val
            w_eg[feat_idx(BLACK, pt, bsq)] = -eg_val

    w_mg[FEAT_WK_CASTLE] = 10.0
    w_mg[FEAT_WQ_CASTLE] = 8.0
    w_mg[FEAT_BK_CASTLE] = -10.0
    w_mg[FEAT_BQ_CASTLE] = -8.0

    n_mg_base = bb.add_l1("MG_BASE", ACT_IDENTITY, 0.0, w_mg)
    n_eg_base = bb.add_l1("EG_BASE", ACT_IDENTITY, 0.0, w_eg)
    mg_linear[n_mg_base] += 1.0
    eg_linear[n_eg_base] += 1.0

    # ========================================================================
    # BANK 2: Exact Tapered Game Phase & Tempo
    # ========================================================================
    w_phase = {}
    phase_inc = {KNIGHT: 1.0 / 24.0, BISHOP: 1.0 / 24.0, ROOK: 2.0 / 24.0, QUEEN: 4.0 / 24.0}
    for c in (WHITE, BLACK):
        for pt, pw in phase_inc.items():
            for sq in range(64):
                w_phase[feat_idx(c, pt, sq)] = pw
    n_phase = bb.add_l1("PHASE", ACT_CLIP01, 0.0, w_phase)

    n_tempo = bb.add_l1("TEMPO_SIGN", ACT_IDENTITY, -1.0, {FEAT_STM: 2.0})
    mg_linear[n_tempo] += 12.0
    eg_linear[n_tempo] += 8.0

    # ========================================================================
    # BANK 3: Exact Passed Pawns + Blocked Passed Pawns
    # ========================================================================
    passer_mg_by_rank = [0, 5, 10, 22, 44, 80, 135, 0]
    passer_eg_by_rank = [0, 12, 24, 48, 88, 152, 245, 0]

    passer_w, passer_b = {}, {}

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

            w_blk = dict(w)
            front_sq = sq_rf(r + 1, f)
            for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
                w_blk[feat_idx(BLACK, pt, front_sq)] = 1.0
            n_blk = bb.add_l1(f"BLK_PASSER_W_{sq}", ACT_STEP, -2.0, w_blk)
            mg_linear[n_blk] -= 0.35 * passer_mg_by_rank[r]
            eg_linear[n_blk] -= 0.40 * passer_eg_by_rank[r]

    for r in range(1, 7):
        rel_r = 7 - r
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
    for f in range(8):
        ww = {feat_idx(WHITE, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        n_dw = bb.add_l1(f"DOUBLED_W_{f}", ACT_RELU, -1.0, ww)
        mg_linear[n_dw] -= 12.0
        eg_linear[n_dw] -= 22.0

        wb = {feat_idx(BLACK, PAWN, sq_rf(r, f)): 1.0 for r in range(1, 7)}
        n_db = bb.add_l1(f"DOUBLED_B_{f}", ACT_RELU, -1.0, wb)
        mg_linear[n_db] += 12.0
        eg_linear[n_db] += 22.0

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

    def_pawn_w, def_pawn_b = {}, {}
    def_mg_by_rank = [0, 0, 5, 10, 14, 18, 22, 0]
    def_eg_by_rank = [0, 0, 4, 7, 11, 16, 22, 0]
    for r in range(2, 7):
        for f in range(8):
            sq = sq_rf(r, f)
            ww = {feat_idx(WHITE, PAWN, sq): 2.0}
            if f > 0: ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1))] = 1.0
            if f < 7: ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1))] = 1.0
            n_defw = bb.add_l1(f"DEF_PAWN_W_{sq}", ACT_STEP, -3.0, ww)
            def_pawn_w[sq] = n_defw
            mg_linear[n_defw] += def_mg_by_rank[r]
            eg_linear[n_defw] += def_eg_by_rank[r]

    for r in range(1, 6):
        rel_r = 7 - r
        for f in range(8):
            sq = sq_rf(r, f)
            wb = {feat_idx(BLACK, PAWN, sq): 2.0}
            if f > 0: wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f - 1))] = 1.0
            if f < 7: wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f + 1))] = 1.0
            n_defb = bb.add_l1(f"DEF_PAWN_B_{sq}", ACT_STEP, -3.0, wb)
            def_pawn_b[sq] = n_defb
            mg_linear[n_defb] -= def_mg_by_rank[rel_r]
            eg_linear[n_defb] -= def_eg_by_rank[rel_r]

    phalanx_mg = [0, 0, 6, 12, 16, 20, 0, 0]
    phalanx_eg = [0, 0, 5, 10, 16, 24, 0, 0]
    for r in range(2, 6):
        for f in range(7):
            ww = {feat_idx(WHITE, PAWN, sq_rf(r, f)): 1.0, feat_idx(WHITE, PAWN, sq_rf(r, f + 1)): 1.0}
            n_pw = bb.add_l1(f"PHALANX_W_{r}_{f}", ACT_STEP, -2.0, ww)
            mg_linear[n_pw] += phalanx_mg[r]
            eg_linear[n_pw] += phalanx_eg[r]

            br = 7 - r
            wb = {feat_idx(BLACK, PAWN, sq_rf(br, f)): 1.0, feat_idx(BLACK, PAWN, sq_rf(br, f + 1)): 1.0}
            n_pb = bb.add_l1(f"PHALANX_B_{br}_{f}", ACT_STEP, -2.0, wb)
            mg_linear[n_pb] -= phalanx_mg[r]
            eg_linear[n_pb] -= phalanx_eg[r]

    # ========================================================================
    # BANK 5: Piece Synergies, Imbalances, Rooks, Outposts, Connected Rooks
    # ========================================================================
    n_bp_w = bb.add_l1("BISHOP_PAIR_W", ACT_STEP, -2.0, {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64)})
    n_bp_b = bb.add_l1("BISHOP_PAIR_B", ACT_STEP, -2.0, {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64)})
    mg_linear[n_bp_w] += 32.0
    eg_linear[n_bp_w] += 52.0
    mg_linear[n_bp_b] -= 32.0
    eg_linear[n_bp_b] -= 52.0

    n_w_lb = bb.add_l1("W_LIGHT_BISHOP", ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64) if is_light_sq(sq)})
    n_w_db = bb.add_l1("W_DARK_BISHOP",  ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, sq): 1.0 for sq in range(64) if not is_light_sq(sq)})
    n_b_lb = bb.add_l1("B_LIGHT_BISHOP", ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64) if is_light_sq(sq)})
    n_b_db = bb.add_l1("B_DARK_BISHOP",  ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, sq): 1.0 for sq in range(64) if not is_light_sq(sq)})

    def pawn_color_weights(color, light):
        return {feat_idx(color, PAWN, sq): (1.5 if 2 <= (sq & 7) <= 5 else 0.75)
                for sq in range(8, 56) if is_light_sq(sq) == light}

    n_wp_light = bb.add_l1("W_PAWNS_LIGHT", ACT_IDENTITY, -3.5, pawn_color_weights(WHITE, True))
    n_wp_dark  = bb.add_l1("W_PAWNS_DARK",  ACT_IDENTITY, -3.5, pawn_color_weights(WHITE, False))
    n_bp_light = bb.add_l1("B_PAWNS_LIGHT", ACT_IDENTITY, -3.5, pawn_color_weights(BLACK, True))
    n_bp_dark  = bb.add_l1("B_PAWNS_DARK",  ACT_IDENTITY, -3.5, pawn_color_weights(BLACK, False))

    w_tot_pawns = {feat_idx(c, PAWN, sq): 1.0 for c in (WHITE, BLACK) for sq in range(8, 56)}
    n_tot_pawns = bb.add_l1("TOTAL_PAWNS_CENTERED", ACT_IDENTITY, -10.0, w_tot_pawns)
    n_knight_diff = bb.add_l1("KNIGHT_DIFF", ACT_IDENTITY, 0.0, {
        **{feat_idx(WHITE, KNIGHT, sq): 1.0 for sq in range(64)},
        **{feat_idx(BLACK, KNIGHT, sq): -1.0 for sq in range(64)},
    })
    n_rook_diff = bb.add_l1("ROOK_DIFF", ACT_IDENTITY, 0.0, {
        **{feat_idx(WHITE, ROOK, sq): 1.0 for sq in range(64)},
        **{feat_idx(BLACK, ROOK, sq): -1.0 for sq in range(64)},
    })

    for f in range(8):
        w_so = {feat_idx(WHITE, ROOK, sq_rf(r, f)): 1.0 for r in range(8)}
        for r in range(1, 7): w_so[feat_idx(WHITE, PAWN, sq_rf(r, f))] = -9.0
        n_rso_w = bb.add_l1(f"ROOK_SEMIOPEN_W_{f}", ACT_RELU, 0.0, w_so)
        mg_linear[n_rso_w] += 15.0
        eg_linear[n_rso_w] += 10.0

        w_fo = dict(w_so)
        for r in range(1, 7): w_fo[feat_idx(BLACK, PAWN, sq_rf(r, f))] = -9.0
        n_rfo_w = bb.add_l1(f"ROOK_OPEN_W_{f}", ACT_RELU, 0.0, w_fo)
        mg_linear[n_rfo_w] += 16.0
        eg_linear[n_rfo_w] += 10.0

        b_so = {feat_idx(BLACK, ROOK, sq_rf(r, f)): 1.0 for r in range(8)}
        for r in range(1, 7): b_so[feat_idx(BLACK, PAWN, sq_rf(r, f))] = -9.0
        n_rso_b = bb.add_l1(f"ROOK_SEMIOPEN_B_{f}", ACT_RELU, 0.0, b_so)
        mg_linear[n_rso_b] -= 15.0
        eg_linear[n_rso_b] -= 10.0

        b_fo = dict(b_so)
        for r in range(1, 7): b_fo[feat_idx(WHITE, PAWN, sq_rf(r, f))] = -9.0
        n_rfo_b = bb.add_l1(f"ROOK_OPEN_B_{f}", ACT_RELU, 0.0, b_fo)
        mg_linear[n_rfo_b] -= 16.0
        eg_linear[n_rfo_b] -= 10.0

        # Doubled rooks on same file
        n_rfw = bb.add_l1(f"ROOK_PAIR_F_W_{f}", ACT_RELU, -1.0,
                          {feat_idx(WHITE, ROOK, sq_rf(r, f)): 1.0 for r in range(8)})
        n_rfb = bb.add_l1(f"ROOK_PAIR_F_B_{f}", ACT_RELU, -1.0,
                          {feat_idx(BLACK, ROOK, sq_rf(r, f)): 1.0 for r in range(8)})
        mg_linear[n_rfw] += 14.0
        eg_linear[n_rfw] += 12.0
        mg_linear[n_rfb] -= 14.0
        eg_linear[n_rfb] -= 12.0

    for r in range(8):
        n_rrw = bb.add_l1(f"ROOK_PAIR_R_W_{r}", ACT_RELU, -1.0,
                          {feat_idx(WHITE, ROOK, sq_rf(r, f)): 1.0 for f in range(8)})
        n_rrb = bb.add_l1(f"ROOK_PAIR_R_B_{r}", ACT_RELU, -1.0,
                          {feat_idx(BLACK, ROOK, sq_rf(r, f)): 1.0 for f in range(8)})
        mg_linear[n_rrw] += 10.0
        eg_linear[n_rrw] += 10.0
        mg_linear[n_rrb] -= 10.0
        eg_linear[n_rrb] -= 10.0

    n_w_r7 = bb.add_l1("W_ROOK_7TH", ACT_IDENTITY, 0.0, {feat_idx(WHITE, ROOK, sq_rf(6, f)): 1.0 for f in range(8)})
    n_b_tgt78 = bb.add_l1("B_TARGET_78", ACT_STEP, -1.0, {
        **{feat_idx(BLACK, KING, sq_rf(7, f)): 1.0 for f in range(8)},
        **{feat_idx(BLACK, PAWN, sq_rf(6, f)): 1.0 for f in range(8)},
    })
    n_b_r2 = bb.add_l1("B_ROOK_2ND", ACT_IDENTITY, 0.0, {feat_idx(BLACK, ROOK, sq_rf(1, f)): 1.0 for f in range(8)})
    n_w_tgt12 = bb.add_l1("W_TARGET_12", ACT_STEP, -1.0, {
        **{feat_idx(WHITE, KING, sq_rf(0, f)): 1.0 for f in range(8)},
        **{feat_idx(WHITE, PAWN, sq_rf(1, f)): 1.0 for f in range(8)},
    })

    # Exact Knight Outposts (int8-safe weights: +6 N, +1 own pawn, -6 enemy pawn, bias -7)
    for r in range(3, 6):
        for f in range(1, 7):
            sq = sq_rf(r, f)
            w = {feat_idx(WHITE, KNIGHT, sq): 6.0,
                 feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1)): 1.0,
                 feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1)): 1.0}
            for r2 in range(r + 1, 7):
                w[feat_idx(BLACK, PAWN, sq_rf(r2, f - 1))] = -6.0
                w[feat_idx(BLACK, PAWN, sq_rf(r2, f + 1))] = -6.0
            n_ow = bb.add_l1(f"OUTPOST_W_{sq}", ACT_STEP, -7.0, w)
            central = (2 <= f <= 5) and (r >= 4)
            mg_linear[n_ow] += 30.0 if central else 20.0
            eg_linear[n_ow] += 18.0 if central else 12.0

            br = 7 - r
            bsq = sq_rf(br, f)
            wb = {feat_idx(BLACK, KNIGHT, bsq): 6.0,
                  feat_idx(BLACK, PAWN, sq_rf(br + 1, f - 1)): 1.0,
                  feat_idx(BLACK, PAWN, sq_rf(br + 1, f + 1)): 1.0}
            for r2 in range(1, br):
                wb[feat_idx(WHITE, PAWN, sq_rf(r2, f - 1))] = -6.0
                wb[feat_idx(WHITE, PAWN, sq_rf(r2, f + 1))] = -6.0
            n_ob = bb.add_l1(f"OUTPOST_B_{bsq}", ACT_STEP, -7.0, wb)
            mg_linear[n_ob] -= 30.0 if central else 20.0
            eg_linear[n_ob] -= 18.0 if central else 12.0

    # Long Diagonal Bishop Openness
    diag1 = [sq_rf(i, i) for i in range(8)]
    diag2 = [sq_rf(i, 7 - i) for i in range(8)]
    n_wb_d1 = bb.add_l1("W_B_DIAG1", ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, s): 1.0 for s in diag1})
    n_wb_d2 = bb.add_l1("W_B_DIAG2", ACT_STEP, -1.0, {feat_idx(WHITE, BISHOP, s): 1.0 for s in diag2})
    n_bb_d1 = bb.add_l1("B_B_DIAG1", ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, s): 1.0 for s in diag1})
    n_bb_d2 = bb.add_l1("B_B_DIAG2", ACT_STEP, -1.0, {feat_idx(BLACK, BISHOP, s): 1.0 for s in diag2})

    def diag_open_weights(diag):
        w = {}
        for s in diag[1:7]:
            w[feat_idx(WHITE, PAWN, s)] = -1.0
            w[feat_idx(BLACK, PAWN, s)] = -1.0
        return w
    n_d1_open = bb.add_l1("DIAG1_OPEN", ACT_IDENTITY, 3.0, diag_open_weights(diag1))
    n_d2_open = bb.add_l1("DIAG2_OPEN", ACT_IDENTITY, 3.0, diag_open_weights(diag2))

    # ========================================================================
    # BANK 6: King Safety — Danger Triggers + Shield + Open King Files + QuadReLU Attack
    # ========================================================================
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

    def add_wing_shield(name, color, files):
        e_color = 1 - color
        w = {}
        r2 = 1 if color == WHITE else 6
        r3 = 2 if color == WHITE else 5
        r4 = 3 if color == WHITE else 4
        for f in files:
            w[feat_idx(color, PAWN, sq_rf(r2, f))] = 14.0
            w[feat_idx(color, PAWN, sq_rf(r3, f))] = 8.0
            w[feat_idx(e_color, PAWN, sq_rf(r3, f))] = -14.0
            w[feat_idx(e_color, PAWN, sq_rf(r4, f))] = -8.0
        return bb.add_l1(name, ACT_IDENTITY, -32.0, w)

    n_w_ks_shield = add_wing_shield("W_KS_SHIELD", WHITE, (5, 6, 7))
    n_w_qs_shield = add_wing_shield("W_QS_SHIELD", WHITE, (0, 1, 2))
    n_b_ks_shield = add_wing_shield("B_KS_SHIELD", BLACK, (5, 6, 7))
    n_b_qs_shield = add_wing_shield("B_QS_SHIELD", BLACK, (0, 1, 2))

    def add_center_shelter(name, color):
        w = {}
        r2 = 1 if color == WHITE else 6
        r3 = 2 if color == WHITE else 5
        for f in (3, 4):
            w[feat_idx(color, PAWN, sq_rf(r2, f))] = 14.0
            w[feat_idx(color, PAWN, sq_rf(r3, f))] = 7.0
        if color == WHITE:
            w[FEAT_WK_CASTLE] = 10.0
            w[FEAT_WQ_CASTLE] = 6.0
        else:
            w[FEAT_BK_CASTLE] = 10.0
            w[FEAT_BQ_CASTLE] = 6.0
        return bb.add_l1(name, ACT_IDENTITY, -40.0, w)

    n_w_ct_shield = add_center_shelter("W_CT_SHELTER", WHITE)
    n_b_ct_shield = add_center_shelter("B_CT_SHELTER", BLACK)

    def add_king_attack_pressure(name, defender_color, files):
        attacker = 1 - defender_color
        w = {}
        zone_ranks = range(0, 5) if defender_color == WHITE else range(3, 8)
        far_ranks  = range(5, 8) if defender_color == WHITE else range(0, 3)
        ext_files = sorted(set(f + df for f in files for df in (-1, 0, 1) if 0 <= f + df < 8))

        piece_atk_w = {KNIGHT: 2.2, BISHOP: 2.0, ROOK: 2.6, QUEEN: 4.5}
        for r in zone_ranks:
            prox = 1.0 if (r <= 2 if defender_color == WHITE else r >= 5) else 0.7
            for f in ext_files:
                f_mult = 1.0 if (f in files) else 0.65
                sq = sq_rf(r, f)
                for pt, pw in piece_atk_w.items():
                    w[feat_idx(attacker, pt, sq)] = pw * prox * f_mult

        for r in far_ranks:
            for f in files:
                sq = sq_rf(r, f)
                w[feat_idx(attacker, ROOK, sq)] = 1.3
                w[feat_idx(attacker, QUEEN, sq)] = 1.8
        # Adjacent-file rook/queen lift aiming at king wing (e.g., Re3/Qf4 vs g8 king!)
        for f in ext_files:
            if f not in files:
                for r in range(2, 6):
                    sq = sq_rf(r, f)
                    w[feat_idx(attacker, ROOK, sq)] = max(w.get(feat_idx(attacker, ROOK, sq), 0.0), 1.5)
                    w[feat_idx(attacker, QUEEN, sq)] = max(w.get(feat_idx(attacker, QUEEN, sq), 0.0), 2.3)

        r2 = 1 if defender_color == WHITE else 6
        r3 = 2 if defender_color == WHITE else 5
        for f in files:
            w[feat_idx(defender_color, PAWN, sq_rf(r2, f))] = -1.0
            w[feat_idx(defender_color, PAWN, sq_rf(r3, f))] = -0.5

        return bb.add_l1(name, ACT_CLAMP_QUAD, -0.6, w)

    n_b_atk_ks = add_king_attack_pressure("B_ATK_WKS", WHITE, (5, 6, 7))
    n_b_atk_qs = add_king_attack_pressure("B_ATK_WQS", WHITE, (0, 1, 2))
    n_b_atk_ct = add_king_attack_pressure("B_ATK_WCT", WHITE, (3, 4))
    n_w_atk_ks = add_king_attack_pressure("W_ATK_BKS", BLACK, (5, 6, 7))
    n_w_atk_qs = add_king_attack_pressure("W_ATK_BQS", BLACK, (0, 1, 2))
    n_w_atk_ct = add_king_attack_pressure("W_ATK_BCT", BLACK, (3, 4))

    # ========================================================================
    # BANK 7: Tactical / Positional Traps & Blocked Pieces
    # ========================================================================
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

    for bsq, psq, tag in ((sq_rf(6, 0), sq_rf(5, 1), "W_a7"), (sq_rf(6, 7), sq_rf(5, 6), "W_h7")):
        n_tr = bb.add_l1(f"TRAPPED_B_{tag}", ACT_STEP, -2.0, {
            feat_idx(WHITE, BISHOP, bsq): 1.0, feat_idx(BLACK, PAWN, psq): 1.0,
        })
        mg_linear[n_tr] -= 110.0
        eg_linear[n_tr] -= 80.0

    for bsq, psq, tag in ((sq_rf(1, 0), sq_rf(2, 1), "B_a2"), (sq_rf(1, 7), sq_rf(2, 6), "B_h2")):
        n_tr = bb.add_l1(f"TRAPPED_B_{tag}", ACT_STEP, -2.0, {
            feat_idx(BLACK, BISHOP, bsq): 1.0, feat_idx(WHITE, PAWN, psq): 1.0,
        })
        mg_linear[n_tr] += 110.0
        eg_linear[n_tr] += 80.0

    n_tr_rw_k = bb.add_l1("TRAPPED_ROOK_WK", ACT_STEP, -2.0, {
        feat_idx(WHITE, KING, sq_rf(0, 5)): 1.0, feat_idx(WHITE, KING, sq_rf(0, 6)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 7)): 1.0, feat_idx(WHITE, ROOK, sq_rf(0, 6)): 1.0,
        FEAT_WK_CASTLE: -2.0,
    })
    n_tr_rw_q = bb.add_l1("TRAPPED_ROOK_WQ", ACT_STEP, -2.0, {
        feat_idx(WHITE, KING, sq_rf(0, 2)): 1.0, feat_idx(WHITE, KING, sq_rf(0, 1)): 1.0,
        feat_idx(WHITE, ROOK, sq_rf(0, 0)): 1.0, feat_idx(WHITE, ROOK, sq_rf(0, 1)): 1.0,
        FEAT_WQ_CASTLE: -2.0,
    })
    n_tr_rb_k = bb.add_l1("TRAPPED_ROOK_BK", ACT_STEP, -2.0, {
        feat_idx(BLACK, KING, sq_rf(7, 5)): 1.0, feat_idx(BLACK, KING, sq_rf(7, 6)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 7)): 1.0, feat_idx(BLACK, ROOK, sq_rf(7, 6)): 1.0,
        FEAT_BK_CASTLE: -2.0,
    })
    n_tr_rb_q = bb.add_l1("TRAPPED_ROOK_BQ", ACT_STEP, -2.0, {
        feat_idx(BLACK, KING, sq_rf(7, 2)): 1.0, feat_idx(BLACK, KING, sq_rf(7, 1)): 1.0,
        feat_idx(BLACK, ROOK, sq_rf(7, 0)): 1.0, feat_idx(BLACK, ROOK, sq_rf(7, 1)): 1.0,
        FEAT_BQ_CASTLE: -2.0,
    })
    mg_linear[n_tr_rw_k] -= 75.0
    mg_linear[n_tr_rw_q] -= 75.0
    mg_linear[n_tr_rb_k] += 75.0
    mg_linear[n_tr_rb_q] += 75.0
    eg_linear[n_tr_rw_k] -= 40.0
    eg_linear[n_tr_rw_q] -= 40.0
    eg_linear[n_tr_rb_k] += 40.0
    eg_linear[n_tr_rb_q] += 40.0

    # ========================================================================
    # BANK 8: 2D King Distances (File + Rank) + Mop-Up + Pawn-Endgame + OCB Draw Scaling
    # ========================================================================
    wk_fdist, bk_fdist = [], []
    wk_rdist, bk_rdist = [], []
    pawns_on_file = []
    for f in range(8):
        ww = {feat_idx(WHITE, KING, sq_rf(r, kf)): float(abs(kf - f)) for r in range(8) for kf in range(8)}
        wb = {feat_idx(BLACK, KING, sq_rf(r, kf)): float(abs(kf - f)) for r in range(8) for kf in range(8)}
        wk_fdist.append(bb.add_l1(f"WK_FDIST_{f}", ACT_IDENTITY, 0.0, ww))
        bk_fdist.append(bb.add_l1(f"BK_FDIST_{f}", ACT_IDENTITY, 0.0, wb))

        pof = {feat_idx(c, PAWN, sq_rf(r, f)): 1.0 for c in (WHITE, BLACK) for r in range(1, 7)}
        pawns_on_file.append(bb.add_l1(f"PAWNS_FILE_{f}", ACT_IDENTITY, 0.0, pof))

    for r_tgt in range(8):
        ww = {feat_idx(WHITE, KING, sq_rf(kr, kf)): float(abs(kr - r_tgt)) for kr in range(8) for kf in range(8)}
        wb = {feat_idx(BLACK, KING, sq_rf(kr, kf)): float(abs(kr - r_tgt)) for kr in range(8) for kf in range(8)}
        wk_rdist.append(bb.add_l1(f"WK_RDIST_{r_tgt}", ACT_IDENTITY, 0.0, ww))
        bk_rdist.append(bb.add_l1(f"BK_RDIST_{r_tgt}", ACT_IDENTITY, 0.0, wb))

    # Opposite-Colored Bishops Pure Endgame detector (W has 1 light B, B has 1 dark B, NO other pieces; or vice versa)
    no_heavy_or_n = {feat_idx(c, pt, sq): -4.0 for c in (WHITE, BLACK) for pt in (KNIGHT, ROOK, QUEEN) for sq in range(64)}
    ocb_w_l = dict(no_heavy_or_n)
    ocb_w_d = dict(no_heavy_or_n)
    for sq in range(64):
        if is_light_sq(sq):
            ocb_w_l[feat_idx(WHITE, BISHOP, sq)] = 1.0
            ocb_w_l[feat_idx(BLACK, BISHOP, sq)] = -4.0
            ocb_w_d[feat_idx(BLACK, BISHOP, sq)] = 1.0
            ocb_w_d[feat_idx(WHITE, BISHOP, sq)] = -4.0
        else:
            ocb_w_l[feat_idx(BLACK, BISHOP, sq)] = 1.0
            ocb_w_l[feat_idx(WHITE, BISHOP, sq)] = -4.0
            ocb_w_d[feat_idx(WHITE, BISHOP, sq)] = 1.0
            ocb_w_d[feat_idx(BLACK, BISHOP, sq)] = -4.0
    n_ocb_pure_1 = bb.add_l1("OCB_PURE_1", ACT_STEP, -2.0, ocb_w_l)
    n_ocb_pure_2 = bb.add_l1("OCB_PURE_2", ACT_STEP, -2.0, ocb_w_d)

    # Zero pawns on board (for pawnless non-mopup drawish endgame scaling!)
    n_zero_pawns = bb.add_l1("ZERO_PAWNS", ACT_STEP, 0.0,
                             {feat_idx(c, PAWN, sq): -1.0 for c in (WHITE, BLACK) for sq in range(8, 56)})

    w_mop_trig_w = {feat_idx(WHITE, pt, sq): 1.0 for pt in (ROOK, QUEEN) for sq in range(64)}
    for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
        for sq in range(64): w_mop_trig_w[feat_idx(BLACK, pt, sq)] = -10.0
    n_w_mop_trig = bb.add_l1("W_MOPUP_TRIG", ACT_STEP, -1.0, w_mop_trig_w)

    b_mop_trig_w = {feat_idx(BLACK, pt, sq): 1.0 for pt in (ROOK, QUEEN) for sq in range(64)}
    for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
        for sq in range(64): b_mop_trig_w[feat_idx(WHITE, pt, sq)] = -10.0
    n_b_mop_trig = bb.add_l1("B_MOPUP_TRIG", ACT_STEP, -1.0, b_mop_trig_w)

    # Pure pawn-endgame triggers (no enemy pieces!) for unstoppable passed pawn surges
    n_no_b_pieces = bb.add_l1("NO_B_PIECES", ACT_STEP, 0.0,
                              {feat_idx(BLACK, pt, sq): -1.0 for pt in (KNIGHT, BISHOP, ROOK, QUEEN) for sq in range(64)})
    n_no_w_pieces = bb.add_l1("NO_W_PIECES", ACT_STEP, 0.0,
                              {feat_idx(WHITE, pt, sq): -1.0 for pt in (KNIGHT, BISHOP, ROOK, QUEEN) for sq in range(64)})

    def king_center_dist(color):
        return {feat_idx(color, KING, sq_rf(r, f)): float(max(3 - r, r - 4) + max(3 - f, f - 4))
                for r in range(8) for f in range(8)}

    n_wk_cdist = bb.add_l1("WK_CENTER_DIST", ACT_IDENTITY, 0.0, king_center_dist(WHITE))
    n_bk_cdist = bb.add_l1("BK_CENTER_DIST", ACT_IDENTITY, 0.0, king_center_dist(BLACK))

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
    # BANK 9 (ULTRA-LEAN TRAILING PURE-STEP BLOCK — ~240 bytes total!)
    #   9A. Open-File Detectors (16 Step)
    #   9B. Exact Safe-Square Detectors W_SAFE / B_SAFE (128 Step)
    #   9C. Exact Pawn-Attack Detectors W_PAWN_ATK / B_PAWN_ATK (96 Step)
    # ========================================================================
    no_wp_file, no_bp_file = [], []
    for f in range(8):
        no_wp_file.append(bb.add_l1(f"NO_WP_FILE_{f}", ACT_STEP, 0.0,
                                    {feat_idx(WHITE, PAWN, sq_rf(r, f)): -1.0 for r in range(1, 7)}))
        no_bp_file.append(bb.add_l1(f"NO_BP_FILE_{f}", ACT_STEP, 0.0,
                                    {feat_idx(BLACK, PAWN, sq_rf(r, f)): -1.0 for r in range(1, 7)}))

    w_safe, b_safe = [], []
    for sq in range(64):
        r, f = divmod(sq, 8)
        ww = {feat_idx(WHITE, pt, sq): -1.0 for pt in range(6)}
        if r < 7:
            if f > 0: ww[feat_idx(BLACK, PAWN, sq_rf(r + 1, f - 1))] = -1.0
            if f < 7: ww[feat_idx(BLACK, PAWN, sq_rf(r + 1, f + 1))] = -1.0
        w_safe.append(bb.add_l1(f"W_SAFE_{sq}", ACT_STEP, 0.0, ww))

        wb = {feat_idx(BLACK, pt, sq): -1.0 for pt in range(6)}
        if r > 0:
            if f > 0: wb[feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1))] = -1.0
            if f < 7: wb[feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1))] = -1.0
        b_safe.append(bb.add_l1(f"B_SAFE_{sq}", ACT_STEP, 0.0, wb))

    w_patk, b_patk = {}, {}
    for r in range(2, 8):
        for f in range(8):
            sq = sq_rf(r, f)
            ww = {}
            if f > 0: ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f - 1))] = 1.0
            if f < 7: ww[feat_idx(WHITE, PAWN, sq_rf(r - 1, f + 1))] = 1.0
            w_patk[sq] = bb.add_l1(f"W_PATK_{sq}", ACT_STEP, -1.0, ww)

    for r in range(0, 6):
        for f in range(8):
            sq = sq_rf(r, f)
            wb = {}
            if f > 0: wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f - 1))] = 1.0
            if f < 7: wb[feat_idx(BLACK, PAWN, sq_rf(r + 1, f + 1))] = 1.0
            b_patk[sq] = bb.add_l1(f"B_PATK_{sq}", ACT_STEP, -1.0, wb)

    # ========================================================================
    # LAYER 2: Sparse GLU + ResNet Input-Skip Gated GLU -> Layer 3 Readout
    # ========================================================================
    bb.add_l2_glu("TAPER_MG", mg_linear, 0.0, ACT_IDENTITY, {n_phase: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("TAPER_EG", eg_linear, 0.0, ACT_IDENTITY, {n_phase: -1.0}, 1.0, ACT_IDENTITY, out_weight=1.0)

    # King Safety: Pawn Shield + Open King Files + QuadReLU Attack
    bb.add_l2_glu("KS_W_SHIELD", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_ks_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("QS_W_SHIELD", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_qs_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("CT_W_SHIELD", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_ct_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("KS_B_SHIELD", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_ks_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)
    bb.add_l2_glu("QS_B_SHIELD", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_qs_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)
    bb.add_l2_glu("CT_B_SHIELD", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_ct_shield: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.0)

    bb.add_l2_glu("OPEN_FILE_WKS", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_wp_file[5]: 1.0, no_wp_file[6]: 1.4, no_wp_file[7]: 1.0}, 0.0, ACT_IDENTITY, out_weight=-12.0)
    bb.add_l2_glu("OPEN_FILE_WQS", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_wp_file[0]: 1.0, no_wp_file[1]: 1.4, no_wp_file[2]: 1.0}, 0.0, ACT_IDENTITY, out_weight=-12.0)
    bb.add_l2_glu("OPEN_FILE_WCT", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_wp_file[3]: 1.2, no_wp_file[4]: 1.2}, 0.0, ACT_IDENTITY, out_weight=-15.0)
    bb.add_l2_glu("OPEN_FILE_BKS", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[5]: 1.0, no_bp_file[6]: 1.4, no_bp_file[7]: 1.0}, 0.0, ACT_IDENTITY, out_weight=12.0)
    bb.add_l2_glu("OPEN_FILE_BQS", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[0]: 1.0, no_bp_file[1]: 1.4, no_bp_file[2]: 1.0}, 0.0, ACT_IDENTITY, out_weight=12.0)
    bb.add_l2_glu("OPEN_FILE_BCT", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[3]: 1.2, no_bp_file[4]: 1.2}, 0.0, ACT_IDENTITY, out_weight=15.0)

    bb.add_l2_glu("ATK_W_KS", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.2)
    bb.add_l2_glu("ATK_W_QS", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.2)
    bb.add_l2_glu("ATK_W_CT", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=-2.5)
    bb.add_l2_glu("ATK_B_KS", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.2)
    bb.add_l2_glu("ATK_B_QS", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.2)
    bb.add_l2_glu("ATK_B_CT", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=2.5)

    # Bad Bishop & Kaufman Imbalances & Rook 7th & Fianchetto
    bb.add_l2_glu("BAD_B_WL", {n_w_lb: 1.0}, 0.0, ACT_IDENTITY, {n_wp_light: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("BAD_B_WD", {n_w_db: 1.0}, 0.0, ACT_IDENTITY, {n_wp_dark: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("BAD_B_BL", {n_b_lb: 1.0}, 0.0, ACT_IDENTITY, {n_bp_light: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("BAD_B_BD", {n_b_db: 1.0}, 0.0, ACT_IDENTITY, {n_bp_dark: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("KNIGHT_PAWN_IMB", {n_knight_diff: 1.0}, 0.0, ACT_IDENTITY, {n_tot_pawns: 1.0}, 0.0, ACT_IDENTITY, out_weight=3.0)
    bb.add_l2_glu("ROOK_PAWN_IMB",   {n_rook_diff: 1.0},   0.0, ACT_IDENTITY, {n_tot_pawns: 1.0}, 0.0, ACT_IDENTITY, out_weight=-3.5)
    bb.add_l2_glu("ROOK7_W", {n_w_r7: 1.0}, 0.0, ACT_IDENTITY, {n_b_tgt78: 1.0}, 0.0, ACT_IDENTITY, out_weight=28.0)
    bb.add_l2_glu("ROOK7_B", {n_b_r2: 1.0}, 0.0, ACT_IDENTITY, {n_w_tgt12: 1.0}, 0.0, ACT_IDENTITY, out_weight=-28.0)
    bb.add_l2_glu("FIO_W_D1", {n_wb_d1: 1.0}, 0.0, ACT_IDENTITY, {n_d1_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("FIO_W_D2", {n_wb_d2: 1.0}, 0.0, ACT_IDENTITY, {n_d2_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=4.0)
    bb.add_l2_glu("FIO_B_D1", {n_bb_d1: 1.0}, 0.0, ACT_IDENTITY, {n_d1_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)
    bb.add_l2_glu("FIO_B_D2", {n_bb_d2: 1.0}, 0.0, ACT_IDENTITY, {n_d2_open: 1.0}, 0.0, ACT_IDENTITY, out_weight=-4.0)

    # Middlegame Central Space Control
    space_w = {}
    for r in (1, 2, 3):
        for f in (2, 3, 4, 5): space_w[w_safe[sq_rf(r, f)]] = 1.0
    for r in (4, 5, 6):
        for f in (2, 3, 4, 5): space_w[b_safe[sq_rf(r, f)]] = -1.0
    bb.add_l2_glu("MG_SPACE", space_w, 0.0, ACT_IDENTITY, {n_phase: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.8)

    # Pawn-Endgame Passed Pawn Surge (when opponent has 0 pieces, advanced passers explode!)
    w_peg_pass = {passer_w[sq_rf(r, f)]: float([0, 0, 0, 15, 35, 75, 140, 0][r]) for r in range(3, 7) for f in range(8)}
    b_peg_pass = {passer_b[sq_rf(r, f)]: float([0, 0, 0, 15, 35, 75, 140, 0][7 - r]) for r in range(1, 5) for f in range(8)}
    bb.add_l2_glu("PAWN_EG_PASS_W", {n_no_b_pieces: 1.0}, 0.0, ACT_IDENTITY, w_peg_pass, 0.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("PAWN_EG_PASS_B", {n_no_w_pieces: 1.0}, 0.0, ACT_IDENTITY, b_peg_pass, 0.0, ACT_IDENTITY, out_weight=-1.0)

    # Connected Passed Pawns & Protected Passed Pawns (event-driven spiking on PASSER Step neuron!)
    conn_passer_bonus = [0, 0, 8, 16, 28, 45, 72, 0]
    prot_passer_bonus = [0, 0, 8, 14, 24, 38, 55, 0]
    for r in range(2, 7):
        for f in range(8):
            sq = sq_rf(r, f)
            bb.add_l2_glu(f"PROT_PASS_W_{sq}", {passer_w[sq]: 1.0}, 0.0, ACT_IDENTITY,
                          {def_pawn_w[sq]: 1.0}, 0.0, ACT_IDENTITY,
                          out_weight=prot_passer_bonus[r])
            if f < 7:
                adj = {passer_w[sq_rf(r + dr, f + 1)]: 1.0 for dr in (-1, 0, 1) if 1 <= r + dr <= 6}
                bb.add_l2_glu(f"CONN_PASS_W_{sq}", {passer_w[sq]: 1.0}, 0.0, ACT_IDENTITY,
                              adj, 0.0, ACT_CLIP01, out_weight=conn_passer_bonus[r])

            br = 7 - r
            bsq = sq_rf(br, f)
            bb.add_l2_glu(f"PROT_PASS_B_{bsq}", {passer_b[bsq]: 1.0}, 0.0, ACT_IDENTITY,
                          {def_pawn_b[bsq]: 1.0}, 0.0, ACT_IDENTITY,
                          out_weight=-prot_passer_bonus[r])
            if f < 7:
                adj_b = {passer_b[sq_rf(br + dr, f + 1)]: 1.0 for dr in (-1, 0, 1) if 1 <= br + dr <= 6}
                bb.add_l2_glu(f"CONN_PASS_B_{bsq}", {passer_b[bsq]: 1.0}, 0.0, ACT_IDENTITY,
                              adj_b, 0.0, ACT_CLIP01, out_weight=-conn_passer_bonus[r])

    # 2D Manhattan King Proximity to Advanced Passed Pawns (event-driven spiking on PASSER Step!)
    prox2d_w = [0, 0, 0, 2.0, 4.5, 8.0, 12.0, 0]
    for r in range(3, 7):
        for f in range(8):
            sq = sq_rf(r, f)
            bb.add_l2_glu(f"PASS_KPROX2D_W_{sq}", {passer_w[sq]: 1.0}, 0.0, ACT_IDENTITY,
                          {bk_fdist[f]: 1.0, bk_rdist[r + 1]: 1.0, wk_fdist[f]: -0.55, wk_rdist[r + 1]: -0.55},
                          0.0, ACT_IDENTITY, out_weight=prox2d_w[r])
            br = 7 - r
            bsq = sq_rf(br, f)
            bb.add_l2_glu(f"PASS_KPROX2D_B_{bsq}", {passer_b[bsq]: 1.0}, 0.0, ACT_IDENTITY,
                          {wk_fdist[f]: 1.0, wk_rdist[br - 1]: 1.0, bk_fdist[f]: -0.55, bk_rdist[br - 1]: -0.55},
                          0.0, ACT_IDENTITY, out_weight=-prox2d_w[r])

    # Endgame King-to-Pawn-Cluster Tropism
    for f in range(8):
        bb.add_l2_glu(f"KING_PAWN_TROP_{f}", {pawns_on_file[f]: 1.0}, 0.0, ACT_IDENTITY,
                      {bk_fdist[f]: 1.0, wk_fdist[f]: -1.0}, 0.0, ACT_IDENTITY, out_weight=1.4)

    # Layer-3 Scalar Draw-Damping Gates:
    #   1. Pure Opposite-Colored Bishops Endgame -> 0.50x eval
    #   2. Pawnless non-mopup endgame (e.g. KRB vs KR, KN vs KB) -> 0.55x eval
    bb.add_l2_glu("DRAW_SCALE_OCB", {n_ocb_pure_1: 1.0, n_ocb_pure_2: 1.0}, 0.0, ACT_CLIP01,
                  {}, 1.0, ACT_IDENTITY, out_weight=0.0, scale_weight=0.50)
    bb.add_l2_glu("DRAW_SCALE_PAWNLESS", {n_zero_pawns: 1.0}, 0.0, ACT_IDENTITY,
                  {n_w_mop_trig: -1.0, n_b_mop_trig: -1.0}, 1.0, ACT_CLIP01, out_weight=0.0, scale_weight=0.45)

    # Winning Endgame Mop-Up
    bb.add_l2_glu("MOPUP_W", {n_w_mop_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_bk_cdist: 14.0, n_kx_pos: -7.0, n_kx_neg: -7.0, n_ky_pos: -7.0, n_ky_neg: -7.0},
                  90.0, ACT_IDENTITY, out_weight=1.0)
    bb.add_l2_glu("MOPUP_B", {n_b_mop_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {n_wk_cdist: 14.0, n_kx_pos: -7.0, n_kx_neg: -7.0, n_ky_pos: -7.0, n_ky_neg: -7.0},
                  90.0, ACT_IDENTITY, out_weight=-1.0)

    # ========================================================================
    # RESNET INPUT-SKIP GATED CIRCUITS (O(num_pieces), ZERO CLEAR overhead!)
    #   - Exact Safe Knight Mobility (gentle +2.6 cp/sq, 2.0x below 2.0 sq)
    #   - Local Safe Bishop & Rook Mobility (step-1 & step-2 safe squares -> catches boxed pieces!)
    #   - Calibrated Pawn Threats on Enemy Pieces (+12 N/B, +18 R, +24 Q)
    # ========================================================================
    n_jumps = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
    b_dirs  = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    r_dirs  = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    for sq in range(64):
        r0, f0 = divmod(sq, 8)

        # Exact Safe Knight Mobility
        w_kn, b_kn = {}, {}
        for dr, df in n_jumps:
            nr, nf = r0 + dr, f0 + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                t = sq_rf(nr, nf)
                w_kn[w_safe[t]] = 1.0
                b_kn[b_safe[t]] = 1.0
        bb.add_l2_glu(f"MOB_WN_{sq}", w_kn, -2.5, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=2.6, gate_input=feat_idx(WHITE, KNIGHT, sq))
        bb.add_l2_glu(f"MOB_BN_{sq}", b_kn, -2.5, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=-2.6, gate_input=feat_idx(BLACK, KNIGHT, sq))

        # Local Safe Bishop Activity (step 1 weighted 1.0, step 2 weighted 0.5)
        w_bl, b_bl = {}, {}
        for dr, df in b_dirs:
            for st, wt in ((1, 1.0), (2, 0.5)):
                nr, nf = r0 + dr * st, f0 + df * st
                if 0 <= nr < 8 and 0 <= nf < 8:
                    t = sq_rf(nr, nf)
                    w_bl[w_safe[t]] = wt
                    b_bl[b_safe[t]] = wt
        bb.add_l2_glu(f"MOB_WB_{sq}", w_bl, -2.0, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=4.0, gate_input=feat_idx(WHITE, BISHOP, sq))
        bb.add_l2_glu(f"MOB_BB_{sq}", b_bl, -2.0, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=-4.0, gate_input=feat_idx(BLACK, BISHOP, sq))

        # Local Safe Rook Activity (step 1 weighted 1.0, step 2 weighted 0.5)
        w_rl, b_rl = {}, {}
        for dr, df in r_dirs:
            for st, wt in ((1, 1.0), (2, 0.5)):
                nr, nf = r0 + dr * st, f0 + df * st
                if 0 <= nr < 8 and 0 <= nf < 8:
                    t = sq_rf(nr, nf)
                    w_rl[w_safe[t]] = wt
                    b_rl[b_safe[t]] = wt
        bb.add_l2_glu(f"MOB_WR_{sq}", w_rl, -2.5, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=3.2, gate_input=feat_idx(WHITE, ROOK, sq))
        bb.add_l2_glu(f"MOB_BR_{sq}", b_rl, -2.5, ACT_ASYM_LIN, {}, 1.0, ACT_IDENTITY,
                      out_weight=-3.2, gate_input=feat_idx(BLACK, ROOK, sq))

        # Calibrated Positional Pawn Threats
        threat_vals = {KNIGHT: 12.0, BISHOP: 12.0, ROOK: 18.0, QUEEN: 24.0}
        if sq in w_patk:
            for pt, tv in threat_vals.items():
                bb.add_l2_glu(f"W_PTHREAT_{pt}_{sq}", {w_patk[sq]: 1.0}, 0.0, ACT_IDENTITY,
                              {}, 1.0, ACT_IDENTITY, out_weight=tv, gate_input=feat_idx(BLACK, pt, sq))
        if sq in b_patk:
            for pt, tv in threat_vals.items():
                bb.add_l2_glu(f"B_PTHREAT_{pt}_{sq}", {b_patk[sq]: 1.0}, 0.0, ACT_IDENTITY,
                              {}, 1.0, ACT_IDENTITY, out_weight=-tv, gate_input=feat_idx(WHITE, pt, sq))

    return bb


def fen_to_features(fen: str) -> list:
    import chess
    board = chess.Board(fen)
    feats = []
    pt_map = {
        chess.PAWN: PAWN, chess.KNIGHT: KNIGHT, chess.BISHOP: BISHOP,
        chess.ROOK: ROOK, chess.QUEEN: QUEEN, chess.KING: KING,
    }
    for sq, piece in board.piece_map().items():
        c = WHITE if piece.color == chess.WHITE else BLACK
        feats.append(feat_idx(c, pt_map[piece.piece_type], sq))
    if board.has_kingside_castling_rights(chess.WHITE): feats.append(FEAT_WK_CASTLE)
    if board.has_queenside_castling_rights(chess.WHITE): feats.append(FEAT_WQ_CASTLE)
    if board.has_kingside_castling_rights(chess.BLACK): feats.append(FEAT_BK_CASTLE)
    if board.has_queenside_castling_rights(chess.BLACK): feats.append(FEAT_BQ_CASTLE)
    if board.turn == chess.WHITE: feats.append(FEAT_STM)
    return feats


def run_circuit_unit_tests(bb: BrainBuilder):
    import chess
    name_to_l2 = {n: i for i, n in enumerate(bb.l2_names)}

    def eval_fen(fen):
        return bb.forward_debug(fen_to_features(fen))

    sc_w, _, _ = eval_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    sc_b, _, _ = eval_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert abs(sc_w + sc_b) < 1e-3, f"Symmetry broken: W={sc_w}, B={sc_b}"
    assert abs(sc_w - 12.0) < 1.0, f"Unexpected startpos eval: {sc_w}"
    print(f"[PASS] Startpos symmetry: W={sc_w:+.2f}cp, B={sc_b:+.2f}cp")

    # Protected passed pawn test (White d5 protected by c4 vs unprotected d5)
    sc_prot, _, h2_p = eval_fen("4k3/7p/8/3P4/2P5/8/8/4K3 w - - 0 1")
    d5 = sq_rf(4, 3)
    assert h2_p[name_to_l2[f"PROT_PASS_W_{d5}"]] == 1.0
    print(f"[PASS] Exact Protected Passed Pawn circuit verified (eval={sc_prot:+.1f}cp)")

    # Safe knight mobility on Kiwipete
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    board = chess.Board(kiwipete)
    _, _, h2_k = eval_fen(kiwipete)
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KNIGHT:
            enemy = not piece.color
            true_safe = sum(
                1 for t in board.attacks(sq)
                if (not board.piece_at(t) or board.piece_at(t).color != piece.color)
                and not any(board.piece_at(a) == chess.Piece(chess.PAWN, enemy) for a in board.attackers(enemy, t))
            )
            c_tag = "W" if piece.color == chess.WHITE else "B"
            z = true_safe - 2.5
            exp = z if z >= 0.0 else 2.0 * z
            assert abs(h2_k[name_to_l2[f"MOB_{c_tag}N_{sq}"]] - exp) < 1e-5
    print("[PASS] Exact Safe Knight Mobility verified on Kiwipete")

    sc_corner, _, _ = eval_fen("k7/8/1K6/8/8/8/8/7Q w - - 0 1")
    sc_center, _, _ = eval_fen("8/8/8/4k3/8/8/8/K6Q w - - 0 1")
    assert sc_corner > sc_center + 80.0
    print(f"[PASS] Mop-Up verified: cornered={sc_corner:+.1f}cp vs center={sc_center:+.1f}cp")


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    bb = build_chess_brain()
    bin_path = os.path.join(out_dir, "brain.bsnn")
    stats = bb.export_binary(bin_path)

    print("=== Brain-Surgery NN v3.0 Built ===")
    for k, v in stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    act_counts = defaultdict(int)
    for a in bb.l1_acts:
        act_counts[ACT_NAMES[a]] += 1
    print("  Layer 1 activations:", dict(act_counts))

    run_circuit_unit_tests(bb)

    with open(os.path.join(out_dir, "brain_meta.json"), "w") as f:
        json.dump({"stats": stats, "l1_activations": dict(act_counts)}, f, indent=2)


if __name__ == "__main__":
    main()
