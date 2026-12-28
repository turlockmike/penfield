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


MG_MATERIAL = [90, 332, 355, 520, 1025, 0]
EG_MATERIAL = [96, 290, 305, 525, 950, 0]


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

        # Multi-Pass 1-Bit Binary Dilated-Conv Block (bsnn v5/v6)
        self.bnn_consts = []
        self.bnn_ops = []          # list of (op, dst, a, b)
        self.bnn_readouts = []     # list of (plane_a, plane_b, mode, w_mg, w_eg)
        self.bnn_wreadouts = []    # list of (plane_a, plane_b, w_mg_64, w_eg_64)
        self.bnn_quad_terms = []   # list of (plane_a, plane_b, mode, weight)
        self.bnn_quad_groups = []  # list of (t_start, t_end, gate_l1_orig, bias, out_w, cap)

        # Generic Cached Subgraph 0 (bsnn v6: exact 2-plane input-subset memoization!)
        self.sub0_in0 = 0
        self.sub0_in1 = 6
        self.sub0_out_planes = []  # list of up to 12 exported plane indices
        self.sub0_ops = []         # list of (op, dst, a, b)
        self.sub0_readouts = []    # list of (plane_a, plane_b, mode, w_mg, w_eg)
        self.sub0_wreadouts = []   # list of (plane_a, plane_b, w_mg_64, w_eg_64)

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
                if j < 2 or len(self.l2_wa[j]) > 64:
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
            f.write(struct.pack("<IIIIIif", 6, NUM_INPUTS, h1_i32, h1_i8, h2, FIXED_SCALE, self.l3_bias))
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

            # bsnn v5: Multi-Pass Binary Dilated-Conv Block
            f.write(struct.pack("<IIIII",
                                len(self.bnn_consts), len(self.bnn_ops),
                                len(self.bnn_readouts), len(self.bnn_quad_terms),
                                len(self.bnn_quad_groups)))
            for cm in self.bnn_consts:
                f.write(struct.pack("<Q", cm))
            for op, dst, a, b in self.bnn_ops:
                f.write(struct.pack("<BBBB", op, dst, a, b))
            for pa, pb, mode, wmg, weg in self.bnn_readouts:
                f.write(struct.pack("<BBBBff", pa, pb, mode, 0, wmg, weg))
            for pa, pb, mode, wt in self.bnn_quad_terms:
                f.write(struct.pack("<BBBBf", pa, pb, mode, 0, wt))
            for ts, te, g_orig, bias, ow, cap in self.bnn_quad_groups:
                g_new = old_to_new[g_orig] if g_orig >= 0 else -1
                f.write(struct.pack("<HHhHfff", ts, te, g_new, 0, bias, ow, cap))

            # bsnn v6: Cached Subgraph 0 + Weighted Spatial Bit-Plane Readouts
            assert len(self.sub0_out_planes) <= 12
            f.write(struct.pack("<BBBBIIII",
                                self.sub0_in0, self.sub0_in1, len(self.sub0_out_planes), 0,
                                len(self.sub0_ops), len(self.sub0_readouts),
                                len(self.sub0_wreadouts), len(self.bnn_wreadouts)))
            if self.sub0_out_planes:
                f.write(struct.pack(f"<{len(self.sub0_out_planes)}B", *self.sub0_out_planes))
            for op, dst, a, b in self.sub0_ops:
                f.write(struct.pack("<BBBB", op, dst, a, b))
            for pa, pb, mode, wmg, weg in self.sub0_readouts:
                f.write(struct.pack("<BBBBff", pa, pb, mode, 0, wmg, weg))
            for pa, pb, wmg64, weg64 in self.sub0_wreadouts:
                f.write(struct.pack("<BBBB64f64f", pa, pb, 0, 0, *wmg64, *weg64))
            for pa, pb, wmg64, weg64 in self.bnn_wreadouts:
                f.write(struct.pack("<BBBB64f64f", pa, pb, 0, 0, *wmg64, *weg64))

        return {
            "version": 6,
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
            "sub0_ops": len(self.sub0_ops),
            "bnn_ops": len(self.bnn_ops),
            "bnn_readouts": len(self.bnn_readouts) + len(self.bnn_wreadouts),
            "bnn_quad_groups": len(self.bnn_quad_groups),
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

        # Evaluate Multi-Pass Binary Dilated-Conv Block (bsnn v5) if present
        bnn_mg, bnn_eg, bnn_quad_tot = 0.0, 0.0, 0.0
        bnn_planes = None
        if self.bnn_ops:
            M64 = 0xFFFFFFFFFFFFFFFF
            B_NOT_A  = 0xFEFEFEFEFEFEFEFE
            B_NOT_H  = 0x7F7F7F7F7F7F7F7F
            B_NOT_AB = 0xFCFCFCFCFCFCFCFC
            B_NOT_GH = 0x3F3F3F3F3F3F3F3F

            def sh2d(x, sid):
                if sid == 0:  return (x << 8) & M64
                if sid == 1:  return x >> 8
                if sid == 2:  return ((x << 1) & B_NOT_A) & M64
                if sid == 3:  return (x >> 1) & B_NOT_H
                if sid == 4:  return ((x << 9) & B_NOT_A) & M64
                if sid == 5:  return ((x << 7) & B_NOT_H) & M64
                if sid == 6:  return (x >> 7) & B_NOT_A
                if sid == 7:  return (x >> 9) & B_NOT_H
                if sid == 8:  return ((x << 17) & B_NOT_A) & M64
                if sid == 9:  return ((x << 15) & B_NOT_H) & M64
                if sid == 10: return ((x << 10) & B_NOT_AB) & M64
                if sid == 11: return ((x << 6)  & B_NOT_GH) & M64
                if sid == 12: return (x >> 6)  & B_NOT_AB
                if sid == 13: return (x >> 10) & B_NOT_GH
                if sid == 14: return (x >> 15) & B_NOT_A
                if sid == 15: return (x >> 17) & B_NOT_H
                return 0

            def dprop(g, empty, op):
                if op == 8: # N
                    p = empty
                    g |= p & ((g << 8) & M64);  p &= ((p << 8) & M64)
                    g |= p & ((g << 16) & M64); p &= ((p << 16) & M64)
                    g |= p & ((g << 32) & M64)
                    return (g << 8) & M64
                if op == 9: # S
                    p = empty
                    g |= p & (g >> 8);  p &= (p >> 8)
                    g |= p & (g >> 16); p &= (p >> 16)
                    g |= p & (g >> 32)
                    return g >> 8
                if op == 10: # E
                    p = empty & B_NOT_A
                    g |= p & ((g << 1) & M64); p &= ((p << 1) & M64)
                    g |= p & ((g << 2) & M64); p &= ((p << 2) & M64)
                    g |= p & ((g << 4) & M64)
                    return ((g << 1) & B_NOT_A) & M64
                if op == 11: # W
                    p = empty & B_NOT_H
                    g |= p & (g >> 1); p &= (p >> 1)
                    g |= p & (g >> 2); p &= (p >> 2)
                    g |= p & (g >> 4)
                    return (g >> 1) & B_NOT_H
                if op == 12: # NE
                    p = empty & B_NOT_A
                    g |= p & ((g << 9) & M64);  p &= ((p << 9) & M64)
                    g |= p & ((g << 18) & M64); p &= ((p << 18) & M64)
                    g |= p & ((g << 36) & M64)
                    return ((g << 9) & B_NOT_A) & M64
                if op == 13: # NW
                    p = empty & B_NOT_H
                    g |= p & ((g << 7) & M64);  p &= ((p << 7) & M64)
                    g |= p & ((g << 14) & M64); p &= ((p << 14) & M64)
                    g |= p & ((g << 28) & M64)
                    return ((g << 7) & B_NOT_H) & M64
                if op == 14: # SE
                    p = empty & B_NOT_A
                    g |= p & (g >> 7);  p &= (p >> 7)
                    g |= p & (g >> 14); p &= (p >> 14)
                    g |= p & (g >> 28)
                    return (g >> 7) & B_NOT_A
                if op == 15: # SW
                    p = empty & B_NOT_H
                    g |= p & (g >> 9);  p &= (p >> 9)
                    g |= p & (g >> 18); p &= (p >> 18)
                    g |= p & (g >> 36)
                    return (g >> 9) & B_NOT_H
                return 0

            def conv_moore(x, mask):
                if not x: return 0
                out = 0
                for k in range(8):
                    if mask & (1 << k): out |= sh2d(x, k)
                return out

            def conv_l2(x, mask):
                if not x: return 0
                out = 0
                for k in range(8):
                    if mask & (1 << k): out |= sh2d(x, 8 + k)
                return out

            P = [0] * 80
            for feat in active_set:
                if feat < 768:
                    P[feat >> 6] |= (1 << (feat & 63))

            def exec_ops_py(ops_list):
                for op, dst, a, b in ops_list:
                    if op == 0: P[dst] = P[a] | P[b]
                    elif op == 1: P[dst] = P[a] & P[b]
                    elif op == 2: P[dst] = P[a] & ((~P[b]) & M64)
                    elif op == 3: P[dst] = (~P[a]) & M64
                    elif op == 4: P[dst] = self.bnn_consts[a]
                    elif op == 5: P[dst] = sh2d(P[a], b)
                    elif op == 6: P[dst] = conv_moore(P[a], b)
                    elif op == 7: P[dst] = conv_l2(P[a], b)
                    elif op == 16: P[dst] = dprop(P[a], P[b], 8) | dprop(P[a], P[b], 9) | dprop(P[a], P[b], 10) | dprop(P[a], P[b], 11)
                    elif op == 17: P[dst] = dprop(P[a], P[b], 12) | dprop(P[a], P[b], 13) | dprop(P[a], P[b], 14) | dprop(P[a], P[b], 15)
                    elif op == 18: P[dst] = (dprop(P[a], P[b], 8) | dprop(P[a], P[b], 9) | dprop(P[a], P[b], 10) | dprop(P[a], P[b], 11)
                                           | dprop(P[a], P[b], 12) | dprop(P[a], P[b], 13) | dprop(P[a], P[b], 14) | dprop(P[a], P[b], 15))
                    elif op == 19: P[dst] |= (P[a] | P[b])
                    elif op == 20:
                        P[dst] |= (P[a] & P[b])
                        P[a] |= P[b]
                    elif op == 21: P[dst] = dprop(P[a], P[b], 8) | dprop(P[a], P[b], 9)
                    elif op == 22: P[dst] = dprop(P[a], P[b], 10) | dprop(P[a], P[b], 11)
                    elif op == 23: P[dst] = dprop(P[a], P[b], 12) | dprop(P[a], P[b], 15)
                    elif op == 24: P[dst] = dprop(P[a], P[b], 13) | dprop(P[a], P[b], 14)
                    else: P[dst] = dprop(P[a], P[b], op)

            if self.sub0_ops:
                exec_ops_py(self.sub0_ops)
                for pa, pb, mode, wmg, weg in self.sub0_readouts:
                    m = P[pa] & P[pb]
                    if m:
                        val = float(m.bit_count()) if mode == 0 else 1.0
                        bnn_mg += wmg * val
                        bnn_eg += weg * val
                for pa, pb, wmg64, weg64 in self.sub0_wreadouts:
                    m = P[pa] & P[pb]
                    while m:
                        lsb = m & -m
                        sq = lsb.bit_length() - 1
                        m ^= lsb
                        bnn_mg += wmg64[sq]
                        bnn_eg += weg64[sq]

            exec_ops_py(self.bnn_ops)
            bnn_planes = P
            for pa, pb, mode, wmg, weg in self.bnn_readouts:
                m = P[pa] & P[pb]
                if m:
                    val = float(m.bit_count()) if mode == 0 else 1.0
                    bnn_mg += wmg * val
                    bnn_eg += weg * val
            for pa, pb, wmg64, weg64 in self.bnn_wreadouts:
                m = P[pa] & P[pb]
                while m:
                    lsb = m & -m
                    sq = lsb.bit_length() - 1
                    m ^= lsb
                    bnn_mg += wmg64[sq]
                    bnn_eg += weg64[sq]
            for ts, te, g_orig, bias, ow, cap in self.bnn_quad_groups:
                gate = h1_out[g_orig] if g_orig >= 0 else 1.0
                if gate == 0.0:
                    continue
                z = bias
                for t in range(ts, te):
                    pa, pb, mode, wt = self.bnn_quad_terms[t]
                    m = P[pa] & P[pb]
                    if m:
                        val = float(m.bit_count()) if mode == 0 else 1.0
                        z += wt * val
                if z > 0.0:
                    bnn_quad_tot += gate * ow * min(cap, z * z)

        h2 = len(self.l2_names)
        h2_out = [0.0] * h2
        total = self.l3_bias + bnn_quad_tot
        damp = 0.0
        for j in range(h2):
            g = self.l2_gate_input[j]
            if g >= 0 and g not in active_set:
                continue
            u = self.l2_bias_a[j] + sum(w * h1_out[k] for k, w in self.l2_wa[j].items())
            if j == 0: u += bnn_mg
            elif j == 1: u += bnn_eg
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

        self._last_bnn_planes = bnn_planes
        return total, h1_out, h2_out


def build_chess_brain() -> BrainBuilder:
    bb = BrainBuilder()
    mg_linear = defaultdict(float)
    eg_linear = defaultdict(float)

    # ========================================================================
    # BANK 1: Material + Piece-Square Tables (centered for exact BNN mobility!)
    # ========================================================================
    # Subtract average BNN safe mobility so PeSTO piece balance stays 100% invariant!
    mob_center_mg = [0.0, -10.0, -15.0, -11.0, -10.0, 0.0]
    mob_center_eg = [0.0,  -9.0, -15.0, -18.0, -18.0, 0.0]
    w_mg, w_eg = {}, {}
    for pt in range(6):
        for sq in range(64):
            mg_val = MG_MATERIAL[pt] + MG_PSTS[pt][sq] + mob_center_mg[pt]
            eg_val = EG_MATERIAL[pt] + EG_PSTS[pt][sq] + mob_center_eg[pt]
            w_mg[feat_idx(WHITE, pt, sq)] = mg_val
            w_eg[feat_idx(WHITE, pt, sq)] = eg_val
            bsq = flip_sq(sq)
            w_mg[feat_idx(BLACK, pt, bsq)] = -mg_val
            w_eg[feat_idx(BLACK, pt, bsq)] = -eg_val

    # Slight extra opening development incentive on back-rank minor home squares (b1/c1/f1/g1)
    for sq_n in (1, 6):
        w_mg[feat_idx(WHITE, KNIGHT, sq_n)] -= 10.0
        w_mg[feat_idx(BLACK, KNIGHT, flip_sq(sq_n))] += 10.0
    for sq_b in (2, 5):
        w_mg[feat_idx(WHITE, BISHOP, sq_b)] -= 10.0
        w_mg[feat_idx(BLACK, BISHOP, flip_sq(sq_b))] += 10.0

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
    # BANK 3 & 4: Moved to 90%-Cached Subgraph 0 (Pure 1-Bit Pawn BNN!)
    #   Deletes ~390 Bank-B L1 neurons & ~160 L2 units for massive NPS boost!
    # ========================================================================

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

    # Doubled rooks on same file / rank (open/semi-open rooks & outposts moved to Cached Subgraph 0 + Subgraph 1!)
    for f in range(8):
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

    # Include rank 3 (r=2 for W, r=5 for B) so a king lifted to h3/g3/h6/g6 NEVER escapes king safety!
    wk_ks_sqs = [sq_rf(r, f) for r in (0, 1, 2) for f in (5, 6, 7)]
    wk_qs_sqs = [sq_rf(r, f) for r in (0, 1, 2) for f in (0, 1, 2)]
    wk_ct_sqs = [sq_rf(r, f) for r in (0, 1, 2) for f in (3, 4)]
    bk_ks_sqs = [sq_rf(r, f) for r in (5, 6, 7) for f in (5, 6, 7)]
    bk_qs_sqs = [sq_rf(r, f) for r in (5, 6, 7) for f in (0, 1, 2)]
    bk_ct_sqs = [sq_rf(r, f) for r in (5, 6, 7) for f in (3, 4)]

    n_wk_ks_trig = add_king_danger_trigger("WK_KS_DANGER_TRIG", WHITE, wk_ks_sqs)
    n_wk_qs_trig = add_king_danger_trigger("WK_QS_DANGER_TRIG", WHITE, wk_qs_sqs)
    n_wk_ct_trig = add_king_danger_trigger("WK_CT_DANGER_TRIG", WHITE, wk_ct_sqs)
    n_bk_ks_trig = add_king_danger_trigger("BK_KS_DANGER_TRIG", BLACK, bk_ks_sqs)
    n_bk_qs_trig = add_king_danger_trigger("BK_QS_DANGER_TRIG", BLACK, bk_qs_sqs)
    n_bk_ct_trig = add_king_danger_trigger("BK_CT_DANGER_TRIG", BLACK, bk_ct_sqs)

    # Penalty for king exposed on ranks 3..8 (or 6..1 for Black) while enemy still has Queen / 2 Rooks
    n_wk_lifted = add_king_danger_trigger("WK_LIFTED_TRIG", WHITE, [sq_rf(r, f) for r in range(2, 8) for f in range(8)])
    n_bk_lifted = add_king_danger_trigger("BK_LIFTED_TRIG", BLACK, [sq_rf(r, f) for r in range(0, 6) for f in range(8)])
    mg_linear[n_wk_lifted] -= 32.0
    mg_linear[n_bk_lifted] += 32.0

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

    def add_king_attack_pressure(name, defender_color, files, wing="ks"):
        attacker = 1 - defender_color
        w = {}
        zone_ranks = range(0, 5) if defender_color == WHITE else range(3, 8)
        far_ranks  = range(5, 8) if defender_color == WHITE else range(0, 3)
        ext_files = sorted(set(f + df for f in files for df in (-1, 0, 1) if 0 <= f + df < 8))

        def set_max(key, val):
            if val > w.get(key, -1e9):
                w[key] = val

        piece_atk_w = {KNIGHT: 2.3, BISHOP: 2.1, ROOK: 2.7, QUEEN: 4.8}
        for r in zone_ranks:
            prox = 1.05 if (r <= 2 if defender_color == WHITE else r >= 5) else 0.75
            for f in ext_files:
                f_mult = 1.0 if (f in files) else 0.70
                sq = sq_rf(r, f)
                for pt, pw in piece_atk_w.items():
                    set_max(feat_idx(attacker, pt, sq), pw * prox * f_mult)

        # Long-range Rooks & Queens aiming down core king files
        for r in far_ranks:
            for f in files:
                sq = sq_rf(r, f)
                set_max(feat_idx(attacker, ROOK, sq), 1.5)
                set_max(feat_idx(attacker, QUEEN, sq), 2.1)

        # Adjacent-file Rook/Queen lifts aiming at king wing (e.g., Re3/Qf4 vs g8 king!)
        for f in ext_files:
            if f not in files:
                for r in range(2, 6):
                    sq = sq_rf(r, f)
                    set_max(feat_idx(attacker, ROOK, sq), 1.5)
                    set_max(feat_idx(attacker, QUEEN, sq), 2.3)

        # Missing defender shield pawns (g-pawn / b-pawn missing is extra deadly!)
        r2 = 1 if defender_color == WHITE else 6
        r3 = 2 if defender_color == WHITE else 5
        core_f = files[1] if len(files) == 3 else -1  # g-file for ks, b-file for qs
        for f in files:
            m = 1.35 if f == core_f else 1.0
            w[feat_idx(defender_color, PAWN, sq_rf(r2, f))] = -1.0 * m
            w[feat_idx(defender_color, PAWN, sq_rf(r3, f))] = -0.5 * m

        return bb.add_l1(name, ACT_CLAMP_QUAD, -0.7, w)

    n_b_atk_ks = add_king_attack_pressure("B_ATK_WKS", WHITE, (5, 6, 7), "ks")
    n_b_atk_qs = add_king_attack_pressure("B_ATK_WQS", WHITE, (0, 1, 2), "qs")
    n_b_atk_ct = add_king_attack_pressure("B_ATK_WCT", WHITE, (3, 4), "ct")
    n_w_atk_ks = add_king_attack_pressure("W_ATK_BKS", BLACK, (5, 6, 7), "ks")
    n_w_atk_qs = add_king_attack_pressure("W_ATK_BQS", BLACK, (0, 1, 2), "qs")
    n_w_atk_ct = add_king_attack_pressure("W_ATK_BCT", BLACK, (3, 4), "ct")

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
    # BANK 8: Mop-Up + OCB & Pawnless Endgame Draw Scaling
    #   (2D King-Passer distance upgraded to exact Chebyshev distance in BNN!)
    # ========================================================================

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
    # BANK 9: Ultra-Lean Open-File Detectors (16 Step — all Safe/Patk/Mob moved to fast BNN!)
    # ========================================================================
    no_wp_file, no_bp_file = [], []
    for f in range(8):
        no_wp_file.append(bb.add_l1(f"NO_WP_FILE_{f}", ACT_STEP, 0.0,
                                    {feat_idx(WHITE, PAWN, sq_rf(r, f)): -1.0 for r in range(1, 7)}))
        no_bp_file.append(bb.add_l1(f"NO_BP_FILE_{f}", ACT_STEP, 0.0,
                                    {feat_idx(BLACK, PAWN, sq_rf(r, f)): -1.0 for r in range(1, 7)}))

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
                  {no_wp_file[5]: 1.0, no_wp_file[6]: 1.6, no_wp_file[7]: 1.1}, 0.0, ACT_IDENTITY, out_weight=-15.0)
    bb.add_l2_glu("OPEN_FILE_WQS", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_wp_file[0]: 1.1, no_wp_file[1]: 1.6, no_wp_file[2]: 1.0}, 0.0, ACT_IDENTITY, out_weight=-15.0)
    bb.add_l2_glu("OPEN_FILE_WCT", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_wp_file[3]: 1.2, no_wp_file[4]: 1.2}, 0.0, ACT_IDENTITY, out_weight=-16.0)
    bb.add_l2_glu("OPEN_FILE_BKS", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[5]: 1.0, no_bp_file[6]: 1.6, no_bp_file[7]: 1.1}, 0.0, ACT_IDENTITY, out_weight=15.0)
    bb.add_l2_glu("OPEN_FILE_BQS", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[0]: 1.1, no_bp_file[1]: 1.6, no_bp_file[2]: 1.0}, 0.0, ACT_IDENTITY, out_weight=15.0)
    bb.add_l2_glu("OPEN_FILE_BCT", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY,
                  {no_bp_file[3]: 1.2, no_bp_file[4]: 1.2}, 0.0, ACT_IDENTITY, out_weight=16.0)

    # Zone-based proximity/shield pressure (dialed back to complement exact BNN King Safety!)
    bb.add_l2_glu("ATK_W_KS", {n_wk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.1)
    bb.add_l2_glu("ATK_W_QS", {n_wk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.1)
    bb.add_l2_glu("ATK_W_CT", {n_wk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_b_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=-1.2)
    bb.add_l2_glu("ATK_B_KS", {n_bk_ks_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_ks: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.1)
    bb.add_l2_glu("ATK_B_QS", {n_bk_qs_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_qs: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.1)
    bb.add_l2_glu("ATK_B_CT", {n_bk_ct_trig: 1.0}, 0.0, ACT_IDENTITY, {n_w_atk_ct: 1.0}, 0.0, ACT_IDENTITY, out_weight=1.2)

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

    # (Passed-pawn protected/connected/king-proximity & space moved to Cached Subgraph 0 + Subgraph 1!)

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
    # BANK 10: bsnn v6 TWO-STAGE BINARY CONV ARCHITECTURE
    #   Subgraph 0 (90%-Cached on (WP, BP) in ~2ns):
    #     - Exact Pawn Attacks, Passed Pawns, Protected/Connected Passers,
    #       Doubled, Isolated, Supported, Phalanx, Backward Pawns,
    #       Outpost Masks, Open/Semi-Open Files, Behind-Pawn Space Masks!
    #   Subgraph 1 (~95 fast fused ops):
    #     - Exact Non-Pawn Attack Planes + Carry-Save ATK2 + Centered Mobility
    #     - Stockfish Behind-Pawn Space + Crisp Threats + Knight/Bishop Outposts
    #     - Open/Semi-Open Rooks + Blocked/Free Passers + Tarrasch Rook-Behind-Passer
    #     - Exact Chebyshev King-Move Distance to Advanced Passers (3 rings!)
    #     - Exact Stockfish-Style Quadratic King Safety (boolean attackers + Weak Ring + Contact Safe Checks!)
    # ========================================================================
    n_w_has_atk_force = bb.add_l1("W_HAS_ATK_FORCE", ACT_STEP, -2.0, {
        **{feat_idx(WHITE, QUEEN, sq): 2.0 for sq in range(64)},
        **{feat_idx(WHITE, ROOK, sq):  1.0 for sq in range(64)},
    })
    n_b_has_atk_force = bb.add_l1("B_HAS_ATK_FORCE", ACT_STEP, -2.0, {
        **{feat_idx(BLACK, QUEEN, sq): 2.0 for sq in range(64)},
        **{feat_idx(BLACK, ROOK, sq):  1.0 for sq in range(64)},
    })

    BNN_OR, BNN_AND, BNN_ANDNOT, BNN_NOT, BNN_CONST, BNN_SHIFT = 0, 1, 2, 3, 4, 5
    BNN_CONV_MOORE, BNN_CONV_L2 = 6, 7
    PROP_N, PROP_S = 8, 9
    BNN_PROP_ORTH, BNN_PROP_DIAG, BNN_PROP_ALL8 = 16, 17, 18
    BNN_OR_ACC, BNN_HALF_ADD = 19, 20

    # Input planes 0..11 = WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK
    WP, WN, WB, WR, WQ, WK = 0, 1, 2, 3, 4, 5
    BP, BN, BB, BR, BQ, BK = 6, 7, 8, 9, 10, 11

    # Exported planes from Cached Subgraph 0 (11 planes <= 12)
    W_PATK, B_PATK = 15, 16
    W_PASSERS, B_PASSERS = 65, 66
    W_OUTPOST_SQ, B_OUTPOST_SQ = 67, 68
    W_NO_PAWN_FILE, B_NO_PAWN_FILE, OPEN_FILES = 69, 70, 71
    W_BEHIND_P, B_BEHIND_P = 72, 73

    # Subgraph 0 internal temporary planes (safe to reuse in Subgraph 1!)
    S0_WFN, S0_BFS, S0_WFS, S0_BFN = 20, 21, 22, 23
    S0_WSPAN, S0_BSPAN = 24, 25
    S0_WFILE, S0_BFILE = 26, 27
    S0_WDOUB, S0_BDOUB, S0_WISO, S0_BISO = 28, 29, 30, 31
    S0_WSUPP, S0_BSUPP, S0_WPHAL, S0_BPHAL = 32, 33, 34, 35
    S0_WBACK, S0_BBACK, S0_WCONP, S0_BCONP = 36, 37, 38, 39
    S0_T0, S0_T1, S0_ALL1 = 40, 41, 42

    # Constants: 0=ZERO, 1=ALL_ONES, 2=CENTER4, 3=SPACE_W, 4=SPACE_B, 5=OUTPOST_W_RANKS, 6=OUTPOST_B_RANKS, 7=ADV_PASS_W, 8=ADV_PASS_B
    center4_mask = (1 << sq_rf(3, 3)) | (1 << sq_rf(3, 4)) | (1 << sq_rf(4, 3)) | (1 << sq_rf(4, 4))
    space_w_mask = sum(1 << sq_rf(r, f) for r in (1, 2, 3) for f in (2, 3, 4, 5))
    space_b_mask = sum(1 << sq_rf(r, f) for r in (4, 5, 6) for f in (2, 3, 4, 5))
    outpost_w_ranks = sum(1 << sq_rf(r, f) for r in (3, 4, 5) for f in range(1, 7))
    outpost_b_ranks = sum(1 << sq_rf(r, f) for r in (2, 3, 4) for f in range(1, 7))
    adv_stop_w = sum(1 << sq_rf(r, f) for r in (4, 5, 6, 7) for f in range(8))  # stop sq of r=3..6 W passers
    adv_stop_b = sum(1 << sq_rf(r, f) for r in (0, 1, 2, 3) for f in range(8))  # stop sq of r=4..1 B passers
    bb.bnn_consts.extend([0, 0xFFFFFFFFFFFFFFFF, center4_mask, space_w_mask, space_b_mask,
                          outpost_w_ranks, outpost_b_ranks, adv_stop_w, adv_stop_b])

    # ---- SUBGRAPH 0 (Cached on (WP, BP)!) ----
    bb.sub0_in0 = WP
    bb.sub0_in1 = BP
    bb.sub0_out_planes = [W_PATK, B_PATK, W_PASSERS, B_PASSERS, W_OUTPOST_SQ, B_OUTPOST_SQ,
                          W_NO_PAWN_FILE, B_NO_PAWN_FILE, OPEN_FILES, W_BEHIND_P, B_BEHIND_P]

    def emit0(op, dst, a, b=0):
        bb.sub0_ops.append((op, dst, a, b))

    emit0(BNN_CONST, S0_ALL1, 1, 0)
    emit0(BNN_CONV_MOORE, W_PATK, WP, 0x30)  # NE | NW
    emit0(BNN_CONV_MOORE, B_PATK, BP, 0xC0)  # SE | SW

    # Directional pawn fills
    emit0(PROP_N, S0_WFN, WP, S0_ALL1); emit0(PROP_S, S0_WFS, WP, S0_ALL1)
    emit0(PROP_S, S0_BFS, BP, S0_ALL1); emit0(PROP_N, S0_BFN, BP, S0_ALL1)
    emit0(BNN_OR, W_BEHIND_P, S0_WFS, S0_WFS)
    emit0(BNN_OR, B_BEHIND_P, S0_BFN, S0_BFN)

    # Full file masks & open/semi-open files
    emit0(BNN_OR, S0_T0, WP, S0_WFN); emit0(BNN_OR, S0_WFILE, S0_T0, S0_WFS)
    emit0(BNN_OR, S0_T0, BP, S0_BFN); emit0(BNN_OR, S0_BFILE, S0_T0, S0_BFS)
    emit0(BNN_NOT, W_NO_PAWN_FILE, S0_WFILE, 0)
    emit0(BNN_NOT, B_NO_PAWN_FILE, S0_BFILE, 0)
    emit0(BNN_AND, OPEN_FILES, W_NO_PAWN_FILE, B_NO_PAWN_FILE)

    # Frontspans + Passed Pawns + Outpost Squares
    emit0(BNN_CONV_MOORE, S0_BSPAN, S0_BFS, 0x0C); emit0(BNN_OR, S0_BSPAN, S0_BSPAN, S0_BFS)
    emit0(BNN_OR, S0_T0, S0_BSPAN, S0_WFS); emit0(BNN_ANDNOT, W_PASSERS, WP, S0_T0)
    emit0(BNN_CONST, S0_T0, 5, 0)
    emit0(BNN_ANDNOT, W_OUTPOST_SQ, W_PATK, S0_BSPAN); emit0(BNN_AND, W_OUTPOST_SQ, W_OUTPOST_SQ, S0_T0)

    emit0(BNN_CONV_MOORE, S0_WSPAN, S0_WFN, 0x0C); emit0(BNN_OR, S0_WSPAN, S0_WSPAN, S0_WFN)
    emit0(BNN_OR, S0_T0, S0_WSPAN, S0_BFN); emit0(BNN_ANDNOT, B_PASSERS, BP, S0_T0)
    emit0(BNN_CONST, S0_T0, 6, 0)
    emit0(BNN_ANDNOT, B_OUTPOST_SQ, B_PATK, S0_WSPAN); emit0(BNN_AND, B_OUTPOST_SQ, B_OUTPOST_SQ, S0_T0)

    # Doubled, Isolated, Supported, Phalanx, Backward, Connected Passers
    emit0(BNN_AND, S0_WDOUB, WP, S0_WFN)
    emit0(BNN_AND, S0_BDOUB, BP, S0_BFS)

    emit0(BNN_CONV_MOORE, S0_T0, S0_WFILE, 0x0C); emit0(BNN_ANDNOT, S0_WISO, WP, S0_T0)
    emit0(BNN_CONV_MOORE, S0_T0, S0_BFILE, 0x0C); emit0(BNN_ANDNOT, S0_BISO, BP, S0_T0)

    emit0(BNN_AND, S0_WSUPP, WP, W_PATK)
    emit0(BNN_AND, S0_BSUPP, BP, B_PATK)

    emit0(BNN_SHIFT, S0_T0, WP, 2); emit0(BNN_AND, S0_WPHAL, WP, S0_T0)  # each E-W pair counted once!
    emit0(BNN_SHIFT, S0_T0, BP, 2); emit0(BNN_AND, S0_BPHAL, BP, S0_T0)

    emit0(BNN_OR, S0_T0, WP, S0_WFN); emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C)
    emit0(BNN_ANDNOT, S0_T1, B_PATK, W_PATK); emit0(BNN_SHIFT, S0_T1, S0_T1, 1)
    emit0(BNN_ANDNOT, S0_WBACK, WP, S0_T0); emit0(BNN_AND, S0_WBACK, S0_WBACK, S0_T1)

    emit0(BNN_OR, S0_T0, BP, S0_BFS); emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C)
    emit0(BNN_ANDNOT, S0_T1, W_PATK, B_PATK); emit0(BNN_SHIFT, S0_T1, S0_T1, 0)
    emit0(BNN_ANDNOT, S0_BBACK, BP, S0_T0); emit0(BNN_AND, S0_BBACK, S0_BBACK, S0_T1)

    # Connected passers: passer with another friendly passer on adjacent file within +-1 rank!
    emit0(BNN_CONV_MOORE, S0_T0, W_PASSERS, 0x03); emit0(BNN_OR, S0_T0, S0_T0, W_PASSERS)
    emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C); emit0(BNN_AND, S0_WCONP, W_PASSERS, S0_T0)
    emit0(BNN_CONV_MOORE, S0_T0, B_PASSERS, 0x03); emit0(BNN_OR, S0_T0, S0_T0, B_PASSERS)
    emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C); emit0(BNN_AND, S0_BCONP, B_PASSERS, S0_T0)

    # Cached Subgraph 0 Readouts
    def add_s0_ro(pa, pb, wmg, weg, mode=0):
        bb.sub0_readouts.append((pa, pb, mode, float(wmg), float(weg)))

    def rank_table(vals_w, sign=1.0, flip=False):
        out = [0.0] * 64
        for sq in range(64):
            r = (sq >> 3)
            rr = (7 - r) if flip else r
            out[sq] = sign * float(vals_w[rr])
        return out

    passer_mg_by_rank = [0, 4, 8, 16, 30, 52, 85, 0]
    passer_eg_by_rank = [0, 8, 16, 32, 56, 94, 140, 0]
    def_mg_by_rank    = [0, 0, 5, 10, 14, 18, 22, 0]
    def_eg_by_rank    = [0, 0, 4, 7, 11, 16, 22, 0]
    phalanx_mg        = [0, 0, 6, 12, 16, 20, 0, 0]
    phalanx_eg        = [0, 0, 5, 10, 16, 24, 0, 0]
    prot_pass_w       = [0, 0, 5, 10, 16, 26, 38, 0]
    conn_pass_half    = [0, 0, 3, 6, 10, 16, 25, 0]

    bb.sub0_wreadouts.append((W_PASSERS, W_PASSERS, rank_table(passer_mg_by_rank, +1.0, False), rank_table(passer_eg_by_rank, +1.0, False)))
    bb.sub0_wreadouts.append((B_PASSERS, B_PASSERS, rank_table(passer_mg_by_rank, -1.0, True),  rank_table(passer_eg_by_rank, -1.0, True)))
    bb.sub0_wreadouts.append((W_PASSERS, W_PATK,    rank_table(prot_pass_w,       +1.0, False), rank_table(prot_pass_w,       +1.0, False)))
    bb.sub0_wreadouts.append((B_PASSERS, B_PATK,    rank_table(prot_pass_w,       -1.0, True),  rank_table(prot_pass_w,       -1.0, True)))
    bb.sub0_wreadouts.append((S0_WCONP,  S0_WCONP,  rank_table(conn_pass_half,    +1.0, False), rank_table(conn_pass_half,    +1.0, False)))
    bb.sub0_wreadouts.append((S0_BCONP,  S0_BCONP,  rank_table(conn_pass_half,    -1.0, True),  rank_table(conn_pass_half,    -1.0, True)))
    bb.sub0_wreadouts.append((S0_WSUPP,  S0_WSUPP,  rank_table(def_mg_by_rank,    +1.0, False), rank_table(def_eg_by_rank,    +1.0, False)))
    bb.sub0_wreadouts.append((S0_BSUPP,  S0_BSUPP,  rank_table(def_mg_by_rank,    -1.0, True),  rank_table(def_eg_by_rank,    -1.0, True)))
    bb.sub0_wreadouts.append((S0_WPHAL,  S0_WPHAL,  rank_table(phalanx_mg,        +1.0, False), rank_table(phalanx_eg,        +1.0, False)))
    bb.sub0_wreadouts.append((S0_BPHAL,  S0_BPHAL,  rank_table(phalanx_mg,        -1.0, True),  rank_table(phalanx_eg,        -1.0, True)))

    add_s0_ro(S0_WDOUB, S0_WDOUB, -12.0, -22.0); add_s0_ro(S0_BDOUB, S0_BDOUB, +12.0, +22.0)
    add_s0_ro(S0_WISO,  S0_WISO,  -13.0, -17.0); add_s0_ro(S0_BISO,  S0_BISO,  +13.0, +17.0)
    add_s0_ro(S0_WBACK, S0_WBACK,  -8.0, -10.0); add_s0_ro(S0_BBACK, S0_BBACK,  +8.0, +10.0)

    # ---- SUBGRAPH 1 (Full Multi-Pass Relational Binary Conv — ~98 ultra-fast ops!) ----
    W_OCC, B_OCC, EMPTY = 12, 13, 14
    W_NATK, B_NATK = 17, 18
    W_BATK, B_BATK, W_RATK, B_RATK = 19, 20, 21, 22
    W_QATK, B_QATK, W_KATK, B_KATK = 23, 24, 25, 26
    W_DEF_NO_K, B_DEF_NO_K, W_ATK2, B_ATK2 = 27, 28, 29, 30
    W_ALL_ATK, B_ALL_ATK = 31, 32
    W_SAFE_M, B_SAFE_M, W_SAFE_Q, B_SAFE_Q = 33, 34, 35, 36
    W_NONPAWN, B_NONPAWN, W_MAJORS, B_MAJORS = 37, 38, 39, 40
    W_MIN_ATK, B_MIN_ATK = 41, 42
    W_KRING, B_KRING, W_KRING_WEAK, B_KRING_WEAK = 43, 44, 45, 46
    W_K_RRAYS, W_K_BRAYS, W_K_NCHK = 47, 48, 49
    B_K_RRAYS, B_K_BRAYS, B_K_NCHK = 50, 51, 52
    W_SAFE_CHK, B_SAFE_CHK = 53, 54
    W_SQ_CHK, B_SQ_CHK, W_SR_CHK, B_SR_CHK = 55, 56, 57, 58
    W_SB_CHK, B_SB_CHK, W_SN_CHK, B_SN_CHK = 59, 60, 61, 62
    W_PASS_STOP, B_PASS_STOP = 63, 64
    W_K2, B_K2, W_PASS_RRAY, B_PASS_RRAY = 74, 75, 76, 77
    T0, T1 = 78, 79

    def emit(op, dst, a, b=0):
        bb.bnn_ops.append((op, dst, a, b))

    # 1. Occupancy, Empty, Piece-Group Masks
    emit(BNN_OR, W_MAJORS, WR, WQ)
    emit(BNN_OR, T0, WN, WB); emit(BNN_OR, W_NONPAWN, T0, W_MAJORS)
    emit(BNN_OR, W_OCC, WP, WK); emit(BNN_OR_ACC, W_OCC, W_NONPAWN, W_NONPAWN)

    emit(BNN_OR, B_MAJORS, BR, BQ)
    emit(BNN_OR, T0, BN, BB); emit(BNN_OR, B_NONPAWN, T0, B_MAJORS)
    emit(BNN_OR, B_OCC, BP, BK); emit(BNN_OR_ACC, B_OCC, B_NONPAWN, B_NONPAWN)

    emit(BNN_OR, T0, W_OCC, B_OCC)
    emit(BNN_NOT, EMPTY, T0, 0)

    # 2. Exact Non-Pawn Attack Planes (W_PATK/B_PATK already loaded from Cached Subgraph 0!)
    emit(BNN_CONV_L2,    W_NATK, WN, 0xFF)
    emit(BNN_CONV_L2,    B_NATK, BN, 0xFF)
    emit(BNN_CONV_MOORE, W_KATK, WK, 0xFF)
    emit(BNN_CONV_MOORE, B_KATK, BK, 0xFF)

    emit(BNN_OR, T0, EMPTY, WQ);       emit(BNN_PROP_DIAG, W_BATK, WB, T0)
    emit(BNN_OR, T0, EMPTY, BQ);       emit(BNN_PROP_DIAG, B_BATK, BB, T0)
    emit(BNN_OR, T0, EMPTY, W_MAJORS); emit(BNN_PROP_ORTH, W_RATK, WR, T0)
    emit(BNN_OR, T0, EMPTY, B_MAJORS); emit(BNN_PROP_ORTH, B_RATK, BR, T0)
    emit(BNN_PROP_ALL8,  W_QATK, WQ, EMPTY)
    emit(BNN_PROP_ALL8,  B_QATK, BQ, EMPTY)

    # 3. Combined Attacks + Carry-Save ATK2
    emit(BNN_OR, W_MIN_ATK, W_NATK, W_BATK)
    emit(BNN_OR, B_MIN_ATK, B_NATK, B_BATK)

    emit(BNN_OR, W_DEF_NO_K, W_PATK, W_PATK); emit(BNN_CONST, W_ATK2, 0, 0)
    emit(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_NATK)
    emit(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_BATK)
    emit(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_RATK)
    emit(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_QATK)
    emit(BNN_OR, W_ALL_ATK, W_DEF_NO_K, W_KATK)

    emit(BNN_OR, B_DEF_NO_K, B_PATK, B_PATK); emit(BNN_CONST, B_ATK2, 0, 0)
    emit(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_NATK)
    emit(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_BATK)
    emit(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_RATK)
    emit(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_QATK)
    emit(BNN_OR, B_ALL_ATK, B_DEF_NO_K, B_KATK)

    # 4. Safe Mobility Masks
    emit(BNN_OR, T0, W_OCC, B_PATK); emit(BNN_NOT, W_SAFE_M, T0, 0)
    emit(BNN_OR, T0, B_OCC, W_PATK); emit(BNN_NOT, B_SAFE_M, T0, 0)
    emit(BNN_OR, T0, B_MIN_ATK, B_RATK); emit(BNN_ANDNOT, W_SAFE_Q, W_SAFE_M, T0)
    emit(BNN_OR, T0, W_MIN_ATK, W_RATK); emit(BNN_ANDNOT, B_SAFE_Q, B_SAFE_M, T0)

    # 5. Exact King Rings + Weak King-Ring Squares
    emit(BNN_OR, W_KRING, W_KATK, WK); emit(BNN_SHIFT, T0, W_KATK, 0); emit(BNN_OR, W_KRING, W_KRING, T0)
    emit(BNN_OR, B_KRING, B_KATK, BK); emit(BNN_SHIFT, T0, B_KATK, 1); emit(BNN_OR, B_KRING, B_KRING, T0)
    emit(BNN_ANDNOT, W_KRING_WEAK, W_KRING, W_DEF_NO_K)
    emit(BNN_ANDNOT, B_KRING_WEAK, B_KRING, B_DEF_NO_K)

    # 6. Exact Distant + Supported-Contact Safe Checks!
    emit(BNN_PROP_ORTH, W_K_RRAYS, WK, EMPTY)
    emit(BNN_PROP_DIAG, W_K_BRAYS, WK, EMPTY)
    emit(BNN_CONV_L2,   W_K_NCHK,  WK, 0xFF)
    emit(BNN_PROP_ORTH, B_K_RRAYS, BK, EMPTY)
    emit(BNN_PROP_DIAG, B_K_BRAYS, BK, EMPTY)
    emit(BNN_CONV_L2,   B_K_NCHK,  BK, 0xFF)

    emit(BNN_OR, T0, W_OCC, B_ALL_ATK); emit(BNN_NOT, W_SAFE_CHK, T0, 0)
    emit(BNN_OR, T0, B_OCC, W_ALL_ATK); emit(BNN_NOT, B_SAFE_CHK, T0, 0)

    emit(BNN_AND, W_SR_CHK, B_K_RRAYS, W_SAFE_CHK)
    emit(BNN_AND, B_SR_CHK, W_K_RRAYS, B_SAFE_CHK)
    emit(BNN_AND, W_SB_CHK, B_K_BRAYS, W_SAFE_CHK)
    emit(BNN_AND, B_SB_CHK, W_K_BRAYS, B_SAFE_CHK)
    emit(BNN_AND, W_SN_CHK, B_K_NCHK,  W_SAFE_CHK)
    emit(BNN_AND, B_SN_CHK, W_K_NCHK,  B_SAFE_CHK)

    emit(BNN_ANDNOT, T0, W_ATK2, B_DEF_NO_K); emit(BNN_ANDNOT, T0, T0, W_OCC)
    emit(BNN_OR, W_SQ_CHK, W_SAFE_CHK, T0)
    emit(BNN_OR, T0, B_K_RRAYS, B_K_BRAYS); emit(BNN_AND, W_SQ_CHK, W_SQ_CHK, T0)

    emit(BNN_ANDNOT, T0, B_ATK2, W_DEF_NO_K); emit(BNN_ANDNOT, T0, T0, B_OCC)
    emit(BNN_OR, B_SQ_CHK, B_SAFE_CHK, T0)
    emit(BNN_OR, T0, W_K_RRAYS, W_K_BRAYS); emit(BNN_AND, B_SQ_CHK, B_SQ_CHK, T0)

    # 7. Passed-Pawn Stop Squares, Tarrasch Rook Rays & Chebyshev King-Move Proximity (2 rings!)
    emit(BNN_SHIFT, W_PASS_STOP, W_PASSERS, 0)
    emit(BNN_SHIFT, B_PASS_STOP, B_PASSERS, 1)
    emit(PROP_S, W_PASS_RRAY, W_PASSERS, EMPTY)
    emit(PROP_N, B_PASS_RRAY, B_PASSERS, EMPTY)
    emit(BNN_CONV_MOORE, W_K2, W_KATK, 0xFF)
    emit(BNN_CONV_MOORE, B_K2, B_KATK, 0xFF)

    # 8. Reuse K_RRAYS/K_BRAYS/K_NCHK for Hanging, Center4, Space, Free-Passer-Advance!
    W_HANG, B_HANG = W_K_RRAYS, B_K_RRAYS
    CENTER4 = W_K_BRAYS
    W_SPACE_SQ, B_SPACE_SQ = B_K_BRAYS, W_K_NCHK
    W_SPACE_P, B_SPACE_P = B_K_NCHK, W_SAFE_CHK
    W_PASS_FREE, B_PASS_FREE = B_SAFE_CHK, T1

    emit(BNN_AND, T0, W_NONPAWN, B_ALL_ATK); emit(BNN_ANDNOT, W_HANG, T0, W_ALL_ATK)
    emit(BNN_AND, T0, B_NONPAWN, W_ALL_ATK); emit(BNN_ANDNOT, B_HANG, T0, B_ALL_ATK)
    emit(BNN_CONST, CENTER4, 2, 0)

    emit(BNN_CONST, T0, 3, 0); emit(BNN_AND, W_SPACE_SQ, W_SAFE_M, T0); emit(BNN_AND, W_SPACE_P, W_SPACE_SQ, W_BEHIND_P)
    emit(BNN_CONST, T0, 4, 0); emit(BNN_AND, B_SPACE_SQ, B_SAFE_M, T0); emit(BNN_AND, B_SPACE_P, B_SPACE_SQ, B_BEHIND_P)

    emit(BNN_AND, T0, W_PASS_STOP, EMPTY); emit(BNN_ANDNOT, W_PASS_FREE, T0, B_ALL_ATK)
    emit(BNN_AND, T0, B_PASS_STOP, EMPTY); emit(BNN_ANDNOT, B_PASS_FREE, T0, W_ALL_ATK)

    # 9. Exact Safe Pawn-Push Threats (Stockfish ThreatByPawnPush in 6 ops!)
    W_PUSH_ATK, B_PUSH_ATK = W_K_RRAYS, B_K_RRAYS  # wait: W_HANG/B_HANG use W_K_RRAYS/B_K_RRAYS! Use W_K_BRAYS? No, CENTER4 uses it. Use W_SAFE_Q? No, readout uses it.
    # Reuse W_DEF_NO_K / B_DEF_NO_K (no readouts reference W_DEF_NO_K/B_DEF_NO_K directly!)
    W_PUSH_ATK, B_PUSH_ATK = W_DEF_NO_K, B_DEF_NO_K
    emit(BNN_SHIFT, T0, WP, 0); emit(BNN_AND, T0, T0, EMPTY); emit(BNN_ANDNOT, T0, T0, B_PATK)
    emit(BNN_CONV_MOORE, W_PUSH_ATK, T0, 0x30)
    emit(BNN_SHIFT, T0, BP, 1); emit(BNN_AND, T0, T0, EMPTY); emit(BNN_ANDNOT, T0, T0, W_PATK)
    emit(BNN_CONV_MOORE, B_PUSH_ATK, T0, 0xC0)

    # --- Linear & Weighted Spatial Readouts ---
    def add_ro(pa, pb, wmg, weg, mode=0):
        bb.bnn_readouts.append((pa, pb, mode, float(wmg), float(weg)))

    # 1. Exact Centered Safe Mobility (N, B, R, Q)
    add_ro(W_NATK, W_SAFE_M,  3.0,  2.5); add_ro(B_NATK, B_SAFE_M, -3.0, -2.5)
    add_ro(W_BATK, W_SAFE_M,  2.5,  2.5); add_ro(B_BATK, B_SAFE_M, -2.5, -2.5)
    add_ro(W_RATK, W_SAFE_M,  1.6,  2.6); add_ro(B_RATK, B_SAFE_M, -1.6, -2.6)
    add_ro(W_QATK, W_SAFE_Q,  1.0,  1.8); add_ro(B_QATK, B_SAFE_Q, -1.0, -1.8)

    # 2. Exact Stockfish Middlegame Space
    add_ro(W_SPACE_SQ, W_SPACE_SQ,  1.4,  0.0); add_ro(B_SPACE_SQ, B_SPACE_SQ, -1.4,  0.0)
    add_ro(W_SPACE_P,  W_SPACE_P,   1.4,  0.0); add_ro(B_SPACE_P,  B_SPACE_P,  -1.4,  0.0)

    # 3. Crisp Exact Threats + Safe Pawn-Push Threats!
    add_ro(B_HANG, B_HANG,       15.0, 12.0); add_ro(W_HANG, W_HANG,      -15.0, -12.0)
    add_ro(B_NONPAWN, W_PATK,    15.0, 10.0); add_ro(W_NONPAWN, B_PATK,   -15.0, -10.0)
    add_ro(B_NONPAWN, W_PUSH_ATK, 14.0, 8.0); add_ro(W_NONPAWN, B_PUSH_ATK,-14.0, -8.0)
    add_ro(B_MAJORS, W_MIN_ATK,  14.0, 10.0); add_ro(W_MAJORS, B_MIN_ATK, -14.0, -10.0)
    add_ro(BQ, W_RATK,           16.0, 10.0); add_ro(WQ, B_RATK,          -16.0, -10.0)

    # 4. Open/Semi-Open Rooks, Tarrasch Rook-Behind-Passer & Free Passer Advance!
    add_ro(WR, W_NO_PAWN_FILE,   15.0, 10.0); add_ro(BR, B_NO_PAWN_FILE,  -15.0, -10.0)
    add_ro(WR, OPEN_FILES,       16.0, 10.0); add_ro(BR, OPEN_FILES,      -16.0, -10.0)
    add_ro(WR, W_PASS_RRAY,      12.0, 24.0); add_ro(BR, B_PASS_RRAY,     -12.0, -24.0)
    add_ro(BR, W_PASS_RRAY,     -10.0,-20.0); add_ro(WR, B_PASS_RRAY,      10.0,  20.0)
    add_ro(W_PASS_FREE, W_PASS_FREE, 10.0, 20.0); add_ro(B_PASS_FREE, B_PASS_FREE, -10.0, -20.0)

    # 5. Exact Chebyshev King-Move Proximity to Passed-Pawn Stop Squares (EG)!
    add_ro(W_PASS_STOP, W_KATK,  0.0,  20.0); add_ro(B_PASS_STOP, B_KATK,  0.0, -20.0)
    add_ro(W_PASS_STOP, W_K2,    0.0,  10.0); add_ro(B_PASS_STOP, B_K2,    0.0, -10.0)
    add_ro(W_PASS_STOP, B_KATK,  0.0, -38.0); add_ro(B_PASS_STOP, W_KATK,  0.0,  38.0)
    add_ro(W_PASS_STOP, B_K2,    0.0, -18.0); add_ro(B_PASS_STOP, W_K2,    0.0,  18.0)

    # 6. Minor Piece Protected by Own Pawn + Bishop Outposts + Center4 Control
    add_ro(WN, W_PATK,  7.0, 5.0); add_ro(BN, B_PATK, -7.0, -5.0)
    add_ro(WB, W_PATK,  5.0, 4.0); add_ro(BB, B_PATK, -5.0, -4.0)
    add_ro(WB, W_OUTPOST_SQ, 16.0, 10.0); add_ro(BB, B_OUTPOST_SQ, -16.0, -10.0)
    add_ro(W_ALL_ATK, CENTER4, 3.5, 1.0); add_ro(B_ALL_ATK, CENTER4, -3.5, -1.0)

    # 7. Exact Weighted Spatial Readouts: Blocked Passers & Central/Flank Knight Outposts!
    # Blocked passer: stop square (r+1) occupied by enemy -> penalty indexed by stop square!
    blk_w_mg = [0.0] * 64; blk_w_eg = [0.0] * 64
    blk_b_mg = [0.0] * 64; blk_b_eg = [0.0] * 64
    for r in range(1, 7):
        for f in range(8):
            blk_w_mg[sq_rf(r + 1, f)] = -0.45 * passer_mg_by_rank[r]
            blk_w_eg[sq_rf(r + 1, f)] = -0.50 * passer_eg_by_rank[r]
            rel_r = 7 - r
            blk_b_mg[sq_rf(r - 1, f)] = +0.45 * passer_mg_by_rank[rel_r]
            blk_b_eg[sq_rf(r - 1, f)] = +0.50 * passer_eg_by_rank[rel_r]
    bb.bnn_wreadouts.append((W_PASS_STOP, B_OCC, blk_w_mg, blk_w_eg))
    bb.bnn_wreadouts.append((B_PASS_STOP, W_OCC, blk_b_mg, blk_b_eg))

    kn_out_w_mg = [0.0] * 64; kn_out_w_eg = [0.0] * 64
    kn_out_b_mg = [0.0] * 64; kn_out_b_eg = [0.0] * 64
    for r in range(3, 6):
        for f in range(1, 7):
            central = (2 <= f <= 5) and (r >= 4)
            kn_out_w_mg[sq_rf(r, f)] = 30.0 if central else 20.0
            kn_out_w_eg[sq_rf(r, f)] = 18.0 if central else 12.0
            br = 7 - r
            kn_out_b_mg[sq_rf(br, f)] = -30.0 if central else -20.0
            kn_out_b_eg[sq_rf(br, f)] = -18.0 if central else -12.0
    bb.bnn_wreadouts.append((WN, W_OUTPOST_SQ, kn_out_w_mg, kn_out_w_eg))
    bb.bnn_wreadouts.append((BN, B_OUTPOST_SQ, kn_out_b_mg, kn_out_b_eg))

    # --- Exact Stockfish-Style Quadratic King-Safety Groups ---
    def add_bnn_quad(gate_l1, bias, out_w, cap, terms):
        ts = len(bb.bnn_quad_terms)
        for pa, pb, mode, wt in terms:
            bb.bnn_quad_terms.append((pa, pb, mode, float(wt)))
        te = len(bb.bnn_quad_terms)
        bb.bnn_quad_groups.append((ts, te, gate_l1, float(bias), float(out_w), float(cap)))

    add_bnn_quad(n_w_has_atk_force, bias=-4.2, out_w=2.8, cap=160.0, terms=[
        (W_NATK, B_KRING,      1, 2.2),
        (W_BATK, B_KRING,      1, 2.0),
        (W_RATK, B_KRING,      1, 2.5),
        (W_QATK, B_KRING,      1, 3.0),
        (W_PATK, B_KRING,      0, 0.8),
        (W_ALL_ATK, B_KRING_WEAK, 0, 0.90),
        (W_ATK2,    B_KRING_WEAK, 0, 1.00),
        (W_NATK, W_SN_CHK,     1, 2.2),
        (W_BATK, W_SB_CHK,     1, 1.8),
        (W_RATK, W_SR_CHK,     1, 2.6),
        (W_QATK, W_SQ_CHK,     1, 3.2),
    ])
    add_bnn_quad(n_b_has_atk_force, bias=-4.2, out_w=-2.8, cap=160.0, terms=[
        (B_NATK, W_KRING,      1, 2.2),
        (B_BATK, W_KRING,      1, 2.0),
        (B_RATK, W_KRING,      1, 2.5),
        (B_QATK, W_KRING,      1, 3.0),
        (B_PATK, W_KRING,      0, 0.8),
        (B_ALL_ATK, W_KRING_WEAK, 0, 0.90),
        (B_ATK2,    W_KRING_WEAK, 0, 1.00),
        (B_NATK, B_SN_CHK,     1, 2.2),
        (B_BATK, B_SB_CHK,     1, 1.8),
        (B_RATK, B_SR_CHK,     1, 2.6),
        (B_QATK, B_SQ_CHK,     1, 3.2),
    ])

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
    sc_prot, _, _ = eval_fen("4k3/7p/8/3P4/2P5/8/8/4K3 w - - 0 1")
    d5 = sq_rf(4, 3)
    assert (bb._last_bnn_planes[65] & bb._last_bnn_planes[15]) == (1 << d5)
    print(f"[PASS] Exact Protected Passed Pawn circuit verified (eval={sc_prot:+.1f}cp)")

    # Verify Multi-Pass 1-Bit Binary Dilated-Conv Attack Planes match python-chess BIT-FOR-BIT!
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    board = chess.Board(kiwipete)
    eval_fen(kiwipete)
    P = bb._last_bnn_planes
    def chess_atk_mask(color, pt):
        m = 0
        for sq in board.pieces(pt, color):
            m |= int(board.attacks(sq))
        return m
    assert P[15] == chess_atk_mask(chess.WHITE, chess.PAWN)
    assert P[16] == chess_atk_mask(chess.BLACK, chess.PAWN)
    assert P[17] == chess_atk_mask(chess.WHITE, chess.KNIGHT)
    assert P[18] == chess_atk_mask(chess.BLACK, chess.KNIGHT)
    assert P[23] == chess_atk_mask(chess.WHITE, chess.QUEEN)
    assert P[24] == chess_atk_mask(chess.BLACK, chess.QUEEN)
    assert P[25] == chess_atk_mask(chess.WHITE, chess.KING)
    assert P[26] == chess_atk_mask(chess.BLACK, chess.KING)
    nobat = "r3k2r/pp2qppp/2n1bn2/3pp3/3PP3/2N1BN2/PPP2PPP/R2QK2R w KQkq - 0 1"
    nb = chess.Board(nobat)
    eval_fen(nobat)
    Pnb = bb._last_bnn_planes
    for idx, c, pt in [(19, chess.WHITE, chess.BISHOP), (20, chess.BLACK, chess.BISHOP),
                       (21, chess.WHITE, chess.ROOK),   (22, chess.BLACK, chess.ROOK),
                       (23, chess.WHITE, chess.QUEEN),  (24, chess.BLACK, chess.QUEEN)]:
        exp = 0
        for sq in nb.pieces(pt, c): exp |= int(nb.attacks(sq))
        assert Pnb[idx] == exp, f"BNN attack plane {idx} mismatch: got={hex(Pnb[idx])} exp={hex(exp)}"
    print("[PASS] Multi-Pass Binary Dilated-Conv attack planes verified BIT-EXACT against python-chess!")

    # Verify Bxh3 gxh3 Qxh3 (lone Queen down a piece) does NOT hallucinate Black advantage,
    # while genuine 4-piece mating attack (Loss 4) triggers strong king danger!
    sc_bxh3, _, _ = eval_fen("r4rk1/pp3pp1/1b1p1n1p/n1p1p3/4P3/2PP1NNq/PPB2P2/R1BQR1K1 w - - 0 17")
    sc_loss4, _, _ = eval_fen("r4r1k/pp4pp/2pb4/3P3n/4N2q/1Q1B1N1b/PP3PP1/2R1R1K1 b - - 1 22")
    assert sc_bxh3 > 60.0, f"Bxh3 hallucination still present: {sc_bxh3}"
    assert sc_loss4 < 30.0, f"Real 4-piece mating attack under-scored: {sc_loss4}"
    print(f"[PASS] King Safety calibrated: Lone-Q Bxh3={sc_bxh3:+.1f}cp (no hallucination!), Real 4-piece attack={sc_loss4:+.1f}cp!")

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
