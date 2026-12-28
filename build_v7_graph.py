#!/usr/bin/env python3
"""
Builds the hand-wired bsnn v7 non-differentiable computation graph skeleton:
  - 32-bucket Dual-Perspective HalfKP + 32x64 King-King geometry (x 8 material buckets)
  - 90%-Cached Subgraph 0: Exact 1-bit Binary Conv Pawn Network
  - Subgraph 1: Multi-Pass 1-bit Binary Dilated-Conv Relational Network +
      * Per-Instance Concave LUT Mobility (N, B, R, Q)
      * Per-File Nearest-Bit King Shelter & Enemy Pawn Storm
      * 40-Term Quadratic Material-Imbalance Polynomial
      * 32-Bin Step-Quantized Nonlinear King-Danger LUT
      * Safe Pawn-Push Threats, Hanging/Minor/Rook Threats, Space, Outposts,
        Open/Semi-Open Rooks, Tarrasch Rook, Chebyshev King-Passer Distance
  - Endgame Draw-Scaling Gates (OCB, OCB+Rooks, Pawnless)

Writes `brain_v7_skel.bsnn` (zero-initialized weights), ready for zero-backprop
closed-form Ridge calibration (`tools/fit_v7.exe`).
"""
import os
import struct


def sq_rf(r: int, f: int) -> int:
    return r * 8 + f


def build_v7_skeleton(out_path: str):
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

    # Subgraph 0 temporaries
    S0_WFN, S0_BFS, S0_WFS, S0_BFN = 20, 21, 22, 23
    S0_WSPAN, S0_BSPAN = 24, 25
    S0_WFILE, S0_BFILE = 26, 27
    S0_WDOUB, S0_BDOUB, S0_WISO, S0_BISO = 28, 29, 30, 31
    S0_WSUPP, S0_BSUPP, S0_WPHAL, S0_BPHAL = 32, 33, 34, 35
    S0_WBACK, S0_BBACK, S0_WCONP, S0_BCONP = 36, 37, 38, 39
    S0_T0, S0_T1, S0_ALL1 = 40, 41, 42

    # Constants
    center4_mask = (1 << sq_rf(3, 3)) | (1 << sq_rf(3, 4)) | (1 << sq_rf(4, 3)) | (1 << sq_rf(4, 4))
    space_w_mask = sum(1 << sq_rf(r, f) for r in (1, 2, 3) for f in (2, 3, 4, 5))
    space_b_mask = sum(1 << sq_rf(r, f) for r in (4, 5, 6) for f in (2, 3, 4, 5))
    outpost_w_ranks = sum(1 << sq_rf(r, f) for r in (3, 4, 5) for f in range(1, 7))
    outpost_b_ranks = sum(1 << sq_rf(r, f) for r in (2, 3, 4) for f in range(1, 7))
    consts = [0, 0xFFFFFFFFFFFFFFFF, center4_mask, space_w_mask, space_b_mask, outpost_w_ranks, outpost_b_ranks]

    # Allocate feature indices per output bucket
    next_feat = 0

    def alloc(n: int) -> int:
        nonlocal next_feat
        o = next_feat
        next_feat += n
        return o

    off_halfkp   = alloc(32 * 10 * 64)  # 20,480
    off_kk       = alloc(32 * 64)       #  2,048
    off_pairwise = alloc(40)            #     40 (15 own-own + 25 own-enemy -> actually 20 own-enemy since i!=j!)
    # Check pairwise count: 15 own-own (i<=j) + 20 own-enemy (i!=j) = 35! (Reserve 40 for clean padding)
    off_flags    = alloc(3)             #      3 (castling K, castling Q, tempo)
    off_bias     = alloc(1)             #      1

    # ---- SUBGRAPH 0 (Cached on (WP, BP)) ----
    sub0_out_planes = [W_PATK, B_PATK, W_PASSERS, B_PASSERS, W_OUTPOST_SQ, B_OUTPOST_SQ,
                       W_NO_PAWN_FILE, B_NO_PAWN_FILE, OPEN_FILES, W_BEHIND_P, B_BEHIND_P]
    sub0_ops = []

    def emit0(op, dst, a, b=0):
        sub0_ops.append((op, dst, a, b))

    emit0(BNN_CONST, S0_ALL1, 1, 0)
    emit0(BNN_CONV_MOORE, W_PATK, WP, 0x30)
    emit0(BNN_CONV_MOORE, B_PATK, BP, 0xC0)

    emit0(PROP_N, S0_WFN, WP, S0_ALL1); emit0(PROP_S, S0_WFS, WP, S0_ALL1)
    emit0(PROP_S, S0_BFS, BP, S0_ALL1); emit0(PROP_N, S0_BFN, BP, S0_ALL1)
    emit0(BNN_OR, W_BEHIND_P, S0_WFS, S0_WFS)
    emit0(BNN_OR, B_BEHIND_P, S0_BFN, S0_BFN)

    emit0(BNN_OR, S0_T0, WP, S0_WFN); emit0(BNN_OR, S0_WFILE, S0_T0, S0_WFS)
    emit0(BNN_OR, S0_T0, BP, S0_BFN); emit0(BNN_OR, S0_BFILE, S0_T0, S0_BFS)
    emit0(BNN_NOT, W_NO_PAWN_FILE, S0_WFILE, 0)
    emit0(BNN_NOT, B_NO_PAWN_FILE, S0_BFILE, 0)
    emit0(BNN_AND, OPEN_FILES, W_NO_PAWN_FILE, B_NO_PAWN_FILE)

    emit0(BNN_CONV_MOORE, S0_BSPAN, S0_BFS, 0x0C); emit0(BNN_OR, S0_BSPAN, S0_BSPAN, S0_BFS)
    emit0(BNN_OR, S0_T0, S0_BSPAN, S0_WFS); emit0(BNN_ANDNOT, W_PASSERS, WP, S0_T0)
    emit0(BNN_CONST, S0_T0, 5, 0)
    emit0(BNN_ANDNOT, W_OUTPOST_SQ, W_PATK, S0_BSPAN); emit0(BNN_AND, W_OUTPOST_SQ, W_OUTPOST_SQ, S0_T0)

    emit0(BNN_CONV_MOORE, S0_WSPAN, S0_WFN, 0x0C); emit0(BNN_OR, S0_WSPAN, S0_WSPAN, S0_WFN)
    emit0(BNN_OR, S0_T0, S0_WSPAN, S0_BFN); emit0(BNN_ANDNOT, B_PASSERS, BP, S0_T0)
    emit0(BNN_CONST, S0_T0, 6, 0)
    emit0(BNN_ANDNOT, B_OUTPOST_SQ, B_PATK, S0_WSPAN); emit0(BNN_AND, B_OUTPOST_SQ, B_OUTPOST_SQ, S0_T0)

    emit0(BNN_AND, S0_WDOUB, WP, S0_WFN)
    emit0(BNN_AND, S0_BDOUB, BP, S0_BFS)

    emit0(BNN_CONV_MOORE, S0_T0, S0_WFILE, 0x0C); emit0(BNN_ANDNOT, S0_WISO, WP, S0_T0)
    emit0(BNN_CONV_MOORE, S0_T0, S0_BFILE, 0x0C); emit0(BNN_ANDNOT, S0_BISO, BP, S0_T0)

    emit0(BNN_AND, S0_WSUPP, WP, W_PATK)
    emit0(BNN_AND, S0_BSUPP, BP, B_PATK)

    emit0(BNN_SHIFT, S0_T0, WP, 2); emit0(BNN_AND, S0_WPHAL, WP, S0_T0)
    emit0(BNN_SHIFT, S0_T0, BP, 2); emit0(BNN_AND, S0_BPHAL, BP, S0_T0)

    emit0(BNN_OR, S0_T0, WP, S0_WFN); emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C)
    emit0(BNN_ANDNOT, S0_T1, B_PATK, W_PATK); emit0(BNN_SHIFT, S0_T1, S0_T1, 1)
    emit0(BNN_ANDNOT, S0_WBACK, WP, S0_T0); emit0(BNN_AND, S0_WBACK, S0_WBACK, S0_T1)

    emit0(BNN_OR, S0_T0, BP, S0_BFS); emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C)
    emit0(BNN_ANDNOT, S0_T1, W_PATK, B_PATK); emit0(BNN_SHIFT, S0_T1, S0_T1, 0)
    emit0(BNN_ANDNOT, S0_BBACK, BP, S0_T0); emit0(BNN_AND, S0_BBACK, S0_BBACK, S0_T1)

    emit0(BNN_CONV_MOORE, S0_T0, W_PASSERS, 0x03); emit0(BNN_OR, S0_T0, S0_T0, W_PASSERS)
    emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C); emit0(BNN_AND, S0_WCONP, W_PASSERS, S0_T0)
    emit0(BNN_CONV_MOORE, S0_T0, B_PASSERS, 0x03); emit0(BNN_OR, S0_T0, S0_T0, B_PASSERS)
    emit0(BNN_CONV_MOORE, S0_T0, S0_T0, 0x0C); emit0(BNN_AND, S0_BCONP, B_PASSERS, S0_T0)

    sub0_readouts = [
        (S0_WDOUB, S0_WDOUB, S0_BDOUB, S0_BDOUB, 0, alloc(1)),
        (S0_WISO,  S0_WISO,  S0_BISO,  S0_BISO,  0, alloc(1)),
        (S0_WBACK, S0_WBACK, S0_BBACK, S0_BBACK, 0, alloc(1)),
    ]
    sub0_rank_readouts = [
        # (pa_pos, pb_pos, pa_neg, pb_neg, flip_neg, mode[0=rank8, 1=sq64], feat_offset)
        (W_PASSERS, W_PASSERS, B_PASSERS, B_PASSERS, 56, 1, alloc(64)),  # exact square-specific passers!
        (W_PASSERS, W_PATK,    B_PASSERS, B_PATK,    56, 0, alloc(8)),   # protected passers by rank
        (S0_WCONP,  S0_WCONP,  S0_BCONP,  S0_BCONP,  56, 0, alloc(8)),   # connected passers by rank
        (S0_WSUPP,  S0_WSUPP,  S0_BSUPP,  S0_BSUPP,  56, 0, alloc(8)),   # supported pawns by rank
        (S0_WPHAL,  S0_WPHAL,  S0_BPHAL,  S0_BPHAL,  56, 0, alloc(8)),   # phalanx pawns by rank
        (S0_WISO,   S0_WISO,   S0_BISO,   S0_BISO,   56, 0, alloc(8)),   # isolated pawns by rank
    ]

    # ---- SUBGRAPH 1 (Multi-Pass Relational Binary Conv) ----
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
    W_B_MASK, B_B_MASK = 78, 79  # Keep EMPTY|WQ and EMPTY|BQ for per-instance InstLut!
    # Wait: need scratch T0! Let's compute W_B_MASK/B_B_MASK cleanly using W_K_RRAYS/B_K_RRAYS after checks!
    T0, T1 = 78, 79

    sub1_ops = []

    def emit1(op, dst, a, b=0):
        sub1_ops.append((op, dst, a, b))

    emit1(BNN_OR, W_MAJORS, WR, WQ)
    emit1(BNN_OR, T0, WN, WB); emit1(BNN_OR, W_NONPAWN, T0, W_MAJORS)
    emit1(BNN_OR, W_OCC, WP, WK); emit1(BNN_OR_ACC, W_OCC, W_NONPAWN, W_NONPAWN)

    emit1(BNN_OR, B_MAJORS, BR, BQ)
    emit1(BNN_OR, T0, BN, BB); emit1(BNN_OR, B_NONPAWN, T0, B_MAJORS)
    emit1(BNN_OR, B_OCC, BP, BK); emit1(BNN_OR_ACC, B_OCC, B_NONPAWN, B_NONPAWN)

    emit1(BNN_OR, T0, W_OCC, B_OCC)
    emit1(BNN_NOT, EMPTY, T0, 0)

    emit1(BNN_CONV_L2,    W_NATK, WN, 0xFF)
    emit1(BNN_CONV_L2,    B_NATK, BN, 0xFF)
    emit1(BNN_CONV_MOORE, W_KATK, WK, 0xFF)
    emit1(BNN_CONV_MOORE, B_KATK, BK, 0xFF)

    emit1(BNN_OR, T0, EMPTY, WQ);       emit1(BNN_PROP_DIAG, W_BATK, WB, T0)
    emit1(BNN_OR, T0, EMPTY, BQ);       emit1(BNN_PROP_DIAG, B_BATK, BB, T0)
    emit1(BNN_OR, T0, EMPTY, W_MAJORS); emit1(BNN_PROP_ORTH, W_RATK, WR, T0)
    emit1(BNN_OR, T0, EMPTY, B_MAJORS); emit1(BNN_PROP_ORTH, B_RATK, BR, T0)
    emit1(BNN_PROP_ALL8,  W_QATK, WQ, EMPTY)
    emit1(BNN_PROP_ALL8,  B_QATK, BQ, EMPTY)

    emit1(BNN_OR, W_MIN_ATK, W_NATK, W_BATK)
    emit1(BNN_OR, B_MIN_ATK, B_NATK, B_BATK)

    emit1(BNN_OR, W_DEF_NO_K, W_PATK, W_PATK); emit1(BNN_CONST, W_ATK2, 0, 0)
    emit1(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_NATK)
    emit1(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_BATK)
    emit1(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_RATK)
    emit1(BNN_HALF_ADD, W_ATK2, W_DEF_NO_K, W_QATK)
    emit1(BNN_OR, W_ALL_ATK, W_DEF_NO_K, W_KATK)

    emit1(BNN_OR, B_DEF_NO_K, B_PATK, B_PATK); emit1(BNN_CONST, B_ATK2, 0, 0)
    emit1(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_NATK)
    emit1(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_BATK)
    emit1(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_RATK)
    emit1(BNN_HALF_ADD, B_ATK2, B_DEF_NO_K, B_QATK)
    emit1(BNN_OR, B_ALL_ATK, B_DEF_NO_K, B_KATK)

    emit1(BNN_OR, T0, W_OCC, B_PATK); emit1(BNN_NOT, W_SAFE_M, T0, 0)
    emit1(BNN_OR, T0, B_OCC, W_PATK); emit1(BNN_NOT, B_SAFE_M, T0, 0)
    emit1(BNN_OR, T0, B_MIN_ATK, B_RATK); emit1(BNN_ANDNOT, W_SAFE_Q, W_SAFE_M, T0)
    emit1(BNN_OR, T0, W_MIN_ATK, W_RATK); emit1(BNN_ANDNOT, B_SAFE_Q, B_SAFE_M, T0)

    emit1(BNN_OR, W_KRING, W_KATK, WK); emit1(BNN_SHIFT, T0, W_KATK, 0); emit1(BNN_OR, W_KRING, W_KRING, T0)
    emit1(BNN_OR, B_KRING, B_KATK, BK); emit1(BNN_SHIFT, T0, B_KATK, 1); emit1(BNN_OR, B_KRING, B_KRING, T0)
    emit1(BNN_ANDNOT, W_KRING_WEAK, W_KRING, W_DEF_NO_K)
    emit1(BNN_ANDNOT, B_KRING_WEAK, B_KRING, B_DEF_NO_K)

    emit1(BNN_PROP_ORTH, W_K_RRAYS, WK, EMPTY)
    emit1(BNN_PROP_DIAG, W_K_BRAYS, WK, EMPTY)
    emit1(BNN_CONV_L2,   W_K_NCHK,  WK, 0xFF)
    emit1(BNN_PROP_ORTH, B_K_RRAYS, BK, EMPTY)
    emit1(BNN_PROP_DIAG, B_K_BRAYS, BK, EMPTY)
    emit1(BNN_CONV_L2,   B_K_NCHK,  BK, 0xFF)

    emit1(BNN_OR, T0, W_OCC, B_ALL_ATK); emit1(BNN_NOT, W_SAFE_CHK, T0, 0)
    emit1(BNN_OR, T0, B_OCC, W_ALL_ATK); emit1(BNN_NOT, B_SAFE_CHK, T0, 0)

    emit1(BNN_AND, W_SR_CHK, B_K_RRAYS, W_SAFE_CHK)
    emit1(BNN_AND, B_SR_CHK, W_K_RRAYS, B_SAFE_CHK)
    emit1(BNN_AND, W_SB_CHK, B_K_BRAYS, W_SAFE_CHK)
    emit1(BNN_AND, B_SB_CHK, W_K_BRAYS, B_SAFE_CHK)
    emit1(BNN_AND, W_SN_CHK, B_K_NCHK,  W_SAFE_CHK)
    emit1(BNN_AND, B_SN_CHK, W_K_NCHK,  B_SAFE_CHK)

    emit1(BNN_ANDNOT, T0, W_ATK2, B_DEF_NO_K); emit1(BNN_ANDNOT, T0, T0, W_OCC)
    emit1(BNN_OR, W_SQ_CHK, W_SAFE_CHK, T0)
    emit1(BNN_OR, T0, B_K_RRAYS, B_K_BRAYS); emit1(BNN_AND, W_SQ_CHK, W_SQ_CHK, T0)

    emit1(BNN_ANDNOT, T0, B_ATK2, W_DEF_NO_K); emit1(BNN_ANDNOT, T0, T0, B_OCC)
    emit1(BNN_OR, B_SQ_CHK, B_SAFE_CHK, T0)
    emit1(BNN_OR, T0, W_K_RRAYS, W_K_BRAYS); emit1(BNN_AND, B_SQ_CHK, B_SQ_CHK, T0)

    emit1(BNN_SHIFT, W_PASS_STOP, W_PASSERS, 0)
    emit1(BNN_SHIFT, B_PASS_STOP, B_PASSERS, 1)
    emit1(PROP_S, W_PASS_RRAY, W_PASSERS, EMPTY)
    emit1(PROP_N, B_PASS_RRAY, B_PASSERS, EMPTY)
    emit1(BNN_CONV_MOORE, W_K2, W_KATK, 0xFF)
    emit1(BNN_CONV_MOORE, B_K2, B_KATK, 0xFF)

    # Reuse now-free K_RRAYS/K_BRAYS/K_NCHK/DEF_NO_K for Hanging, Center4, Space, Free-Passer, Safe Pawn-Push, and X-Ray Masks!
    W_HANG, B_HANG = W_K_RRAYS, B_K_RRAYS
    CENTER4 = W_K_BRAYS
    W_SPACE_SQ, B_SPACE_SQ = B_K_BRAYS, W_K_NCHK
    W_SPACE_P, B_SPACE_P = B_K_NCHK, W_SAFE_CHK
    W_PASS_FREE, B_PASS_FREE = B_SAFE_CHK, T1
    W_PUSH_ATK, B_PUSH_ATK = W_DEF_NO_K, B_DEF_NO_K

    emit1(BNN_AND, T0, W_NONPAWN, B_ALL_ATK); emit1(BNN_ANDNOT, W_HANG, T0, W_ALL_ATK)
    emit1(BNN_AND, T0, B_NONPAWN, W_ALL_ATK); emit1(BNN_ANDNOT, B_HANG, T0, B_ALL_ATK)
    emit1(BNN_CONST, CENTER4, 2, 0)

    emit1(BNN_CONST, T0, 3, 0); emit1(BNN_AND, W_SPACE_SQ, W_SAFE_M, T0); emit1(BNN_AND, W_SPACE_P, W_SPACE_SQ, W_BEHIND_P)
    emit1(BNN_CONST, T0, 4, 0); emit1(BNN_AND, B_SPACE_SQ, B_SAFE_M, T0); emit1(BNN_AND, B_SPACE_P, B_SPACE_SQ, B_BEHIND_P)

    emit1(BNN_AND, T0, W_PASS_STOP, EMPTY); emit1(BNN_ANDNOT, W_PASS_FREE, T0, B_ALL_ATK)
    emit1(BNN_AND, T0, B_PASS_STOP, EMPTY); emit1(BNN_ANDNOT, B_PASS_FREE, T0, W_ALL_ATK)

    emit1(BNN_SHIFT, T0, WP, 0); emit1(BNN_AND, T0, T0, EMPTY); emit1(BNN_ANDNOT, T0, T0, B_PATK)
    emit1(BNN_CONV_MOORE, W_PUSH_ATK, T0, 0x30)
    emit1(BNN_SHIFT, T0, BP, 1); emit1(BNN_AND, T0, T0, EMPTY); emit1(BNN_ANDNOT, T0, T0, W_PATK)
    emit1(BNN_CONV_MOORE, B_PUSH_ATK, T0, 0xC0)

    # Subgraph 1 Symmetric Readouts
    sub1_readouts = [
        (W_SPACE_SQ, W_SPACE_SQ, B_SPACE_SQ, B_SPACE_SQ, 0, alloc(1)),
        (W_SPACE_P,  W_SPACE_P,  B_SPACE_P,  B_SPACE_P,  0, alloc(1)),
        (B_HANG,     B_HANG,     W_HANG,     W_HANG,     0, alloc(1)),
        (B_NONPAWN,  W_PATK,     W_NONPAWN,  B_PATK,     0, alloc(1)),
        (B_NONPAWN,  W_PUSH_ATK, W_NONPAWN,  B_PUSH_ATK, 0, alloc(1)),
        (B_MAJORS,   W_MIN_ATK,  W_MAJORS,   B_MIN_ATK,  0, alloc(1)),
        (BQ,         W_RATK,     WQ,         B_RATK,     0, alloc(1)),
        (WR,         W_NO_PAWN_FILE, BR,     B_NO_PAWN_FILE, 0, alloc(1)),
        (WR,         OPEN_FILES, BR,         OPEN_FILES, 0, alloc(1)),
        (WR,         W_PASS_RRAY, BR,        B_PASS_RRAY, 0, alloc(1)),
        (BR,         W_PASS_RRAY, WR,        B_PASS_RRAY, 0, alloc(1)),
        (W_PASS_FREE, W_PASS_FREE, B_PASS_FREE, B_PASS_FREE, 0, alloc(1)),
        (W_PASS_STOP, W_KATK,    B_PASS_STOP, B_KATK,    0, alloc(1)),
        (W_PASS_STOP, W_K2,      B_PASS_STOP, B_K2,      0, alloc(1)),
        (W_PASS_STOP, B_KATK,    B_PASS_STOP, W_KATK,    0, alloc(1)),
        (W_PASS_STOP, B_K2,      B_PASS_STOP, W_K2,      0, alloc(1)),
        (WN,         W_PATK,     BN,         B_PATK,     0, alloc(1)),
        (WB,         W_PATK,     BB,         B_PATK,     0, alloc(1)),
        (WN,         W_OUTPOST_SQ, BN,       B_OUTPOST_SQ, 0, alloc(1)),
        (WB,         W_OUTPOST_SQ, BB,       B_OUTPOST_SQ, 0, alloc(1)),
        (W_ALL_ATK,  CENTER4,    B_ALL_ATK,  CENTER4,    0, alloc(1)),
        (W_ATK2,     B_NONPAWN,  B_ATK2,     W_NONPAWN,  0, alloc(1)),
    ]

    sub1_rank_readouts = [
        (W_PASS_STOP, B_OCC,     B_PASS_STOP, W_OCC,     56, 0, alloc(8)),  # blocked passers by stop rank!
        (W_PASS_FREE, W_PASS_FREE, B_PASS_FREE, B_PASS_FREE, 56, 0, alloc(8)),  # free passer advance by rank!
    ]

    # Per-Instance Concave LUT Mobility (Knight 0..8, Bishop 0..13, Rook 0..14, Queen 0..27)
    off_mob_n = alloc(9)
    off_mob_b = alloc(14)
    off_mob_r = alloc(15)
    off_mob_q = alloc(28)
    inst_luts = [
        # (piece_plane, mask_plane, safe_plane, conv_type, max_cnt, sign, feat_offset)
        (WN, EMPTY, W_SAFE_M, 0,  8, +1, off_mob_n),
        (BN, EMPTY, B_SAFE_M, 0,  8, -1, off_mob_n),
        (WB, EMPTY, W_SAFE_M, 1, 13, +1, off_mob_b),
        (BB, EMPTY, B_SAFE_M, 1, 13, -1, off_mob_b),
        (WR, EMPTY, W_SAFE_M, 2, 14, +1, off_mob_r),
        (BR, EMPTY, B_SAFE_M, 2, 14, -1, off_mob_r),
        (WQ, EMPTY, W_SAFE_Q, 3, 27, +1, off_mob_q),
        (BQ, EMPTY, B_SAFE_Q, 3, 27, -1, off_mob_q),
    ]

    # Exact Per-File King Shelter & Enemy Pawn Storm (3 files x 8 distances = 24 each, color-symmetric!)
    off_shelter = alloc(24)
    off_storm   = alloc(24)
    shelters = [
        # (sel_plane, tgt_plane, dir, sign, feat_offset)
        (WK, WP, +1, +1, off_shelter),
        (BK, BP, -1, -1, off_shelter),
        (WK, BP, +1, +1, off_storm),
        (BK, WP, -1, -1, off_storm),
    ]

    # 32-Bin Step-Quantized Nonlinear King-Danger LUT (color-symmetric!)
    off_kdanger = alloc(32)
    quant_terms = []
    quant_groups = []

    def add_qg(gate_q, gate_r, sign, bias, scale, num_bins, feat_off, terms):
        ts = len(quant_terms)
        for pa, pb, mode, wt in terms:
            quant_terms.append((pa, pb, mode, float(wt)))
        te = len(quant_terms)
        quant_groups.append((ts, te, gate_q, gate_r, sign, num_bins, float(scale), float(bias), feat_off))

    add_qg(WQ, WR, +1, bias=-1.5, scale=2.0, num_bins=32, feat_off=off_kdanger, terms=[
        (W_NATK, B_KRING,      1, 2.0),
        (W_BATK, B_KRING,      1, 1.8),
        (W_RATK, B_KRING,      1, 2.4),
        (W_QATK, B_KRING,      1, 3.0),
        (W_PATK, B_KRING,      0, 0.8),
        (W_ALL_ATK, B_KRING_WEAK, 0, 0.9),
        (W_ATK2,    B_KRING_WEAK, 0, 1.0),
        (W_NATK, W_SN_CHK,     1, 2.2),
        (W_BATK, W_SB_CHK,     1, 1.8),
        (W_RATK, W_SR_CHK,     1, 2.6),
        (W_QATK, W_SQ_CHK,     1, 3.2),
    ])
    add_qg(BQ, BR, -1, bias=-1.5, scale=2.0, num_bins=32, feat_off=off_kdanger, terms=[
        (B_NATK, W_KRING,      1, 2.0),
        (B_BATK, W_KRING,      1, 1.8),
        (B_RATK, W_KRING,      1, 2.4),
        (B_QATK, W_KRING,      1, 3.0),
        (B_PATK, W_KRING,      0, 0.8),
        (B_ALL_ATK, W_KRING_WEAK, 0, 0.9),
        (B_ATK2,    W_KRING_WEAK, 0, 1.0),
        (B_NATK, B_SN_CHK,     1, 2.2),
        (B_BATK, B_SB_CHK,     1, 1.8),
        (B_RATK, B_SR_CHK,     1, 2.6),
        (B_QATK, B_SQ_CHK,     1, 3.2),
    ])

    draw_gates = [
        (0, 0.45),  # Pure OCB -> 0.55x
        (1, 0.22),  # OCB + equal rooks -> 0.78x
        (2, 0.42),  # Pawnless non-mopup -> 0.58x
    ]

    # Mirrored King Bucket Maps (32 buckets: r * 4 + min(f, 7 - f))
    kmap_a, kflip_a, kmap_b, kflip_b = [], [], [], []
    for sq in range(64):
        r, f = divmod(sq, 8)
        mf = f if f < 4 else (7 - f)
        kmap_a.append(r * 4 + mf)
        kflip_a.append(0 if f < 4 else 7)
        kmap_b.append((7 - r) * 4 + mf)
        kflip_b.append(56 ^ (0 if f < 4 else 7))

    feats_per_bucket = next_feat
    total_weights = 8 * feats_per_bucket

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BSNN")
        f.write(struct.pack("<III", 7, 773, feats_per_bucket))
        f.write(struct.pack("<BBBB", WK, BK, WP, BP))
        f.write(bytes(kmap_a))
        f.write(bytes(kflip_a))
        f.write(bytes(kmap_b))
        f.write(bytes(kflip_b))
        f.write(struct.pack("<IIIII", off_halfkp, off_kk, off_pairwise, off_flags, off_bias))
        f.write(struct.pack("<13I",
                            len(consts), len(sub0_out_planes), len(sub0_ops),
                            len(sub0_readouts), len(sub0_rank_readouts),
                            len(sub1_ops), len(sub1_readouts), len(sub1_rank_readouts),
                            len(inst_luts), len(shelters), len(quant_terms),
                            len(quant_groups), len(draw_gates)))
        for c in consts:
            f.write(struct.pack("<Q", c))
        f.write(bytes(sub0_out_planes))
        for op, dst, a, b in sub0_ops:
            f.write(struct.pack("<BBBB", op, dst, a, b))
        for pa1, pb1, pa2, pb2, mode, fo in sub0_readouts:
            f.write(struct.pack("<BBBBBBH", pa1, pb1, pa2, pb2, mode, 0, fo))
        for pa1, pb1, pa2, pb2, fn, mode, fo in sub0_rank_readouts:
            f.write(struct.pack("<BBBBBBH", pa1, pb1, pa2, pb2, fn, mode, fo))
        for op, dst, a, b in sub1_ops:
            f.write(struct.pack("<BBBB", op, dst, a, b))
        for pa1, pb1, pa2, pb2, mode, fo in sub1_readouts:
            f.write(struct.pack("<BBBBBBH", pa1, pb1, pa2, pb2, mode, 0, fo))
        for pa1, pb1, pa2, pb2, fn, mode, fo in sub1_rank_readouts:
            f.write(struct.pack("<BBBBBBH", pa1, pb1, pa2, pb2, fn, mode, fo))
        for pp, mp, sp, ct, mc, sg, fo in inst_luts:
            f.write(struct.pack("<BBBBBbH", pp, mp, sp, ct, mc, sg, fo))
        for sel, tgt, d, sg, fo in shelters:
            f.write(struct.pack("<BBbbHH", sel, tgt, d, sg, fo, 0))
        for pa, pb, mode, wt in quant_terms:
            f.write(struct.pack("<BBBBf", pa, pb, mode, 0, wt))
        for ts, te, gq, gr, sg, nb, sc, bi, fo in quant_groups:
            f.write(struct.pack("<HHBBbBffHH", ts, te, gq, gr, sg, nb, sc, bi, fo, 0))
        for kind, damp in draw_gates:
            f.write(struct.pack("<BBBBf", kind, 0, 0, 0, damp))
        # Zero-initialized int16 weights
        f.write(b"\x00\x00" * total_weights)

    print(f"Built bsnn v7 graph skeleton: {out_path}")
    print(f"  feats_per_bucket: {feats_per_bucket:,} x 8 buckets = {total_weights:,} int16 weights")
    print(f"  sub0_ops: {len(sub0_ops)}, sub1_ops: {len(sub1_ops)}, inst_luts: {len(inst_luts)}, shelters: {len(shelters)}")
    print(f"  file_bytes: {os.path.getsize(out_path):,} bytes ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    build_v7_skeleton(os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain_v7_skel.bsnn"))
