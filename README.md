# Penfield (`BrainSurgeryNN`) Chess Engine

A UCI chess engine powered by a **100% zero-backpropagation Neural Network** — **zero gradient descent, zero autograd, zero PyTorch**. All chess knowledge lives inside the serialized weight/graph file (`brain.bsnn`), while the C++ inference runtime ([src/nn.hpp](src/nn.hpp), [src/nn_v7.hpp](src/nn_v7.hpp), [src/nn_v8.hpp](src/nn_v8.hpp)) contains zero chess rules, zero piece-square tables, and zero hand-coded chess heuristics.

## Architecture (`bsnn v12` / Penfield 17.2 — **1.81 MB**)
- **100% Generic C++ NN Runtime (`src/nn.hpp`, `src/nn_v8.hpp`)**: Takes only the raw 773-dim binary board input (`768` piece-square bits + `4` castling bits + `1` side-to-move bit) and executes the serialized `bsnn v12` computation graph (**1.81 MB**, exact `0.0000 cp` color-flip parity on both score and doubt).
- **Stage 1 — 32 Structural Regimes (Lazy Incremental AVX-512 `HalfKP-32` + 1,510 Nonlinear LUTs)**:
  - **32 Regimes**: `QueensOn` splits opposite-wing (`|ka_f - kb_f| >= 3`) vs same-wing kings × 8 piece-count buckets; `QueensOff` splits pawns-on-both-wings vs single-wing × 8 piece-count buckets.
  - **Lazy Incremental 32-Bucket AVX-512 `HalfKP-32` Accumulator**: Transposed 64-byte-aligned `int16[20480][32]` rows accumulated into two ZMM `int32[32]` registers on make/unmake (~2 ns update, ~0.5 ns leaf readout, bit-exact verified on `--perft`).
  - **Exact King-King Geometry (`32 × 64`)** + **40-Term Quadratic Material Imbalance** + **Endgame Draw-Scaling Gates**.
  - **90%-Cached Subgraph 0 (Pure 1-Bit Binary Conv Pawn Network)**: Lazy single-bucket 4096-entry exact-key pawn cache computing passers, outposts, open/semi-open files, behind-pawn masks, and spatial pawn readouts.
  - **Single-Pass BMI2 PEXT 8×8 Ray/L2/Moore Propagation**: Concave per-piece mobility LUTs, L1-tiny bitboard-parallel threats (`5×16` + `5×8`), Attacker-Victim-Defended-STM matrix, direct integer shelter/storm, fast synergy readouts, plus **1,510 L1-tiny Nonlinear Stage-1 LUTs** (32-level King-Attack × `hasQ`, 2D King-Attack × Shelter, Passed-Pawn `Rank × OwnKDist × EnemyKDist`, Piece × EnemyKDist, Threat-Gated Piece-Rank, Piece × PawnCount, Bishop-Color Blockage, Phalanx/Protected Pawns, Pins/Batteries/Unstoppable Passers).
  - **Fitted with Zero Backpropagation (`tools/fit_v8.cpp`)**: Exact coupled 32-regime weighted Normal Equations `(A^T W A + R) w = A^T W y` via 2-round Huber-IRLS Jacobi-Preconditioned Conjugate Gradient on **9M quiet positions**.
- **Stage 2 — 8-Regime AVX-512 Bilinear + `SCReLU` + Interleaved `PS × Ctx16` Tensor + 24-ch AVX-512BW Spatial Attack Map + Cholesky `Doubt` Head (`tools/fit_v12_stage2.cpp`)**:
  - **Block A (`56 × 56` Color-Symmetric AVX-512 Bilinear + `SCReLU`)**: 8 structural regimes (splitting middlegame by piece count & opposite-wing kings), smooth odd-bounded `sqsh` inputs on decomposed Stage-1 sub-evals (eliminating high-material quadratic sign-inversion), plus 8 bitboard exchange-verdict & fork/tension signals (`top1`, `top2`, `stm ? top1 : top2`, `even_exch`, `ptens`, `opp_q`, `opp_maj`, `overloaded`).
  - **Block B (Interleaved L1D-Resident `PS × Ctx16` Spatial-Context Tensor)**: `8` regimes × `384 × {own[16], opp[16]}` (`int16` scale=32, 24 KB/regime — one 64-byte ZMM load + one `vpaddw` per piece!), modulating every piece-square by 16 bounded tactical/king-safety/structural context signals.
  - **Block C (24-Channel 64-Square Spatial Attack & King-Zone Control Map)**: `8` regimes × `24 × 64` (`int16` scale=32, 3 KB/regime) evaluated in ~2 ns via `bswap64` + AVX-512BW `_mm512_mask_add_epi16` / `_mm512_mask_sub_epi16` (zero loops, zero branches).
  - **Block D (Closed-Form `113 × 113` Cholesky Color-Symmetric `Doubt` Head)**: Predicts expected static-eval uncertainty `doubt(s, |d|) ∈ [15, 220]` per regime (exact `0.0000 cp` color-flip parity, 7×–14× Q1→Q4 MAE separation), wired into `EvalCacheEntry`, LMR, QSearch futility, and threat-answer LMP guards.
  - **Fitted with Zero Backpropagation (`tools/fit_v12_stage2.cpp`)**: 3-Pass Exact Block-Gauss-Seidel Alternating Huber-IRLS CG Normal Equations + Cholesky on **6.5M quiet positions**, cutting held-out `val.binpack` (100k quiet positions) **All MAE to `116.92 cp`** and **Close (`<=300 cp`) MAE to `57.38 cp`** (`NoQ_EG: 41.41`, `NoQ_MG: 58.10`, `Q_EG: 66.48`, `Q_MG: 63.43`), with **0.00 cp quantization loss** and **`1.96M nps` (`33,315` nodes in `17 ms` on `--bench`)**.
- **Search (`src/search.hpp`, `src/board.hpp`)**:
  - Persistent Lazy SMP worker thread pool (`10.6M nps` at 8T, `14.9M nps` at 12T, `18.3M nps` at 16T on Ryzen 7 9800X3D) with warm per-worker `Sub0` pawn caches, `depth²` move-vote aggregation, and 3-way helper LMR diversity.
  - Full 64-bit Lockless XOR 4-bucket TT, 16K per-thread Zobrist Eval+Doubt Cache, 6-table Static Eval Correction History, Threat-Indexed Quiet History, 1/2/4/6-ply Continuation History, Low-Ply History, Eval-Delta History, Capture History, Skipped-Answers-to-Threats ordering & LMP guard, Doubt-modulated LMR/QSearch, ProbCut, NMP + zugzwang verification, Singular/Double/Negative Extensions + Multi-Cut, Node-TM, and 34 UCI-tunable SPSA parameters (`tools/spsa_search.py`, calibrated via 4,000 paired games).

## Build & Verify
```bash
# 1. Fast dev build
g++ -O3 -std=c++20 -march=native -Isrc src/main.cpp -o brain_chess.exe -lpthread
./brain_chess.exe --perft
./brain_chess.exe --bench

# 2. Release PGO + LTO build
g++ -O3 -std=c++20 -march=native -flto=auto -fprofile-generate -Isrc src/main.cpp -o brain_chess.exe -lpthread
./brain_chess.exe --bench
g++ -O3 -std=c++20 -march=native -flto=auto -fprofile-use -fprofile-correction -Isrc src/main.cpp -o brain_chess.exe -lpthread

# 3. Zero-Backprop Two-Stage Training (requires train.binpack / val.binpack + nnue-pytorch binpack.h)
g++ -O3 -std=c++20 -march=native -Isrc tools/fit_v8.cpp -o tools/fit_v8.exe -lpthread
./tools/fit_v8.exe --compact_th --v11 --n_train 9000000 --stride 2 --trees 0 --wdl_blend 0.08 --out brain_s1.bsnn
g++ -O3 -std=c++20 -march=native -Isrc tools/fit_v12_stage2.cpp -o tools/fit_v12_stage2.exe -lpthread
./tools/fit_v12_stage2.exe --in brain_s1.bsnn --n_train 6500000 --stride 2 --out brain.bsnn
```

## Verified Progression (`fastchess`, `UHO_Lichess_4852_v1.epd`, Ryzen 7 9800X3D)

| Version | Key Changes | 1T vs Weiss 2.0 (~3210 CCRL, `2+0.04s`) | Self-Play / Multi-Thread External Benchmarks | Est. CCRL |
| :--- | :--- | :--- | :--- | :---: |
| **v7.0** (`69b8ad6`) | Hand-wired `bsnn v6` (54.6 KB) | `3.0 / 60` (`-511.5 Elo`) | `11.5 / 20` vs SF 3000 (`6+0.1s`, 8T) | ~2700 (1T) |
| **v8.0** | `bsnn v7` (`HalfKP-32 × 8`), zero-BP CG Ridge (2M pos) | `11.5 / 60` (`-250.0 Elo`) | `+88.7 Elo` vs v7.3 (LOS `99.92%`) | ~2960 (1T) |
| **v9.4** | `bsnn v8` (16 regimes, 8M pos, lazy Sub0) | `18.0 / 60` (`-147.2 Elo`) | `+74.1 Elo` vs v9.3 (LOS `99.90%`) | ~3085 (1T) |
| **v11.1** | `bsnn v9` Stage-2 48×48 AVX2 Bilinear + `SCReLU` | `22.0 / 60` (`-94.9 Elo`) | `+67.0 Elo` vs v10.1 (`59.5/100`, LOS `98.75%`) | ~3115 (1T) |
| **v13.0** (`c29db89`) | 12M Stage-1 + 5M Stage-2 (`776 KB`), incremental `HalfKP-32`, `depth²` SMP | `50.5 / 120` (`42.1%`, `-55.5 Elo`) | 8T vs Weiss 2.0: `21.5 / 30` (`+161 Elo`); 8T vs Stardust v2.0.0: `4.0 / 20` (`-240 Elo`) | ~3155 (1T) / ~3325 (8T) |
| **v14.0** | `bsnn v10` 56-dim AVX-512 Bilinear + Exchange verdicts + Cholesky `Doubt` head | — | **`+45.4 Elo`** vs v13.0 (`56.5 / 100`, LOS `97.8%`) | — |
| **v15.0** | 33-param High-LR SPSA (4,000 games) + `Doubt` LMR/QS + Threat-Retreat | — | **`+59.6 Elo`** vs v14.0 (`58.5 / 100`, LOS `99.1%`) | — |
| **v15.1** | Fixed Stage-2 quadratic sign-inversion (`sqsh` bounds + `base_w >= 0.15` floor) | `26.5 / 60` (`44.2%`, `-40.7 Elo`) | **`+64.4 Elo`** vs v15.0 (`35.5 / 60`, LOS `97.2%`); 8T vs Stardust v2.0.0: `6.0 / 20` (`-147 Elo`) | ~3170 (1T) / ~3420 (8T) |
| **v16.1** | `bsnn v11` 32-regime AVX-512 Stage-1 + 1,510 LUTs + 8-regime Bilinear + L1 speedups | — | **`+13.9 Elo`** (`v16.0` vs `v15.1`, `52.0 / 100`) + `+6.1%` NPS bit-exact speedup | ~3190 (1T) |
| **v17.2** | **`bsnn v12` Interleaved L1D `PS × Ctx16` + 24-ch AVX-512BW Spatial Attack Map** (3-Pass Block-Gauss-Seidel, 6.5M pos, `1.81 MB`, `1.96M nps`) | **`28.0 / 60`** (`46.7%`, `-23.2 Elo`) | **`+49.0 Elo`** vs v16.1 (`57.0 / 100`, `38W 24L 38D`); **12T vs Stardust v2.0.0 (1T, ~3565): `8.5 / 20` (`42.5%`, `5W 8L 7D`, `-52.5 Elo`, 0 double-losses!)**; **12T vs Berserk 14 (1T, ~3750): `4.0 / 20` (`20.0%`, `1W 13L 6D`, `-240 Elo`)** | **~3187 (1T)** / **~3510+ (12T)** |
