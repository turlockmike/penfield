# Penfield (`BrainSurgeryNN`) Chess Engine

A UCI chess engine powered by a **100% zero-backpropagation Neural Network** — **zero gradient descent, zero autograd, zero PyTorch**. All chess knowledge lives inside the serialized weight/graph file (`brain.bsnn`), while the C++ inference runtime ([src/nn.hpp](src/nn.hpp), [src/nn_v7.hpp](src/nn_v7.hpp), [src/nn_v8.hpp](src/nn_v8.hpp)) contains zero chess rules, zero piece-square tables, and zero hand-coded chess heuristics.

## Architecture (`bsnn v9` / Penfield 13.0 — **776 KB**)
- **100% Generic C++ NN Runtime (`src/nn.hpp`, `src/nn_v8.hpp`)**: Takes only the raw 773-dim binary board input (`768` piece-square bits + `4` castling bits + `1` side-to-move bit) and executes the serialized `bsnn v9` computation graph (**776 KB**).
- **Stage 1 (~107 ns full, ~2 ns Early-Exit, 16 Structural Regimes = `QueensOn/Off × 8 piece-count buckets`)**:
  - **Lazy Incremental 16-Bucket AVX2 `HalfKP-32` Accumulator**: Transposed `int16[20480][16]` rows accumulated incrementally into `int32[16]` AVX2 registers on make/unmake (~2 ns update, ~0.5 ns leaf readout, bit-exact verified on `--perft`).
  - **Exact King-King Geometry (`32 × 64`)** + **40-Term Quadratic Material Imbalance** + **Endgame Draw-Scaling Gates**.
  - **90%-Cached Subgraph 0 (Pure 1-Bit Binary Conv Pawn Network)**: Lazy single-bucket 4096-entry exact-key pawn cache computing passers, outposts, open/semi-open files, behind-pawn masks, and spatial pawn readouts.
  - **Single-Pass BMI2 PEXT 8×8 Ray/L2/Moore Propagation**: Per-instance concave mobility LUTs, L1-tiny bitboard-parallel threat/STM tables (`5×16` + `5×8` = 240 B/bucket), Attacker-Victim-Defended-STM matrix, symmetric per-column shelter/storm, and fast synergy readouts.
  - **Fitted with Zero Backpropagation (`tools/fit_v8.cpp`)**: Exact coupled 16-regime weighted Normal Equations `(A^T W A + R) w = A^T W y` via 2-round Huber-IRLS Jacobi-Preconditioned Conjugate Gradient on **12M quiet positions** (exact `0.0000 cp` color-flip parity).
- **Stage 2 — Color-Symmetric AVX2 FMA Bilinear + `SCReLU` Nonlinear Head (`tools/fit_v9_bilin.cpp`)**:
  - **4 Regimes × 48×48 Exact Bilinear + `SCReLU` Layer** (`(z_A + z_B)^T W (z_A - z_B) + w_lin·(z_A - z_B) + w_scr·(SCReLU(z_A) - SCReLU(z_B))`, 38.4 KB L1-resident, branchless 2-row unrolled AVX2 FMA, exact `0.0000 cp` color-flip parity).
  - Operates on 48 perspective signals: 7 decomposed Stage-1 sub-evals, exact BMI2 PEXT king-pins, safe checks, king-zone attack counts & weak squares, pawn shelter/storm, hanging & attacked-by-lesser material, passed-pawn king-race distances, OCB, and pawnless gates.
  - Fitted via 2-round Huber-IRLS Conjugate Gradient Normal Equations on **5M quiet positions**, cutting held-out `val.binpack` (50k quiet positions) **All MAE from `138.22 → 120.11 cp` (`-18.11 cp`)** and **Close (`<=300 cp`) MAE from `67.92 → 59.71 cp` (`-8.21 cp`; `NoQ_EG: 73.55 → 42.56 cp`)**.
- **Search (`src/search.hpp`, `src/board.hpp`)**:
  - Persistent Lazy SMP worker thread pool with warm per-worker `Sub0` pawn caches, `depth²` move-vote aggregation, and 3-way helper LMR diversity (**`+207 Elo` verified scaling from 1T → 8T**).
  - Full 64-bit Lockless XOR 4-bucket TT, 16K per-thread Zobrist EvalCache, 6-table Static Eval Correction History (`pawn`, `nonpawn W/B`, `minor`, `major`, `prev`, `cont`), Threat-Indexed Quiet History `[2][64][64][2][2]`, 1/2/4/6-ply Continuation History, Low-Ply History, Eval-Delta Prior-Move History, Capture History, ProbCut, NMP + zugzwang verification, Singular/Double/Negative Extensions + Multi-Cut, calibrated Stockfish-style LMR, Node-TM time management, and 20 UCI-tunable SPSA search parameters (`tools/spsa_search.py`).

## Build & Verify
```bash
# 1. Fast dev build
g++ -O3 -std=c++20 -march=native -mbmi2 -mavx2 -mfma -fno-exceptions -fno-rtti -lpthread src/main.cpp -o brain_chess.exe
./brain_chess.exe --perft
./brain_chess.exe --bench

# 2. Release PGO + LTO build
g++ -O3 -std=c++20 -march=native -mtune=native -mbmi2 -mavx2 -mfma -fno-exceptions -fno-rtti -fprofile-generate=pgo_tmp src/main.cpp -o brain_chess.exe -lpthread
./brain_chess.exe --bench
g++ -O3 -std=c++20 -march=native -mtune=native -mbmi2 -mavx2 -mfma -fno-exceptions -fno-rtti -flto=auto -fprofile-use=pgo_tmp -fprofile-correction src/main.cpp -o brain_chess.exe -lpthread

# 3. Zero-Backprop Two-Stage Training (requires train.binpack / val.binpack + nnue-pytorch binpack.h)
python build_v7_graph.py
g++ -O3 -std=c++20 -march=native -mbmi2 -mavx2 -mfma -I/path/to/binpack/lib tools/fit_v8.cpp -o tools/fit_v8.exe -lpthread
./tools/fit_v8.exe --compact_th --n_train 12000000 --stride 1 --trees 0 --wdl_blend 0.08 --out brain_s1.bsnn
g++ -O3 -std=c++20 -march=native -mbmi2 -mavx2 -mfma -I/path/to/binpack/lib tools/fit_v9_bilin.cpp -o tools/fit_v9_bilin.exe -lpthread
./tools/fit_v9_bilin.exe --in brain_s1.bsnn --n_train 5000000 --stride 2 --out brain.bsnn
```

## Verified Progression (`fastchess`, `UHO_Lichess_4852_v1.epd`, Ryzen 7 9800X3D)

| Version | Key Changes | 1T vs Weiss 2.0 (~3210 CCRL, `2+0.04s`) | Multi-Thread / Self-Play Highlights | Est. CCRL |
| :--- | :--- | :--- | :--- | :---: |
| **v7.0** (`69b8ad6`) | Hand-wired `bsnn v6` (54.6 KB) | `3.0 / 60` (`-511.5 Elo`) | `11.5 / 20` vs SF 3000 (`6+0.1s`, 8T) | ~2700 (1T) |
| **v7.3** | QSearch check-exemption fix, `tt_pv`, `corrhist` | `8.5 / 60` (`-313.0 Elo`) | `+88.7 Elo` (`v7.2 vs v7.1`) | ~2897 (1T) |
| **v8.0** | `bsnn v7` (`HalfKP-32 × 8`), zero-BP CG Ridge (2M pos) | `11.5 / 60` (`-250.0 Elo`) | `+88.7 Elo` vs v7.3 (LOS `99.92%`) | ~2960 (1T) |
| **v8.2** | BMI2 PEXT 2D rays, EvalCache, ThreatHist, 6-ply ContHist, scale calibration | `16.5 / 60` (`-168.4 Elo`) | `+82 Elo` vs v8.0 vs Weiss | ~3042 (1T) |
| **v9.4** | `bsnn v8` (16 regimes, 8M pos, endgame TB-win fix, 2-fold rep fix, lazy Sub0) | `18.0 / 60` (`-147.2 Elo`) | `+74.1 Elo` vs v9.3 (LOS `99.90%`) | ~3085 (1T) |
| **v11.1** | **`bsnn v9` Stage-2 48×48 AVX2 Bilinear + `SCReLU`**, persistent SMP pool | `22.0 / 60` (`-94.9 Elo`) | **`+67.0 Elo`** vs v10.1 (`59.5/100`, LOS `98.75%`) | ~3115 (1T) |
| **v12.1** | **Incremental 16-bucket AVX2 `HalfKP-32`**, L1-tiny threats (`240 B/bucket`), 4 search bug fixes + calibrated LMR/NMP | `25.5 / 60` (`-52.5 Elo`) | `+21.0 Elo` (`v12.0 vs v11.1`) + **`+38.4 Elo`** (`v12.1 vs v12.0`, LOS `96.17%`); **8T vs 1T = `+207 Elo`** (`23.0/30`, LOS `100%`) | ~3158 (1T) |
| **v13.0** | **12M Stage-1 + 5M Stage-2 Bilinear** (`776 KB`), Eval-Delta History, Check-Ext cap, `depth²` SMP voting, Node-TM | **`25.0 / 60`** (`50.5 / 120` combined = `42.1%`, `-55.5 Elo`) | **8T vs Weiss 2.0 (1T): `21.5 / 30` (`71.7%`, `+161.3 Elo`, LOS `100%`)**; **8T vs SF19 `UCI_Elo=3190`: `9.0 / 20` (`8W 10L 2D`)**; 8T vs Berserk 14 (1T, ~3620): `3.5 / 30` | **~3155 (1T)** / **~3371 (8T)** |
