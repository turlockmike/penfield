# BrainSurgeryNN Chess Engine

A UCI chess engine whose evaluation function is a **100% hand-wired, zero-backpropagation Neural Network** — every weight, bias, binary convolution graph, and non-differentiable activation is authored directly by hand ("brain surgery") with **zero training data** and **zero gradient descent**.

## Architecture (`bsnn v6` / BrainSurgeryNN 7.0)
- **100% Generic C++ NN Runtime (`src/nn.hpp`)**: Zero chess rules, zero piece-square tables, zero hand-coded chess heuristics. Takes only the raw 773-dim binary board input (`768` piece-square bits + `4` castling bits + `1` side-to-move bit) and executes the serialized computation graph in `brain.bsnn` (**54.6 KB**).
- **Stage-1 Cascaded Early-Exit Head**: 4-neuron fast path (~4 ns) skips the full forward pass when far outside the alpha-beta window, guarded against TT static-eval pollution.
- **Ultra-Lean Incremental Layer 1 Core (`122` neurons, `221 bytes/ply`)**: Dual-precision (`33` `int32` Bank A + `89` `int8` Bank B with AVX2 `_mm256_movemask_epi8` event-driven spiking dispatch) with exact fixed-point CSC updates (bit-exact vs. cold forward pass).
- **90%-Cached Subgraph 0 (Pure 1-Bit Binary Conv Pawn Network)**: Generic 2-plane exact-key memoization cache (4096 entries) computing exact pawn attacks, passed pawns, protected/connected passers, doubled/isolated/backward/phalanx/supported pawns, outpost masks, open/semi-open files, and behind-pawn masks via weighted bit-plane pooling (`BnnWeightedReadout`).
- **Subgraph 1 (Multi-Pass 1-Bit Binary Dilated-Conv Relational Network — 105 fused ops)**:
  - 3-pass Kogge-Stone dilated binary convolutions (`strides 1, 2, 4`) computing exact unobstructed attack planes for all 12 piece types (with X-ray battery transparency).
  - Generic 1-bit carry-save half-adder (`BNN_HALF_ADD`) computing exact multi-attacker maps (`ATK2`).
  - Zero-mean centered safe mobility (`N/B/R/Q`), behind-pawn space, crisp tactical threats, Tarrasch rook-behind-passer, free passer advance, exact Chebyshev king-move proximity to passers, and unified Stockfish-style quadratic King Safety (boolean per-attacker hits + weak king-ring squares + distant & supported-contact safe checks).
- **Layer 3 Dual Scalar Readout + Endgame Draw-Damping Gates**: Opposite-colored bishops and pawnless draw scaling + winning mop-up.
- **Search (`src/search.hpp`)**: BMI2 PEXT bitboards, full 64-bit Lockless XOR 4-bucket TT with hardware prefetch, 5-stage lazy MovePicker, lazy QSearch SEE, ProbCut, NMP + mate-threat detection + zugzwang verification, singular/double/negative extensions + multi-cut, 1/2/4-ply continuation history, capture history, Stockfish deeper/shallower LMR re-search, and multi-thread Lazy SMP with move-vote aggregation (**2.48M nps 1T / 13.76M nps 8T** on Ryzen 7 9800X3D).

## Build & Verify
```bash
# 1. Generate brain.bsnn (v6, 54.6 KB) and run Python circuit unit tests
python build_brain.py

# 2. Fast dev build
g++ -O3 -std=c++20 -march=native -pthread src/main.cpp -o brain_chess.exe
./brain_chess.exe --perft
./brain_chess.exe --bench

# 3. Release PGO + LTO build
g++ -O3 -std=c++20 -march=native -flto=auto -fprofile-generate -pthread src/main.cpp -o brain_chess.exe
./brain_chess.exe --perft && ./brain_chess.exe --bench
g++ -O3 -std=c++20 -march=native -flto=auto -fprofile-use -fprofile-correction -pthread src/main.cpp -o brain_chess.exe

# 4. Fast parallel A/B self-play (~45s for 64 games on 8 cores)
python sprt_match.py --a ./brain_chess.exe --b ./ref_engine.exe --pairs 32 --tc 1.2 --inc 0.025 --workers 8

# 5. Benchmark vs Stockfish 19 (UCI_LimitStrength)
python eval_match.py --sf-elo 3000 --pairs 10 --tc 6.0 --inc 0.10 --threads 8 --hash 256 --workers 1
```

## Empirical Elo Progression (vs Stockfish 19 `UCI_LimitStrength`)

| Version | Architecture & Key Changes | Brain Size | Speed (NPS) | Match Result | Est. Strength |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **v1.0** | `773 -> 509 (Heterogeneous) -> 114 GLU -> 1` | 76 KB | 723k (1T) | `11.0/12` vs SF 1800; `7.5/12` vs SF 2200 (`4+0.08s`, 1T) | **~2289 Elo** |
| **v2.0** | BMI2 PEXT bitboards, lazy NN accumulator, GM alpha-beta search | 82 KB | 2.04M (1T) | `14.5/24` (+13 =3 -8) vs SF 2600 (`4+0.08s`, 1T) | **~2673 Elo** |
| **v4.0** | Dual-precision L1 (`int32`/`int8`), AVX2 spiking-Step dispatch, OCB/pawnless draw gates, Search v4 | 121 KB | ~15M (8T) | `6.0/16` (+1 =10 -5) vs SF 3000 (`6+0.1s`, 8T, 256MB) | **~2911 Elo** |
| **v7.0** | **`bsnn v6`**: 90%-cached Pawn BNN Subgraph 0, 105-op Multi-Pass Binary Dilated-Conv Subgraph 1, 122-neuron L1 (`221 B/ply`), unified Stockfish-style King Safety, Lockless 64-bit XOR TT, deeper/shallower LMR | **54.6 KB** | **2.48M (1T)** / **13.76M (8T)** | `49.0/64` (+40 =18 -6, **+205.6 Elo**) vs v4.0; **`11.5/20` (+7 =9 -4, 57.5%)** vs SF 3000 (`6+0.1s`, 8T, 256MB) | **~3053 Elo** |
