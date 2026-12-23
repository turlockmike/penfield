# BrainSurgeryNN Chess Engine

A UCI chess engine whose evaluation function is a **hand-wired, zero-backpropagation Neural Network**—every weight, bias, and non-differentiable activation function is authored directly by hand ("brain surgery") without any training data or gradient descent.

## Key Ideas
- **Pure Generic NN Evaluator (`src/nn.hpp`)**: Zero chess rules, zero piece-square tables, zero heuristics. Takes only a raw 773-dim binary board input (`768` piece-square bits + `4` castling bits + `1` side-to-move bit) and executes sparse matrix ops, heterogeneous activations, and Gated Linear Units (GLU) loaded from `brain.bsnn`.
- **Non-Differentiable Circuits (`build_brain.py`)**: Uses exact `Step` threshold logic gates, `ReLU` exact counters, `Clip01` phase interpolation, `ClampQuadReLU` superlinear king-attack curves, and sparse GLU bilinear gates (exact logical AND / conditional routing).
- **Exact Fixed-Point Incremental Layer 1**: `int32` fixed-point CSC incremental updates guarantee zero floating-point drift (bit-exact vs. cold forward pass).

## Build & Run
```bash
python build_brain.py
g++ -O3 -march=native -std=c++20 src/main.cpp -o brain_chess.exe
./brain_chess.exe --perft
./brain_chess.exe --bench
python eval_match.py --sf-elo 2200 --pairs 6 --tc 4.0 --inc 0.08
```

## Milestones
- **v1.0**: `773 -> 509 (Heterogeneous) -> 114 (GLU) -> 1` (~76 KB).
  - vs Stockfish 1800: **11.0/12 (91.7%, +11 =0 -1)**
  - vs Stockfish 2200: **7.5/12 (62.5%, +5 =5 -2, ~2289 Elo)**
