#!/usr/bin/env python3
"""
Fast Parallel Self-Play & A/B Elo Tester (BrainSurgeryNN)
Runs N balanced opening pairs (2N games) across W parallel workers on 1 thread each.
Reports W/D/L, Elo diff, 95% CI, and Likelihood of Superiority (LOS).
"""
import argparse
import concurrent.futures
import math
import os
import time
import chess
import chess.engine

OPENING_FENS = [
    # 1. Startpos & Classical Open Games
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",         # Italian
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",         # Ruy Lopez Morphy
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",           # Scotch
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",       # Four Knights
    "rnbqkb1r/ppp2ppp/3p1n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4",          # Philidor
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",           # Petrov
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 4",         # Classical Italian/Evans
    # 2. Sicilian Defenses
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",           # Najdorf
    "rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",           # Dragon
    "r1bqkbnr/pp1p1ppp/2n1p3/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 0 5",             # Taimanov
    "r1bqkb1r/pp1ppppp/2n2n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 1 5",           # Classical Sicilian
    "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",            # Open Sicilian
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 2 3",           # Closed Sicilian
    "rnbqkbnr/pp2pppp/2p5/8/3pP3/2P5/PP3PPP/RNBQKBNR b KQkq - 0 4",               # Alapin
    "r1bqkb1r/1p1p1ppp/p1n1pn2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",         # Paulsen
    # 3. Semi-Open Defenses (French, Caro-Kann, Pirc, Scandinavian)
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",            # French
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",            # Caro-Kann
    "rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4",          # Pirc
    "rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 2 4",                # Scandinavian
    "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",               # Alekhine
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPPN1PPP/R1BQKBNR b KQkq - 1 3",             # French Tarrasch
    "rnbqkbnr/pp2pppp/2p5/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3",              # Caro-Kann Advance
    "rnbqkbnr/ppp2ppp/4p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3",              # French Advance
    # 4. Queen's Pawn & Indian Defenses
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",           # QGD
    "rnbqkbnr/pp3ppp/2p1p3/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",           # Semi-Slav
    "rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 1 3",           # QG/Slav
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",          # KID
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",            # Nimzo-Indian
    "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",          # Grunfeld
    "rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4",          # Queen's Indian
    "rnbqk2r/ppp1ppbp/3p1np1/8/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 1 5",         # Benoni/KID
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4",        # Slav
    "rnbqkb1r/pppp1ppp/4p3/8/2PPn3/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4",            # QGA/Indian
    "rnbqkb1r/ppp2ppp/4pn2/3p4/3P1B2/5N2/PPP1PPPP/RN1QKB1R b KQkq - 1 4",         # London
    "rnbqkb1r/ppp1pppp/3p4/8/2PPn3/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",            # Benoni
    # 5. Flank Openings (English, Reti, Catalan, Bird)
    "rnbqkbnr/pppp1ppp/8/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq - 1 2",             # Reversed Sicilian
    "rnbqkb1r/pppppp1p/5np1/8/2P5/2N2N2/PP1PPPPP/R1BQKB1R b KQkq - 2 3",          # English Symm/KID
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 4",           # Catalan
    "rnbqkb1r/ppp1pppp/5n2/3p4/8/5NP1/PPPPPP1P/RNBQKB1R b KQkq - 1 3",            # Reti
]


def play_one(args_tuple):
    idx, fen, a_is_white, eng_a_path, eng_b_path, tc, inc, hash_mb, nodes = args_tuple
    ea = chess.engine.SimpleEngine.popen_uci(eng_a_path, cwd=os.path.dirname(os.path.abspath(eng_a_path)))
    eb = chess.engine.SimpleEngine.popen_uci(eng_b_path, cwd=os.path.dirname(os.path.abspath(eng_b_path)))
    try:
        for e in (ea, eb):
            for opt, val in (("Threads", 1), ("Hash", hash_mb)):
                if opt in e.options:
                    e.configure({opt: val})

        board = chess.Board(fen)
        wt, bt = tc, tc
        plies = 0
        while not board.is_game_over(claim_draw=True) and plies < 260:
            is_a_turn = (board.turn == chess.WHITE) == a_is_white
            eng = ea if is_a_turn else eb
            if nodes > 0:
                lim = chess.engine.Limit(nodes=nodes)
            else:
                lim = chess.engine.Limit(white_clock=max(0.02, wt), black_clock=max(0.02, bt),
                                         white_inc=inc, black_inc=inc)
            t0 = time.perf_counter()
            res = eng.play(board, lim)
            dt = time.perf_counter() - t0
            if board.turn == chess.WHITE:
                wt = max(0.01, wt - dt + inc)
            else:
                bt = max(0.01, bt - dt + inc)
            if res.move is None:
                break
            board.push(res.move)
            plies += 1

        out = board.outcome(claim_draw=True)
        if out is None or out.winner is None:
            sc = 0.5
        elif (out.winner == chess.WHITE) == a_is_white:
            sc = 1.0
        else:
            sc = 0.0
        return idx, sc, plies
    finally:
        ea.quit()
        eb.quit()


def compute_stats(w, d, l):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 50.0
    p = (w + 0.5 * d) / n
    p_clamped = min(max(p, 1e-4), 1.0 - 1e-4)
    elo = -400.0 * math.log10(1.0 / p_clamped - 1.0)
    # Standard error of score
    var = (w * (1.0 - p) ** 2 + d * (0.5 - p) ** 2 + l * (0.0 - p) ** 2) / n
    se = math.sqrt(var / n)
    p_lo = min(max(p - 1.96 * se, 1e-4), 1.0 - 1e-4)
    p_hi = min(max(p + 1.96 * se, 1e-4), 1.0 - 1e-4)
    ci = 0.5 * ((-400.0 * math.log10(1.0 / p_hi - 1.0)) - (-400.0 * math.log10(1.0 / p_lo - 1.0)))
    # LOS via normal approximation on decisive + draws
    z = (p - 0.5) / max(se, 1e-9)
    los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return elo, ci, los


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Engine A (candidate)")
    ap.add_argument("--b", required=True, help="Engine B (baseline)")
    ap.add_argument("--pairs", type=int, default=40, help="Number of opening pairs (2*pairs games)")
    ap.add_argument("--tc", type=float, default=1.2)
    ap.add_argument("--inc", type=float, default=0.025)
    ap.add_argument("--nodes", type=int, default=0, help="Fixed nodes per move (overrides tc if >0)")
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    jobs = []
    for p in range(args.pairs):
        fen = OPENING_FENS[p % len(OPENING_FENS)]
        jobs.append((2 * p, fen, True, args.a, args.b, args.tc, args.inc, args.hash, args.nodes))
        jobs.append((2 * p + 1, fen, False, args.a, args.b, args.tc, args.inc, args.hash, args.nodes))

    t0 = time.perf_counter()
    w = d = l = 0
    mode_str = f"nodes={args.nodes}" if args.nodes > 0 else f"TC={args.tc}+{args.inc}s"
    print(f"A/B Match: {os.path.basename(args.a)} vs {os.path.basename(args.b)} | {len(jobs)} games | {mode_str} | workers={args.workers}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done, (idx, sc, plies) in enumerate(ex.map(play_one, jobs), 1):
            if sc == 1.0: w += 1
            elif sc == 0.5: d += 1
            else: l += 1
            if done % 16 == 0 or done == len(jobs):
                elo, ci, los = compute_stats(w, d, l)
                tot = w + 0.5 * d
                print(f"  [{done:3d}/{len(jobs)}] +{w} ={d} -{l} ({tot:.1f}/{done}, {100*tot/done:.1f}%) | Elo: {elo:+.1f} +/- {ci:.1f} | LOS: {los:.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
