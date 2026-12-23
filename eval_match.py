#!/usr/bin/env python3
"""
UCI Match Harness to benchmark BrainSurgeryNN against Stockfish (UCI_LimitStrength).
Plays paired games (alternating White and Black from a diverse suite of balanced openings)
and computes W/D/L, score %, and Elo difference.
"""

import argparse
import math
import os
import sys
import time
import chess
import chess.engine
import chess.pgn

# 12 diverse, balanced opening positions (played as both White and Black = 24 games)
OPENING_FENS = [
    # 1. Italian Game
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # 2. Sicilian Najdorf-ish setup
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # 3. Queen's Gambit Declined
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # 4. French Defense
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",
    # 5. Caro-Kann Defense
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",
    # 6. Ruy Lopez Morphy
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    # 7. King's Indian Defense
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",
    # 8. English Opening Symmetrical
    "r1bqkbnr/pp1ppppp/2n5/2p5/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq - 2 3",
    # 9. Slav Defense
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4",
    # 10. Scotch Game
    "r1bqkbnr/pppp1ppp/2n5/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4",
    # 11. Nimzo-Indian
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # 12. Scandinavian / Open center
    "rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 2 4",
]


def play_game(eng_w, eng_b, fen, tc_sec, inc_sec, max_plies=220):
    board = chess.Board(fen)
    wtime = tc_sec
    btime = tc_sec

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        is_white = board.turn == chess.WHITE
        eng = eng_w if is_white else eng_b
        limit = chess.engine.Limit(
            white_clock=max(0.05, wtime),
            black_clock=max(0.05, btime),
            white_inc=inc_sec,
            black_inc=inc_sec,
        )
        t0 = time.perf_counter()
        res = eng.play(board, limit)
        dt = time.perf_counter() - t0
        if is_white:
            wtime = max(0.05, wtime - dt + inc_sec)
        else:
            btime = max(0.05, btime - dt + inc_sec)

        if res.move is None or res.move not in board.legal_moves:
            # Illegal or null move -> forfeit
            return ("0-1" if is_white else "1-0"), board.ply(), "illegal"
        board.push(res.move)

    if board.is_game_over(claim_draw=True):
        outcome = board.outcome(claim_draw=True)
        return outcome.result(), board.ply(), str(outcome.termination.name)
    return "1/2-1/2", board.ply(), "MAX_PLIES"


def elo_diff(score_frac: float) -> float:
    s = min(max(score_frac, 0.01), 0.99)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(__file__), "brain_chess.exe"))
    ap.add_argument("--stockfish", default=r"C:\workspace\sf-lab\bin\stockfish19.exe")
    ap.add_argument("--sf-elo", type=int, default=1800)
    ap.add_argument("--pairs", type=int, default=6, help="Number of opening pairs (2x games)")
    ap.add_argument("--tc", type=float, default=6.0, help="Base time per side (seconds)")
    ap.add_argument("--inc", type=float, default=0.1, help="Increment per move (seconds)")
    args = ap.parse_args()

    sf_path = args.stockfish
    if not os.path.exists(sf_path):
        sf_path = r"C:\workspace\chess-prep\engine\stockfish.exe"

    print(f"Match: BrainSurgeryNN vs Stockfish (UCI_Elo={args.sf_elo}) | {args.pairs*2} games | TC {args.tc}+{args.inc}s")
    print(f"  Engine   : {args.engine}")
    print(f"  Stockfish: {sf_path}")

    brain = chess.engine.SimpleEngine.popen_uci(args.engine)
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)

    # Check Stockfish UCI_Elo limits
    elo_opt = sf.options.get("UCI_Elo")
    if elo_opt:
        print(f"  Stockfish UCI_Elo range: [{elo_opt.min}, {elo_opt.max}]")
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": args.sf_elo, "Threads": 1, "Hash": 32})
    brain.configure({"Hash": 64})

    wins = draws = losses = 0
    total_games = args.pairs * 2

    try:
        for i in range(args.pairs):
            fen = OPENING_FENS[i % len(OPENING_FENS)]
            for brain_is_white in (True, False):
                if brain_is_white:
                    res, plies, term = play_game(brain, sf, fen, args.tc, args.inc)
                    score_str = "W" if res == "1-0" else ("L" if res == "0-1" else "D")
                else:
                    res, plies, term = play_game(sf, brain, fen, args.tc, args.inc)
                    score_str = "W" if res == "0-1" else ("L" if res == "1-0" else "D")

                if score_str == "W":
                    wins += 1
                elif score_str == "L":
                    losses += 1
                else:
                    draws += 1

                gnum = wins + draws + losses
                color_tag = "W" if brain_is_white else "B"
                print(f"  Game {gnum:2d}/{total_games} (Pair {i+1}, Brain={color_tag}): "
                      f"{score_str} ({res}, {plies} plies, {term}) | Cum: +{wins} ={draws} -{losses}",
                      flush=True)
    finally:
        brain.quit()
        sf.quit()

    pts = wins + 0.5 * draws
    pct = pts / total_games
    diff = elo_diff(pct)
    est_elo = args.sf_elo + diff
    print(f"\n=== FINAL RESULT vs Stockfish {args.sf_elo} ===")
    print(f"  Score: {pts:.1f}/{total_games} ({pct*100:.1f}%) | +{wins} ={draws} -{losses}")
    print(f"  Estimated Elo diff: {diff:+.0f} -> Est. Strength ~{est_elo:.0f} Elo")


if __name__ == "__main__":
    main()
