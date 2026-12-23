#!/usr/bin/env python3
"""
Parallel UCI Match Harness to benchmark BrainSurgeryNN against Stockfish (UCI_LimitStrength).
Plays paired games (alternating White and Black from a diverse suite of 24 balanced openings)
across worker processes and computes W/D/L, score %, and Elo difference.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import time
import chess
import chess.engine

OPENING_FENS = [
    # 1. Italian Game
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # 2. Sicilian Najdorf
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
    # 8. English Symmetrical
    "r1bqkbnr/pp1ppppp/2n5/2p5/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq - 2 3",
    # 9. Slav Defense
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4",
    # 10. Scotch Game
    "r1bqkbnr/pppp1ppp/2n5/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4",
    # 11. Nimzo-Indian
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # 12. Scandinavian
    "rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 2 4",
    # 13. Sicilian Dragon
    "rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # 14. Grunfeld Defense
    "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    # 15. Queen's Indian
    "rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4",
    # 16. Petrov Defense
    "rnbqkb1r/ppp2ppp/3p4/4N3/4P3/8/PPPP1PPP/RNBQKB1R b KQkq - 0 4",
    # 17. Vienna Game
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 3 3",
    # 18. London System
    "rnbqkb1r/ppp1pppp/5n2/3p4/3P1B2/4PN2/PPP2PPP/RN1QKB1R b KQkq - 1 4",
    # 19. Sicilian Rossolimo
    "r1bqkbnr/pp1p1ppp/2n1p3/1Bp5/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    # 20. Catalan
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 4",
    # 21. Pirc Defense
    "rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N2N2/PPP2PPP/R1BQKB1R b KQkq - 1 4",
    # 22. Benoni
    "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5",
    # 23. Four Knights Scotch
    "r1bqkb1r/pppp1ppp/2n2n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 0 5",
    # 24. Reti Opening
    "rnbqkb1r/ppp1pppp/5n2/3p4/2P5/5NP1/PP1PPP1P/RNBQKB1R b KQkq - 0 3",
]


def _run_pair(task):
    pair_idx, fen, engine_path, sf_path, sf_elo, tc_sec, inc_sec, threads, sf_threads, hash_mb = task
    brain = chess.engine.SimpleEngine.popen_uci(engine_path)
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)

    brain_opts = {"Hash": hash_mb}
    if "Threads" in brain.options:
        brain_opts["Threads"] = threads
    brain.configure(brain_opts)

    sf_opts = {"Threads": sf_threads, "Hash": 32}
    if sf_elo > 0:
        sf_opts["UCI_LimitStrength"] = True
        sf_opts["UCI_Elo"] = sf_elo
    sf.configure(sf_opts)

    results = []
    try:
        for brain_is_white in (True, False):
            board = chess.Board(fen)
            wtime = tc_sec
            btime = tc_sec
            eng_w, eng_b = (brain, sf) if brain_is_white else (sf, brain)
            term = "MAX_PLIES"
            res_str = "1/2-1/2"

            while not board.is_game_over(claim_draw=True) and board.ply() < 240:
                is_white = board.turn == chess.WHITE
                eng = eng_w if is_white else eng_b
                limit = chess.engine.Limit(
                    white_clock=max(0.05, wtime),
                    black_clock=max(0.05, btime),
                    white_inc=inc_sec,
                    black_inc=inc_sec,
                )
                t0 = time.perf_counter()
                play_res = eng.play(board, limit)
                dt = time.perf_counter() - t0
                if is_white:
                    wtime = max(0.05, wtime - dt + inc_sec)
                else:
                    btime = max(0.05, btime - dt + inc_sec)

                if play_res.move is None or play_res.move not in board.legal_moves:
                    res_str = "0-1" if is_white else "1-0"
                    term = "ILLEGAL"
                    break
                board.push(play_res.move)
            else:
                if board.is_game_over(claim_draw=True):
                    out = board.outcome(claim_draw=True)
                    res_str = out.result()
                    term = out.termination.name

            if brain_is_white:
                score = "W" if res_str == "1-0" else ("L" if res_str == "0-1" else "D")
            else:
                score = "W" if res_str == "0-1" else ("L" if res_str == "1-0" else "D")

            uci_moves = " ".join(m.uci() for m in board.move_stack)
            results.append((pair_idx, brain_is_white, score, res_str, board.ply(), term, fen, uci_moves))
    finally:
        brain.quit()
        sf.quit()
    return results


def elo_diff(score_frac: float) -> float:
    s = min(max(score_frac, 0.01), 0.99)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(__file__), "brain_chess.exe"))
    ap.add_argument("--stockfish", default=r"C:\workspace\sf-lab\bin\stockfish19.exe")
    ap.add_argument("--sf-elo", type=int, default=2600, help="Stockfish UCI_Elo (0 = full strength)")
    ap.add_argument("--pairs", type=int, default=12, help="Opening pairs (2x games)")
    ap.add_argument("--tc", type=float, default=4.0, help="Base time per side (s)")
    ap.add_argument("--inc", type=float, default=0.08, help="Increment per move (s)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel game workers")
    ap.add_argument("--threads", type=int, default=1, help="Threads for BrainSurgeryNN")
    ap.add_argument("--sf-threads", type=int, default=1, help="Threads for Stockfish")
    ap.add_argument("--hash", type=int, default=64, help="Hash MB for BrainSurgeryNN")
    ap.add_argument("--save-losses", default="", help="Optional path to save lost games (FEN + UCI moves)")
    args = ap.parse_args()

    sf_path = args.stockfish
    if not os.path.exists(sf_path):
        sf_path = r"C:\workspace\chess-prep\engine\stockfish.exe"

    total_games = args.pairs * 2
    print(f"Match: BrainSurgeryNN (T={args.threads}, H={args.hash}MB) vs Stockfish (UCI_Elo={args.sf_elo}, T={args.sf_threads})"
          f" | {total_games} games | TC {args.tc}+{args.inc}s | workers={args.workers}", flush=True)

    tasks = [
        (i + 1, OPENING_FENS[i % len(OPENING_FENS)], args.engine, sf_path,
         args.sf_elo, args.tc, args.inc, args.threads, args.sf_threads, args.hash)
        for i in range(args.pairs)
    ]

    wins = draws = losses = 0
    loss_records = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_pair, t) for t in tasks]
        for fut in as_completed(futs):
            for pair_idx, brain_w, score, res_str, plies, term, fen, uci_moves in fut.result():
                if score == "W":
                    wins += 1
                elif score == "L":
                    losses += 1
                    loss_records.append((pair_idx, brain_w, res_str, plies, fen, uci_moves))
                else:
                    draws += 1
                gnum = wins + draws + losses
                ctag = "W" if brain_w else "B"
                print(f"  Game {gnum:2d}/{total_games} (Pair {pair_idx:2d}, Brain={ctag}): "
                      f"{score} ({res_str}, {plies:3d} plies, {term}) | Cum: +{wins} ={draws} -{losses}",
                      flush=True)

    if args.save_losses and loss_records:
        with open(args.save_losses, "w") as lf:
            for pair_idx, brain_w, res_str, plies, fen, uci_moves in loss_records:
                lf.write(f"PAIR={pair_idx} BRAIN={'W' if brain_w else 'B'} RES={res_str} PLIES={plies}\n")
                lf.write(f"FEN={fen}\nMOVES={uci_moves}\n\n")

    dt = time.perf_counter() - t_start
    pts = wins + 0.5 * draws
    pct = pts / total_games
    diff = elo_diff(pct)
    est_elo = (args.sf_elo + diff) if args.sf_elo > 0 else diff
    print(f"\n=== FINAL RESULT vs Stockfish {args.sf_elo} ({dt:.1f}s wall) ===")
    print(f"  Score: {pts:.1f}/{total_games} ({pct*100:.1f}%) | +{wins} ={draws} -{losses}")
    if args.sf_elo > 0:
        print(f"  Estimated Elo diff: {diff:+.0f} -> Est. Strength ~{est_elo:.0f} Elo")


if __name__ == "__main__":
    main()
