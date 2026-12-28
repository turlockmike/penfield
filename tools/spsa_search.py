#!/usr/bin/env python3
"""
Zero-Backprop SPSA (Simultaneous Perturbation Stochastic Approximation) Search Tuner
for Penfield (BrainSurgeryNN). Pure derivative-free black-box game-playing optimization.
"""
import argparse
import math
import random
import re
import subprocess
import time

FASTCHESS = r"C:\workspace\sf-lab\bin\fastchess_bin\fastchess-windows-x86-64\fastchess.exe"
BOOK      = r"C:\workspace\sf-lab\data\books\UHO_Lichess_4852_v1.epd"

# (name, init_val, min_val, max_val, c_step, r_rate)
PARAMS = [
    ("lmr_base",       85.0,   30.0,  160.0,  12.0,  0.12),
    ("lmr_div",       165.0,  100.0,  280.0,  18.0,  0.12),
    ("lmr_cut",      1536.0,  512.0, 2560.0, 220.0,  0.12),
    ("lmr_hist_div",   10.0,    4.0,   24.0,   2.5,  0.12),
    ("rfp_mult",       58.0,   28.0,  110.0,   8.0,  0.12),
    ("rfp_imp",        18.0,    0.0,   45.0,   5.0,  0.12),
    ("razor_mult",    190.0,  100.0,  360.0,  28.0,  0.12),
    ("nmp_eval_div",  140.0,   60.0,  280.0,  24.0,  0.12),
    ("fp_mult",        65.0,   25.0,  130.0,  10.0,  0.12),
    ("fp_base",        75.0,   10.0,  180.0,  18.0,  0.12),
    ("see_q_mult",     20.0,    8.0,   45.0,   4.0,  0.12),
    ("probcut_margin",165.0,   80.0,  280.0,  22.0,  0.12),
    ("qs_futility",   115.0,   40.0,  220.0,  18.0,  0.12),
    ("qs_delta",      140.0,   60.0,  260.0,  22.0,  0.12),
    ("lazy_qs",       300.0,  150.0,  550.0,  40.0,  0.12),
    ("lazy_nm",       340.0,  160.0,  600.0,  45.0,  0.12),
    ("corr_scale",    256.0,  100.0,  450.0,  32.0,  0.12),
    ("asp_delta",      14.0,    6.0,   32.0,   3.0,  0.12),
]


def run_match(exe: str, p_plus: dict, p_minus: dict, rounds: int, tc: str, conc: int) -> tuple[int, int, int]:
    cmd = [FASTCHESS, "-engine", f"cmd={exe}", "name=Plus"]
    for k, v in p_plus.items():
        cmd.append(f"option.{k}={int(round(v))}")
    cmd += ["-engine", f"cmd={exe}", "name=Minus"]
    for k, v in p_minus.items():
        cmd.append(f"option.{k}={int(round(v))}")
    cmd += [
        "-each", f"tc={tc}", "option.Hash=32", "option.Threads=1",
        "-openings", f"file={BOOK}", "format=epd", "order=random",
        "-rounds", str(rounds), "-repeat", "-concurrency", str(conc), "-recover",
    ]
    res = subprocess.run(cmd, text=True, capture_output=True)
    m = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", res.stdout)
    if not m:
        return 0, 0, 0
    _, w, l, d = m[-1]
    return int(w), int(l), int(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=20, help="paired rounds per iter (2*rounds games)")
    ap.add_argument("--tc", default="0.6+0.015")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log", default="spsa_log.txt")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    theta = {p[0]: p[1] for p in PARAMS}
    A = 8.0
    t0 = time.time()

    with open(args.log, "w") as lf:
        lf.write("Zero-Backprop SPSA Search Calibration\n")
        for it in range(args.iters):
            ck_scale = 1.0 / ((it + 1) ** 0.101)
            ak_scale = 1.0 / ((it + 1 + A) ** 0.602) * ((1.0 + A) ** 0.602)
            delta = {}
            p_plus, p_minus = {}, {}
            for name, _, lo, hi, c0, _ in PARAMS:
                d = 1.0 if rng.random() < 0.5 else -1.0
                delta[name] = d
                c = max(1.0, c0 * ck_scale)
                p_plus[name]  = min(hi, max(lo, theta[name] + c * d))
                p_minus[name] = min(hi, max(lo, theta[name] - c * d))

            w, l, dr = run_match(args.exe, p_plus, p_minus, args.rounds, args.tc, args.concurrency)
            tot = max(1, w + l + dr)
            score_diff = (w - l) / tot  # in [-1, +1]

            for name, _, lo, hi, c0, r0 in PARAMS:
                c = max(1.0, c0 * ck_scale)
                step = (r0 * c0 * ak_scale) * score_diff * delta[name] * 2.5
                theta[name] = min(hi, max(lo, theta[name] + step))

            el = time.time() - t0
            msg = (f"Iter {it+1:2d}/{args.iters} [{el:5.0f}s] | +{w} -{l} ={dr} (diff={score_diff:+.3f}) | "
                   f"lmr={theta['lmr_base']:.0f}/{theta['lmr_div']:.0f}/{theta['lmr_cut']:.0f} "
                   f"rfp={theta['rfp_mult']:.0f}/{theta['rfp_imp']:.0f} fp={theta['fp_mult']:.0f}/{theta['fp_base']:.0f} "
                   f"qs={theta['qs_futility']:.0f}/{theta['qs_delta']:.0f} corr={theta['corr_scale']:.0f} lazy={theta['lazy_qs']:.0f}/{theta['lazy_nm']:.0f}")
            print(msg, flush=True)
            lf.write(msg + "\n")
            lf.flush()

        print("\n=== FINAL TUNED SEARCH PARAMS ===")
        lf.write("\n=== FINAL TUNED SEARCH PARAMS ===\n")
        for name, init_v, _, _, _, _ in PARAMS:
            line = f"  {name:16s} = {int(round(theta[name])):4d}  (init {int(round(init_v)):4d})"
            print(line)
            lf.write(line + "\n")


if __name__ == "__main__":
    main()
