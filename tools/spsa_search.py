#!/usr/bin/env python3
"""
Zero-Backprop High-LR SPSA (Simultaneous Perturbation Stochastic Approximation)
33-Parameter Search + Doubt + Time-Management Tuner for Penfield (BrainSurgeryNN).
Pure derivative-free black-box game-playing optimization (ZERO backprop).
"""
import argparse
import json
import math
import random
import re
import subprocess
import time

import os

FASTCHESS = (
    r"C:\workspace\sf-lab\bin\fastchess\fastchess-windows-x86-64\fastchess.exe"
    if os.path.exists(r"C:\workspace\sf-lab\bin\fastchess\fastchess-windows-x86-64\fastchess.exe")
    else r"C:\workspace\sf-lab\bin\fastchess_bin\fastchess-windows-x86-64\fastchess.exe"
)
BOOK      = r"C:\workspace\sf-lab\data\books\UHO_Lichess_4852_v1.epd"

# (name, init_val, min_val, max_val, c_step, r_rate)
# Initialized from Penfield v18.4 SPSA winners; ready to recalibrate for v21.x (bsnn v16 + refit 8r Doubt)!
PARAMS = [
    ("lmr_base",        70.0,    25.0,  160.0,  10.0,  0.40),
    ("lmr_div",        205.0,   100.0,  320.0,  18.0,  0.40),
    ("lmr_cut",        912.0,   256.0, 2400.0, 180.0,  0.40),
    ("lmr_hist_div",     9.0,     4.0,   28.0,   2.0,  0.40),
    ("lmr_not_imp",    841.0,   256.0, 2200.0, 160.0,  0.40),
    ("lmr_tt_cap",     913.0,   128.0, 1800.0, 160.0,  0.40),
    ("lmr_ttpv",       961.0,   256.0, 2200.0, 160.0,  0.40),
    ("rfp_mult",        51.0,    25.0,  120.0,   8.0,  0.40),
    ("rfp_imp",         24.0,     0.0,   50.0,   5.0,  0.40),
    ("rfp_doubt",        0.0,   -60.0,  180.0,  20.0,  0.40),
    ("razor_mult",     162.0,    90.0,  380.0,  25.0,  0.40),
    ("razor_doubt",     34.0,   -60.0,  220.0,  22.0,  0.40),
    ("nmp_eval_div",   148.0,    60.0,  300.0,  22.0,  0.40),
    ("nm_near_beta",    11.0,     0.0,  160.0,  20.0,  0.40),
    ("fp_mult",         77.0,    25.0,  140.0,   9.0,  0.40),
    ("fp_base",         86.0,    10.0,  200.0,  16.0,  0.40),
    ("fp_doubt",         1.0,   -60.0,  180.0,  20.0,  0.40),
    ("lmr_doubt",       35.0,   -60.0,  150.0,  20.0,  0.40),
    ("qs_doubt",        10.0,   -60.0,  150.0,  18.0,  0.40),
    ("lmp_base",         4.0,     1.0,   10.0,   1.2,  0.38),
    ("hist_prune_mult",2608.0,  500.0, 5000.0, 350.0,  0.40),
    ("see_q_mult",      23.0,     6.0,   50.0,   3.5,  0.40),
    ("see_bad_cap",     76.0,    25.0,  160.0,  11.0,  0.40),
    ("probcut_margin", 185.0,    70.0,  300.0,  20.0,  0.40),
    ("qs_futility",    144.0,    35.0,  240.0,  16.0,  0.40),
    ("qs_delta",       154.0,    55.0,  280.0,  20.0,  0.40),
    ("lazy_qs",        403.0,   200.0,  750.0,  40.0,  0.40),
    ("lazy_nm",        485.0,   200.0,  750.0,  45.0,  0.40),
    ("corr_scale",     288.0,    90.0,  460.0,  30.0,  0.40),
    ("asp_delta",       16.0,     6.0,   32.0,   2.5,  0.40),
    ("threat_retreat",   6.0,     0.0,   14.0,   1.4,  0.38),
    ("sing_margin",     20.0,    10.0,   40.0,   3.0,  0.40),
    ("tm_base_div",     28.0,    15.0,   40.0,   2.5,  0.38),
    ("tm_inc_pct",      64.0,    30.0,  100.0,   7.0,  0.38),
]


def run_match(exe: str, brain: str, p_plus: dict, p_minus: dict, rounds: int, tc: str, conc: int, srand: int) -> tuple[int, int, int]:
    exe_dir = os.path.dirname(os.path.abspath(exe))
    cmd = [FASTCHESS, "-srand", str(srand), "-engine", f"cmd={exe}", f"dir={exe_dir}", "name=Plus"]
    if brain:
        cmd.append(f"args=--weights {brain}")
    for k, v in p_plus.items():
        cmd.append(f"option.{k}={int(round(v))}")
    cmd += ["-engine", f"cmd={exe}", f"dir={exe_dir}", "name=Minus"]
    if brain:
        cmd.append(f"args=--weights {brain}")
    for k, v in p_minus.items():
        cmd.append(f"option.{k}={int(round(v))}")
    cmd += [
        "-each", f"tc={tc}", "option.Hash=32", "option.Threads=1",
        "-openings", f"file={BOOK}", "format=epd", "order=random", "plies=16",
        "-resign", "movecount=4", "score=600",
        "-draw", "movenumber=40", "movecount=8", "score=10",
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
    ap.add_argument("--brain", default="")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=20, help="paired rounds per iter (2*rounds games)")
    ap.add_argument("--tc", default="0.5+0.012")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--log", default="spsa_log.txt")
    ap.add_argument("--out_json", default="spsa_params.json")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    theta = {p[0]: p[1] for p in PARAMS}
    start_iter = 0
    if args.resume:
        with open(args.resume, "r") as rf:
            st = json.load(rf)
            theta.update(st["theta"])
            start_iter = int(st.get("iter", 0))
    A = max(10.0, 0.1 * args.iters)
    t0 = time.time()

    with open(args.log, "a" if args.resume else "w") as lf:
        if not args.resume:
            lf.write(f"Zero-Backprop 33-Param SPSA Search Calibration ({args.iters} iters, {2*args.rounds}g/iter, tc={args.tc})\n")
        for it in range(start_iter, args.iters):
            ck_scale = 1.0 / ((it + 1) ** 0.101)
            ak_scale = ((1.0 + A) ** 0.602) / ((it + 1 + A) ** 0.602)
            delta = {}
            p_plus, p_minus = {}, {}
            for name, _, lo, hi, c0, _ in PARAMS:
                d = 1.0 if rng.random() < 0.5 else -1.0
                delta[name] = d
                c = max(1.0, c0 * ck_scale)
                p_plus[name]  = min(hi, max(lo, theta[name] + c * d))
                p_minus[name] = min(hi, max(lo, theta[name] - c * d))

            srand = rng.randint(1, 2_000_000_000)
            w, l, dr = run_match(args.exe, args.brain, p_plus, p_minus, args.rounds, args.tc, args.concurrency, srand)
            tot = max(1, w + l + dr)
            score_diff = (w - l) / tot  # in [-1, +1]

            for name, _, lo, hi, c0, r0 in PARAMS:
                step = (r0 * c0 * ak_scale) * score_diff * delta[name] * 2.0
                theta[name] = min(hi, max(lo, theta[name] + step))

            el = time.time() - t0
            msg = (f"Iter {it+1:3d}/{args.iters} [{el:5.0f}s] | +{w:2d} -{l:2d} ={dr:2d} (diff={score_diff:+.3f}) | "
                   f"lmr={theta['lmr_base']:.0f}/{theta['lmr_div']:.0f}/{theta['lmr_cut']:.0f} "
                   f"rfp={theta['rfp_mult']:.0f}/{theta['rfp_imp']:.0f}/d{theta['rfp_doubt']:.0f} "
                   f"nmnb={theta['nm_near_beta']:.0f} "
                   f"lmrd={theta['lmr_doubt']:.0f} qs={theta['qs_futility']:.0f}/{theta['qs_delta']:.0f} "
                   f"corr={theta['corr_scale']:.0f} tr={theta['threat_retreat']:.1f} tm={theta['tm_base_div']:.0f}/{theta['tm_inc_pct']:.0f}")
            print(msg, flush=True)
            lf.write(msg + "\n")
            lf.flush()
            if (it + 1) % 5 == 0 or (it + 1) == args.iters:
                with open(args.out_json, "w") as jf:
                    json.dump({"iter": it + 1, "theta": {k: round(v, 2) for k, v in theta.items()}}, jf, indent=2)

        print("\n=== FINAL TUNED SEARCH PARAMS ===")
        lf.write("\n=== FINAL TUNED SEARCH PARAMS ===\n")
        for name, init_v, _, _, _, _ in PARAMS:
            line = f"  {name:16s} = {int(round(theta[name])):4d}  (init {int(round(init_v)):4d})"
            print(line)
            lf.write(line + "\n")


if __name__ == "__main__":
    main()
