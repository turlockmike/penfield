// ============================================================================
// Brain-Surgery NN Chess Engine — UCI Entrypoint & Diagnostics
// ============================================================================

#include "board.hpp"
#include "nn.hpp"
#include "search.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

using namespace chess;

static const std::string STARTPOS_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

uint64_t perft(Board& b, int depth, bool verify_nn = false) {
    if (depth == 0) {
        if (verify_nn) {
            auto feats = b.collect_active_features();
            if (!b.nn->verify_exact(feats)) {
                std::cerr << "ERROR: Incremental NN accumulator drift detected!\n";
                std::exit(2);
            }
        }
        return 1;
    }
    MoveList ml;
    b.generate_moves(ml, false);
    uint64_t total = 0;
    for (int i = 0; i < ml.count; ++i) {
        if (!b.make_move(ml.moves[i])) continue;
        total += perft(b, depth - 1, verify_nn);
        b.unmake_move(ml.moves[i]);
    }
    return total;
}

void run_perft_suite(bsnn::NetworkWeights& weights) {
    struct Case { const char* name; const char* fen; int depth; uint64_t expected; };
    const Case cases[] = {
        {"Startpos D4", STARTPOS_FEN.c_str(), 4, 197281},
        {"Kiwipete D3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"Pos3 EP  D4", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238},
        {"Pos4     D3", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
        {"Pos5     D3", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
    };

    bsnn::Evaluator eval;
    eval.init(&weights);
    Board b;
    b.attach_nn(&eval);

    bool all_ok = true;
    for (const auto& c : cases) {
        b.set_fen(c.fen);
        auto t0 = std::chrono::steady_clock::now();
        // Verify bit-exact incremental NN on every leaf of Kiwipete D3 and Pos3 D4!
        bool check_nn = (c.expected <= 100000);
        uint64_t got = perft(b, c.depth, check_nn);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        bool ok = (got == c.expected);
        all_ok &= ok;
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << c.name
                  << ": got=" << got << " expected=" << c.expected
                  << (check_nn ? " (NN bit-exact verified!)" : "")
                  << " [" << ms << " ms]\n";
    }
    if (!all_ok) std::exit(1);
}

void run_bench(bsnn::NetworkWeights& weights) {
    bsnn::Evaluator eval;
    eval.init(&weights);
    Board b;
    b.attach_nn(&eval);
    Searcher s(32);

    const char* fens[] = {
        STARTPOS_FEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 7",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };

    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : fens) {
        b.set_fen(fen);
        SearchLimits lim;
        lim.max_depth = 8;
        s.search(b, lim, false);
        total_nodes += s.nodes;
    }
    int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count());
    std::cout << "Bench: " << total_nodes << " nodes in " << ms << " ms ("
              << (total_nodes * 1000ULL / ms) << " nps)\n";
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    // Locate brain.bsnn next to executable or in current directory
    std::filesystem::path exe_dir = std::filesystem::path(argv[0]).parent_path();
    std::string weights_path = (exe_dir / "brain.bsnn").string();
    if (!std::filesystem::exists(weights_path)) {
        weights_path = "brain.bsnn";
    }
    bool do_perft = false, do_bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) { weights_path = argv[++i]; }
        else if (a == "--perft") do_perft = true;
        else if (a == "--bench") do_bench = true;
    }

    bsnn::NetworkWeights weights;
    if (!weights.load(weights_path)) {
        std::cerr << "Failed to load Brain-Surgery NN weights from: " << weights_path << "\n";
        return 1;
    }

    if (do_perft) {
        run_perft_suite(weights);
        return 0;
    }
    if (do_bench) {
        run_bench(weights);
        return 0;
    }

    bsnn::Evaluator eval;
    eval.init(&weights);
    Board board;
    board.attach_nn(&eval);
    board.set_fen(STARTPOS_FEN);
    Searcher searcher(64);

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        if (cmd == "uci") {
            std::cout << "id name Penfield 16.0 (Zero Backprop NN)\n";
            std::cout << "id author Hand-Wired Weights (Zero Backprop)\n";
            std::cout << "option name Hash type spin default 64 min 1 max 1024\n";
            std::cout << "option name Threads type spin default 1 min 1 max 16\n";
            std::cout << "option name lmr_base type spin default 71 min 20 max 200\n";
            std::cout << "option name lmr_div type spin default 188 min 80 max 350\n";
            std::cout << "option name lmr_cut type spin default 972 min 0 max 3072\n";
            std::cout << "option name lmr_hist_div type spin default 10 min 3 max 32\n";
            std::cout << "option name lmr_not_imp type spin default 1001 min 0 max 2560\n";
            std::cout << "option name lmr_tt_cap type spin default 956 min 0 max 2048\n";
            std::cout << "option name lmr_ttpv type spin default 960 min 0 max 2560\n";
            std::cout << "option name rfp_mult type spin default 49 min 20 max 140\n";
            std::cout << "option name rfp_imp type spin default 19 min 0 max 60\n";
            std::cout << "option name rfp_doubt type spin default 0 min -100 max 250\n";
            std::cout << "option name razor_mult type spin default 180 min 80 max 450\n";
            std::cout << "option name razor_doubt type spin default 5 min -100 max 300\n";
            std::cout << "option name nmp_base type spin default 3 min 2 max 6\n";
            std::cout << "option name nmp_div type spin default 3 min 2 max 8\n";
            std::cout << "option name nmp_eval_div type spin default 140 min 50 max 350\n";
            std::cout << "option name fp_mult type spin default 73 min 20 max 160\n";
            std::cout << "option name fp_base type spin default 92 min 0 max 250\n";
            std::cout << "option name fp_doubt type spin default 4 min -100 max 250\n";
            std::cout << "option name lmr_doubt type spin default 27 min -100 max 200\n";
            std::cout << "option name qs_doubt type spin default 11 min -100 max 200\n";
            std::cout << "option name lmp_base type spin default 5 min 1 max 10\n";
            std::cout << "option name hist_prune_mult type spin default 2411 min 400 max 6000\n";
            std::cout << "option name see_q_mult type spin default 21 min 5 max 60\n";
            std::cout << "option name see_bad_cap type spin default 75 min 20 max 180\n";
            std::cout << "option name probcut_margin type spin default 167 min 60 max 350\n";
            std::cout << "option name qs_futility type spin default 129 min 30 max 300\n";
            std::cout << "option name qs_delta type spin default 149 min 50 max 350\n";
            std::cout << "option name lazy_qs type spin default 398 min 120 max 800\n";
            std::cout << "option name lazy_nm type spin default 483 min 120 max 800\n";
            std::cout << "option name corr_scale type spin default 285 min 80 max 512\n";
            std::cout << "option name asp_delta type spin default 17 min 6 max 40\n";
            std::cout << "option name threat_retreat type spin default 6 min 0 max 16\n";
            std::cout << "option name sing_margin type spin default 19 min 8 max 45\n";
            std::cout << "option name nm_near_beta type spin default 0 min 0 max 200\n";
            std::cout << "option name tm_base_div type spin default 29 min 14 max 40\n";
            std::cout << "option name tm_inc_pct type spin default 58 min 30 max 100\n";
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            while (iss >> tok) {
                if (tok == "name") iss >> name;
                else if (tok == "value") iss >> val;
            }
            if (name == "Hash" && !val.empty()) {
                int mb = std::clamp(std::stoi(val), 1, 1024);
                searcher.tt.resize(static_cast<size_t>(mb));
            } else if (name == "Threads" && !val.empty()) {
                int nt = std::clamp(std::stoi(val), 1, 16);
                searcher.set_threads(nt);
            } else if (!val.empty()) {
                int v = std::stoi(val);
                if (name == "lmr_base")        { searcher.sp.lmr_base = v; searcher.rebuild_lmr(); }
                else if (name == "lmr_div")    { searcher.sp.lmr_div = v; searcher.rebuild_lmr(); }
                else if (name == "lmr_cut")    searcher.sp.lmr_cut = v;
                else if (name == "lmr_hist_div") searcher.sp.lmr_hist_div = v;
                else if (name == "lmr_not_imp") searcher.sp.lmr_not_imp = v;
                else if (name == "lmr_tt_cap") searcher.sp.lmr_tt_cap = v;
                else if (name == "lmr_ttpv") searcher.sp.lmr_ttpv = v;
                else if (name == "rfp_mult")   searcher.sp.rfp_mult = v;
                else if (name == "rfp_imp")    searcher.sp.rfp_imp = v;
                else if (name == "rfp_doubt")  searcher.sp.rfp_doubt = v;
                else if (name == "razor_mult") searcher.sp.razor_mult = v;
                else if (name == "razor_doubt") searcher.sp.razor_doubt = v;
                else if (name == "nmp_base")   searcher.sp.nmp_base = v;
                else if (name == "nmp_div")    searcher.sp.nmp_div = v;
                else if (name == "nmp_eval_div") searcher.sp.nmp_eval_div = v;
                else if (name == "fp_mult")    searcher.sp.fp_mult = v;
                else if (name == "fp_base")    searcher.sp.fp_base = v;
                else if (name == "fp_doubt")   searcher.sp.fp_doubt = v;
                else if (name == "lmr_doubt")  searcher.sp.lmr_doubt = v;
                else if (name == "qs_doubt")   searcher.sp.qs_doubt = v;
                else if (name == "lmp_base")   searcher.sp.lmp_base = v;
                else if (name == "hist_prune_mult") searcher.sp.hist_prune_mult = v;
                else if (name == "see_q_mult") searcher.sp.see_q_mult = v;
                else if (name == "see_bad_cap") searcher.sp.see_bad_cap = v;
                else if (name == "probcut_margin") searcher.sp.probcut_margin = v;
                else if (name == "qs_futility") searcher.sp.qs_futility = v;
                else if (name == "qs_delta")   searcher.sp.qs_delta = v;
                else if (name == "lazy_qs")    searcher.sp.lazy_qs = v;
                else if (name == "lazy_nm")    searcher.sp.lazy_nm = v;
                else if (name == "corr_scale") searcher.sp.corr_scale = v;
                else if (name == "asp_delta")  searcher.sp.asp_delta = v;
                else if (name == "threat_retreat") searcher.sp.threat_retreat = v;
                else if (name == "sing_margin") searcher.sp.sing_margin = v;
                else if (name == "nm_near_beta") searcher.sp.nm_near_beta = v;
                else if (name == "tm_base_div") searcher.sp.tm_base_div = v;
                else if (name == "tm_inc_pct") searcher.sp.tm_inc_pct = v;
            }
        } else if (cmd == "ucinewgame") {
            searcher.tt.clear();
            searcher.clear_heuristics();
            board.set_fen(STARTPOS_FEN);
        } else if (cmd == "position") {
            std::string sub;
            iss >> sub;
            if (sub == "startpos") {
                board.set_fen(STARTPOS_FEN);
                iss >> sub; // optional "moves"
            } else if (sub == "fen") {
                std::string fen, tok;
                while (iss >> tok && tok != "moves") {
                    if (!fen.empty()) fen += ' ';
                    fen += tok;
                }
                board.set_fen(fen);
                sub = tok;
            }
            if (sub == "moves") {
                std::string mstr;
                while (iss >> mstr) {
                    Move m = board.parse_uci_move(mstr);
                    if (m != MOVE_NONE) board.make_move(m);
                }
                board.sync_nn_full(); // Reset NN accumulator stack pointer to 0 at root
            }
        } else if (cmd == "go") {
            SearchLimits lim;
            int64_t wtime = 0, btime = 0, winc = 0, binc = 0, movetime = 0;
            int movestogo = 0;
            std::string tok;
            while (iss >> tok) {
                if (tok == "depth") iss >> lim.max_depth;
                else if (tok == "nodes") iss >> lim.max_nodes;
                else if (tok == "movetime") iss >> movetime;
                else if (tok == "wtime") iss >> wtime;
                else if (tok == "btime") iss >> btime;
                else if (tok == "winc") iss >> winc;
                else if (tok == "binc") iss >> binc;
                else if (tok == "movestogo") iss >> movestogo;
                else if (tok == "infinite") lim.infinite = true;
            }

            if (movetime > 0) {
                int64_t safe_mt = std::max<int64_t>(5, movetime - 15);
                lim.soft_ms = safe_mt;
                lim.hard_ms = safe_mt;
            } else if (!lim.infinite && (wtime > 0 || btime > 0)) {
                int64_t rem = (board.side == WHITE) ? wtime : btime;
                int64_t inc = (board.side == WHITE) ? winc  : binc;
                int64_t overhead = 20;
                int64_t usable = std::max<int64_t>(1, rem - overhead);
                int64_t div = (movestogo > 0) ? (movestogo + 2) : std::max(10, searcher.sp.tm_base_div);
                int64_t target = usable / div + (inc * std::clamp(searcher.sp.tm_inc_pct, 20, 100)) / 100;
                int64_t max_soft = std::max<int64_t>(1, usable / 3);
                int64_t max_hard = std::max<int64_t>(2, (usable * 2) / 3);
                lim.soft_ms = std::clamp<int64_t>(target, 1, max_soft);
                lim.hard_ms = std::clamp<int64_t>(target * 3, 2, max_hard);
            } else if (!lim.infinite && lim.max_depth == 64 && lim.max_nodes == 0) {
                lim.max_depth = 10;
            }

            Move best = searcher.search(board, lim, true);
            std::cout << "bestmove " << move_to_uci(best) << std::endl;
        } else if (cmd == "eval") {
            auto feats = board.collect_active_features();
            float inc_val = eval.forward();
            float cold_val = eval.forward_cold(feats);
            bool exact = eval.verify_exact(feats);
            std::cout << "NN White-POV: " << inc_val << " cp (cold=" << cold_val
                      << " cp, incremental_exact=" << (exact ? "YES" : "NO")
                      << ", STM-POV=" << board.evaluate_stm() << " cp)" << std::endl;
        } else if (cmd == "perft") {
            int d = 4;
            iss >> d;
            uint64_t n = perft(board, d, false);
            std::cout << "perft(" << d << ") = " << n << std::endl;
        } else if (cmd == "quit") {
            break;
        }
    }
    return 0;
}
