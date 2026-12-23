#pragma once
// ============================================================================
// Alpha-Beta Search Engine (Iterative Deepening, Aspiration, TT, Quiescence,
// SEE, NMP, RFP, Futility, LMR, Killers, History) — Pure NN Leaf Evaluation
// ============================================================================

#include "board.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace chess {

constexpr int INF_SCORE  = 32000;
constexpr int MATE_SCORE = 30000;
constexpr int MATE_BOUND = 29000;
constexpr int MAX_PLY    = 128;

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    U64 key = 0;
    Move best_move = MOVE_NONE;
    int16_t score = 0;
    int8_t depth = -1;
    uint8_t flag = TT_NONE;
};

class TranspositionTable {
public:
    std::vector<TTEntry> table;
    size_t mask = 0;

    TranspositionTable(size_t mb = 64) { resize(mb); }

    void resize(size_t mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t count = 1;
        while ((count << 1) * sizeof(TTEntry) <= bytes) count <<= 1;
        table.assign(count, TTEntry{});
        mask = count - 1;
    }

    void clear() {
        std::fill(table.begin(), table.end(), TTEntry{});
    }

    inline TTEntry* probe(U64 key) {
        return &table[key & mask];
    }

    inline void store(U64 key, Move best, int score, int depth, uint8_t flag, int ply) {
        TTEntry& e = table[key & mask];
        if (score > MATE_BOUND) score += ply;
        else if (score < -MATE_BOUND) score -= ply;

        if (e.key != key || depth >= e.depth || flag == TT_EXACT) {
            e.key = key;
            if (best != MOVE_NONE || e.key != key) e.best_move = best;
            e.score = static_cast<int16_t>(score);
            e.depth = static_cast<int8_t>(depth);
            e.flag = flag;
        }
    }

    static inline int score_from_tt(int score, int ply) {
        if (score > MATE_BOUND) return score - ply;
        if (score < -MATE_BOUND) return score + ply;
        return score;
    }
};

struct SearchLimits {
    int max_depth = 64;
    int64_t soft_ms = 0;
    int64_t hard_ms = 0;
    uint64_t max_nodes = 0;
    bool infinite = false;
};

class Searcher {
public:
    TranspositionTable tt;
    std::atomic<bool> stop_flag{false};

    uint64_t nodes = 0;
    int seldepth = 0;
    std::chrono::steady_clock::time_point start_time;
    SearchLimits limits;

    Move killers[MAX_PLY][2]{};
    int history[2][64][64]{};
    int lmr_table[64][64]{};

    Searcher(size_t tt_mb = 64) : tt(tt_mb) {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                lmr_table[d][m] = static_cast<int>(0.75 + std::log(d) * std::log(m) / 2.25);
            }
        }
    }

    void clear_heuristics() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }

    inline int64_t elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_time).count();
    }

    inline void check_time() {
        if (limits.max_nodes > 0 && nodes >= limits.max_nodes) {
            stop_flag.store(true, std::memory_order_relaxed);
            return;
        }
        if (limits.hard_ms > 0 && elapsed_ms() >= limits.hard_ms) {
            stop_flag.store(true, std::memory_order_relaxed);
        }
    }

    // Static Exchange Evaluation (for move ordering and Q-search bad-capture pruning)
    static constexpr int SEE_VAL[7] = {100, 320, 330, 500, 950, 20000, 0};

    static U64 attackers_to(const Board& b, int sq, U64 occ) {
        const auto& tb = T();
        U64 atk = 0;
        atk |= tb.pawn_atk[BLACK][sq] & b.bb[WHITE][PAWN];
        atk |= tb.pawn_atk[WHITE][sq] & b.bb[BLACK][PAWN];
        atk |= tb.knight_atk[sq] & (b.bb[WHITE][KNIGHT] | b.bb[BLACK][KNIGHT]);
        atk |= tb.king_atk[sq] & (b.bb[WHITE][KING] | b.bb[BLACK][KING]);
        U64 bq = b.bb[WHITE][BISHOP] | b.bb[BLACK][BISHOP] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];
        U64 rq = b.bb[WHITE][ROOK] | b.bb[BLACK][ROOK] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];
        atk |= tb.bishop_attacks(sq, occ) & bq;
        atk |= tb.rook_attacks(sq, occ) & rq;
        return atk & occ;
    }

    static int see(const Board& b, Move m) {
        if (move_flag(m) == MF_EP) return 0;
        const int from = move_from(m);
        const int to = move_to(m);
        int gain[32];
        int d = 0;

        int victim_pt = b.is_empty(to) ? NONE_PT : b.pt_at(to);
        int atk_pt = b.pt_at(from);
        if (move_is_promo(m)) {
            gain[0] = SEE_VAL[victim_pt] + SEE_VAL[move_promo_pt(m)] - SEE_VAL[PAWN];
            atk_pt = move_promo_pt(m);
        } else {
            gain[0] = SEE_VAL[victim_pt];
        }

        U64 occ = b.all_occ ^ (1ULL << from);
        U64 atk = attackers_to(b, to, occ);
        int stm = b.side ^ 1;
        const auto& tb = T();
        U64 bq = b.bb[WHITE][BISHOP] | b.bb[BLACK][BISHOP] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];
        U64 rq = b.bb[WHITE][ROOK] | b.bb[BLACK][ROOK] | b.bb[WHITE][QUEEN] | b.bb[BLACK][QUEEN];

        while (true) {
            ++d;
            gain[d] = SEE_VAL[atk_pt] - gain[d - 1];
            if (std::max(-gain[d - 1], gain[d]) < 0) break;

            U64 side_atk = atk & b.occ[stm];
            if (!side_atk) break;

            int next_sq = -1;
            for (int pt = PAWN; pt <= KING; ++pt) {
                U64 sub = side_atk & b.bb[stm][pt];
                if (sub) {
                    next_sq = lsb(sub);
                    atk_pt = pt;
                    break;
                }
            }
            if (next_sq < 0) break;

            occ ^= (1ULL << next_sq);
            if (atk_pt == PAWN || atk_pt == BISHOP || atk_pt == QUEEN)
                atk |= tb.bishop_attacks(to, occ) & bq;
            if (atk_pt == ROOK || atk_pt == QUEEN)
                atk |= tb.rook_attacks(to, occ) & rq;
            atk &= occ;
            stm ^= 1;
        }

        while (--d) {
            gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
        }
        return gain[0];
    }

    inline int score_move(const Board& b, Move m, Move tt_move, int ply) const {
        if (m == tt_move) return 2000000;
        if (move_is_capture(m) || move_is_promo(m)) {
            int victim = (move_flag(m) == MF_EP) ? PAWN : (b.is_empty(move_to(m)) ? NONE_PT : b.pt_at(move_to(m)));
            int attacker = b.pt_at(move_from(m));
            int mvvlva = SEE_VAL[victim] * 10 - attacker;
            if (move_is_promo(m)) mvvlva += SEE_VAL[move_promo_pt(m)] * 8;
            int s = see(b, m);
            return (s >= 0) ? (1000000 + mvvlva + s) : (-100000 + s);
        }
        if (m == killers[ply][0]) return 900000;
        if (m == killers[ply][1]) return 800000;
        return history[b.side][move_from(m)][move_to(m)];
    }

    static inline Move pick_best_move(MoveList& ml, int* scores, int idx) {
        int best_i = idx;
        int best_s = scores[idx];
        for (int i = idx + 1; i < ml.count; ++i) {
            if (scores[i] > best_s) {
                best_s = scores[i];
                best_i = i;
            }
        }
        if (best_i != idx) {
            std::swap(ml.moves[idx], ml.moves[best_i]);
            std::swap(scores[idx], scores[best_i]);
        }
        return ml.moves[idx];
    }

    int qsearch(Board& b, int alpha, int beta, int ply) {
        if ((++nodes & 2047) == 0) check_time();
        if (stop_flag.load(std::memory_order_relaxed)) return 0;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return b.evaluate_stm();

        const bool in_chk = b.in_check(b.side);
        int stand_pat = -INF_SCORE;
        if (!in_chk) {
            stand_pat = b.evaluate_stm();
            if (stand_pat >= beta) return beta;
            if (stand_pat > alpha) alpha = stand_pat;
        }

        MoveList ml;
        b.generate_moves(ml, !in_chk); // If in check, generate all evasions!
        int scores[256];
        for (int i = 0; i < ml.count; ++i) {
            scores[i] = score_move(b, ml.moves[i], MOVE_NONE, ply);
        }

        int legal = 0;
        for (int i = 0; i < ml.count; ++i) {
            Move m = pick_best_move(ml, scores, i);

            // Delta & SEE pruning for captures when not in check
            if (!in_chk) {
                int victim = (move_flag(m) == MF_EP) ? PAWN : (b.is_empty(move_to(m)) ? NONE_PT : b.pt_at(move_to(m)));
                int delta = SEE_VAL[victim] + (move_is_promo(m) ? 850 : 0) + 200;
                if (stand_pat + delta < alpha) continue;
                if (scores[i] < 0) continue; // SEE < 0 losing capture
            }

            if (!b.make_move(m)) continue;
            ++legal;
            int sc = -qsearch(b, -beta, -alpha, ply + 1);
            b.unmake_move(m);

            if (stop_flag.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta) return beta;
            if (sc > alpha) alpha = sc;
        }

        if (in_chk && legal == 0) return -MATE_SCORE + ply;
        return alpha;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply, bool allow_null) {
        if ((++nodes & 2047) == 0) check_time();
        if (stop_flag.load(std::memory_order_relaxed)) return 0;

        if (ply > 0) {
            if (b.halfmove >= 100 || b.is_repetition()) return 0;
            // Mate distance pruning
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,  MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        const bool in_chk = b.in_check(b.side);
        if (in_chk) ++depth; // Check extension

        if (depth <= 0 || ply >= MAX_PLY - 1) {
            return qsearch(b, alpha, beta, ply);
        }
        if (ply > seldepth) seldepth = ply;

        const bool pv_node = (beta - alpha > 1);
        const int orig_alpha = alpha;

        // TT Probe
        Move tt_move = MOVE_NONE;
        TTEntry* tte = tt.probe(b.hash);
        if (tte->key == b.hash) {
            tt_move = tte->best_move;
            if (!pv_node && tte->depth >= depth) {
                int tt_sc = TranspositionTable::score_from_tt(tte->score, ply);
                if (tte->flag == TT_EXACT) return tt_sc;
                if (tte->flag == TT_LOWER && tt_sc >= beta) return tt_sc;
                if (tte->flag == TT_UPPER && tt_sc <= alpha) return tt_sc;
            }
        }

        int static_eval = in_chk ? -INF_SCORE : b.evaluate_stm();

        // Reverse Futility Pruning (Static Null-Move Pruning)
        if (!pv_node && !in_chk && depth <= 6 && std::abs(beta) < MATE_BOUND) {
            int rfp_margin = 85 * depth;
            if (static_eval - rfp_margin >= beta) {
                return static_eval;
            }
        }

        // Null-Move Pruning
        if (allow_null && !pv_node && !in_chk && depth >= 3 && static_eval >= beta
            && b.has_non_pawn_material(b.side)) {
            int R = 2 + depth / 6;
            b.make_null_move();
            int sc = -negamax(b, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
            b.unmake_null_move();
            if (stop_flag.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta && sc < MATE_BOUND) return beta;
        }

        MoveList ml;
        b.generate_moves(ml, false);
        int scores[256];
        for (int i = 0; i < ml.count; ++i) {
            scores[i] = score_move(b, ml.moves[i], tt_move, ply);
        }

        int legal = 0;
        int best_score = -INF_SCORE;
        Move best_move = MOVE_NONE;
        Move quiets_tried[64];
        int n_quiets = 0;

        for (int i = 0; i < ml.count; ++i) {
            Move m = pick_best_move(ml, scores, i);
            const bool is_quiet = !move_is_capture(m) && !move_is_promo(m);

            // Futility pruning for late quiet moves at shallow depth
            if (!pv_node && !in_chk && legal > 0 && is_quiet && depth <= 3) {
                if (static_eval + 110 * depth <= alpha) continue;
            }

            if (!b.make_move(m)) continue;
            ++legal;

            int sc = 0;
            const bool gives_chk = b.in_check(b.side);

            if (legal == 1) {
                sc = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                // Late Move Reductions (LMR)
                int reduction = 0;
                if (depth >= 3 && legal >= 4 && is_quiet && !in_chk && !gives_chk) {
                    reduction = lmr_table[std::min(depth, 63)][std::min(legal, 63)];
                    if (pv_node) --reduction;
                    if (m == killers[ply][0] || m == killers[ply][1]) --reduction;
                    reduction = std::clamp(reduction, 0, depth - 2);
                }

                // PVS zero-window search
                sc = -negamax(b, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && reduction > 0) {
                    sc = -negamax(b, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if (sc > alpha && sc < beta) {
                    sc = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }

            b.unmake_move(m);
            if (stop_flag.load(std::memory_order_relaxed)) return 0;

            if (sc > best_score) {
                best_score = sc;
                best_move = m;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) {
                        if (is_quiet) {
                            if (killers[ply][0] != m) {
                                killers[ply][1] = killers[ply][0];
                                killers[ply][0] = m;
                            }
                            int bonus = std::min(400, depth * depth * 4);
                            int& h = history[b.side][move_from(m)][move_to(m)];
                            h = std::min(32000, h + bonus);
                            for (int q = 0; q < n_quiets; ++q) {
                                int& hq = history[b.side][move_from(quiets_tried[q])][move_to(quiets_tried[q])];
                                hq = std::max(-32000, hq - bonus / 2);
                            }
                        }
                        break;
                    }
                }
            }

            if (is_quiet && n_quiets < 64) {
                quiets_tried[n_quiets++] = m;
            }
        }

        if (legal == 0) {
            return in_chk ? (-MATE_SCORE + ply) : 0;
        }

        uint8_t flag = (best_score <= orig_alpha) ? TT_UPPER
                     : (best_score >= beta)       ? TT_LOWER
                                                  : TT_EXACT;
        tt.store(b.hash, best_move, best_score, depth, flag, ply);
        return best_score;
    }

    std::vector<Move> extract_pv(Board& b, int max_len) {
        std::vector<Move> pv;
        std::vector<Move> made;
        for (int i = 0; i < max_len; ++i) {
            TTEntry* e = tt.probe(b.hash);
            if (e->key != b.hash || e->best_move == MOVE_NONE) break;
            Move m = e->best_move;
            // Validate legality
            MoveList ml;
            b.generate_moves(ml, false);
            bool found = false;
            for (int k = 0; k < ml.count; ++k) {
                if (ml.moves[k] == m) { found = true; break; }
            }
            if (!found || !b.make_move(m)) break;
            pv.push_back(m);
            made.push_back(m);
            if (b.is_repetition()) break;
        }
        while (!made.empty()) {
            b.unmake_move(made.back());
            made.pop_back();
        }
        return pv;
    }

    Move search(Board& b, const SearchLimits& lim, bool verbose = true) {
        limits = lim;
        stop_flag.store(false, std::memory_order_relaxed);
        nodes = 0;
        start_time = std::chrono::steady_clock::now();

        // Decay history between moves
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history[c][f][t] /= 2;
        std::memset(killers, 0, sizeof(killers));

        // Pick first legal move as emergency fallback
        Move best_move = MOVE_NONE;
        {
            MoveList ml;
            b.generate_moves(ml, false);
            for (int i = 0; i < ml.count; ++i) {
                if (b.make_move(ml.moves[i])) {
                    b.unmake_move(ml.moves[i]);
                    best_move = ml.moves[i];
                    break;
                }
            }
        }
        if (best_move == MOVE_NONE) return MOVE_NONE;

        int prev_score = 0;
        int max_d = std::min(limits.max_depth, MAX_PLY - 4);

        for (int depth = 1; depth <= max_d; ++depth) {
            seldepth = depth;
            int alpha = -INF_SCORE;
            int beta  =  INF_SCORE;
            int delta = 35;

            if (depth >= 4 && std::abs(prev_score) < MATE_BOUND) {
                alpha = std::max(-INF_SCORE, prev_score - delta);
                beta  = std::min( INF_SCORE, prev_score + delta);
            }

            int score = 0;
            while (true) {
                score = negamax(b, depth, alpha, beta, 0, true);
                if (stop_flag.load(std::memory_order_relaxed)) break;
                if (score <= alpha) {
                    alpha = std::max(-INF_SCORE, alpha - delta);
                    delta *= 2;
                } else if (score >= beta) {
                    beta = std::min(INF_SCORE, beta + delta);
                    delta *= 2;
                } else {
                    break;
                }
            }

            if (stop_flag.load(std::memory_order_relaxed) && depth > 1) break;

            prev_score = score;
            TTEntry* root_tt = tt.probe(b.hash);
            if (root_tt->key == b.hash && root_tt->best_move != MOVE_NONE) {
                best_move = root_tt->best_move;
            }

            if (verbose) {
                int64_t ms = std::max<int64_t>(1, elapsed_ms());
                uint64_t nps = (nodes * 1000ULL) / static_cast<uint64_t>(ms);
                std::cout << "info depth " << depth << " seldepth " << seldepth << " score ";
                if (score > MATE_BOUND) {
                    int m_plies = MATE_SCORE - score;
                    std::cout << "mate " << ((m_plies + 1) / 2);
                } else if (score < -MATE_BOUND) {
                    int m_plies = MATE_SCORE + score;
                    std::cout << "mate -" << ((m_plies + 1) / 2);
                } else {
                    std::cout << "cp " << score;
                }
                std::cout << " nodes " << nodes << " nps " << nps << " time " << ms << " pv";
                auto pv = extract_pv(b, depth);
                if (pv.empty()) {
                    std::cout << " " << move_to_uci(best_move);
                } else {
                    for (Move pm : pv) std::cout << " " << move_to_uci(pm);
                }
                std::cout << std::endl;
            }

            // Stop early if mate found or soft time limit exceeded
            if (std::abs(score) > MATE_BOUND && depth >= 4) break;
            if (limits.soft_ms > 0 && elapsed_ms() >= limits.soft_ms) break;
        }

        return best_move;
    }
};

} // namespace chess
