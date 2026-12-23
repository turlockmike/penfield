#pragma once
// ============================================================================
// Grandmaster-Grade Alpha-Beta Search Engine v2
//   - 4-Bucket Cache-Line-Aligned TT with Static Eval Cache & Generation Aging
//   - Staged TT-First Move Ordering (skips movegen on TT cutoffs)
//   - 1-ply & 2-ply Continuation History + Capture History + Countermove + Killers
//   - Improving Heuristic, Razoring, Adaptive RFP, Adaptive NMP + Verification
//   - Singular Extensions + Multi-Cut, IIR, LMP, Futility, SEE Pruning
//   - History-Modulated LMR, Quiescence TT, Stability Time Mgmt, Lazy SMP
//   - 100% Pure Brain-Surgery NN Evaluation at every leaf!
// ============================================================================

#include "board.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

namespace chess {

constexpr int INF_SCORE  = 32000;
constexpr int MATE_SCORE = 30000;
constexpr int MATE_BOUND = 29000;
constexpr int NO_EVAL    = 32001;
constexpr int MAX_PLY    = 128;

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    uint32_t key32 = 0;
    Move best_move = MOVE_NONE;
    int16_t score = 0;
    int16_t static_eval = NO_EVAL;
    int8_t depth = -1;
    uint8_t gen_bound = 0; // bits 0..1: flag, bits 2..7: generation
    uint16_t pad = 0;

    inline uint8_t flag() const { return gen_bound & 3; }
    inline uint8_t gen() const { return gen_bound >> 2; }
};
static_assert(sizeof(TTEntry) == 16);

struct alignas(64) TTCluster {
    TTEntry entries[4];
};
static_assert(sizeof(TTCluster) == 64);

class TranspositionTable {
public:
    std::vector<TTCluster> table;
    size_t mask = 0;
    uint8_t generation = 0;

    TranspositionTable(size_t mb = 64) { resize(mb); }

    void resize(size_t mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t count = 1;
        while ((count << 1) * sizeof(TTCluster) <= bytes) count <<= 1;
        table.assign(count, TTCluster{});
        mask = count - 1;
    }

    void clear() {
        std::fill(table.begin(), table.end(), TTCluster{});
        generation = 0;
    }

    inline void new_search() {
        generation = (generation + 1) & 63;
    }

    inline bool probe(U64 key, TTEntry& out) const {
        const TTCluster& cl = table[key & mask];
        const uint32_t k32 = static_cast<uint32_t>(key >> 32);
        for (int i = 0; i < 4; ++i) {
            if (cl.entries[i].key32 == k32 && cl.entries[i].flag() != TT_NONE) {
                out = cl.entries[i];
                return true;
            }
        }
        return false;
    }

    inline void store(U64 key, Move best, int score, int static_eval, int depth, uint8_t flag, int ply) {
        TTCluster& cl = table[key & mask];
        const uint32_t k32 = static_cast<uint32_t>(key >> 32);

        if (score > MATE_BOUND) score += ply;
        else if (score < -MATE_BOUND) score -= ply;

        int replace_idx = 0;
        int worst_val = 1000000;

        for (int i = 0; i < 4; ++i) {
            TTEntry& e = cl.entries[i];
            if (e.key32 == k32 || e.flag() == TT_NONE) {
                if (e.key32 == k32 && flag != TT_EXACT && depth < e.depth - 3 && e.gen() == generation) {
                    if (best != MOVE_NONE && e.best_move == MOVE_NONE) e.best_move = best;
                    return;
                }
                replace_idx = i;
                break;
            }
            int age = (generation - e.gen()) & 63;
            int val = static_cast<int>(e.depth) - age * 4;
            if (val < worst_val) {
                worst_val = val;
                replace_idx = i;
            }
        }

        TTEntry& dst = cl.entries[replace_idx];
        if (best != MOVE_NONE || dst.key32 != k32) {
            dst.best_move = best;
        }
        dst.key32 = k32;
        dst.score = static_cast<int16_t>(score);
        dst.static_eval = static_cast<int16_t>(static_eval);
        dst.depth = static_cast<int8_t>(std::clamp(depth, -128, 127));
        dst.gen_bound = static_cast<uint8_t>((generation << 2) | (flag & 3));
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

struct SearchStack {
    int static_eval = NO_EVAL;
    Move move = MOVE_NONE;
    Move excluded_move = MOVE_NONE;
    Move killers[2]{};
    int moved_pc = -1; // color * 6 + pt
};

inline void update_hist_gravity(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -16384, 16384);
    entry = static_cast<int16_t>(entry + clamped - (static_cast<int>(entry) * std::abs(clamped)) / 16384);
}

struct WorkerData {
    uint64_t nodes = 0;
    int seldepth = 0;
    int thread_id = 0;

    SearchStack ss[MAX_PLY + 6]{};
    int16_t history[2][64][64]{};
    int16_t cap_hist[12][64][6]{};
    Move countermove[12][64]{};
    // 1-ply & 2-ply Continuation History: [prev_pc][prev_to][cur_pc][cur_to] (~1.18 MB)
    std::vector<int16_t> cont_hist;

    WorkerData() : cont_hist(12 * 64 * 12 * 64, 0) {}

    void clear_all() {
        std::memset(history, 0, sizeof(history));
        std::memset(cap_hist, 0, sizeof(cap_hist));
        std::memset(countermove, 0, sizeof(countermove));
        std::fill(cont_hist.begin(), cont_hist.end(), 0);
    }

    void decay_between_moves() {
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history[c][f][t] = static_cast<int16_t>(history[c][f][t] / 2);
        for (auto& v : cont_hist) v = static_cast<int16_t>(v / 2);
        for (int p = 0; p < 12; ++p)
            for (int sq = 0; sq < 64; ++sq)
                for (int c = 0; c < 6; ++c)
                    cap_hist[p][sq][c] = static_cast<int16_t>(cap_hist[p][sq][c] / 2);
    }

    inline int16_t& ch_entry(int prev_pc, int prev_to, int cur_pc, int cur_to) {
        size_t idx = (((static_cast<size_t>(prev_pc) * 64 + prev_to) * 12 + cur_pc) * 64 + cur_to);
        return cont_hist[idx];
    }

    inline int ch_get(int prev_pc, int prev_to, int cur_pc, int cur_to) const {
        size_t idx = (((static_cast<size_t>(prev_pc) * 64 + prev_to) * 12 + cur_pc) * 64 + cur_to);
        return cont_hist[idx];
    }
};

class Searcher {
public:
    TranspositionTable tt;
    std::atomic<bool> stop_flag{false};
    int num_threads = 1;

    std::chrono::steady_clock::time_point start_time;
    SearchLimits limits;
    uint64_t nodes = 0; // total nodes from last search

    int lmr_table[64][64]{};
    std::vector<std::unique_ptr<WorkerData>> workers;

    Searcher(size_t tt_mb = 64) : tt(tt_mb) {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                lmr_table[d][m] = static_cast<int>(0.75 + std::log(d) * std::log(m) / 2.05);
            }
        }
        set_threads(1);
    }

    void set_threads(int n) {
        num_threads = std::clamp(n, 1, 16);
        workers.clear();
        for (int i = 0; i < num_threads; ++i) {
            auto w = std::make_unique<WorkerData>();
            w->thread_id = i;
            workers.push_back(std::move(w));
        }
    }

    void clear_heuristics() {
        for (auto& w : workers) w->clear_all();
    }

    inline int64_t elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_time).count();
    }

    inline void check_time(WorkerData& w) {
        if (w.thread_id != 0) return;
        if (limits.max_nodes > 0 && w.nodes >= limits.max_nodes) {
            stop_flag.store(true, std::memory_order_relaxed);
            return;
        }
        if (limits.hard_ms > 0 && elapsed_ms() >= limits.hard_ms) {
            stop_flag.store(true, std::memory_order_relaxed);
        }
    }

    static constexpr int SEE_VAL[7] = {100, 325, 340, 510, 975, 20000, 0};

    static inline U64 attackers_to(const Board& b, int sq, U64 occ) {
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

    inline int quiet_history_score(const WorkerData& w, const Board& b, Move m, int ply) const {
        const int from = move_from(m);
        const int to = move_to(m);
        const int pc = b.side * 6 + b.pt_at(from);
        int sc = w.history[b.side][from][to];
        if (ply >= 1 && w.ss[ply - 1].moved_pc >= 0) {
            sc += w.ch_get(w.ss[ply - 1].moved_pc, move_to(w.ss[ply - 1].move), pc, to);
        }
        if (ply >= 2 && w.ss[ply - 2].moved_pc >= 0) {
            sc += w.ch_get(w.ss[ply - 2].moved_pc, move_to(w.ss[ply - 2].move), pc, to);
        }
        return sc;
    }

    inline int score_move(const WorkerData& w, const Board& b, Move m, Move tt_move, int ply) const {
        if (m == tt_move) return 20000000;
        const int from = move_from(m);
        const int to = move_to(m);

        if (move_is_capture(m) || move_is_promo(m)) {
            int victim = (move_flag(m) == MF_EP) ? PAWN : (b.is_empty(to) ? PAWN : b.pt_at(to));
            int attacker = b.pt_at(from);
            int pc = b.side * 6 + attacker;
            int mvvlva = SEE_VAL[victim] * 16 - attacker * 8;
            if (move_is_promo(m)) mvvlva += SEE_VAL[move_promo_pt(m)] * 12;
            int ch = w.cap_hist[pc][to][victim];
            int s = see(b, m);
            return (s >= 0) ? (10000000 + mvvlva + ch) : (-1000000 + s * 64 + ch);
        }

        if (m == w.ss[ply].killers[0]) return 9000000;
        if (m == w.ss[ply].killers[1]) return 8000000;
        if (ply >= 1 && w.ss[ply - 1].moved_pc >= 0) {
            if (m == w.countermove[w.ss[ply - 1].moved_pc][move_to(w.ss[ply - 1].move)]) {
                return 7000000;
            }
        }
        return quiet_history_score(w, b, m, ply);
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

    int qsearch(WorkerData& w, Board& b, int alpha, int beta, int ply) {
        if ((++w.nodes & 2047) == 0) check_time(w);
        if (stop_flag.load(std::memory_order_relaxed)) return 0;
        if (ply > w.seldepth) w.seldepth = ply;
        if (ply >= MAX_PLY - 1) return b.evaluate_stm();

        if (b.halfmove >= 100 || b.is_insufficient_material() || b.is_repetition()) return 0;

        const bool pv_node = (beta - alpha > 1);
        const bool in_chk = b.in_check(b.side);
        const int orig_alpha = alpha;

        // Quiescence TT Probe
        TTEntry tte;
        Move tt_move = MOVE_NONE;
        bool tt_hit = tt.probe(b.hash, tte);
        if (tt_hit) {
            tt_move = tte.best_move;
            if (!pv_node) {
                int tt_sc = TranspositionTable::score_from_tt(tte.score, ply);
                uint8_t fl = tte.flag();
                if (fl == TT_EXACT) return tt_sc;
                if (fl == TT_LOWER && tt_sc >= beta) return tt_sc;
                if (fl == TT_UPPER && tt_sc <= alpha) return tt_sc;
            }
        }

        int static_eval = NO_EVAL;
        int best_score = -INF_SCORE;
        if (!in_chk) {
            static_eval = (tt_hit && tte.static_eval != NO_EVAL) ? tte.static_eval : b.evaluate_stm();
            best_score = static_eval;
            if (best_score >= beta) return best_score;
            if (best_score > alpha) alpha = best_score;
        }

        MoveList ml;
        b.generate_moves(ml, !in_chk);
        int scores[256];
        for (int i = 0; i < ml.count; ++i) {
            scores[i] = score_move(w, b, ml.moves[i], tt_move, ply);
        }

        int legal = 0;
        Move best_move = MOVE_NONE;
        for (int i = 0; i < ml.count; ++i) {
            Move m = pick_best_move(ml, scores, i);

            if (!in_chk) {
                if (scores[i] < 0) continue; // SEE < 0 losing capture
                int victim = (move_flag(m) == MF_EP) ? PAWN : (b.is_empty(move_to(m)) ? NONE_PT : b.pt_at(move_to(m)));
                int delta = SEE_VAL[victim] + (move_is_promo(m) ? 850 : 0) + 180;
                if (static_eval + delta < alpha) continue;
            }

            if (!b.make_move(m)) continue;
            ++legal;
            int sc = -qsearch(w, b, -beta, -alpha, ply + 1);
            b.unmake_move(m);

            if (stop_flag.load(std::memory_order_relaxed)) return 0;
            if (sc > best_score) {
                best_score = sc;
                best_move = m;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) break;
                }
            }
        }

        if (in_chk && legal == 0) return -MATE_SCORE + ply;

        uint8_t flag = (best_score >= beta) ? TT_LOWER
                     : (best_score > orig_alpha) ? TT_EXACT : TT_UPPER;
        tt.store(b.hash, best_move, best_score, static_eval, 0, flag, ply);
        return best_score;
    }

    void update_quiet_histories(WorkerData& w, int side, Move m, int moved_pc, int ply, int bonus) {
        const int from = move_from(m);
        const int to = move_to(m);
        update_hist_gravity(w.history[side][from][to], bonus);
        if (ply >= 1 && w.ss[ply - 1].moved_pc >= 0) {
            update_hist_gravity(w.ch_entry(w.ss[ply - 1].moved_pc, move_to(w.ss[ply - 1].move), moved_pc, to), bonus);
        }
        if (ply >= 2 && w.ss[ply - 2].moved_pc >= 0) {
            update_hist_gravity(w.ch_entry(w.ss[ply - 2].moved_pc, move_to(w.ss[ply - 2].move), moved_pc, to), bonus);
        }
    }

    int negamax(WorkerData& w, Board& b, int depth, int alpha, int beta, int ply, bool allow_null) {
        if ((++w.nodes & 2047) == 0) check_time(w);
        if (stop_flag.load(std::memory_order_relaxed)) return 0;

        const bool root = (ply == 0);
        const bool pv_node = (beta - alpha > 1);

        if (!root) {
            if (b.halfmove >= 100 || b.is_insufficient_material() || b.is_repetition()) return 0;
            alpha = std::max(alpha, -MATE_SCORE + ply);
            beta  = std::min(beta,  MATE_SCORE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        const bool in_chk = b.in_check(b.side);
        if (in_chk && ply < MAX_PLY - 4) ++depth;

        if (depth <= 0 || ply >= MAX_PLY - 1) {
            return qsearch(w, b, alpha, beta, ply);
        }
        if (ply > w.seldepth) w.seldepth = ply;

        const int orig_alpha = alpha;
        const Move excluded = w.ss[ply].excluded_move;
        w.ss[ply + 1].killers[0] = MOVE_NONE;
        w.ss[ply + 1].killers[1] = MOVE_NONE;
        w.ss[ply + 1].excluded_move = MOVE_NONE;

        // TT Probe (skipped during singular extension sub-search!)
        TTEntry tte;
        bool tt_hit = false;
        Move tt_move = MOVE_NONE;
        int tt_score = NO_EVAL;

        if (excluded == MOVE_NONE) {
            tt_hit = tt.probe(b.hash, tte);
            if (tt_hit) {
                tt_move = tte.best_move;
                tt_score = TranspositionTable::score_from_tt(tte.score, ply);
                if (!pv_node && tte.depth >= depth) {
                    uint8_t fl = tte.flag();
                    if (fl == TT_EXACT) return tt_score;
                    if (fl == TT_LOWER && tt_score >= beta) return tt_score;
                    if (fl == TT_UPPER && tt_score <= alpha) return tt_score;
                }
            }
        }

        // Static Evaluation (cached from TT when available!)
        int static_eval = NO_EVAL;
        int eval = NO_EVAL;
        if (!in_chk) {
            static_eval = (tt_hit && tte.static_eval != NO_EVAL) ? tte.static_eval : b.evaluate_stm();
            eval = static_eval;
            // Refine eval using TT bound if more informative
            if (tt_hit && std::abs(tt_score) < MATE_BOUND) {
                uint8_t fl = tte.flag();
                if ((fl == TT_EXACT) || (fl == TT_LOWER && tt_score > eval) || (fl == TT_UPPER && tt_score < eval)) {
                    eval = tt_score;
                }
            }
        }
        w.ss[ply].static_eval = static_eval;

        const bool improving = !in_chk && ply >= 2
                            && w.ss[ply - 2].static_eval != NO_EVAL
                            && static_eval > w.ss[ply - 2].static_eval;

        // Razoring (shallow depth drop straight to qsearch)
        if (!pv_node && !in_chk && excluded == MOVE_NONE && depth <= 2 && eval + 280 * depth < alpha) {
            int qsc = qsearch(w, b, alpha, beta, ply);
            if (qsc < alpha) return qsc;
        }

        // Adaptive Reverse Futility Pruning (Static Null-Move Pruning)
        if (!pv_node && !in_chk && excluded == MOVE_NONE && depth <= 7 && std::abs(beta) < MATE_BOUND) {
            int rfp_margin = 75 * depth - (improving ? 20 * depth : 0);
            if (eval - rfp_margin >= beta) {
                return eval;
            }
        }

        // Adaptive Null-Move Pruning (+ Verification at high depth)
        if (allow_null && !pv_node && !in_chk && excluded == MOVE_NONE
            && depth >= 3 && eval >= beta && static_eval >= beta - 25 * depth
            && b.has_non_pawn_material(b.side)) {
            int R = 3 + depth / 3 + std::min(3, (eval - beta) / 200);
            w.ss[ply].move = MOVE_NONE;
            w.ss[ply].moved_pc = -1;
            b.make_null_move();
            int sc = -negamax(w, b, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
            b.unmake_null_move();
            if (stop_flag.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta) {
                if (sc >= MATE_BOUND) sc = beta;
                if (depth < 12 || std::abs(beta) >= MATE_BOUND) return sc;
                // Verification search at high depth to guard against zugzwang
                int vsc = negamax(w, b, depth - R, beta - 1, beta, ply, false);
                if (stop_flag.load(std::memory_order_relaxed)) return 0;
                if (vsc >= beta) return sc;
            }
        }

        // Internal Iterative Reductions (IIR)
        if (depth >= 4 && tt_move == MOVE_NONE && excluded == MOVE_NONE) {
            --depth;
        }

        // Staged Move Loop: Phase 0 = TT Move (avoids movegen on TT cutoffs!), Phase 1 = Full MoveList
        MoveList ml;
        int scores[256];
        bool moves_generated = false;
        const bool has_tt_move = (tt_move != MOVE_NONE && tt_move != excluded && b.is_pseudo_legal(tt_move));
        const bool tt_capture = has_tt_move && (move_is_capture(tt_move) || move_is_promo(tt_move));

        int legal = 0;
        int best_score = -INF_SCORE;
        Move best_move = MOVE_NONE;

        Move quiets_tried[64];
        int quiet_pcs[64];
        int n_quiets = 0;

        Move caps_tried[32];
        int cap_pcs[32];
        int cap_victims[32];
        int n_caps = 0;

        int total_phases = has_tt_move ? 2 : 1;
        for (int phase = 0; phase < total_phases; ++phase) {
            int count = 0;
            if (phase == 0 && has_tt_move) {
                count = 1;
            } else {
                if (!moves_generated) {
                    b.generate_moves(ml, false);
                    for (int i = 0; i < ml.count; ++i) {
                        scores[i] = score_move(w, b, ml.moves[i], tt_move, ply);
                    }
                    moves_generated = true;
                }
                count = ml.count;
            }

            for (int i = 0; i < count; ++i) {
                Move m = (phase == 0 && has_tt_move) ? tt_move : pick_best_move(ml, scores, i);
                if (m == excluded) continue;
                if (phase == 1 && has_tt_move && m == tt_move) continue;

                const bool is_quiet = !move_is_capture(m) && !move_is_promo(m);
                const int from = move_from(m);
                const int to = move_to(m);
                const int moved_pc = b.side * 6 + b.pt_at(from);
                const int victim_pt = (move_flag(m) == MF_EP) ? PAWN
                                    : (b.is_empty(to) ? PAWN : b.pt_at(to));

                // Quiet & Capture Pruning (non-root, after at least 1 legal move)
                if (!root && best_score > -MATE_BOUND && legal > 0) {
                    if (is_quiet) {
                        // Late Move Pruning (LMP)
                        int lmp_limit = improving ? (4 + depth * depth) : (2 + (depth * depth) / 2);
                        if (!pv_node && !in_chk && depth <= 5 && legal >= lmp_limit) continue;

                        // Futility Pruning
                        if (!pv_node && !in_chk && depth <= 5) {
                            int fp_margin = 90 * depth + (improving ? 80 : 30);
                            if (static_eval + fp_margin <= alpha) continue;
                        }

                        // Quiet SEE Pruning at low depth
                        if (!pv_node && depth <= 5 && see(b, m) < -25 * depth * depth) continue;
                    } else {
                        // Bad-Capture SEE Pruning at low depth
                        if (!pv_node && depth <= 6 && see(b, m) < -80 * depth) continue;
                    }
                }

                // Singular Extensions (SE) for strong TT move
                int extension = 0;
                if (!root && depth >= 7 && m == tt_move && excluded == MOVE_NONE
                    && tt_hit && tte.depth >= depth - 3
                    && (tte.flag() == TT_LOWER || tte.flag() == TT_EXACT)
                    && std::abs(tt_score) < MATE_BOUND) {
                    int se_beta = std::max(-MATE_BOUND, tt_score - 2 * depth);
                    int se_depth = (depth - 1) / 2;
                    w.ss[ply].excluded_move = m;
                    int se_sc = negamax(w, b, se_depth, se_beta - 1, se_beta, ply, false);
                    w.ss[ply].excluded_move = MOVE_NONE;
                    if (stop_flag.load(std::memory_order_relaxed)) return 0;

                    if (se_sc < se_beta) {
                        extension = 1;
                        if (!pv_node && se_sc < se_beta - 30 && ply < MAX_PLY / 2) {
                            extension = 2;
                        }
                    } else if (se_beta >= beta) {
                        return se_beta; // Multi-Cut!
                    }
                }

                if (!b.make_move(m)) continue;
                ++legal;

                w.ss[ply].move = m;
                w.ss[ply].moved_pc = moved_pc;

                int sc = 0;
                const int new_depth = depth - 1 + extension;
                const bool gives_chk = b.in_check(b.side);

                if (legal == 1) {
                    sc = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, true);
                } else {
                    int reduction = 0;
                    if (depth >= 3 && legal >= 3 && !in_chk) {
                        if (is_quiet) {
                            reduction = lmr_table[std::min(depth, 63)][std::min(legal, 63)];
                            if (pv_node) --reduction;
                            if (!improving) ++reduction;
                            if (tt_capture) ++reduction;
                            if (gives_chk) --reduction;
                            if (m == w.ss[ply].killers[0] || m == w.ss[ply].killers[1]) --reduction;
                            int h_sc = (phase == 1) ? scores[i] : 0;
                            if (h_sc < 5000000) {
                                reduction -= std::clamp(h_sc / 8192, -2, 2);
                            }
                            reduction = std::clamp(reduction, 0, new_depth - 1);
                        } else if (phase == 1 && scores[i] < 0 && !gives_chk) {
                            // Reduce losing captures slightly
                            reduction = std::clamp(lmr_table[std::min(depth, 63)][std::min(legal, 63)] / 2, 0, new_depth - 1);
                        }
                    }

                    sc = -negamax(w, b, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true);
                    if (sc > alpha && reduction > 0) {
                        sc = -negamax(w, b, new_depth, -alpha - 1, -alpha, ply + 1, true);
                    }
                    if (sc > alpha && sc < beta) {
                        sc = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, true);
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
                            int bonus = std::min(2000, depth * depth * 12 + depth * 20);
                            if (is_quiet) {
                                if (w.ss[ply].killers[0] != m) {
                                    w.ss[ply].killers[1] = w.ss[ply].killers[0];
                                    w.ss[ply].killers[0] = m;
                                }
                                if (ply >= 1 && w.ss[ply - 1].moved_pc >= 0) {
                                    w.countermove[w.ss[ply - 1].moved_pc][move_to(w.ss[ply - 1].move)] = m;
                                }
                                update_quiet_histories(w, b.side, m, moved_pc, ply, bonus);
                                for (int q = 0; q < n_quiets; ++q) {
                                    update_quiet_histories(w, b.side, quiets_tried[q], quiet_pcs[q], ply, -bonus);
                                }
                            } else {
                                update_hist_gravity(w.cap_hist[moved_pc][to][victim_pt], bonus);
                            }
                            for (int c = 0; c < n_caps; ++c) {
                                update_hist_gravity(w.cap_hist[cap_pcs[c]][move_to(caps_tried[c])][cap_victims[c]], -bonus);
                            }
                            goto done_moves;
                        }
                    }
                }

                if (is_quiet) {
                    if (n_quiets < 64) {
                        quiets_tried[n_quiets] = m;
                        quiet_pcs[n_quiets] = moved_pc;
                        ++n_quiets;
                    }
                } else {
                    if (n_caps < 32) {
                        caps_tried[n_caps] = m;
                        cap_pcs[n_caps] = moved_pc;
                        cap_victims[n_caps] = victim_pt;
                        ++n_caps;
                    }
                }
            }
        }

    done_moves:
        if (legal == 0) {
            if (excluded != MOVE_NONE) return alpha;
            return in_chk ? (-MATE_SCORE + ply) : 0;
        }

        if (excluded == MOVE_NONE) {
            uint8_t flag = (best_score <= orig_alpha) ? TT_UPPER
                         : (best_score >= beta)       ? TT_LOWER
                                                      : TT_EXACT;
            tt.store(b.hash, best_move, best_score, static_eval, depth, flag, ply);
        }
        return best_score;
    }

    std::vector<Move> extract_pv(Board& b, int max_len) {
        std::vector<Move> pv;
        std::vector<Move> made;
        for (int i = 0; i < max_len; ++i) {
            TTEntry e;
            if (!tt.probe(b.hash, e) || e.best_move == MOVE_NONE) break;
            Move m = e.best_move;
            if (!b.is_pseudo_legal(m) || !b.make_move(m)) break;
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

    Move search_worker(WorkerData& w, Board& b, bool verbose) {
        w.nodes = 0;
        w.decay_between_moves();
        for (int p = 0; p < MAX_PLY + 4; ++p) {
            w.ss[p].killers[0] = MOVE_NONE;
            w.ss[p].killers[1] = MOVE_NONE;
            w.ss[p].excluded_move = MOVE_NONE;
            w.ss[p].move = MOVE_NONE;
            w.ss[p].moved_pc = -1;
            w.ss[p].static_eval = NO_EVAL;
        }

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
        Move prev_best = MOVE_NONE;
        int stable_iters = 0;
        int max_d = std::min(limits.max_depth, MAX_PLY - 6);

        for (int depth = 1; depth <= max_d; ++depth) {
            w.seldepth = depth;
            int alpha = -INF_SCORE;
            int beta  =  INF_SCORE;
            int delta = 25;

            if (depth >= 4 && std::abs(prev_score) < MATE_BOUND) {
                alpha = std::max(-INF_SCORE, prev_score - delta);
                beta  = std::min( INF_SCORE, prev_score + delta);
            }

            int score = 0;
            while (true) {
                score = negamax(w, b, depth, alpha, beta, 0, true);
                if (stop_flag.load(std::memory_order_relaxed)) break;
                if (score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF_SCORE, alpha - delta);
                    delta += delta / 2 + 10;
                } else if (score >= beta) {
                    beta = std::min(INF_SCORE, beta + delta);
                    delta += delta / 2 + 10;
                } else {
                    break;
                }
            }

            if (stop_flag.load(std::memory_order_relaxed) && depth > 1) break;

            TTEntry root_tt;
            if (tt.probe(b.hash, root_tt) && root_tt.best_move != MOVE_NONE && b.is_pseudo_legal(root_tt.best_move)) {
                best_move = root_tt.best_move;
            }

            if (best_move == prev_best) ++stable_iters;
            else { prev_best = best_move; stable_iters = 0; }
            int score_drop = prev_score - score;
            prev_score = score;

            if (verbose && w.thread_id == 0) {
                uint64_t tot_nodes = 0;
                for (auto& wk : workers) tot_nodes += wk->nodes;
                int64_t ms = std::max<int64_t>(1, elapsed_ms());
                uint64_t nps = (tot_nodes * 1000ULL) / static_cast<uint64_t>(ms);
                std::cout << "info depth " << depth << " seldepth " << w.seldepth << " score ";
                if (score > MATE_BOUND) {
                    int m_plies = MATE_SCORE - score;
                    std::cout << "mate " << ((m_plies + 1) / 2);
                } else if (score < -MATE_BOUND) {
                    int m_plies = MATE_SCORE + score;
                    std::cout << "mate -" << ((m_plies + 1) / 2);
                } else {
                    std::cout << "cp " << score;
                }
                std::cout << " nodes " << tot_nodes << " nps " << nps << " time " << ms << " pv";
                auto pv = extract_pv(b, depth);
                if (pv.empty()) std::cout << " " << move_to_uci(best_move);
                else for (Move pm : pv) std::cout << " " << move_to_uci(pm);
                std::cout << std::endl;
            }

            if (w.thread_id == 0) {
                if (std::abs(score) > MATE_BOUND && depth >= 4) break;
                if (limits.soft_ms > 0) {
                    double scale = 1.0;
                    if (depth >= 7 && stable_iters >= 4 && score_drop < 15) scale = 0.65;
                    else if (score_drop > 35 || stable_iters == 0) scale = 1.35;
                    int64_t eff_soft = std::min<int64_t>(limits.hard_ms, static_cast<int64_t>(limits.soft_ms * scale));
                    if (elapsed_ms() >= eff_soft) break;
                }
            }
        }

        if (w.thread_id == 0) {
            stop_flag.store(true, std::memory_order_relaxed);
        }
        return best_move;
    }

    Move search(Board& b, const SearchLimits& lim, bool verbose = true) {
        limits = lim;
        stop_flag.store(false, std::memory_order_relaxed);
        start_time = std::chrono::steady_clock::now();
        tt.new_search();

        // Spawn helper Lazy SMP threads if num_threads > 1
        std::vector<std::thread> helper_threads;
        const bsnn::NetworkWeights* net_ptr = (b.nn != nullptr) ? b.nn->net : nullptr;

        for (int t = 1; t < num_threads; ++t) {
            Board b_copy = b;
            b_copy.nn = nullptr;
            helper_threads.emplace_back([this, t, b_copy, net_ptr]() mutable {
                bsnn::Evaluator local_eval;
                if (net_ptr) {
                    local_eval.init(net_ptr);
                    b_copy.attach_nn(&local_eval);
                }
                search_worker(*workers[t], b_copy, false);
            });
        }

        Move best = search_worker(*workers[0], b, verbose);
        stop_flag.store(true, std::memory_order_relaxed);
        for (auto& th : helper_threads) th.join();

        nodes = 0;
        for (auto& wk : workers) nodes += wk->nodes;
        return best;
    }
};

} // namespace chess
