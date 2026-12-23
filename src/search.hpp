#pragma once
// ============================================================================
// Grandmaster-Grade Alpha-Beta Search Engine v3.0
//   - 4-Bucket Cache-Line-Aligned TT with Static Eval Cache & Generation Aging
//   - True 5-Stage Lazy MovePicker (TT -> Good Caps -> Killers/CM -> Quiets -> Bad Caps)
//   - 1-ply, 2-ply, and 4-ply Continuation History + Capture History + Countermove
//   - Improving Heuristic, CutNode Tracking, Razoring, Adaptive RFP
//   - ProbCut, Adaptive NMP + Verification, Singular + Multi-Cut + Negative Ext
//   - 7th-Rank Pawn Extension, IIR, LMP, Futility, History Leaf Pruning, SEE Pruning
//   - History-Modulated LMR with Deeper/Shallower Re-Search, QSearch TT
//   - Diversified Multi-Threaded Lazy SMP + Stability Time Management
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
    uint8_t gen_bound = 0;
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
    int moved_pc = -1;
};

inline void update_hist_gravity(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -16384, 16384);
    entry = static_cast<int16_t>(entry + clamped - (static_cast<int>(entry) * std::abs(clamped)) / 16384);
}

struct WorkerData {
    uint64_t nodes = 0;
    int seldepth = 0;
    int thread_id = 0;
    int completed_depth = 0;
    int best_score = -INF_SCORE;
    Move best_move = MOVE_NONE;
    uint64_t root_nodes[64][64]{};

    SearchStack ss[MAX_PLY + 6]{};
    int16_t history[2][64][64]{};
    int16_t cap_hist[12][64][6]{};
    Move countermove[12][64]{};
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
    uint64_t nodes = 0;

    int lmr_table[64][64]{};
    std::vector<std::unique_ptr<WorkerData>> workers;

    Searcher(size_t tt_mb = 64) : tt(tt_mb) {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                lmr_table[d][m] = static_cast<int>(1024.0 * (0.90 + std::log(d) * std::log(m) / 2.00));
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
        if (ply >= 4 && w.ss[ply - 4].moved_pc >= 0) {
            sc += w.ch_get(w.ss[ply - 4].moved_pc, move_to(w.ss[ply - 4].move), pc, to) / 2;
        }
        return sc;
    }

    inline int score_capture(const WorkerData& w, const Board& b, Move m) const {
        const int from = move_from(m);
        const int to = move_to(m);
        int victim = (move_flag(m) == MF_EP) ? PAWN : (b.is_empty(to) ? PAWN : b.pt_at(to));
        int attacker = b.pt_at(from);
        int pc = b.side * 6 + attacker;
        int mvvlva = SEE_VAL[victim] * 16 - attacker * 8;
        if (move_is_promo(m)) mvvlva += SEE_VAL[move_promo_pt(m)] * 12;
        return mvvlva + w.cap_hist[pc][to][victim];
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
            Move m = ml.moves[i];
            if (m == tt_move) {
                scores[i] = 20000000;
            } else if (move_is_capture(m) || move_is_promo(m)) {
                int s = see(b, m);
                scores[i] = (s >= 0) ? (10000000 + score_capture(w, b, m)) : (-1000000 + s * 64);
            } else {
                scores[i] = quiet_history_score(w, b, m, ply);
            }
        }

        int legal = 0;
        Move best_move = MOVE_NONE;
        for (int i = 0; i < ml.count; ++i) {
            Move m = pick_best_move(ml, scores, i);

            if (!in_chk) {
                if (scores[i] < 0) continue; // SEE < 0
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
        if (ply >= 4 && w.ss[ply - 4].moved_pc >= 0) {
            update_hist_gravity(w.ch_entry(w.ss[ply - 4].moved_pc, move_to(w.ss[ply - 4].move), moved_pc, to), bonus / 2);
        }
    }

    int negamax(WorkerData& w, Board& b, int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node) {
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

        int static_eval = NO_EVAL;
        int eval = NO_EVAL;
        if (!in_chk) {
            static_eval = (tt_hit && tte.static_eval != NO_EVAL) ? tte.static_eval : b.evaluate_stm();
            eval = static_eval;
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

        // Razoring
        if (!pv_node && !in_chk && excluded == MOVE_NONE && depth <= 2 && eval + 280 * depth < alpha) {
            int qsc = qsearch(w, b, alpha, beta, ply);
            if (qsc < alpha) return qsc;
        }

        // Adaptive Reverse Futility Pruning (RFP)
        if (!pv_node && !in_chk && excluded == MOVE_NONE && depth <= 7 && std::abs(beta) < MATE_BOUND) {
            int rfp_margin = 72 * depth - (improving ? 20 * depth : 0);
            if (eval - rfp_margin >= beta) {
                return eval;
            }
        }

        // Adaptive Null-Move Pruning + Zugzwang Verification
        if (allow_null && !pv_node && !in_chk && excluded == MOVE_NONE
            && depth >= 3 && eval >= beta && static_eval >= beta - 25 * depth
            && b.has_non_pawn_material(b.side)) {
            int R = 3 + depth / 3 + std::min(3, (eval - beta) / 200);
            w.ss[ply].move = MOVE_NONE;
            w.ss[ply].moved_pc = -1;
            b.make_null_move();
            int sc = -negamax(w, b, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node);
            b.unmake_null_move();
            if (stop_flag.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta) {
                if (sc >= MATE_BOUND) sc = beta;
                if (depth < 12 || std::abs(beta) >= MATE_BOUND) return sc;
                int vsc = negamax(w, b, depth - R, beta - 1, beta, ply, false, false);
                if (stop_flag.load(std::memory_order_relaxed)) return 0;
                if (vsc >= beta) return sc;
            }
        }

        // ProbCut (tactical capture pruning at depth >= 5)
        if (!pv_node && !in_chk && excluded == MOVE_NONE && depth >= 5 && std::abs(beta) < MATE_BOUND) {
            int pc_beta = beta + 200;
            int pc_depth = depth - 4;
            if (!(tt_hit && tte.depth >= pc_depth && tt_score < pc_beta)) {
                MoveList pc_caps;
                b.generate_moves(pc_caps, true);
                int pc_scores[256];
                for (int i = 0; i < pc_caps.count; ++i) {
                    pc_scores[i] = score_capture(w, b, pc_caps.moves[i]);
                }
                for (int i = 0; i < pc_caps.count; ++i) {
                    Move m = pick_best_move(pc_caps, pc_scores, i);
                    if (see(b, m) < pc_beta - static_eval) continue;
                    const int moved_pc = b.side * 6 + b.pt_at(move_from(m));
                    if (!b.make_move(m)) continue;
                    w.ss[ply].move = m;
                    w.ss[ply].moved_pc = moved_pc;
                    int sc = -qsearch(w, b, -pc_beta, -pc_beta + 1, ply + 1);
                    if (sc >= pc_beta) {
                        sc = -negamax(w, b, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, true, !cut_node);
                    }
                    b.unmake_move(m);
                    if (stop_flag.load(std::memory_order_relaxed)) return 0;
                    if (sc >= pc_beta) {
                        tt.store(b.hash, m, sc, static_eval, pc_depth + 1, TT_LOWER, ply);
                        return sc;
                    }
                }
            }
        }

        // Internal Iterative Reductions (IIR)
        if (depth >= 4 && tt_move == MOVE_NONE && excluded == MOVE_NONE) {
            --depth;
        }

        // ====================================================================
        // True 5-Stage Lazy MovePicker:
        //   Stage 0: TT Move (0 movegen)
        //   Stage 1: Good Captures (SEE >= 0) — skips generating quiets!
        //   Stage 2: Killers + Countermove (0 quiet movegen!)
        //   Stage 3: Quiet Moves (scored by Butterfly + 1/2/4-ply ContHist)
        //   Stage 4: Bad Captures (SEE < 0)
        // ====================================================================
        const bool has_tt_move = (tt_move != MOVE_NONE && tt_move != excluded && b.is_pseudo_legal(tt_move));
        const bool tt_capture = has_tt_move && (move_is_capture(tt_move) || move_is_promo(tt_move));

        Move k0 = w.ss[ply].killers[0];
        Move k1 = w.ss[ply].killers[1];
        Move cm = (ply >= 1 && w.ss[ply - 1].moved_pc >= 0)
                  ? w.countermove[w.ss[ply - 1].moved_pc][move_to(w.ss[ply - 1].move)] : MOVE_NONE;
        if (k0 == tt_move || k0 == excluded || move_is_capture(k0) || move_is_promo(k0) || !b.is_pseudo_legal(k0)) k0 = MOVE_NONE;
        if (k1 == tt_move || k1 == excluded || k1 == k0 || move_is_capture(k1) || move_is_promo(k1) || !b.is_pseudo_legal(k1)) k1 = MOVE_NONE;
        if (cm == tt_move || cm == excluded || cm == k0 || cm == k1 || move_is_capture(cm) || move_is_promo(cm) || !b.is_pseudo_legal(cm)) cm = MOVE_NONE;

        MoveList caps_ml, quiets_ml, bad_caps_ml;
        int cap_scores[256], quiet_scores[256], bad_cap_scores[256];
        int cap_idx = 0, quiet_idx = 0, bad_cap_idx = 0;

        Move special_quiets[3];
        int n_special = 0, special_idx = 0;
        if (k0 != MOVE_NONE) special_quiets[n_special++] = k0;
        if (k1 != MOVE_NONE) special_quiets[n_special++] = k1;
        if (cm != MOVE_NONE) special_quiets[n_special++] = cm;

        int stage = has_tt_move ? 0 : 1;
        bool caps_generated = false;
        bool quiets_generated = false;
        bool skip_quiets = false;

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

        while (true) {
            Move m = MOVE_NONE;
            int move_stage = stage;
            int move_hist_sc = 0;

            if (stage == 0) {
                m = tt_move;
                stage = 1;
            } else if (stage == 1) {
                if (!caps_generated) {
                    b.generate_moves(caps_ml, true);
                    for (int i = 0; i < caps_ml.count; ++i) {
                        cap_scores[i] = score_capture(w, b, caps_ml.moves[i]);
                    }
                    caps_generated = true;
                }
                while (cap_idx < caps_ml.count) {
                    Move cand = pick_best_move(caps_ml, cap_scores, cap_idx);
                    int csc = cap_scores[cap_idx];
                    ++cap_idx;
                    if (cand == tt_move || cand == excluded) continue;
                    int s = see(b, cand);
                    if (s >= 0) {
                        m = cand;
                        move_hist_sc = csc;
                        break;
                    } else {
                        bad_cap_scores[bad_caps_ml.count] = s; // store raw SEE for Stage 4 pruning!
                        bad_caps_ml.push(cand);
                    }
                }
                if (m == MOVE_NONE) { stage = 2; continue; }
            } else if (stage == 2) {
                if (skip_quiets || special_idx >= n_special) { stage = 3; continue; }
                m = special_quiets[special_idx++];
                move_hist_sc = 8000000;
            } else if (stage == 3) {
                if (skip_quiets) { stage = 4; continue; }
                if (!quiets_generated) {
                    b.generate_quiets(quiets_ml);
                    for (int i = 0; i < quiets_ml.count; ++i) {
                        quiet_scores[i] = quiet_history_score(w, b, quiets_ml.moves[i], ply);
                    }
                    quiets_generated = true;
                }
                while (quiet_idx < quiets_ml.count) {
                    Move cand = pick_best_move(quiets_ml, quiet_scores, quiet_idx);
                    int qsc = quiet_scores[quiet_idx];
                    ++quiet_idx;
                    if (cand == tt_move || cand == excluded || cand == k0 || cand == k1 || cand == cm) continue;
                    m = cand;
                    move_hist_sc = qsc;
                    break;
                }
                if (m == MOVE_NONE) { stage = 4; continue; }
            } else if (stage == 4) {
                if (bad_cap_idx >= bad_caps_ml.count) break;
                m = pick_best_move(bad_caps_ml, bad_cap_scores, bad_cap_idx);
                move_hist_sc = bad_cap_scores[bad_cap_idx]; // stores SEE value directly!
                ++bad_cap_idx;
            } else {
                break;
            }

            if (m == MOVE_NONE) break;

            const bool is_quiet = !move_is_capture(m) && !move_is_promo(m);
            const int from = move_from(m);
            const int to = move_to(m);
            const int pt = b.pt_at(from);
            const int moved_pc = b.side * 6 + pt;
            const int victim_pt = (move_flag(m) == MF_EP) ? PAWN
                                : (b.is_empty(to) ? PAWN : b.pt_at(to));

            // Quiet & Capture Pruning
            if (!root && best_score > -MATE_BOUND && legal > 0) {
                if (is_quiet) {
                    int lmp_limit = improving ? (4 + depth * depth) : (2 + (depth * depth) / 2);
                    if (!pv_node && !in_chk && depth <= 6 && legal >= lmp_limit) {
                        skip_quiets = true;
                        continue;
                    }
                    if (!pv_node && !in_chk && depth <= 6) {
                        int fp_margin = 85 * depth + (improving ? 75 : 25);
                        if (static_eval + fp_margin <= alpha) {
                            skip_quiets = true;
                            continue;
                        }
                    }
                    if (!pv_node && !in_chk && depth <= 4 && move_stage == 3 && move_hist_sc < -2200 * depth) {
                        continue;
                    }
                    if (!pv_node && depth <= 6 && see(b, m) < -22 * depth * depth) continue;
                } else if (move_stage == 4) {
                    if (!pv_node && depth <= 6 && move_hist_sc < -75 * depth) continue;
                }
            }

            // Extensions: Singular + Multi-Cut + Negative Extension + 7th-Rank Pawn Push
            int extension = 0;
            if (!root && depth >= 7 && m == tt_move && excluded == MOVE_NONE
                && tt_hit && tte.depth >= depth - 3
                && (tte.flag() == TT_LOWER || tte.flag() == TT_EXACT)
                && std::abs(tt_score) < MATE_BOUND) {
                int se_beta = std::max(-MATE_BOUND, tt_score - 2 * depth);
                int se_depth = (depth - 1) / 2;
                w.ss[ply].excluded_move = m;
                int se_sc = negamax(w, b, se_depth, se_beta - 1, se_beta, ply, false, cut_node);
                w.ss[ply].excluded_move = MOVE_NONE;
                if (stop_flag.load(std::memory_order_relaxed)) return 0;

                if (se_sc < se_beta) {
                    extension = 1;
                    if (!pv_node && se_sc < se_beta - 30 && ply < MAX_PLY / 2) extension = 2;
                } else if (se_beta >= beta) {
                    return se_beta; // Multi-Cut!
                } else if (tt_score >= beta) {
                    extension = -2; // Negative extension on non-singular fail-high TT move
                } else if (cut_node) {
                    extension = -1;
                }
            } else if (!root && !in_chk && depth >= 4 && pt == PAWN
                       && ((b.side == WHITE && (to >> 3) == 6) || (b.side == BLACK && (to >> 3) == 1))) {
                extension = 1; // 7th-rank pawn push extension (capped to depth >= 4)
            }

            const uint64_t nodes_before = root ? w.nodes : 0;

            if (!b.make_move(m)) continue;
            ++legal;

            w.ss[ply].move = m;
            w.ss[ply].moved_pc = moved_pc;

            int sc = 0;
            const int new_depth = depth - 1 + extension;
            const bool gives_chk = b.in_check(b.side);

            if (legal == 1) {
                sc = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, true, pv_node ? false : !cut_node);
            } else {
                int reduction = 0;
                if (depth >= 3 && legal >= 3 && !in_chk) {
                    if (is_quiet) {
                        int r = lmr_table[std::min(depth, 63)][std::min(legal, 63)];
                        if (pv_node) r -= 1024;
                        if (cut_node) r += 1024;
                        if (!improving) r += 1024;
                        if (tt_capture) r += 768;
                        if (gives_chk) r -= 1024;
                        if (move_stage == 2) r -= 1024;
                        if (move_stage == 3) {
                            r -= std::clamp(move_hist_sc / 12, -2048, 2048);
                        }
                        reduction = std::clamp((r + 512) / 1024, 0, new_depth - 1);
                    } else if (move_stage == 4 && !gives_chk) {
                        int r = lmr_table[std::min(depth, 63)][std::min(legal, 63)] / 2;
                        reduction = std::clamp(r / 1024, 0, new_depth - 1);
                    }
                }

                sc = -negamax(w, b, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                if (sc > alpha && reduction > 0) {
                    sc = -negamax(w, b, new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if (sc > alpha && sc < beta) {
                    sc = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, true, false);
                }
            }

            b.unmake_move(m);
            if (root) {
                w.root_nodes[from][to] += (w.nodes - nodes_before);
            }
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
                        break;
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
        w.completed_depth = 0;
        w.best_score = -INF_SCORE;
        w.best_move = MOVE_NONE;
        std::memset(w.root_nodes, 0, sizeof(w.root_nodes));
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
        w.best_move = best_move;
        if (best_move == MOVE_NONE) return MOVE_NONE;

        int prev_score = 0;
        Move prev_best = MOVE_NONE;
        int stable_iters = 0;
        int max_d = std::min(limits.max_depth, MAX_PLY - 6);

        for (int depth = 1; depth <= max_d; ++depth) {
            // Lazy SMP depth diversification for helper threads
            if (w.thread_id > 0 && depth >= 4 && ((depth + w.thread_id) % 2 == 0) && (w.thread_id % 2 == 1)) {
                continue;
            }
            if (w.thread_id > 0 && depth >= 6 && ((depth + w.thread_id) % 3 == 0)) {
                continue;
            }

            w.seldepth = depth;
            int alpha = -INF_SCORE;
            int beta  =  INF_SCORE;
            int delta = 22 + (w.thread_id % 4) * 4;

            if (depth >= 4 && std::abs(prev_score) < MATE_BOUND) {
                alpha = std::max(-INF_SCORE, prev_score - delta);
                beta  = std::min( INF_SCORE, prev_score + delta);
            }

            int score = 0;
            while (true) {
                score = negamax(w, b, depth, alpha, beta, 0, true, false);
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

            w.completed_depth = depth;
            w.best_score = score;
            w.best_move = best_move;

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
                    if (depth >= 7 && w.nodes > 0) {
                        double bm_frac = static_cast<double>(w.root_nodes[move_from(best_move)][move_to(best_move)])
                                       / static_cast<double>(w.nodes);
                        // Stockfish-style node-fraction TM: clear favorite -> stop early, tight race -> extend!
                        double node_tm = (1.55 - bm_frac) * 1.15;
                        scale *= std::clamp(node_tm, 0.55, 1.55);
                    }
                    if (depth >= 7 && stable_iters >= 5 && score_drop < 12) scale *= 0.80;
                    else if (score_drop > 30 || stable_iters == 0) scale *= 1.30;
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

        // Lazy SMP Best-Thread Voting: prefer a helper that reached higher depth with equal/better score!
        WorkerData* best_w = workers[0].get();
        int min_score = best_w->best_score;
        for (auto& wk : workers) {
            if (wk->completed_depth > 0 && wk->best_score < min_score) min_score = wk->best_score;
        }
        auto vote_val = [&](const WorkerData* wk) -> int64_t {
            if (wk->completed_depth <= 0 || wk->best_move == MOVE_NONE) return -1;
            return static_cast<int64_t>(wk->best_score - min_score + 14) * wk->completed_depth;
        };
        if (num_threads > 1) {
            for (int t = 1; t < num_threads; ++t) {
                WorkerData* cand = workers[t].get();
                if (cand->best_move == MOVE_NONE || cand->completed_depth <= 0) continue;
                if (cand->best_score > MATE_BOUND && cand->best_score > best_w->best_score) {
                    best_w = cand;
                } else if (best_w->best_score <= MATE_BOUND && cand->completed_depth >= best_w->completed_depth
                           && vote_val(cand) > vote_val(best_w)) {
                    best_w = cand;
                }
            }
            if (best_w->best_move != MOVE_NONE && b.is_pseudo_legal(best_w->best_move)) {
                best = best_w->best_move;
            }
        }

        nodes = 0;
        for (auto& wk : workers) nodes += wk->nodes;
        return best;
    }
};

} // namespace chess
