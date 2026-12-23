#pragma once
// ============================================================================
// Fast C++20 Bitboard Chess Board, Attack Tables, MoveGen, Zobrist, and
// Incremental Neural-Network Feature Binding
// ============================================================================

#include "nn.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace chess {

using U64 = uint64_t;

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NONE_PT = 6 };

constexpr int WK_CR = 1;
constexpr int WQ_CR = 2;
constexpr int BK_CR = 4;
constexpr int BQ_CR = 8;

constexpr int FEAT_WK_CASTLE = 768;
constexpr int FEAT_WQ_CASTLE = 769;
constexpr int FEAT_BK_CASTLE = 770;
constexpr int FEAT_BQ_CASTLE = 771;
constexpr int FEAT_STM       = 772;

inline constexpr int feat_idx(int c, int pt, int sq) {
    return (c * 6 + pt) * 64 + sq;
}

inline int lsb(U64 b) { return std::countr_zero(b); }
inline int pop_lsb(U64& b) {
    int sq = std::countr_zero(b);
    b &= b - 1;
    return sq;
}
inline int popcount(U64 b) { return std::popcount(b); }

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_H = 0x8080808080808080ULL;
constexpr U64 NOT_FILE_A = ~FILE_A;
constexpr U64 NOT_FILE_H = ~FILE_H;

// Move encoding (uint32_t):
// bits 0..5: from
// bits 6..11: to
// bits 12..15: flags (0=quiet, 1=double_push, 2=k_castle, 3=q_castle,
//                     4=capture, 5=ep_capture,
//                     8..11=promo (N,B,R,Q), 12..15=promo_capture (N,B,R,Q))
using Move = uint32_t;
constexpr Move MOVE_NONE = 0;

enum MoveFlag : uint32_t {
    MF_QUIET      = 0,
    MF_DOUBLE     = 1,
    MF_KCASTLE    = 2,
    MF_QCASTLE    = 3,
    MF_CAPTURE    = 4,
    MF_EP         = 5,
    MF_PROMO_N    = 8,
    MF_PROMO_B    = 9,
    MF_PROMO_R    = 10,
    MF_PROMO_Q    = 11,
    MF_PCAP_N     = 12,
    MF_PCAP_B     = 13,
    MF_PCAP_R     = 14,
    MF_PCAP_Q     = 15,
};

inline constexpr Move make_move_enc(int from, int to, uint32_t flag) {
    return static_cast<uint32_t>(from) | (static_cast<uint32_t>(to) << 6) | (flag << 12);
}
inline constexpr int move_from(Move m) { return m & 63; }
inline constexpr int move_to(Move m) { return (m >> 6) & 63; }
inline constexpr uint32_t move_flag(Move m) { return (m >> 12) & 15; }
inline constexpr bool move_is_capture(Move m) { return (move_flag(m) & 4) != 0; }
inline constexpr bool move_is_promo(Move m) { return (move_flag(m) & 8) != 0; }
inline constexpr int move_promo_pt(Move m) { return KNIGHT + (move_flag(m) & 3); }

inline std::string sq_to_str(int sq) {
    std::string s(2, ' ');
    s[0] = static_cast<char>('a' + (sq & 7));
    s[1] = static_cast<char>('1' + (sq >> 3));
    return s;
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s = sq_to_str(move_from(m)) + sq_to_str(move_to(m));
    if (move_is_promo(m)) {
        static constexpr char pc[4] = {'n', 'b', 'r', 'q'};
        s.push_back(pc[move_flag(m) & 3]);
    }
    return s;
}

// ============================================================================
// Precomputed Attack Tables & Zobrist Keys
// ============================================================================
struct Tables {
    U64 knight_atk[64]{};
    U64 king_atk[64]{};
    U64 pawn_atk[2][64]{};
    U64 ray_atk[8][64]{}; // N, NE, E, SE, S, SW, W, NW

    U64 zobrist_piece[2][6][64]{};
    U64 zobrist_castle[16]{};
    U64 zobrist_ep[9]{}; // 0..7 file, 8=none
    U64 zobrist_side = 0;

    int castling_mask[64]{};

    Tables() {
        // SplitMix64 deterministic PRNG for Zobrist
        U64 seed = 0x9E3779B97F4A7C15ULL;
        auto next_u64 = [&]() {
            U64 z = (seed += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        for (int c = 0; c < 2; ++c)
            for (int pt = 0; pt < 6; ++pt)
                for (int sq = 0; sq < 64; ++sq)
                    zobrist_piece[c][pt][sq] = next_u64();
        for (int i = 0; i < 16; ++i) zobrist_castle[i] = next_u64();
        for (int i = 0; i < 9; ++i) zobrist_ep[i] = next_u64();
        zobrist_side = next_u64();

        for (int sq = 0; sq < 64; ++sq) castling_mask[sq] = 15;
        castling_mask[0]  &= ~WQ_CR; // a1
        castling_mask[4]  &= ~(WK_CR | WQ_CR); // e1
        castling_mask[7]  &= ~WK_CR; // h1
        castling_mask[56] &= ~BQ_CR; // a8
        castling_mask[60] &= ~(BK_CR | BQ_CR); // e8
        castling_mask[63] &= ~BK_CR; // h8

        static constexpr int k_dr[8] = {1, 1, 0, -1, -1, -1, 0, 1};
        static constexpr int k_df[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        static constexpr int n_dr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
        static constexpr int n_df[8] = {1, 2, 2, 1, -1, -2, -2, -1};

        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, f = sq & 7;
            U64 ka = 0, na = 0;
            for (int d = 0; d < 8; ++d) {
                int nr = r + k_dr[d], nf = f + k_df[d];
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= (1ULL << (nr * 8 + nf));
                int kr = r + n_dr[d], kf = f + n_df[d];
                if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) na |= (1ULL << (kr * 8 + kf));

                U64 ray = 0;
                int cr = r + k_dr[d], cf = f + k_df[d];
                while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                    ray |= (1ULL << (cr * 8 + cf));
                    cr += k_dr[d];
                    cf += k_df[d];
                }
                ray_atk[d][sq] = ray;
            }
            king_atk[sq] = ka;
            knight_atk[sq] = na;

            U64 wpa = 0, bpa = 0;
            if (r < 7) {
                if (f > 0) wpa |= (1ULL << ((r + 1) * 8 + (f - 1)));
                if (f < 7) wpa |= (1ULL << ((r + 1) * 8 + (f + 1)));
            }
            if (r > 0) {
                if (f > 0) bpa |= (1ULL << ((r - 1) * 8 + (f - 1)));
                if (f < 7) bpa |= (1ULL << ((r - 1) * 8 + (f + 1)));
            }
            pawn_atk[WHITE][sq] = wpa;
            pawn_atk[BLACK][sq] = bpa;
        }
    }

    inline U64 ray_positive(int dir, int sq, U64 occ) const {
        U64 atk = ray_atk[dir][sq];
        U64 blk = atk & occ;
        if (blk) {
            int first = std::countr_zero(blk);
            atk ^= ray_atk[dir][first];
        }
        return atk;
    }

    inline U64 ray_negative(int dir, int sq, U64 occ) const {
        U64 atk = ray_atk[dir][sq];
        U64 blk = atk & occ;
        if (blk) {
            int first = 63 - std::countl_zero(blk);
            atk ^= ray_atk[dir][first];
        }
        return atk;
    }

    // Directions: 0=N(+8), 1=NE(+9), 2=E(+1), 3=SE(-7), 4=S(-8), 5=SW(-9), 6=W(-1), 7=NW(+7)
    inline U64 rook_attacks(int sq, U64 occ) const {
        return ray_positive(0, sq, occ) | ray_positive(2, sq, occ)
             | ray_negative(4, sq, occ) | ray_negative(6, sq, occ);
    }

    inline U64 bishop_attacks(int sq, U64 occ) const {
        return ray_positive(1, sq, occ) | ray_positive(7, sq, occ)
             | ray_negative(3, sq, occ) | ray_negative(5, sq, occ);
    }

    inline U64 queen_attacks(int sq, U64 occ) const {
        return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
    }
};

inline const Tables& T() {
    static const Tables tables;
    return tables;
}

struct UndoState {
    int castling = 0;
    int ep_sq = -1;
    int halfmove = 0;
    int captured_pt = NONE_PT;
    U64 hash = 0;
};

struct MoveList {
    Move moves[256];
    int count = 0;
    inline void push(Move m) { moves[count++] = m; }
};

class Board {
public:
    U64 bb[2][6]{};
    U64 occ[2]{};
    U64 all_occ = 0;
    uint8_t piece_on[64]{}; // encoded as (color<<3)|pt, or 0xFF if empty

    int side = WHITE;
    int castling = 0;
    int ep_sq = -1;
    int halfmove = 0;
    int fullmove = 1;
    U64 hash = 0;

    std::vector<UndoState> history;
    std::vector<U64> rep_stack; // position hashes for repetition detection

    bsnn::Evaluator* nn = nullptr;

    Board() { clear(); }

    void attach_nn(bsnn::Evaluator* eval) {
        nn = eval;
        sync_nn_full();
    }

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = all_occ = 0;
        std::memset(piece_on, 0xFF, sizeof(piece_on));
        side = WHITE;
        castling = 0;
        ep_sq = -1;
        halfmove = 0;
        fullmove = 1;
        hash = 0;
        history.clear();
        rep_stack.clear();
    }

    inline bool is_empty(int sq) const { return piece_on[sq] == 0xFF; }
    inline int color_at(int sq) const { return piece_on[sq] >> 3; }
    inline int pt_at(int sq) const { return piece_on[sq] & 7; }

    void put_piece(int c, int pt, int sq) {
        U64 b = 1ULL << sq;
        bb[c][pt] |= b;
        occ[c] |= b;
        all_occ |= b;
        piece_on[sq] = static_cast<uint8_t>((c << 3) | pt);
        hash ^= T().zobrist_piece[c][pt][sq];
    }

    void remove_piece(int c, int pt, int sq) {
        U64 b = 1ULL << sq;
        bb[c][pt] ^= b;
        occ[c] ^= b;
        all_occ ^= b;
        piece_on[sq] = 0xFF;
        hash ^= T().zobrist_piece[c][pt][sq];
    }

    void sync_nn_full() {
        if (!nn || !nn->net) return;
        nn->reset_empty();
        for (int c = 0; c < 2; ++c) {
            for (int pt = 0; pt < 6; ++pt) {
                U64 b = bb[c][pt];
                while (b) {
                    int sq = pop_lsb(b);
                    nn->add_feature(feat_idx(c, pt, sq));
                }
            }
        }
        if (castling & WK_CR) nn->add_feature(FEAT_WK_CASTLE);
        if (castling & WQ_CR) nn->add_feature(FEAT_WQ_CASTLE);
        if (castling & BK_CR) nn->add_feature(FEAT_BK_CASTLE);
        if (castling & BQ_CR) nn->add_feature(FEAT_BQ_CASTLE);
        if (side == WHITE)    nn->add_feature(FEAT_STM);
    }

    std::vector<int> collect_active_features() const {
        std::vector<int> feats;
        feats.reserve(40);
        for (int c = 0; c < 2; ++c) {
            for (int pt = 0; pt < 6; ++pt) {
                U64 b = bb[c][pt];
                while (b) {
                    feats.push_back(feat_idx(c, pt, pop_lsb(b)));
                }
            }
        }
        if (castling & WK_CR) feats.push_back(FEAT_WK_CASTLE);
        if (castling & WQ_CR) feats.push_back(FEAT_WQ_CASTLE);
        if (castling & BK_CR) feats.push_back(FEAT_BK_CASTLE);
        if (castling & BQ_CR) feats.push_back(FEAT_BQ_CASTLE);
        if (side == WHITE)    feats.push_back(FEAT_STM);
        return feats;
    }

    void set_fen(const std::string& fen) {
        clear();
        std::istringstream iss(fen);
        std::string board_s, side_s, castle_s, ep_s;
        iss >> board_s >> side_s >> castle_s >> ep_s;
        if (!(iss >> halfmove)) halfmove = 0;
        if (!(iss >> fullmove)) fullmove = 1;

        int r = 7, f = 0;
        for (char ch : board_s) {
            if (ch == '/') { --r; f = 0; }
            else if (ch >= '1' && ch <= '8') { f += (ch - '0'); }
            else {
                int c = (ch >= 'a') ? BLACK : WHITE;
                char lc = (ch >= 'a') ? ch : static_cast<char>(ch - 'A' + 'a');
                int pt = PAWN;
                if (lc == 'n') pt = KNIGHT;
                else if (lc == 'b') pt = BISHOP;
                else if (lc == 'r') pt = ROOK;
                else if (lc == 'q') pt = QUEEN;
                else if (lc == 'k') pt = KING;
                put_piece(c, pt, r * 8 + f);
                ++f;
            }
        }

        side = (side_s == "b") ? BLACK : WHITE;
        if (side == BLACK) hash ^= T().zobrist_side;

        castling = 0;
        if (castle_s.find('K') != std::string::npos) castling |= WK_CR;
        if (castle_s.find('Q') != std::string::npos) castling |= WQ_CR;
        if (castle_s.find('k') != std::string::npos) castling |= BK_CR;
        if (castle_s.find('q') != std::string::npos) castling |= BQ_CR;
        hash ^= T().zobrist_castle[castling];

        ep_sq = -1;
        if (ep_s.size() == 2 && ep_s[0] >= 'a' && ep_s[0] <= 'h' && ep_s[1] >= '1' && ep_s[1] <= '8') {
            ep_sq = (ep_s[1] - '1') * 8 + (ep_s[0] - 'a');
            hash ^= T().zobrist_ep[ep_sq & 7];
        } else {
            hash ^= T().zobrist_ep[8];
        }

        rep_stack.push_back(hash);
        sync_nn_full();
    }

    inline bool is_square_attacked(int sq, int by_color) const {
        const auto& tb = T();
        if (tb.pawn_atk[by_color ^ 1][sq] & bb[by_color][PAWN]) return true;
        if (tb.knight_atk[sq] & bb[by_color][KNIGHT]) return true;
        if (tb.king_atk[sq] & bb[by_color][KING]) return true;
        U64 rq = bb[by_color][ROOK] | bb[by_color][QUEEN];
        if (rq && (tb.rook_attacks(sq, all_occ) & rq)) return true;
        U64 bq = bb[by_color][BISHOP] | bb[by_color][QUEEN];
        if (bq && (tb.bishop_attacks(sq, all_occ) & bq)) return true;
        return false;
    }

    inline bool in_check(int c) const {
        return is_square_attacked(lsb(bb[c][KING]), c ^ 1);
    }

    inline bool has_non_pawn_material(int c) const {
        return (bb[c][KNIGHT] | bb[c][BISHOP] | bb[c][ROOK] | bb[c][QUEEN]) != 0;
    }

    inline bool is_repetition() const {
        int n = static_cast<int>(rep_stack.size());
        int limit = std::max(0, n - 1 - halfmove);
        for (int i = n - 3; i >= limit; i -= 2) {
            if (rep_stack[i] == hash) return true;
        }
        return false;
    }

    // Make move (returns false and undoes if own king is left in check)
    bool make_move(Move m) {
        UndoState u;
        u.castling = castling;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;

        const int us = side;
        const int them = us ^ 1;
        const int from = move_from(m);
        const int to = move_to(m);
        const uint32_t flag = move_flag(m);
        const int pt = pt_at(from);

        const bool use_nn = (nn != nullptr && nn->net != nullptr);
        if (use_nn) nn->push();

        // Remove old ep and castling from hash
        hash ^= T().zobrist_ep[(ep_sq >= 0) ? (ep_sq & 7) : 8];
        hash ^= T().zobrist_castle[castling];

        ep_sq = -1;
        ++halfmove;

        // Handle captures
        if (flag == MF_EP) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            u.captured_pt = PAWN;
            remove_piece(them, PAWN, cap_sq);
            if (use_nn) nn->sub_feature(feat_idx(them, PAWN, cap_sq));
            halfmove = 0;
        } else if (flag & 4) {
            int cap_pt = pt_at(to);
            u.captured_pt = cap_pt;
            remove_piece(them, cap_pt, to);
            if (use_nn) nn->sub_feature(feat_idx(them, cap_pt, to));
            halfmove = 0;
        }

        // Move piece
        remove_piece(us, pt, from);
        if (use_nn) nn->sub_feature(feat_idx(us, pt, from));

        if (flag & 8) {
            int promo_pt = KNIGHT + (flag & 3);
            put_piece(us, promo_pt, to);
            if (use_nn) nn->add_feature(feat_idx(us, promo_pt, to));
            halfmove = 0;
        } else {
            put_piece(us, pt, to);
            if (use_nn) nn->add_feature(feat_idx(us, pt, to));
        }

        if (pt == PAWN) halfmove = 0;

        // Double pawn push -> set EP square
        if (flag == MF_DOUBLE) {
            ep_sq = (us == WHITE) ? (from + 8) : (from - 8);
        }

        // Castling rook move
        if (flag == MF_KCASTLE) {
            int r_from = (us == WHITE) ? 7 : 63;
            int r_to   = (us == WHITE) ? 5 : 61;
            remove_piece(us, ROOK, r_from);
            put_piece(us, ROOK, r_to);
            if (use_nn) {
                nn->sub_feature(feat_idx(us, ROOK, r_from));
                nn->add_feature(feat_idx(us, ROOK, r_to));
            }
        } else if (flag == MF_QCASTLE) {
            int r_from = (us == WHITE) ? 0 : 56;
            int r_to   = (us == WHITE) ? 3 : 59;
            remove_piece(us, ROOK, r_from);
            put_piece(us, ROOK, r_to);
            if (use_nn) {
                nn->sub_feature(feat_idx(us, ROOK, r_from));
                nn->add_feature(feat_idx(us, ROOK, r_to));
            }
        }

        // Update castling rights & NN castling features
        int new_castling = castling & T().castling_mask[from] & T().castling_mask[to];
        if (new_castling != castling) {
            int lost = castling ^ new_castling;
            if (use_nn) {
                if (lost & WK_CR) nn->sub_feature(FEAT_WK_CASTLE);
                if (lost & WQ_CR) nn->sub_feature(FEAT_WQ_CASTLE);
                if (lost & BK_CR) nn->sub_feature(FEAT_BK_CASTLE);
                if (lost & BQ_CR) nn->sub_feature(FEAT_BQ_CASTLE);
            }
            castling = new_castling;
        }

        // Flip side to move & NN STM feature
        side = them;
        if (use_nn) {
            if (side == WHITE) nn->add_feature(FEAT_STM);
            else               nn->sub_feature(FEAT_STM);
        }

        hash ^= T().zobrist_side;
        hash ^= T().zobrist_castle[castling];
        hash ^= T().zobrist_ep[(ep_sq >= 0) ? (ep_sq & 7) : 8];

        history.push_back(u);
        rep_stack.push_back(hash);

        if (in_check(us)) {
            unmake_move(m);
            return false;
        }
        return true;
    }

    void unmake_move(Move m) {
        const UndoState u = history.back();
        history.pop_back();
        rep_stack.pop_back();

        if (nn != nullptr && nn->net != nullptr) nn->pop();

        side ^= 1;
        const int us = side;
        const int them = us ^ 1;
        const int from = move_from(m);
        const int to = move_to(m);
        const uint32_t flag = move_flag(m);

        // Undo castling rook
        if (flag == MF_KCASTLE) {
            int r_from = (us == WHITE) ? 7 : 63;
            int r_to   = (us == WHITE) ? 5 : 61;
            remove_piece(us, ROOK, r_to);
            put_piece(us, ROOK, r_from);
        } else if (flag == MF_QCASTLE) {
            int r_from = (us == WHITE) ? 0 : 56;
            int r_to   = (us == WHITE) ? 3 : 59;
            remove_piece(us, ROOK, r_to);
            put_piece(us, ROOK, r_from);
        }

        // Move piece back
        if (flag & 8) {
            int promo_pt = KNIGHT + (flag & 3);
            remove_piece(us, promo_pt, to);
            put_piece(us, PAWN, from);
        } else {
            int pt = pt_at(to);
            remove_piece(us, pt, to);
            put_piece(us, pt, from);
        }

        // Restore captured piece
        if (flag == MF_EP) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            put_piece(them, PAWN, cap_sq);
        } else if (u.captured_pt != NONE_PT) {
            put_piece(them, u.captured_pt, to);
        }

        castling = u.castling;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
    }

    void make_null_move() {
        UndoState u;
        u.castling = castling;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;
        history.push_back(u);

        if (nn != nullptr && nn->net != nullptr) {
            nn->push();
            if (side == WHITE) nn->sub_feature(FEAT_STM);
            else               nn->add_feature(FEAT_STM);
        }

        hash ^= T().zobrist_ep[(ep_sq >= 0) ? (ep_sq & 7) : 8];
        ep_sq = -1;
        hash ^= T().zobrist_ep[8];
        side ^= 1;
        hash ^= T().zobrist_side;
        ++halfmove;
        rep_stack.push_back(hash);
    }

    void unmake_null_move() {
        const UndoState u = history.back();
        history.pop_back();
        rep_stack.pop_back();
        if (nn != nullptr && nn->net != nullptr) nn->pop();
        side ^= 1;
        castling = u.castling;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
    }

    // Generate pseudo-legal moves (captures_only = true for quiescence search)
    void generate_moves(MoveList& ml, bool captures_only = false) const {
        ml.count = 0;
        const int us = side;
        const int them = us ^ 1;
        const U64 our_occ = occ[us];
        const U64 their_occ = occ[them];
        const U64 empty = ~all_occ;
        const auto& tb = T();

        // 1. Pawns
        U64 pawns = bb[us][PAWN];
        if (us == WHITE) {
            constexpr U64 RANK_7 = 0x00FF000000000000ULL;
            constexpr U64 RANK_3 = 0x0000000000FF0000ULL;

            // Captures
            U64 cap_l = ((pawns & NOT_FILE_A) << 7) & their_occ;
            U64 cap_r = ((pawns & NOT_FILE_H) << 9) & their_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                int from = to - 7;
                if (to >= 56) {
                    ml.push(make_move_enc(from, to, MF_PCAP_Q));
                    ml.push(make_move_enc(from, to, MF_PCAP_R));
                    ml.push(make_move_enc(from, to, MF_PCAP_B));
                    ml.push(make_move_enc(from, to, MF_PCAP_N));
                } else {
                    ml.push(make_move_enc(from, to, MF_CAPTURE));
                }
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                int from = to - 9;
                if (to >= 56) {
                    ml.push(make_move_enc(from, to, MF_PCAP_Q));
                    ml.push(make_move_enc(from, to, MF_PCAP_R));
                    ml.push(make_move_enc(from, to, MF_PCAP_B));
                    ml.push(make_move_enc(from, to, MF_PCAP_N));
                } else {
                    ml.push(make_move_enc(from, to, MF_CAPTURE));
                }
            }

            // En passant
            if (ep_sq >= 0) {
                U64 ep_from = tb.pawn_atk[BLACK][ep_sq] & pawns;
                while (ep_from) {
                    ml.push(make_move_enc(pop_lsb(ep_from), ep_sq, MF_EP));
                }
            }

            // Promotions (push) - include queen promos even in captures_only!
            U64 promo_push = ((pawns & RANK_7) << 8) & empty;
            while (promo_push) {
                int to = pop_lsb(promo_push);
                int from = to - 8;
                ml.push(make_move_enc(from, to, MF_PROMO_Q));
                if (!captures_only) {
                    ml.push(make_move_enc(from, to, MF_PROMO_R));
                    ml.push(make_move_enc(from, to, MF_PROMO_B));
                    ml.push(make_move_enc(from, to, MF_PROMO_N));
                }
            }

            if (!captures_only) {
                U64 single = ((pawns & ~RANK_7) << 8) & empty;
                U64 dbl = ((single & RANK_3) << 8) & empty;
                while (single) {
                    int to = pop_lsb(single);
                    ml.push(make_move_enc(to - 8, to, MF_QUIET));
                }
                while (dbl) {
                    int to = pop_lsb(dbl);
                    ml.push(make_move_enc(to - 16, to, MF_DOUBLE));
                }
            }
        } else {
            constexpr U64 RANK_2 = 0x000000000000FF00ULL;
            constexpr U64 RANK_6 = 0x0000FF0000000000ULL;

            U64 cap_l = ((pawns & NOT_FILE_A) >> 9) & their_occ;
            U64 cap_r = ((pawns & NOT_FILE_H) >> 7) & their_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                int from = to + 9;
                if (to < 8) {
                    ml.push(make_move_enc(from, to, MF_PCAP_Q));
                    ml.push(make_move_enc(from, to, MF_PCAP_R));
                    ml.push(make_move_enc(from, to, MF_PCAP_B));
                    ml.push(make_move_enc(from, to, MF_PCAP_N));
                } else {
                    ml.push(make_move_enc(from, to, MF_CAPTURE));
                }
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                int from = to + 7;
                if (to < 8) {
                    ml.push(make_move_enc(from, to, MF_PCAP_Q));
                    ml.push(make_move_enc(from, to, MF_PCAP_R));
                    ml.push(make_move_enc(from, to, MF_PCAP_B));
                    ml.push(make_move_enc(from, to, MF_PCAP_N));
                } else {
                    ml.push(make_move_enc(from, to, MF_CAPTURE));
                }
            }

            if (ep_sq >= 0) {
                U64 ep_from = tb.pawn_atk[WHITE][ep_sq] & pawns;
                while (ep_from) {
                    ml.push(make_move_enc(pop_lsb(ep_from), ep_sq, MF_EP));
                }
            }

            U64 promo_push = ((pawns & RANK_2) >> 8) & empty;
            while (promo_push) {
                int to = pop_lsb(promo_push);
                int from = to + 8;
                ml.push(make_move_enc(from, to, MF_PROMO_Q));
                if (!captures_only) {
                    ml.push(make_move_enc(from, to, MF_PROMO_R));
                    ml.push(make_move_enc(from, to, MF_PROMO_B));
                    ml.push(make_move_enc(from, to, MF_PROMO_N));
                }
            }

            if (!captures_only) {
                U64 single = ((pawns & ~RANK_2) >> 8) & empty;
                U64 dbl = ((single & RANK_6) >> 8) & empty;
                while (single) {
                    int to = pop_lsb(single);
                    ml.push(make_move_enc(to + 8, to, MF_QUIET));
                }
                while (dbl) {
                    int to = pop_lsb(dbl);
                    ml.push(make_move_enc(to + 16, to, MF_DOUBLE));
                }
            }
        }

        const U64 target_mask = captures_only ? their_occ : ~our_occ;

        // 2. Knights
        U64 knights = bb[us][KNIGHT];
        while (knights) {
            int from = pop_lsb(knights);
            U64 atk = tb.knight_atk[from] & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                ml.push(make_move_enc(from, to, ((1ULL << to) & their_occ) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 3. Bishops
        U64 bishops = bb[us][BISHOP];
        while (bishops) {
            int from = pop_lsb(bishops);
            U64 atk = tb.bishop_attacks(from, all_occ) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                ml.push(make_move_enc(from, to, ((1ULL << to) & their_occ) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 4. Rooks
        U64 rooks = bb[us][ROOK];
        while (rooks) {
            int from = pop_lsb(rooks);
            U64 atk = tb.rook_attacks(from, all_occ) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                ml.push(make_move_enc(from, to, ((1ULL << to) & their_occ) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 5. Queens
        U64 queens = bb[us][QUEEN];
        while (queens) {
            int from = pop_lsb(queens);
            U64 atk = tb.queen_attacks(from, all_occ) & target_mask;
            while (atk) {
                int to = pop_lsb(atk);
                ml.push(make_move_enc(from, to, ((1ULL << to) & their_occ) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 6. King
        int ksq = lsb(bb[us][KING]);
        U64 katk = tb.king_atk[ksq] & target_mask;
        while (katk) {
            int to = pop_lsb(katk);
            ml.push(make_move_enc(ksq, to, ((1ULL << to) & their_occ) ? MF_CAPTURE : MF_QUIET));
        }

        // 7. Castling
        if (!captures_only) {
            if (us == WHITE) {
                if ((castling & WK_CR) && !(all_occ & ((1ULL << 5) | (1ULL << 6)))) {
                    if (!is_square_attacked(4, BLACK) && !is_square_attacked(5, BLACK) && !is_square_attacked(6, BLACK)) {
                        ml.push(make_move_enc(4, 6, MF_KCASTLE));
                    }
                }
                if ((castling & WQ_CR) && !(all_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)))) {
                    if (!is_square_attacked(4, BLACK) && !is_square_attacked(3, BLACK) && !is_square_attacked(2, BLACK)) {
                        ml.push(make_move_enc(4, 2, MF_QCASTLE));
                    }
                }
            } else {
                if ((castling & BK_CR) && !(all_occ & ((1ULL << 61) | (1ULL << 62)))) {
                    if (!is_square_attacked(60, WHITE) && !is_square_attacked(61, WHITE) && !is_square_attacked(62, WHITE)) {
                        ml.push(make_move_enc(60, 62, MF_KCASTLE));
                    }
                }
                if ((castling & BQ_CR) && !(all_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59)))) {
                    if (!is_square_attacked(60, WHITE) && !is_square_attacked(59, WHITE) && !is_square_attacked(58, WHITE)) {
                        ml.push(make_move_enc(60, 58, MF_QCASTLE));
                    }
                }
            }
        }
    }

    Move parse_uci_move(const std::string& s) {
        if (s.size() < 4) return MOVE_NONE;
        MoveList ml;
        generate_moves(ml, false);
        for (int i = 0; i < ml.count; ++i) {
            if (move_to_uci(ml.moves[i]) == s) {
                if (make_move(ml.moves[i])) {
                    unmake_move(ml.moves[i]);
                    return ml.moves[i];
                }
            }
        }
        return MOVE_NONE;
    }

    // Pure NN evaluation returned from Side-to-Move POV (in centipawns)
    inline int evaluate_stm() const {
        float white_cp = nn->forward();
        int cp = static_cast<int>(std::lround(white_cp));
        return (side == WHITE) ? cp : -cp;
    }
};

} // namespace chess
