/* Xiangqi rules, C port of xiaozu/rules.py + geometry.py
 * Board: sq = rank*9 + file, rank 0 = Red back rank (bottom), file 0..8 = a..i.
 * Pieces: +1..7 Red (K A B N R C P), -1..-7 Black, 0 empty.
 * Moves: from*90 + to.
 */
#ifndef XIAOZU_RULES_H
#define XIAOZU_RULES_H

#include <stdint.h>

#define NSQ 90
#define NMOVES 8100
#define EMPTY 0
#define KING 1
#define ADVISOR 2
#define ELEPHANT 3
#define HORSE 4
#define ROOK 5
#define CANNON 6
#define PAWN 7
#define RED 1
#define BLACK (-1)
#define MAX_MOVES 120
#define START_FEN "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

typedef struct {
    int8_t sq[10];
    int8_t len;
} Ray;

typedef struct {
    int8_t to, leg;
} Step;

typedef struct {
    int m, cap, halfmove, fullmove, kr, kb;
} Undo;

typedef struct {
    int8_t board[NSQ];
    int side;          /* +1 RED, -1 BLACK */
    int kr, kb;        /* king squares, -1 if captured */
    int halfmove, fullmove;
    Undo stack[256];
    int stack_len;
} Position;

/* Precomputed geometry (init once via rules_init) */
extern Ray RAYS[NSQ][4];
extern Step HORSE_MOVES[NSQ][8];
extern int HORSE_MOVES_N[NSQ];
extern Step HORSE_ATTACKERS[NSQ][16];
extern int HORSE_ATTACKERS_N[NSQ];
extern int8_t KING_MOVES[2][NSQ][4];
extern int KING_MOVES_N[2][NSQ];
extern int8_t ADVISOR_MOVES[2][NSQ][4];
extern int ADVISOR_MOVES_N[2][NSQ];
extern Step ELEPHANT_MOVES[2][NSQ][4];
extern int ELEPHANT_MOVES_N[2][NSQ];
extern int8_t PAWN_MOVES[2][NSQ][3];
extern int PAWN_MOVES_N[2][NSQ];

void rules_init(void);
void pos_set_fen(Position *p, const char *fen);
void pos_fen(const Position *p, char *out, int cap);
int flip_square(int s);
int mirror_square(int s);
void move_to_uci(int m, char *out);
int uci_to_move(const char *u);
int is_attacked_king(const Position *p, int color);
int in_check(const Position *p);
int pseudo_legal_moves(const Position *p, int *out);
int legal_moves(const Position *p, int *out);
void pos_push(Position *p, int m);
int pos_pop(Position *p);
long long perft(Position *p, int depth);

#endif
