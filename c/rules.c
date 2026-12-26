/* C port of xiaozu/rules.py */
#include "rules.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

Ray RAYS[NSQ][4];
Step HORSE_MOVES[NSQ][8];
int HORSE_MOVES_N[NSQ];
Step HORSE_ATTACKERS[NSQ][16];
int HORSE_ATTACKERS_N[NSQ];
int8_t KING_MOVES[2][NSQ][4];
int KING_MOVES_N[2][NSQ];
int8_t ADVISOR_MOVES[2][NSQ][4];
int ADVISOR_MOVES_N[2][NSQ];
Step ELEPHANT_MOVES[2][NSQ][4];
int ELEPHANT_MOVES_N[2][NSQ];
int8_t PAWN_MOVES[2][NSQ][3];
int PAWN_MOVES_N[2][NSQ];

static const char FILES[] = "abcdefghi";

static int ci(int color) { return color == RED ? 0 : 1; }
static int ok(int r, int f) { return r >= 0 && r < 10 && f >= 0 && f < 9; }
static int sq(int r, int f) { return r * 9 + f; }
static int in_palace(int r, int f, int color) {
    return f >= 3 && f <= 5 && ((color == RED) ? (r >= 0 && r <= 2) : (r >= 7 && r <= 9));
}
static int own_half(int r, int color) {
    return color == RED ? (r <= 4) : (r >= 5);
}

void rules_init(void) {
    static int done = 0;
    if (done) return;
    done = 1;

    const int dr4[4] = {1, -1, 0, 0};
    const int df4[4] = {0, 0, 1, -1};
    for (int s = 0; s < NSQ; s++) {
        int r = s / 9, f = s % 9;
        for (int d = 0; d < 4; d++) {
            Ray *ray = &RAYS[s][d];
            ray->len = 0;
            int rr = r + dr4[d], ff = f + df4[d];
            while (ok(rr, ff)) {
                ray->sq[ray->len++] = (int8_t)sq(rr, ff);
                rr += dr4[d];
                ff += df4[d];
            }
        }
        /* Horse: (dr, df, lr, lf) */
        const int hm[8][4] = {
            {2, 1, 1, 0}, {2, -1, 1, 0}, {-2, 1, -1, 0}, {-2, -1, -1, 0},
            {1, 2, 0, 1}, {-1, 2, 0, 1}, {1, -2, 0, -1}, {-1, -2, 0, -1}
        };
        HORSE_MOVES_N[s] = 0;
        for (int i = 0; i < 8; i++) {
            int rr = r + hm[i][0], ff = f + hm[i][1];
            if (ok(rr, ff)) {
                Step *st = &HORSE_MOVES[s][HORSE_MOVES_N[s]++];
                st->to = (int8_t)sq(rr, ff);
                st->leg = (int8_t)sq(r + hm[i][2], f + hm[i][3]);
            }
        }
    }
    /* Reverse horse attackers */
    for (int s = 0; s < NSQ; s++) HORSE_ATTACKERS_N[s] = 0;
    for (int h = 0; h < NSQ; h++) {
        for (int i = 0; i < HORSE_MOVES_N[h]; i++) {
            Step st = HORSE_MOVES[h][i];
            Step *dst = &HORSE_ATTACKERS[st.to][HORSE_ATTACKERS_N[st.to]++];
            dst->to = (int8_t)h; /* 'to' here holds the horse square */
            dst->leg = st.leg;
        }
    }
    for (int c = 0; c < 2; c++) {
        int color = c == 0 ? RED : BLACK;
        const int kd[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
        const int ad[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
        const int ed[4][2] = {{2,2},{2,-2},{-2,2},{-2,-2}};
        int fwd = (color == RED) ? 1 : -1;
        for (int s = 0; s < NSQ; s++) {
            int r = s / 9, f = s % 9;
            KING_MOVES_N[c][s] = 0;
            for (int i = 0; i < 4; i++) {
                int rr = r + kd[i][0], ff = f + kd[i][1];
                if (ok(rr, ff) && in_palace(rr, ff, color))
                    KING_MOVES[c][s][KING_MOVES_N[c][s]++] = (int8_t)sq(rr, ff);
            }
            ADVISOR_MOVES_N[c][s] = 0;
            for (int i = 0; i < 4; i++) {
                int rr = r + ad[i][0], ff = f + ad[i][1];
                if (ok(rr, ff) && in_palace(rr, ff, color))
                    ADVISOR_MOVES[c][s][ADVISOR_MOVES_N[c][s]++] = (int8_t)sq(rr, ff);
            }
            ELEPHANT_MOVES_N[c][s] = 0;
            for (int i = 0; i < 4; i++) {
                int rr = r + ed[i][0], ff = f + ed[i][1];
                if (ok(rr, ff) && own_half(rr, color)) {
                    Step *st = &ELEPHANT_MOVES[c][s][ELEPHANT_MOVES_N[c][s]++];
                    st->to = (int8_t)sq(rr, ff);
                    st->leg = (int8_t)sq(r + ed[i][0] / 2, f + ed[i][1] / 2);
                }
            }
            PAWN_MOVES_N[c][s] = 0;
            if (ok(r + fwd, f)) PAWN_MOVES[c][s][PAWN_MOVES_N[c][s]++] = (int8_t)sq(r + fwd, f);
            if (!own_half(r, color)) {
                for (int df = 1; df >= -1; df -= 2)
                    if (ok(r, f + df)) PAWN_MOVES[c][s][PAWN_MOVES_N[c][s]++] = (int8_t)sq(r, f + df);
            }
        }
    }
}

int flip_square(int s) { return (9 - s / 9) * 9 + s % 9; }
int mirror_square(int s) { return (s / 9) * 9 + 8 - s % 9; }

void move_to_uci(int m, char *out) {
    int fr = m / 90, to = m % 90;
    out[0] = FILES[fr % 9]; out[1] = (char)('0' + fr / 9);
    out[2] = FILES[to % 9]; out[3] = (char)('0' + to / 9);
    out[4] = '\0';
}

int uci_to_move(const char *u) {
    const char *pf = strchr(FILES, u[0]);
    const char *pt = strchr(FILES, u[2]);
    int fr = (int)(pf - FILES) + 9 * (u[1] - '0');
    int to = (int)(pt - FILES) + 9 * (u[3] - '0');
    return fr * 90 + to;
}

void pos_set_fen(Position *p, const char *fen) {
    memset(p->board, 0, sizeof(p->board));
    char buf[256];
    strncpy(buf, fen, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char *parts[8], *q = buf, *tok;
    int np = 0;
    while ((tok = strtok(q, " \t\n")) && np < 8) { parts[np++] = tok; q = NULL; }
    /* rank 0 = red back rank = LAST fen row */
    char *rows[10];
    int nr = 0;
    q = parts[0];
    while ((tok = strtok(q, "/")) && nr < 10) { rows[nr++] = tok; q = NULL; }
    for (int i = 0; i < 10; i++) {
        int rank = 9 - i, f = 0;
        for (const char *ch = rows[i]; *ch; ch++) {
            if (*ch >= '0' && *ch <= '9') f += *ch - '0';
            else {
                int t;
                switch (*ch | 32) {
                    case 'k': t = KING; break;
                    case 'a': t = ADVISOR; break;
                    case 'b': case 'e': t = ELEPHANT; break;
                    case 'n': case 'h': t = HORSE; break;
                    case 'r': t = ROOK; break;
                    case 'c': t = CANNON; break;
                    case 'p': t = PAWN; break;
                    default: t = 0; break;
                }
                p->board[sq(rank, f)] = (*ch >= 'A' && *ch <= 'Z') ? t : -t;
                f++;
            }
        }
    }
    p->side = (np > 1 && (parts[1][0] == 'b' || parts[1][0] == 'B')) ? BLACK : RED;
    p->halfmove = (np > 4) ? atoi(parts[4]) : 0;
    p->fullmove = (np > 5) ? atoi(parts[5]) : 1;
    p->kr = p->kb = -1;
    for (int s = 0; s < NSQ; s++) {
        if (p->board[s] == KING) p->kr = s;
        else if (p->board[s] == -KING) p->kb = s;
    }
    p->stack_len = 0;
}

void pos_fen(const Position *p, char *out, int cap) {
    char rows[10][32];
    for (int rank = 9; rank >= 0; rank--) {
        int i = 9 - rank, f = 0, len = 0, empty = 0;
        for (; f < 9; f++) {
            int pc = p->board[sq(rank, f)];
            if (pc == 0) { empty++; continue; }
            if (empty) { rows[i][len++] = (char)('0' + empty); empty = 0; }
            char c;
            switch (abs(pc)) {
                case KING: c = 'k'; break;
                case ADVISOR: c = 'a'; break;
                case ELEPHANT: c = 'b'; break;
                case HORSE: c = 'n'; break;
                case ROOK: c = 'r'; break;
                case CANNON: c = 'c'; break;
                default: c = 'p'; break;
            }
            rows[i][len++] = pc > 0 ? (char)(c - 32) : c;
        }
        if (empty) rows[i][len++] = (char)('0' + empty);
        rows[i][len] = '\0';
    }
    char boardstr[320];
    boardstr[0] = '\0';
    for (int i = 0; i < 10; i++) {
        if (i) strcat(boardstr, "/");
        strcat(boardstr, rows[i]);
    }
    snprintf(out, cap, "%s %s - - %d %d", boardstr,
             p->side == RED ? "w" : "b", p->halfmove, p->fullmove);
}

static int attacked_king_sq(const int8_t *b, int k, int color) {
    if (k < 0) return 1;
    int e = -color;
    int e_rook = e * ROOK, e_cannon = e * CANNON, e_king = e * KING,
        e_horse = e * HORSE, e_pawn = e * PAWN;
    for (int d = 0; d < 4; d++) {
        const Ray *ray = &RAYS[k][d];
        int screened = 0;
        for (int i = 0; i < ray->len; i++) {
            int s = ray->sq[i];
            int pc = b[s];
            if (pc == 0) continue;
            if (!screened) {
                if (pc == e_rook || pc == e_king) return 1;
                screened = 1;
            } else {
                if (pc == e_cannon) return 1;
                break;
            }
        }
    }
    for (int i = 0; i < HORSE_ATTACKERS_N[k]; i++) {
        Step st = HORSE_ATTACKERS[k][i];
        if (b[st.to] == e_horse && b[st.leg] == 0) return 1;
    }
    int kfwd = k + 9 * color;
    if (kfwd >= 0 && kfwd < 90 && b[kfwd] == e_pawn) return 1;
    int f = k % 9;
    if (f > 0 && b[k - 1] == e_pawn) return 1;
    if (f < 8 && b[k + 1] == e_pawn) return 1;
    return 0;
}

int is_attacked_king(const Position *p, int color) {
    int k = (color == RED) ? p->kr : p->kb;
    return attacked_king_sq(p->board, k, color);
}

int in_check(const Position *p) { return is_attacked_king(p, p->side); }

int pseudo_legal_moves(const Position *p, int *out) {
    const int8_t *b = p->board;
    int c = p->side, n = 0;
    for (int s = 0; s < NSQ; s++) {
        int pc = b[s] * c;
        if (pc <= 0) continue;
        int base = s * 90;
        if (pc == ROOK) {
            for (int d = 0; d < 4; d++) {
                const Ray *ray = &RAYS[s][d];
                for (int i = 0; i < ray->len; i++) {
                    int t = ray->sq[i], q = b[t];
                    if (q == 0) out[n++] = base + t;
                    else { if (q * c < 0) out[n++] = base + t; break; }
                }
            }
        } else if (pc == CANNON) {
            for (int d = 0; d < 4; d++) {
                const Ray *ray = &RAYS[s][d];
                int screened = 0;
                for (int i = 0; i < ray->len; i++) {
                    int t = ray->sq[i], q = b[t];
                    if (!screened) {
                        if (q == 0) out[n++] = base + t;
                        else screened = 1;
                    } else if (q != 0) {
                        if (q * c < 0) out[n++] = base + t;
                        break;
                    }
                }
            }
        } else if (pc == HORSE) {
            for (int i = 0; i < HORSE_MOVES_N[s]; i++) {
                Step st = HORSE_MOVES[s][i];
                if (b[st.leg] == 0 && b[st.to] * c <= 0) out[n++] = base + st.to;
            }
        } else if (pc == PAWN) {
            int ci_ = ci(c);
            for (int i = 0; i < PAWN_MOVES_N[ci_][s]; i++) {
                int t = PAWN_MOVES[ci_][s][i];
                if (b[t] * c <= 0) out[n++] = base + t;
            }
        } else if (pc == ELEPHANT) {
            int ci_ = ci(c);
            for (int i = 0; i < ELEPHANT_MOVES_N[ci_][s]; i++) {
                Step st = ELEPHANT_MOVES[ci_][s][i];
                if (b[st.leg] == 0 && b[st.to] * c <= 0) out[n++] = base + st.to;
            }
        } else if (pc == ADVISOR) {
            int ci_ = ci(c);
            for (int i = 0; i < ADVISOR_MOVES_N[ci_][s]; i++) {
                int t = ADVISOR_MOVES[ci_][s][i];
                if (b[t] * c <= 0) out[n++] = base + t;
            }
        } else { /* KING */
            int ci_ = ci(c);
            for (int i = 0; i < KING_MOVES_N[ci_][s]; i++) {
                int t = KING_MOVES[ci_][s][i];
                if (b[t] * c <= 0) out[n++] = base + t;
            }
        }
    }
    return n;
}

int legal_moves(const Position *p, int *out) {
    int8_t *b = (int8_t *)p->board;
    int c = p->side, n = 0;
    int pseudo[MAX_MOVES];
    int np = pseudo_legal_moves(p, pseudo);
    int k0 = (c == RED) ? p->kr : p->kb;
    for (int i = 0; i < np; i++) {
        int m = pseudo[i], fr = m / 90, to = m % 90;
        int moved = b[fr], cap = b[to];
        b[to] = (int8_t)moved;
        b[fr] = 0;
        int k = (moved * c == KING) ? to : k0;
        int ok_ = !attacked_king_sq(b, k, c);
        b[fr] = (int8_t)moved;
        b[to] = (int8_t)cap;
        if (ok_) out[n++] = m;
    }
    return n;
}

void pos_push(Position *p, int m) {
    int fr = m / 90, to = m % 90;
    int moved = p->board[fr], cap = p->board[to];
    Undo *u = &p->stack[p->stack_len++];
    u->m = m; u->cap = cap; u->halfmove = p->halfmove;
    u->fullmove = p->fullmove; u->kr = p->kr; u->kb = p->kb;
    p->board[to] = (int8_t)moved;
    p->board[fr] = 0;
    if (abs(moved) == KING) {
        if (moved == KING) p->kr = to; else p->kb = to;
    }
    if (cap == -KING) p->kb = -1;
    if (cap == KING) p->kr = -1;
    int mover = p->side;
    p->side = -p->side;
    p->halfmove = cap ? 0 : p->halfmove + 1;
    if (mover == BLACK) p->fullmove++;
}

int pos_pop(Position *p) {
    Undo *u = &p->stack[--p->stack_len];
    int m = u->m, fr = m / 90, to = m % 90;
    int moved = p->board[to];
    p->board[fr] = (int8_t)moved;
    p->board[to] = (int8_t)u->cap;
    p->side = -p->side;
    p->kr = u->kr;
    p->kb = u->kb;
    p->halfmove = u->halfmove;
    p->fullmove = u->fullmove;
    return m;
}

long long perft(Position *p, int depth) {
    if (depth == 0) return 1;
    int moves[MAX_MOVES];
    int n = legal_moves(p, moves);
    if (depth == 1) return n;
    long long total = 0;
    for (int i = 0; i < n; i++) {
        pos_push(p, moves[i]);
        total += perft(p, depth - 1);
        pos_pop(p);
    }
    return total;
}
