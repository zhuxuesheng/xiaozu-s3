/* C port of geometry.py (_geometry) + encoding.py + np_infer.NumpyAttackFeatures */
#include "encode.h"
#include <string.h>

typedef struct {
    int8_t nblock;
    int8_t block[10];
    uint8_t line, horse, eleph, adv, king, pawn;
} MoveGeom;

static MoveGeom G[NMOVES];
static const uint8_t VALUE_CLASS[8] = {0, 5, 2, 2, 3, 4, 3, 1};
static int done = 0;

static int palace_norm(int r, int f) { return r >= 0 && r <= 2 && f >= 3 && f <= 5; }
static int sgn(int x) { return (x > 0) - (x < 0); }
static int abs_(int x) { return x < 0 ? -x : x; }

void encode_init(void) {
    rules_init();
    if (done) return;
    done = 1;
    memset(G, 0, sizeof(G));
    for (int fr = 0; fr < NSQ; fr++) {
        int r0 = fr / 9, f0 = fr % 9;
        for (int to = 0; to < NSQ; to++) {
            if (to == fr) continue;
            int r1 = to / 9, f1 = to % 9;
            int dr = r1 - r0, df = f1 - f0;
            int m = fr * NSQ + to;
            MoveGeom *g = &G[m];
            if (dr == 0 || df == 0) {
                g->line = 1;
                int sr = sgn(dr), sf = sgn(df);
                int steps = abs_(dr) > abs_(df) ? abs_(dr) : abs_(df);
                for (int k = 1; k < steps; k++)
                    g->block[g->nblock++] = (int8_t)((r0 + k * sr) * 9 + f0 + k * sf);
                if (abs_(dr) + abs_(df) == 1 && palace_norm(r0, f0) && palace_norm(r1, f1))
                    g->king = 1;
                if ((dr == 1 && df == 0) || (dr == 0 && abs_(df) == 1 && r0 >= 5))
                    g->pawn = 1;
            } else if ((abs_(dr) == 2 && abs_(df) == 1) || (abs_(dr) == 1 && abs_(df) == 2)) {
                g->horse = 1;
                int lr = (abs_(dr) == 2) ? dr / 2 : 0;
                int lf = (abs_(df) == 2) ? df / 2 : 0;
                g->block[g->nblock++] = (int8_t)((r0 + lr) * 9 + f0 + lf);
            } else if (abs_(dr) == 2 && abs_(df) == 2 && r1 <= 4) {
                g->eleph = 1;
                g->block[g->nblock++] = (int8_t)((r0 + dr / 2) * 9 + f0 + df / 2);
            } else if (abs_(dr) == 1 && abs_(df) == 1 && palace_norm(r0, f0) && palace_norm(r1, f1)) {
                g->adv = 1;
            }
        }
    }
}

void encode_position(const int8_t board[NSQ], int side, uint8_t tokens[NSQ]) {
    for (int s = 0; s < NSQ; s++) {
        int b = (side == BLACK) ? -board[flip_square(s)] : board[s];
        tokens[s] = (uint8_t)(b > 0 ? b : (b < 0 ? 7 - b : 0));
    }
}

static void ours(const uint8_t tok[NSQ], uint8_t n_out[NSQ], uint8_t mv_out[NSQ]) {
    for (int s = 0; s < NSQ; s++) { n_out[s] = 0; mv_out[s] = 99; }
    for (int m = 0; m < NMOVES; m++) {
        int fr = m / NSQ, to = m % NSQ;
        int pf = tok[fr];
        if (pf == 0) continue;
        const MoveGeom *g = &G[m];
        int cnt = 0;
        for (int k = 0; k < g->nblock; k++) if (tok[g->block[k]] != 0) cnt++;
        int att = 0;
        if (pf == ROOK && g->line && cnt == 0) att = 1;
        else if (pf == CANNON && g->line && cnt == 1) att = 1;
        else if (pf == HORSE && g->horse && cnt == 0) att = 1;
        else if (pf == ELEPHANT && g->eleph && cnt == 0) att = 1;
        else if (pf == ADVISOR && g->adv) att = 1;
        else if (pf == KING && g->king) att = 1;
        else if (pf == PAWN && g->pawn) att = 1;
        if (att) {
            if (n_out[to] < 3) n_out[to]++;
            int v = VALUE_CLASS[pf < 7 ? pf : 7];
            if (v < mv_out[to]) mv_out[to] = (uint8_t)v;
        }
    }
    for (int s = 0; s < NSQ; s++) if (mv_out[s] == 99) mv_out[s] = 0;
}

void attack_features(const uint8_t tokens[NSQ], uint8_t feats[NSQ][4]) {
    uint8_t n_us[NSQ], mv_us[NSQ], n_th_f[NSQ], mv_th_f[NSQ];
    uint8_t opp[NSQ];
    ours(tokens, n_us, mv_us);
    /* opp[s] = swap[tokens[flip_sq(s)]] : opponent's view, colours swapped */
    for (int s = 0; s < NSQ; s++) {
        int t = tokens[flip_square(s)];
        int v = (t >= 1 && t <= 7) ? t + 7 : ((t >= 8 && t <= 14) ? t - 7 : 0);
        opp[s] = (uint8_t)v;
    }
    ours(opp, n_th_f, mv_th_f);
    for (int s = 0; s < NSQ; s++) {
        int fs = flip_square(s);
        feats[s][0] = n_us[s];
        feats[s][1] = n_th_f[fs];
        feats[s][2] = mv_us[s];
        feats[s][3] = mv_th_f[fs];
    }
}
