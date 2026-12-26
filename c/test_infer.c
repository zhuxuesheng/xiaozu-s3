/* Verify C float inference against golden vectors from official xiaozu.js */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "infer.h"
#include "encode.h"

static char *next_token(char **p) {
    char *s = *p;
    while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
    if (*s == '\0') { *p = s; return NULL; }
    char *start = s;
    while (*s && *s != ' ' && *s != '\n' && *s != '\r' && *s != '\t') s++;
    if (*s) *s++ = '\0';
    *p = s;
    return start;
}
static void read_floats(char *line, float *out, int maxn, int *count) {
    char *p = line;
    next_token(&p); /* tag */
    int n = 0;
    char *t;
    while ((t = next_token(&p)) != NULL && n < maxn) out[n++] = strtof(t, NULL);
    *count = n;
}
static void read_ints(char *line, int *out, int maxn, int *count) {
    char *p = line;
    next_token(&p);
    int n = 0;
    char *t;
    while ((t = next_token(&p)) != NULL && n < maxn) out[n++] = atoi(t);
    *count = n;
}
static int norm_move(int m, int side) {
    if (side == RED) return m;
    int fr = flip_square(m / 90), to = flip_square(m % 90);
    return fr * 90 + to;
}

int main(int argc, char **argv) {
    const char *weights = argc > 1 ? argv[1] : "weights/xiaozu-l.bin";
    const char *path = argc > 2 ? argv[2] : "tests/infer_vectors.txt";
    rules_init();
    encode_init();
    Net net;
    if (net_load(&net, weights) != 0) return 2;
    printf("loaded %s: d=%d L=%d H=%d dp=%d vd=%d swiglu=%d tensors=%d\n",
           weights, net.d_model, net.n_layers, net.n_heads, net.policy_dim,
           net.value_dim, net.swiglu, net.ntensors);

    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    char line[131072];
    float *pol_exp = (float *)malloc(NMOVES * sizeof(float));
    float wdl_exp[3];
    int tok_exp[90], n;
    int npos = 0, best_ok = 0, fail = 0;
    float max_diff = 0.0f, sum_diff = 0.0f;
    double sum_sq = 0.0;

    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "---", 3) != 0) continue;
        char fen[256], best[16];
        if (!fgets(fen, sizeof(fen), f)) break;
        char *p = fen; next_token(&p); /* "FEN" */
        char fenstr[256]; fenstr[0] = '\0';
        char *t;
        while ((t = next_token(&p)) != NULL) { if (fenstr[0]) strcat(fenstr, " "); strcat(fenstr, t); }
        Position pos; pos_set_fen(&pos, fenstr);

        if (!fgets(line, sizeof(line), f)) break; read_ints(line, tok_exp, 90, &n);
        if (!fgets(line, sizeof(line), f)) break; /* FEATS not needed, recomputed */
        if (!fgets(line, sizeof(line), f)) break; read_floats(line, pol_exp, NMOVES, &n);
        if (!fgets(line, sizeof(line), f)) break; read_floats(line, wdl_exp, 3, &n);
        if (!fgets(line, sizeof(line), f)) break; sscanf(line, "BEST %15s", best);

        uint8_t tok[90], feats[90][4];
        encode_position(pos.board, pos.side, tok);
        attack_features(tok, feats);
        float logits[NMOVES], wdl[3];
        net_forward(&net, tok, feats, logits, wdl);

        float md = 0.0f;
        for (int i = 0; i < NMOVES; i++) {
            float d = fabsf(logits[i] - pol_exp[i]);
            if (d > md) md = d;
            sum_diff += d; sum_sq += (double)d * d;
        }
        if (md > max_diff) max_diff = md;

        /* C best move = argmax logits[norm(m)] over legal moves */
        int legal[200], nl = legal_moves(&pos, legal);
        int best_m = -1; float best_v = -INFINITY;
        for (int i = 0; i < nl; i++) {
            float v = logits[norm_move(legal[i], pos.side)];
            if (v > best_v) { best_v = v; best_m = legal[i]; }
        }
        char got_uci[16];
        move_to_uci(best_m, got_uci);
        int ok = (strcmp(got_uci, best) == 0);
        if (ok) best_ok++; else {
            fail++;
            if (fail <= 5) printf("BEST DIFF #%d fen=%s got=%s exp=%s maxlogitdiff=%.5f\n",
                                  npos, fenstr, got_uci, best, md);
        }
        npos++;
    }
    fclose(f);
    printf("positions=%d bestmove=%d/%d (%.2f%%)  policy max_diff=%.5f mean=%.6f rmse=%.6f\n",
           npos, best_ok, npos, 100.0 * best_ok / npos, max_diff,
           sum_diff / (npos * NMOVES), sqrt(sum_sq / (npos * NMOVES)));
    FILE *rf = fopen("tests/result_infer.txt", "w");
    if (rf) {
        fprintf(rf, "positions=%d bestmove=%d/%d acc=%.4f policy_max_diff=%.6f mean=%.6f rmse=%.6f\n",
                npos, best_ok, npos, 100.0 * best_ok / npos, max_diff,
                sum_diff / (npos * NMOVES), sqrt(sum_sq / (npos * NMOVES)));
        fclose(rf);
    }
    free(pol_exp);
    net_free(&net);
    return (best_ok == npos) ? 0 : 1;
}
