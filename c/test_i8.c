/* Verify int8 engine: FEN -> encode -> i8_forward -> bestmove vs official JS fp32 BEST. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "infer_i8.h"
#include "encode.h"

static int norm_move(int m, int side) {
    if (side == RED) return m;
    return flip_square(m / 90) * 90 + flip_square(m % 90);
}

int main(int argc, char **argv) {
    const char *weights = argc > 1 ? argv[1] : "weights/xiaozu-l.bin";
    const char *path = argc > 2 ? argv[2] : "tests/best_vectors.txt";
    int limit = argc > 3 ? atoi(argv[3]) : 0;
    setvbuf(stderr, NULL, _IONBF, 0);
    rules_init(); encode_init();
    NetI8 net;
    if (i8_load(&net, weights) != 0) return 2;
    FILE *f = fopen(path, "r"), *rf = fopen("tests/result_i8.txt", "w");
    if (!f || !rf) return 2;
    char line[512];
    int n = 0, ok = 0, bad = 0;
    while (fgets(line, sizeof(line), f)) {
        if (limit > 0 && n >= limit) break;
        char *sep = strstr(line, " | ");
        if (!sep) continue;
        *sep = '\0';
        char *fen = line, *best = sep + 3;
        best[strcspn(best, "\r\n")] = '\0';
        Position pos; pos_set_fen(&pos, fen);
        uint8_t tok[90], feats[90][4];
        encode_position(pos.board, pos.side, tok);
        attack_features(tok, feats);
        float logits[NMOVES], wdl[3];
        i8_forward(&net, tok, feats, logits, wdl);
        int legal[200], nl = legal_moves(&pos, legal);
        int best_m = -1; float bv = -1e30f;
        for (int i = 0; i < nl; i++) {
            float v = logits[norm_move(legal[i], pos.side)];
            if (v > bv) { bv = v; best_m = legal[i]; }
        }
        char got[16]; move_to_uci(best_m, got);
        int match = strcmp(got, best) == 0;
        if (match) ok++; else bad++;
        fprintf(stderr, "[i8] #%d got=%s exp=%s %s wdl=%.2f/%.2f/%.2f\n", n, got, best, match ? "ok" : "DIFF", wdl[0], wdl[1], wdl[2]);
        if (!match) fprintf(rf, "DIFF #%d fen=%s got=%s exp=%s\n", n, fen, got, best);
        n++;
    }
    fprintf(rf, "RESULT total=%d ok=%d bad=%d acc=%.4f%%\n", n, ok, bad, n ? 100.0 * ok / n : 0.0);
    fclose(f); fclose(rf);
    i8_free(&net);
    return (bad == 0) ? 0 : 1;
}
