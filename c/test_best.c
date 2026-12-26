/* Clean full-chain verification: FEN -> C net_forward -> bestmove vs official JS */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "infer.h"
#include "encode.h"

static int norm_move(int m, int side) {
    if (side == RED) return m;
    return flip_square(m / 90) * 90 + flip_square(m % 90);
}

int main(int argc, char **argv) {
    const char *weights = argc > 1 ? argv[1] : "weights/xiaozu-l.bin";
    const char *path = argc > 2 ? argv[2] : "tests/best_vectors.txt";
    rules_init(); encode_init();
    Net net;
    if (net_load(&net, weights) != 0) return 2;
    FILE *f = fopen(path, "r"), *rf = fopen("tests/result_best.txt", "w");
    if (!f || !rf) return 2;
    char line[512];
    int n = 0, ok = 0, bad = 0;
    while (fgets(line, sizeof(line), f)) {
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
        net_forward(&net, tok, feats, logits, wdl);
        int legal[200], nl = legal_moves(&pos, legal);
        int best_m = -1; float bv = -1e30f;
        for (int i = 0; i < nl; i++) {
            float v = logits[norm_move(legal[i], pos.side)];
            if (v > bv) { bv = v; best_m = legal[i]; }
        }
        char got[16]; move_to_uci(best_m, got);
        if (strcmp(got, best) == 0) ok++;
        else {
            bad++;
            if (bad <= 10) fprintf(rf, "DIFF #%d fen=%s got=%s exp=%s\n", n, fen, got, best);
        }
        n++;
    }
    fprintf(rf, "RESULT total=%d ok=%d bad=%d acc=%.4f%%\n", n, ok, bad, 100.0 * ok / n);
    fclose(f); fclose(rf);
    net_free(&net);
    return (bad == 0) ? 0 : 1;
}
