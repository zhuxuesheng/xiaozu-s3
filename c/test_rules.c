/* Verify C rules/encoding against golden vectors from official Python */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rules.h"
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

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void read_values(char *line, int *out, int maxn, int *count) {
    char *p = line;
    next_token(&p); /* tag */
    int n = 0;
    char *t;
    while ((t = next_token(&p)) != NULL && n < maxn) out[n++] = atoi(t);
    *count = n;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "tests/rules_vectors.txt";
    rules_init();
    encode_init();
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    char line[8192];
    int npos = 0, ok_count = 0, fail_count = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "---", 3) != 0) continue;
        npos++;
        char full[256];
        if (!fgets(full, sizeof(full), f)) break;
        char *p = full;
        next_token(&p); /* "FEN" */
        char fen[256];
        fen[0] = '\0';
        char *t;
        while ((t = next_token(&p)) != NULL) {
            if (fen[0]) strcat(fen, " ");
            strcat(fen, t);
        }
        Position pos;
        pos_set_fen(&pos, fen);

        int side_exp, tmp;
        int legal_exp[200], nlegal;
        int tok_exp[90], ntok;
        int feat_exp[400], nfeat;

        if (!fgets(line, sizeof(line), f)) break;
        sscanf(line, "SIDE %d", &side_exp);
        if (!fgets(line, sizeof(line), f)) break;
        read_values(line, legal_exp, 200, &nlegal);
        if (!fgets(line, sizeof(line), f)) break;
        read_values(line, tok_exp, 90, &ntok);
        if (!fgets(line, sizeof(line), f)) break;
        read_values(line, feat_exp, 400, &nfeat);
        (void)tmp;

        int legal_got[200];
        int nl = legal_moves(&pos, legal_got);
        uint8_t tok[90], feats[90][4];
        encode_position(pos.board, pos.side, tok);
        attack_features(tok, feats);

        qsort(legal_exp, nlegal, sizeof(int), cmp_int);
        qsort(legal_got, nl, sizeof(int), cmp_int);

        int err = 0;
        if (pos.side != side_exp) err |= 1;
        if (nl != nlegal) err |= 2;
        else for (int i = 0; i < nl; i++) if (legal_got[i] != legal_exp[i]) { err |= 2; break; }
        for (int i = 0; i < 90; i++) if (tok[i] != tok_exp[i]) { err |= 4; break; }
        for (int i = 0; i < 90; i++) for (int j = 0; j < 4; j++)
            if (feats[i][j] != feat_exp[i * 4 + j]) { err |= 8; break; }
        if (err == 0) ok_count++;
        else {
            fail_count++;
            if (fail_count <= 5) {
                char fen2[256]; pos_fen(&pos, fen2, sizeof(fen2));
                printf("FAIL #%d err=%d fen=%s\n  legal got=%d exp=%d\n", npos, err, fen2, nl, nlegal);
                if (err & 4) for (int i = 0; i < 90; i++) if (tok[i] != tok_exp[i]) {
                    printf("  tok[%d] got=%d exp=%d\n", i, tok[i], tok_exp[i]); break; }
                if (err & 8) for (int i = 0; i < 90; i++) for (int j = 0; j < 4; j++)
                    if (feats[i][j] != feat_exp[i * 4 + j]) {
                        printf("  feat[%d][%d] got=%d exp=%d\n", i, j, feats[i][j], feat_exp[i * 4 + j]);
                        i = 90; break; }
            }
        }
    }
    fclose(f);
    printf("positions=%d ok=%d fail=%d\n", npos, ok_count, fail_count);
    return fail_count ? 1 : 0;
}
