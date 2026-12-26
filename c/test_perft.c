#include <stdio.h>
#include "rules.h"

int main(void) {
    rules_init();
    Position p;
    pos_set_fen(&p, START_FEN);
    long long expect[] = {44, 1920, 79666, 3290240};
    int fail = 0;
    for (int d = 1; d <= 4; d++) {
        long long got = perft(&p, d);
        printf("perft(%d) = %lld  expected %lld  %s\n", d, got, expect[d-1],
               got == expect[d-1] ? "OK" : "FAIL");
        if (got != expect[d-1]) fail++;
    }
    return fail ? 1 : 0;
}
