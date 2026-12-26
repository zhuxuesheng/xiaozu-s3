/* C port of xiaozu/geometry.py + encoding.py + np_infer.NumpyAttackFeatures */
#ifndef XIAOZU_ENCODE_H
#define XIAOZU_ENCODE_H
#include "rules.h"

/* Normalised tokens [90] from board + side (side-to-move at bottom, ranks 0..4) */
void encode_position(const int8_t board[NSQ], int side, uint8_t tokens[NSQ]);

/* Attack features [90][4] from normalised tokens, matches NumpyAttackFeatures */
void attack_features(const uint8_t tokens[NSQ], uint8_t feats[NSQ][4]);

/* Static geometry in normalised frame, init once */
void encode_init(void);

#endif
