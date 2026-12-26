/* C port of xiaozu.js Net: XQZ1 weight loader + float forward pass.
 * All tensor dims come from the JSON header so S/M/L weights are interchangeable.
 */
#ifndef XIAOZU_INFER_H
#define XIAOZU_INFER_H
#include "encode.h"

typedef struct {
    char name[64];
    float *data;
    int shape[4];
    int ndim;
    int size;
} Tensor;

typedef struct {
    int d_model, n_layers, n_heads, policy_dim, value_dim;
    int swiglu, attack_feats, value_detach;
    Tensor *T;
    int ntensors;
    float **bias;      /* [n_layers] each [n_heads * 8100] precomputed attention bias */
    int rel_idx[8100]; /* static 2-D relative index */
} Net;

int net_load(Net *net, const char *path);
void net_free(Net *net);
Tensor *net_tensor(const Net *net, const char *name);
/* forward: tokens[90], feats[90][4] -> logits[8100], wdl[3] */
void net_forward(const Net *net, const uint8_t tokens[NSQ], const uint8_t feats[NSQ][4],
                 float logits[NMOVES], float wdl[3]);

#endif
