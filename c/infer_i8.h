/* Xiaozu int8 inference engine (final config: group-32 SwiGLU act quant + QK int16).
 *
 * Weights: XQZ1 i8 tensors stay int8 + per-row float32 scale (as in file);
 *          f16 tensors (embeddings, norms, biases, rel) are expanded to float.
 * Compute: activations are quantized to int8 per row (linear inputs) or per
 *          32-element group (SwiGLU act); all linear layers run int8->int32;
 *          Q/K are quantized to int16 per row, QK^T runs int16->int64.
 *          RMSNorm, softmax, SwiGLU, policy bilinear stay float.
 *
 * Memory: all workspace buffers live in NetI8.wk (heap). On ESP32-S3 large
 *         mallocs go to PSRAM automatically (CONFIG_SPIRAM_USE_MALLOC).
 */
#ifndef XIAOZU_INFER_I8_H
#define XIAOZU_INFER_I8_H
#include <stddef.h>
#include "encode.h"

typedef struct {
    char name[64];
    int is_i8;
    int shape[4], ndim, size;
    float *f;       /* f16/f32 tensor -> float data (NULL for i8) */
    int8_t *q;      /* i8 weights, rows*cols (NULL for f16); may point into flash map */
    float *scale;   /* per-row scale, rows (owned, always copied) */
    int rows, cols; /* valid when is_i8 */
} QT;

typedef struct {
    int hd, dh, dact, dp;
    float *x, *h;            /* [N*D] */
    int8_t *hq; float *hs;   /* [N*D] / [N] */
    float *qkv;              /* [N*3D] */
    int16_t *q16, *k16;      /* [N*hd] */
    float *qs, *ks;          /* [N] */
    float *p;                /* [N*N] */
    float *o, *o2;           /* [N*D] */
    int8_t *oq; float *os;   /* [N*D] / [N] */
    float *f1;               /* [N*dh] */
    float *act;              /* [N*dact] */
    int8_t *aq; float *asg;  /* [N*dact] / [N*(dact/32)] */
    int16_t *arg; float *ars; /* fixed-point group ratios [N*ng] + per-row scale [N] */
    float *qp, *kp;          /* [N*dp] */
} I8Work;

typedef struct {
    int d_model, n_layers, n_heads, policy_dim, value_dim;
    int swiglu, attack_feats, value_detach;
    QT *T;
    int ntensors;
    float **abias;       /* [n_layers] each [n_heads * 8100] */
    int rel_idx[8100];
    float *feat_f;       /* dequantized feat.weight [20 * d_model] for embedding lookup */
    I8Work wk;
} NetI8;

/* Parse weights from a memory buffer (XQZ1 image). If copy_weights==0, i8 data
 * pointers alias the buffer (caller must keep it alive; ESP uses flash mmap).
 * Scales and f16 tables are always copied/expanded to owned memory. */
int i8_load_mem(NetI8 *net, const uint8_t *buf, size_t len, int copy_weights);
/* Convenience: load from file (reads whole file, then i8_load_mem with copy). */
int i8_load(NetI8 *net, const char *path);
void i8_free(NetI8 *net);
QT *i8_tensor(const NetI8 *net, const char *name);
/* forward: tokens[90], feats[90][4] -> logits[8100], wdl[3] */
void i8_forward(const NetI8 *net, const uint8_t tokens[NSQ], const uint8_t feats[NSQ][4],
                float logits[NMOVES], float wdl[3]);

#endif
