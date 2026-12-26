/* C port of xiaozu.js Net: XQZ1 loader + float forward pass. */
#include "infer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float f16_to_f32(uint16_t h) {
    int s = (h & 0x8000) ? -1 : 1;
    int e = (h >> 10) & 0x1f;
    int m = h & 0x3ff;
    if (e == 0) return (float)s * ldexpf((float)m / 1024.0f, -14);
    if (e == 31) return m ? NAN : (float)s * INFINITY;
    return (float)s * ldexpf(1.0f + (float)m / 1024.0f, e - 15);
}
static float erf_as(float x) {
    float s = x >= 0 ? 1.0f : -1.0f;
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t * expf(-a * a);
    return s * y;
}
static float gelu(float x) { return 0.5f * x * (1.0f + erf_as(x / 1.41421356237f)); }

/* simple JSON string field extraction within [start, end) (no external JSON lib) */
static const char *json_find_str_r(const char *start, const char *end, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    size_t plen = strlen(pat);
    for (const char *p = start; p + plen < end; p++) {
        if (strncmp(p, pat, plen) != 0) continue;
        const char *q = p + plen;
        while (q < end && (*q == ' ' || *q == ':' || *q == '\n')) q++;
        if (q < end && *q == '"') return q + 1;
    }
    return NULL;
}
static int json_find_int_r(const char *start, const char *end, const char *key, int defval) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    size_t plen = strlen(pat);
    for (const char *p = start; p + plen < end; p++) {
        if (strncmp(p, pat, plen) != 0) continue;
        const char *q = p + plen;
        while (q < end && (*q == ' ' || *q == ':' || *q == '\n')) q++;
        return (int)strtol(q, NULL, 10);
    }
    return defval;
}
static int json_find_bool(const char *j, const char *key, int defval) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(j, pat);
    if (!p) return defval;
    p += strlen(pat);
    while (*p == ' ' || *p == ':' || *p == '\n') p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return defval;
}

static int parse_ints(const char **p, int *out, int maxn) {
    int n = 0;
    const char *s = *p;
    while (*s == ' ' || *s == '[' || *s == ':') s++;
    while (*s) {
        while (*s == ' ' || *s == ',' || *s == '\n' || *s == '\r') s++;
        if (*s == ']' || (*s != '-' && (*s < '0' || *s > '9'))) break;
        if (n >= maxn) break;
        out[n++] = (int)strtol(s, (char **)&s, 10);
    }
    *p = s;
    return n;
}

Tensor *net_tensor(const Net *net, const char *name) {
    for (int i = 0; i < net->ntensors; i++)
        if (strcmp(net->T[i].name, name) == 0) return &net->T[i];
    return NULL;
}

int net_load(Net *net, const char *path) {
    memset(net, 0, sizeof(*net));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsize);
    if (fread(buf, 1, fsize, f) != (size_t)fsize) { fclose(f); free(buf); return -1; }
    fclose(f);
    if (memcmp(buf, "XQZ1", 4) != 0) { fprintf(stderr, "bad magic\n"); free(buf); return -1; }
    uint32_t hlen = rd_u32(buf + 4);
    char *header = (char *)malloc(hlen + 1);
    memcpy(header, buf + 8, hlen);
    header[hlen] = '\0';
    int base = 8 + (int)hlen;

    net->d_model = json_find_int_r(header, header + hlen, "d_model", 192);
    net->n_layers = json_find_int_r(header, header + hlen, "n_layers", 6);
    net->n_heads = json_find_int_r(header, header + hlen, "n_heads", 8);
    net->policy_dim = json_find_int_r(header, header + hlen, "policy_dim", 128);
    net->value_dim = json_find_int_r(header, header + hlen, "value_dim", 128);
    net->swiglu = json_find_bool(header, "swiglu", 1);
    net->attack_feats = json_find_bool(header, "attack_feats", 1);
    net->value_detach = json_find_bool(header, "value_detach", 1);

    /* locate tensors array in header */
    const char *tarr = strstr(header, "\"tensors\"");
    if (!tarr) { fprintf(stderr, "no tensors\n"); free(header); free(buf); return -1; }
    /* count tensor objects by counting "name" occurrences from tarr onward */
    int nt = 0;
    for (const char *p = tarr; (p = strstr(p, "\"name\"")) != NULL; p += 6) nt++;
    net->ntensors = nt;
    net->T = (Tensor *)calloc(nt, sizeof(Tensor));

    const char *p = tarr;
    for (int i = 0; i < nt; i++) {
        Tensor *t = &net->T[i];
        const char *q = strstr(p, "\"name\"");
        if (!q) break;
        const char *next = strstr(q + 6, "\"name\"");
        const char *end = next ? next : header + hlen;
        const char *nm = json_find_str_r(q, end, "name");
        int l = 0;
        while (nm && nm[l] && nm[l] != '"' && l < 63) { t->name[l] = nm[l]; l++; }
        t->name[l] = '\0';
        const char *dt = json_find_str_r(q, end, "dtype");
        int is_f16 = dt && strncmp(dt, "f16", 3) == 0;
        const char *sh = strstr(q, "\"shape\"");
        if (!sh || sh >= end) { fprintf(stderr, "no shape for %s\n", t->name); free(header); free(buf); return -1; }
        const char *sp = strchr(sh, '[');
        t->ndim = sp ? parse_ints(&sp, t->shape, 4) : 0;
        t->size = 1;
        for (int k = 0; k < t->ndim; k++) t->size *= t->shape[k];
        int off = json_find_int_r(q, end, "offset", 0);
        t->data = (float *)malloc((size_t)t->size * sizeof(float));
        if (is_f16) {
            const uint8_t *src = buf + base + off;
            for (int k = 0; k < t->size; k++) t->data[k] = f16_to_f32(rd_u16(src + 2 * k));
        } else {
            const int8_t *q8 = (const int8_t *)(buf + base + off);
            int scoff = json_find_int_r(q, end, "scale_offset", 0);
            const float *sc = (const float *)(buf + base + scoff);
            int rows = t->shape[0];
            int cols = t->size / rows;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    t->data[r * cols + c] = (float)q8[r * cols + c] * sc[r];
        }
        p = end;
    }

    /* static relative index */
    for (int i = 0; i < NSQ; i++) for (int j = 0; j < NSQ; j++)
        net->rel_idx[i * NSQ + j] = (j / 9 - i / 9 + 9) * 17 + (j % 9 - i % 9 + 8);

    /* precompute attention bias per layer */
    net->bias = (float **)calloc(net->n_layers, sizeof(float *));
    for (int l = 0; l < net->n_layers; l++) {
        char name[64];
        snprintf(name, sizeof(name), "blocks.%d.rel", l);
        Tensor *rel = net_tensor(net, name);
        float *b = (float *)malloc((size_t)net->n_heads * NMOVES * sizeof(float));
        for (int h = 0; h < net->n_heads; h++)
            for (int ij = 0; ij < NMOVES; ij++)
                b[h * NMOVES + ij] = rel->data[h * 323 + net->rel_idx[ij]];
        Tensor *ab = net_tensor(net, "abs_bias");
        if (ab) for (int k = 0; k < net->n_heads * NMOVES; k++) b[k] += ab->data[k];
        net->bias[l] = b;
    }

    free(header);
    free(buf);
    return 0;
}

void net_free(Net *net) {
    for (int i = 0; i < net->ntensors; i++) free(net->T[i].data);
    free(net->T);
    for (int l = 0; l < net->n_layers; l++) free(net->bias[l]);
    free(net->bias);
}

/* y[n,dout] = x[n,din] @ W[dout,din]^T + b[dout] (b may be NULL) */
static void linear(const float *x, int n, int din, const Tensor *W, const Tensor *b, int dout, float *y) {
    const float *w = W->data;
    const float *bd = b ? b->data : NULL;
    for (int i = 0; i < n; i++) {
        const float *xi = x + i * din;
        float *yi = y + i * dout;
        for (int o = 0; o < dout; o++) {
            const float *wo = w + o * din;
            float acc = bd ? bd[o] : 0.0f;
            for (int k = 0; k < din; k++) acc += xi[k] * wo[k];
            yi[o] = acc;
        }
    }
}

static void rms(const float *x, int n, int d, const Tensor *w, float *y) {
    const float *wd = w->data;
    const float eps = 1.1920929e-7f;
    for (int i = 0; i < n; i++) {
        const float *xi = x + i * d;
        float ss = 0.0f;
        for (int k = 0; k < d; k++) ss += xi[k] * xi[k];
        float r = 1.0f / sqrtf(ss / d + eps);
        float *yi = y + i * d;
        for (int k = 0; k < d; k++) yi[k] = xi[k] * r * wd[k];
    }
}

void net_forward(const Net *net, const uint8_t tokens[NSQ], const uint8_t feats[NSQ][4],
                 float logits[NMOVES], float wdl[3]) {
    const int N = NSQ, D = net->d_model, H = net->n_heads, hd = D / H;
    const float attn_scale = 1.0f / sqrtf((float)hd);
    /* allocate scratch once (stack would be large; use static-ish heap via local arrays sized for L) */
    float *x = (float *)malloc(N * D * sizeof(float));
    float *h = (float *)malloc(N * D * sizeof(float));
    float *qkv = (float *)malloc(N * 3 * D * sizeof(float));
    float *sc = (float *)malloc(N * N * sizeof(float));
    float *o = (float *)malloc(N * D * sizeof(float));
    float *pr = (float *)malloc(N * D * sizeof(float));
    float *h2 = (float *)malloc(N * D * sizeof(float));
    int dh = net_tensor(net, "blocks.0.ff1.bias")->size;
    float *f1 = (float *)malloc(N * dh * sizeof(float));
    float *f2 = (float *)malloc(N * D * sizeof(float));
    float *qp = (float *)malloc(N * net->policy_dim * sizeof(float));
    float *kp = (float *)malloc(N * net->policy_dim * sizeof(float));

    /* input embeddings */
    Tensor *tok = net_tensor(net, "tok.weight"), *pos = net_tensor(net, "pos");
    for (int s = 0; s < N; s++) {
        const float *te = tok->data + tokens[s] * D;
        for (int k = 0; k < D; k++) x[s * D + k] = te[k] + pos->data[s * D + k];
    }
    if (net->attack_feats) {
        Tensor *fw = net_tensor(net, "feat.weight");
        const int foo[4] = {0, 4, 8, 14};
        for (int s = 0; s < N; s++) {
            for (int c = 0; c < 4; c++) {
                const float *fe = fw->data + (feats[s][c] + foo[c]) * D;
                for (int k = 0; k < D; k++) x[s * D + k] += fe[k];
            }
        }
    }

    for (int l = 0; l < net->n_layers; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "blocks.%d.", l);
        Tensor *n1 = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.n1.weight", l), nm));
        Tensor *qkvW = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.qkv.weight", l), nm));
        Tensor *qkvB = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.qkv.bias", l), nm));
        Tensor *projW = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.proj.weight", l), nm));
        Tensor *projB = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.proj.bias", l), nm));
        Tensor *n2 = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.n2.weight", l), nm));
        Tensor *ff1W = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.ff1.weight", l), nm));
        Tensor *ff1B = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.ff1.bias", l), nm));
        Tensor *ff2W = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.ff2.weight", l), nm));
        Tensor *ff2B = net_tensor(net, (snprintf(nm, sizeof(nm), "blocks.%d.ff2.bias", l), nm));

        rms(x, N, D, n1, h);
        linear(h, N, D, qkvW, qkvB, 3 * D, qkv);

        for (int head = 0; head < H; head++) {
            float *qh = (float *)malloc(N * hd * sizeof(float));
            float *kh = (float *)malloc(N * hd * sizeof(float));
            float *vh = (float *)malloc(N * hd * sizeof(float));
            for (int i = 0; i < N; i++) {
                const float *row = qkv + i * 3 * D;
                for (int k = 0; k < hd; k++) {
                    qh[i * hd + k] = row[head * hd + k] * attn_scale;
                    kh[i * hd + k] = row[D + head * hd + k];
                    vh[i * hd + k] = row[2 * D + head * hd + k];
                }
            }
            const float *bias = net->bias[l] + head * NMOVES;
            for (int i = 0; i < N; i++) {
                float mx = -INFINITY;
                for (int j = 0; j < N; j++) {
                    const float *q = qh + i * hd, *k = kh + j * hd;
                    float s = 0.0f;
                    for (int kk = 0; kk < hd; kk++) s += q[kk] * k[kk];
                    s += bias[i * N + j];
                    sc[i * N + j] = s;
                    if (s > mx) mx = s;
                }
                float z = 0.0f;
                for (int j = 0; j < N; j++) { float e = expf(sc[i * N + j] - mx); sc[i * N + j] = e; z += e; }
                float iz = 1.0f / z;
                for (int j = 0; j < N; j++) sc[i * N + j] *= iz;
                for (int kk = 0; kk < hd; kk++) {
                    float acc = 0.0f;
                    for (int j = 0; j < N; j++) acc += sc[i * N + j] * vh[j * hd + kk];
                    o[i * D + head * hd + kk] = acc;
                }
            }
            free(qh); free(kh); free(vh);
        }
        linear(o, N, D, projW, projB, D, pr);
        for (int i = 0; i < N * D; i++) x[i] += pr[i];

        rms(x, N, D, n2, h2);
        linear(h2, N, D, ff1W, ff1B, dh, f1);
        if (net->swiglu) {
            int dact = dh / 2;
            /* ff2.weight is [D, dact] row-major */
            const float *w2 = ff2W->data;
            const float *b2 = ff2B->data;
            for (int i = 0; i < N; i++) {
                const float *row = f1 + i * dh;
                float *yi = f2 + i * D;
                for (int o = 0; o < D; o++) {
                    const float *wo = w2 + o * dact;
                    float acc = b2[o];
                    for (int k = 0; k < dact; k++) {
                        float g = row[k], u = row[dact + k];
                        acc += (g / (1.0f + expf(-g)) * u) * wo[k];
                    }
                    yi[o] = acc;
                }
            }
        } else {
            for (int i = 0; i < N * dh; i++) f1[i] = gelu(f1[i]);
            linear(f1, N, dh, ff2W, ff2B, D, f2);
        }
        for (int i = 0; i < N * D; i++) x[i] += f2[i];
    }

    rms(x, N, D, net_tensor(net, "nf.weight"), h);
    int dp = net->policy_dim;
    linear(h, N, D, net_tensor(net, "pq.weight"), net_tensor(net, "pq.bias"), dp, qp);
    linear(h, N, D, net_tensor(net, "pk.weight"), net_tensor(net, "pk.bias"), dp, kp);
    float ps = 1.0f / sqrtf((float)dp);
    const float *pb = net_tensor(net, "pbias")->data;
    for (int i = 0; i < N; i++) {
        float *qi = qp + i * dp;
        for (int j = 0; j < N; j++) {
            float *kj = kp + j * dp;
            float s = 0.0f;
            for (int k = 0; k < dp; k++) s += qi[k] * kj[k];
            logits[i * N + j] = s * ps + pb[i * N + j];
        }
    }
    float mean[256];
    for (int k = 0; k < D; k++) {
        float s = 0.0f;
        for (int i = 0; i < N; i++) s += (net->value_detach ? h : x)[i * D + k];
        mean[k] = s / N;
    }
    float v1[256];
    Tensor *v1W = net_tensor(net, "v1.weight"), *v1B = net_tensor(net, "v1.bias");
    for (int o = 0; o < net->value_dim; o++) {
        float acc = v1B->data[o];
        for (int k = 0; k < D; k++) acc += mean[k] * v1W->data[o * D + k];
        v1[o] = gelu(acc);
    }
    Tensor *v2W = net_tensor(net, "v2.weight"), *v2B = net_tensor(net, "v2.bias");
    for (int o = 0; o < 3; o++) {
        float acc = v2B->data[o];
        for (int k = 0; k < net->value_dim; k++) acc += v1[k] * v2W->data[o * net->value_dim + k];
        wdl[o] = acc;
    }

    free(x); free(h); free(qkv); free(sc); free(o); free(pr); free(h2); free(f1); free(f2); free(qp); free(kp);
}
