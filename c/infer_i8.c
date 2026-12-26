/* Xiaozu int8 inference engine (final config: group-32 SwiGLU act quant + QK int16). */
#include "infer_i8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
extern int32_t xz_dot_s8_s3(const int8_t *a, const int8_t *b, int n);
extern long long xz_dot_s16_s3(const int16_t *a, const int16_t *b, int n);
#endif

/* 16-byte aligned allocation: PIE 128-bit loads need aligned addresses */
static void *xalloc16(size_t n) {
    /* extra 16 bytes tail padding: PIE dot loop reads 16B past the end */
    size_t r = ((n + 15) & ~(size_t)15) + 16;
#if defined(ESP_PLATFORM)
    if (r >= 4096) {
        void *p = heap_caps_aligned_alloc(16, r, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (p) return p;
    }
    return heap_caps_aligned_alloc(16, r, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    return malloc(r);  /* PC scalar path: alignment not needed */
#endif
}

static void build_luts(void);

/* ---- optional stage profiler (set xz_prof=1 on device) ---- */
#if defined(ESP_PLATFORM)
#include "esp_timer.h"
#endif
int xz_prof = 0;
static uint64_t xz_slots[12];
static uint64_t xz_now(void) {
#if defined(ESP_PLATFORM)
    return (uint64_t)esp_timer_get_time();
#else
    return 0;
#endif
}
void xz_prof_reset(void) { for (int i = 0; i < 12; i++) xz_slots[i] = 0; }
void xz_prof_print(void) {
    printf("PROF(mus) embed=%llu qkv=%llu attn=%llu proj=%llu ff1=%llu swiglu=%llu ff2=%llu final=%llu qg=%llu ff2lin=%llu\n",
           (unsigned long long)xz_slots[0], (unsigned long long)xz_slots[1], (unsigned long long)xz_slots[2],
           (unsigned long long)xz_slots[3], (unsigned long long)xz_slots[4], (unsigned long long)xz_slots[5],
           (unsigned long long)xz_slots[6], (unsigned long long)xz_slots[7],
           (unsigned long long)xz_slots[8], (unsigned long long)xz_slots[9]);
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float rd_f32(const uint8_t *p) { uint32_t u = rd_u32(p); float f; memcpy(&f, &u, 4); return f; }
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

QT *i8_tensor(const NetI8 *net, const char *name) {
    for (int i = 0; i < net->ntensors; i++)
        if (strcmp(net->T[i].name, name) == 0) return &net->T[i];
    return NULL;
}

int i8_load_mem(NetI8 *net, const uint8_t *buf, size_t len, int copy_weights) {
    memset(net, 0, sizeof(*net));
    if (len < 8 || memcmp(buf, "XQZ1", 4) != 0) { fprintf(stderr, "bad XQZ1 magic\n"); return -1; }
    uint32_t hlen = rd_u32(buf + 4);
    if (8 + (size_t)hlen > len) return -1;
    char *header = (char *)malloc(hlen + 1);
    if (!header) return -1;
    memcpy(header, buf + 8, hlen);
    header[hlen] = '\0';
    size_t base = 8 + (size_t)hlen;

    net->d_model = json_find_int_r(header, header + hlen, "d_model", 192);
    net->n_layers = json_find_int_r(header, header + hlen, "n_layers", 6);
    net->n_heads = json_find_int_r(header, header + hlen, "n_heads", 8);
    net->policy_dim = json_find_int_r(header, header + hlen, "policy_dim", 128);
    net->value_dim = json_find_int_r(header, header + hlen, "value_dim", 128);
    net->swiglu = json_find_bool(header, "swiglu", 1);
    net->attack_feats = json_find_bool(header, "attack_feats", 1);
    net->value_detach = json_find_bool(header, "value_detach", 1);

    const char *tarr = strstr(header, "\"tensors\"");
    if (!tarr) { free(header); return -1; }
    int nt = 0;
    for (const char *p = tarr; (p = strstr(p, "\"name\"")) != NULL; p += 6) nt++;
    net->ntensors = nt;
    net->T = (QT *)calloc((size_t)nt, sizeof(QT));
    if (!net->T) { free(header); return -1; }

    const char *p = tarr;
    for (int i = 0; i < nt; i++) {
        QT *t = &net->T[i];
        const char *q = strstr(p, "\"name\"");
        if (!q) break;
        const char *next = strstr(q + 6, "\"name\"");
        const char *end = next ? next : header + hlen;
        const char *nm = json_find_str_r(q, end, "name");
        int l = 0;
        while (nm && nm[l] && nm[l] != '"' && l < 63) { t->name[l] = nm[l]; l++; }
        t->name[l] = '\0';
        const char *dt = json_find_str_r(q, end, "dtype");
        t->is_i8 = !(dt && strncmp(dt, "f16", 3) == 0);
        const char *sh = strstr(q, "\"shape\"");
        if (!sh || sh >= end) { free(header); return -1; }
        const char *sp = strchr(sh, '[');
        t->ndim = sp ? parse_ints(&sp, t->shape, 4) : 0;
        t->size = 1;
        for (int k = 0; k < t->ndim; k++) t->size *= t->shape[k];
        int off = json_find_int_r(q, end, "offset", 0);
        if (t->is_i8) {
            int rows = t->shape[0];
            int cols = rows ? t->size / rows : 0;
            int scoff = json_find_int_r(q, end, "scale_offset", 0);
            t->rows = rows; t->cols = cols;
            if (copy_weights) {
                t->q = (int8_t *)xalloc16((size_t)t->size);
                if (!t->q) { free(header); return -1; }
                memcpy(t->q, buf + base + off, (size_t)t->size);
            } else {
                t->q = (int8_t *)(buf + base + off); /* aliases mapped flash */
            }
            t->scale = (float *)malloc((size_t)rows * sizeof(float));
            if (!t->scale) { free(header); return -1; }
            const uint8_t *sc = buf + base + scoff;
            for (int r = 0; r < rows; r++) t->scale[r] = rd_f32(sc + 4 * r);
        } else {
            t->f = (float *)malloc((size_t)t->size * sizeof(float));
            if (!t->f) { free(header); return -1; }
            const uint8_t *src = buf + base + off;
            for (int k = 0; k < t->size; k++) t->f[k] = f16_to_f32(rd_u16(src + 2 * k));
        }
        p = end;
    }

    /* dequantized feat.weight for embedding lookup (20 x D) */
    QT *fw = i8_tensor(net, "feat.weight");
    if (fw && fw->is_i8) {
        net->feat_f = (float *)malloc((size_t)fw->size * sizeof(float));
        if (!net->feat_f) { free(header); return -1; }
        for (int r = 0; r < fw->rows; r++)
            for (int c = 0; c < fw->cols; c++)
                net->feat_f[r * fw->cols + c] = (float)fw->q[r * fw->cols + c] * fw->scale[r];
    }

    for (int i = 0; i < NSQ; i++) for (int j = 0; j < NSQ; j++)
        net->rel_idx[i * NSQ + j] = (j / 9 - i / 9 + 9) * 17 + (j % 9 - i % 9 + 8);

    net->abias = (float **)calloc((size_t)net->n_layers, sizeof(float *));
    if (!net->abias) { free(header); return -1; }
    for (int l = 0; l < net->n_layers; l++) {
        char name[64];
        snprintf(name, sizeof(name), "blocks.%d.rel", l);
        QT *rel = i8_tensor(net, name);
        if (!rel) { free(header); return -1; }
        float *b = (float *)malloc((size_t)net->n_heads * NMOVES * sizeof(float));
        if (!b) { free(header); return -1; }
        for (int h = 0; h < net->n_heads; h++)
            for (int ij = 0; ij < NMOVES; ij++)
                b[h * NMOVES + ij] = rel->f[h * 323 + net->rel_idx[ij]];
        net->abias[l] = b;
    }

    /* workspace allocation */
    I8Work *w = &net->wk;
    int D = net->d_model, H = net->n_heads;
    QT *ff1 = i8_tensor(net, "blocks.0.ff1.weight");
    w->hd = D / H;
    w->dh = ff1 ? ff1->rows : 0;
    w->dact = net->swiglu ? w->dh / 2 : w->dh;
    w->dp = net->policy_dim;
    size_t N = NSQ;
    w->x = (float *)malloc(N * D * sizeof(float));
    w->h = (float *)malloc(N * D * sizeof(float));
    w->hq = (int8_t *)xalloc16(N * D);
    w->hs = (float *)malloc(N * sizeof(float));
    w->qkv = (float *)malloc(N * 3 * D * sizeof(float));
    w->q16 = (int16_t *)xalloc16(N * w->hd * sizeof(int16_t));
    w->k16 = (int16_t *)xalloc16(N * w->hd * sizeof(int16_t));
    w->qs = (float *)malloc(N * sizeof(float));
    w->ks = (float *)malloc(N * sizeof(float));
    w->p = (float *)malloc(N * N * sizeof(float));
    w->o = (float *)malloc(N * D * sizeof(float));
    w->o2 = (float *)malloc(N * D * sizeof(float));
    w->oq = (int8_t *)xalloc16(N * D);
    w->os = (float *)malloc(N * sizeof(float));
    w->f1 = (float *)malloc(N * (size_t)w->dh * sizeof(float));
    w->act = (float *)malloc(N * (size_t)w->dact * sizeof(float));
    w->aq = (int8_t *)xalloc16(N * (size_t)w->dact);
    w->asg = (float *)malloc(N * (size_t)((w->dact + 31) / 32) * sizeof(float));
    w->arg = (int16_t *)xalloc16(N * (size_t)((w->dact + 31) / 32) * sizeof(int16_t));
    w->ars = (float *)malloc(N * sizeof(float));
    w->qp = (float *)malloc(N * (size_t)w->dp * sizeof(float));
    w->kp = (float *)malloc(N * (size_t)w->dp * sizeof(float));
    free(header);
    build_luts();
    if (!w->x || !w->h || !w->hq || !w->hs || !w->qkv || !w->q16 || !w->k16 || !w->qs || !w->ks ||
        !w->p || !w->o || !w->o2 || !w->oq || !w->os || !w->f1 || !w->act || !w->aq || !w->asg ||
        !w->arg || !w->ars || !w->qp || !w->kp) {
        i8_free(net);
        return -1;
    }
    return 0;
}

int i8_load(NetI8 *net, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsize);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)fsize, f) != (size_t)fsize) { fclose(f); free(buf); return -1; }
    fclose(f);
    int r = i8_load_mem(net, buf, (size_t)fsize, 1);
    free(buf);
    return r;
}

void i8_free(NetI8 *net) {
    if (net->T) {
        for (int i = 0; i < net->ntensors; i++) {
            free(net->T[i].f); free(net->T[i].q); free(net->T[i].scale);
        }
        free(net->T);
    }
    if (net->abias) {
        for (int l = 0; l < net->n_layers; l++) free(net->abias[l]);
        free(net->abias);
    }
    free(net->feat_f);
    I8Work *w = &net->wk;
    free(w->x); free(w->h); free(w->hq); free(w->hs); free(w->qkv);
    free(w->q16); free(w->k16); free(w->qs); free(w->ks); free(w->p);
    free(w->o); free(w->o2); free(w->oq); free(w->os); free(w->f1);
    free(w->act); free(w->aq); free(w->asg); free(w->arg); free(w->ars); free(w->qp); free(w->kp);
    memset(net, 0, sizeof(*net));
}

/* ---- kernels ---- */

/* ---- lookup tables (built once at load) ---- */
#define SILU_LO (-12.0f)
#define SILU_STEP 256.0f           /* 1/256 grid */
#define SILU_N 6145                /* [-12 .. 12] */
#define EXP_STEP 256.0f
#define EXP_N 4097                 /* exp(-i/256), i = 0..4096 (e^-16) */
static float g_silu_lut[SILU_N];
static float g_exp_lut[EXP_N];
static int g_lut_ready = 0;
static void build_luts(void) {
    if (g_lut_ready) return;
    for (int i = 0; i < SILU_N; i++) {
        float x = SILU_LO + (float)i / SILU_STEP;
        g_silu_lut[i] = x / (1.0f + expf(-x));
    }
    for (int i = 0; i < EXP_N; i++) g_exp_lut[i] = expf(-(float)i / EXP_STEP);
    g_lut_ready = 1;
}

/* silu(g) via LUT + linear interpolation; g outside [-12,12] handled asymptotically */
static inline float silu_lut(float g) {
    float t = (g - SILU_LO) * SILU_STEP;
    if (t <= 0.0f) return 0.0f;           /* g <= -12: silu ~ -7.4e-5 max, treat as 0 */
    if (t >= (float)(SILU_N - 1)) return g; /* g >= 12: silu ~ g (rel err <1e-5) */
    int i = (int)t;
    float fr = t - (float)i;
    return g_silu_lut[i] + fr * (g_silu_lut[i + 1] - g_silu_lut[i]);
}

/* exp(x) for x <= 0 via LUT + linear interpolation over [-16, 0] */
static inline float fast_exp_neg(float x) {
    float d = -x * EXP_STEP;
    if (d <= 0.0f) return 1.0f;
    if (d >= (float)(EXP_N - 1)) return 0.0f;
    int i = (int)d;
    float fr = d - (float)i;
    return g_exp_lut[i] + fr * (g_exp_lut[i + 1] - g_exp_lut[i]);
}

/* fast round-to-nearest (avoids libm lrintf soft-float call) */
static inline long z_round(float v) { return (long)(v >= 0.0f ? v + 0.5f : v - 0.5f); }

/* symmetric per-row quantization to int8: q = round(x / (maxabs/127)) */
static void quant_rows(const float *x, int n, int d, int8_t *q, float *s) {
    for (int i = 0; i < n; i++) {
        const float *xi = x + (size_t)i * d;
        int8_t *qi = q + (size_t)i * d;
        float ma = 0.0f;
        for (int k = 0; k < d; k++) { float a = fabsf(xi[k]); if (a > ma) ma = a; }
        float sc = ma / 127.0f;
        if (sc <= 0.0f) { s[i] = 1.0f; memset(qi, 0, (size_t)d); continue; }
        s[i] = sc;
        float inv = 1.0f / sc;
        for (int k = 0; k < d; k++) {
            long v = z_round(xi[k] * inv);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            qi[k] = (int8_t)v;
        }
    }
}

/* group-wise symmetric quantization (32 elements per group along k).
 * Group scales are emitted as int16 ratios relative to the row's max scale
 * (ars[i] = max_scale/32767) so the final combine can run in int64 fixed point. */
static void quant_groups32(const float *x, int n, int d, int8_t *q, int16_t *rg, float *ars) {
    const int QG = 32;
    int ng = (d + QG - 1) / QG;
    float sc[64];
    for (int i = 0; i < n; i++) {
        const float *xi = x + (size_t)i * d;
        int8_t *qi = q + (size_t)i * d;
        float smax = 0.0f;
        for (int g = 0; g < ng; g++) {
            int k0 = g * QG, k1 = k0 + QG; if (k1 > d) k1 = d;
            float ma = 0.0f;
            for (int k = k0; k < k1; k++) { float a = fabsf(xi[k]); if (a > ma) ma = a; }
            float scg = ma / 127.0f;
            sc[g] = scg;
            if (scg > smax) smax = scg;
            float inv = scg > 0.0f ? 1.0f / scg : 0.0f;
            for (int k = k0; k < k1; k++) {
                long v = z_round(xi[k] * inv);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                qi[k] = (int8_t)v;
            }
        }
        if (smax <= 0.0f) {
            ars[i] = 0.0f;
            for (int g = 0; g < ng; g++) rg[i * ng + g] = 0;
        } else {
            ars[i] = smax / 32767.0f;
            float ism = 32767.0f / smax;
            for (int g = 0; g < ng; g++) {
                long r = z_round(sc[g] * ism);
                if (r < 0) r = 0;
                if (r > 32767) r = 32767;
                rg[i * ng + g] = (int16_t)r;
            }
        }
    }
}

/* int8 dot product of n elements (n multiple of 16; 16-byte aligned on ESP) */
static int32_t xz_dot(const int8_t *a, const int8_t *b, int n) {
#if defined(ESP_PLATFORM)
    return xz_dot_s8_s3(a, b, n);
#else
    int32_t s = 0;
    for (int k = 0; k < n; k++) s += (int32_t)a[k] * (int32_t)b[k];
    return s;
#endif
}

/* int16 dot product of n elements (n multiple of 8; 16-byte aligned on ESP).
 * Full 40-bit accx is returned as long long (15-bit q/k fits: 24 terms < 2^35). */
static long long xz_dot_s16(const int16_t *a, const int16_t *b, int n) {
#if defined(ESP_PLATFORM)
    return xz_dot_s16_s3(a, b, n);
#else
    long long s = 0;
    for (int k = 0; k < n; k++) s += (long long)a[k] * (long long)b[k];
    return s;
#endif
}

/* y[n,dout] = xs[i]*(xq[i] @ Wq^T)*Wscale[o] + b[o]  (int8 x int8 -> int32) */
static void lin_i8(const int8_t *xq, const float *xs, int n, int din,
                   const QT *W, const float *b, int dout, float *y) {
    for (int o = 0; o < dout; o++) {
        const int8_t *wo = W->q + (size_t)o * din;
        const float wsc = W->scale[o];
        const float bo = b ? b[o] : 0.0f;
        for (int i = 0; i < n; i++) {
            const int8_t *xi = xq + (size_t)i * din;
            int32_t acc = xz_dot(xi, wo, din);
            y[(size_t)i * dout + o] = (float)acc * xs[i] * wsc + bo;
        }
    }
}

/* group quantized variant: int32 dot per 32-group, int64 fixed-point combine */
static void lin_i8g32(const int8_t *xq, const int16_t *rg, const float *ars, int n, int din,
                      const QT *W, const float *b, int dout, float *y) {
    const int QG = 32;
    int ng = (din + QG - 1) / QG;
    const int IB = 12; /* token tile: keep active xq slice cache-resident, stream W per tile */
    for (int ib = 0; ib < n; ib += IB) {
        int ie = ib + IB; if (ie > n) ie = n;
        for (int o = 0; o < dout; o++) {
            const int8_t *wo = W->q + (size_t)o * din;
            const float wsc = W->scale[o];
            const float bo = b ? b[o] : 0.0f;
            for (int i = ib; i < ie; i++) {
                const int8_t *xi = xq + (size_t)i * din;
                const int16_t *gi = rg + (size_t)i * ng;
                long long sum = 0;
                for (int g = 0; g < ng; g++) {
                    int k0 = g * QG, k1 = k0 + QG; if (k1 > din) k1 = din;
                    int32_t a = xz_dot(xi + k0, wo + k0, k1 - k0);
                    sum += (long long)a * (long long)gi[g];
                }
                y[(size_t)i * dout + o] = (float)sum * ars[i] * wsc + bo;
            }
        }
    }
}

static void rms(const float *x, int n, int d, const float *wd, float *y) {
    const float eps = 1.1920929e-7f;
    for (int i = 0; i < n; i++) {
        const float *xi = x + (size_t)i * d;
        float ss = 0.0f;
        for (int k = 0; k < d; k++) ss += xi[k] * xi[k];
        float r = 1.0f / sqrtf(ss / d + eps);
        float *yi = y + (size_t)i * d;
        for (int k = 0; k < d; k++) yi[k] = xi[k] * r * wd[k];
    }
}

void i8_forward(const NetI8 *net, const uint8_t tokens[NSQ], const uint8_t feats[NSQ][4],
                float logits[NMOVES], float wdl[3]) {
    const int N = NSQ, D = net->d_model, H = net->n_heads;
    I8Work *w = (I8Work *)&net->wk;
    const int hd = w->hd;
    const float attn_scale = 1.0f / sqrtf((float)hd);
    float *x = w->x, *h = w->h, *qkv = w->qkv, *o = w->o, *f2 = w->o2;
    float *f1 = w->f1, *act = w->act, *qp = w->qp, *kp = w->kp;
    int8_t *hq = w->hq, *oq = w->oq, *aq = w->aq;
    float *hs = w->hs, *os = w->os, *asg = w->asg;
    int16_t *arg = w->arg;
    float *ars = w->ars;
    int16_t *q16 = w->q16, *k16 = w->k16;
    float *qs = w->qs, *ks = w->ks, *p = w->p;

    uint64_t t0 = 0, t1 = 0;
    #define XZ_TICK(slot) do { if (xz_prof) { t1 = xz_now(); xz_slots[slot] += t1 - t0; t0 = t1; } } while (0)
    if (xz_prof) t0 = xz_now();
    const QT *tok = i8_tensor(net, "tok.weight"), *pos = i8_tensor(net, "pos");
    for (int s = 0; s < N; s++) {
        const float *te = tok->f + tokens[s] * D;
        const float *pe = pos->f + s * D;
        for (int k = 0; k < D; k++) x[s * D + k] = te[k] + pe[k];
    }
    if (net->attack_feats && net->feat_f) {
        const int foo[4] = {0, 4, 8, 14};
        for (int s = 0; s < N; s++)
            for (int c = 0; c < 4; c++) {
                const float *fe = net->feat_f + (feats[s][c] + foo[c]) * D;
                for (int k = 0; k < D; k++) x[s * D + k] += fe[k];
            }
    }

    XZ_TICK(0);
    for (int l = 0; l < net->n_layers; l++) {
        char nm[64];
        #define T(name) i8_tensor(net, name)
        snprintf(nm, sizeof(nm), "blocks.%d.n1.weight", l); const QT *n1 = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.qkv.weight", l); const QT *qkvW = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.qkv.bias", l);   const QT *qkvB = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.proj.weight", l); const QT *projW = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.proj.bias", l);   const QT *projB = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.n2.weight", l);   const QT *n2 = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.ff1.weight", l);  const QT *ff1W = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.ff1.bias", l);    const QT *ff1B = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.ff2.weight", l);  const QT *ff2W = T(nm);
        snprintf(nm, sizeof(nm), "blocks.%d.ff2.bias", l);    const QT *ff2B = T(nm);
        #undef T

        /* attention block */
        rms(x, N, D, n1->f, h);
        quant_rows(h, N, D, hq, hs);
        lin_i8(hq, hs, N, D, qkvW, qkvB->f, 3 * D, qkv);
        XZ_TICK(1);
        memset(o, 0, sizeof(float) * (size_t)N * D);
        for (int head = 0; head < H; head++) {
            const float *bias = net->abias[l] + head * NMOVES;
            /* quantize q/k slices to int16 per row (maxabs -> 32767) */
            for (int i = 0; i < N; i++) {
                const float *qrow = qkv + i * 3 * D + head * hd;
                float ma = 0.0f;
                for (int k = 0; k < hd; k++) { float a = fabsf(qrow[k]); if (a > ma) ma = a; }
                float sq = ma / 32767.0f;
                qs[i] = sq > 0.0f ? sq : 1.0f;
                float inv = sq > 0.0f ? 1.0f / sq : 0.0f;
                for (int k = 0; k < hd; k++) {
                    long v = z_round(qrow[k] * inv);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    q16[i * hd + k] = (int16_t)v;
                }
                const float *krow = qkv + i * 3 * D + D + head * hd;
                ma = 0.0f;
                for (int k = 0; k < hd; k++) { float a = fabsf(krow[k]); if (a > ma) ma = a; }
                float sk = ma / 32767.0f;
                ks[i] = sk > 0.0f ? sk : 1.0f;
                inv = sk > 0.0f ? 1.0f / sk : 0.0f;
                for (int k = 0; k < hd; k++) {
                    long v = z_round(krow[k] * inv);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    k16[i * hd + k] = (int16_t)v;
                }
            }
            for (int i = 0; i < N; i++) {
                const int16_t *qi = q16 + i * hd;
                float mx = -INFINITY;
                float *pi = p + i * N;
                for (int j = 0; j < N; j++) {
                    const int16_t *kj = k16 + j * hd;
                    long long acc64 = xz_dot_s16(qi, kj, hd);
                    float sc = (float)acc64 * qs[i] * ks[j] * attn_scale + bias[i * N + j];
                    pi[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float z = 0.0f;
                for (int j = 0; j < N; j++) { float e = fast_exp_neg(pi[j] - mx); pi[j] = e; z += e; }
                float iz = 1.0f / z;
                for (int j = 0; j < N; j++) pi[j] *= iz;
                for (int k = 0; k < hd; k++) {
                    float acc = 0.0f;
                    for (int j = 0; j < N; j++)
                        acc += pi[j] * qkv[j * 3 * D + 2 * D + head * hd + k];
                    o[i * D + head * hd + k] = acc;
                }
            }
        }
        XZ_TICK(2);
        quant_rows(o, N, D, oq, os);
        lin_i8(oq, os, N, D, projW, projB->f, D, f2);
        for (int i = 0; i < N * D; i++) x[i] += f2[i];
        XZ_TICK(3);

        /* FFN block */
        rms(x, N, D, n2->f, h);
        int dh = ff1W->rows;
        int dact = dh / 2;
        quant_rows(h, N, D, hq, hs);
        lin_i8(hq, hs, N, D, ff1W, ff1B->f, dh, f1);
        XZ_TICK(4);
        if (net->swiglu) {
            for (int i = 0; i < N; i++) {
                const float *row = f1 + (size_t)i * dh;
                float *ai = act + (size_t)i * dact;
                for (int k = 0; k < dact; k++) {
                    float g = row[k];
                    float u = row[dact + k];
                    ai[k] = silu_lut(g) * u;
                }
            }
            XZ_TICK(5);
            quant_groups32(act, N, dact, aq, arg, ars);
            XZ_TICK(8);
            lin_i8g32(aq, arg, ars, N, dact, ff2W, ff2B->f, D, f2);
        } else {
            for (int k = 0; k < N * dh; k++) f1[k] = gelu(f1[k]);
            quant_rows(f1, N, dh, aq, asg);
            lin_i8(aq, asg, N, dh, ff2W, ff2B->f, D, f2);
        }
        for (int i = 0; i < N * D; i++) x[i] += f2[i];
        XZ_TICK(9);
        XZ_TICK(6);
    }

    /* final norm + policy head */
    rms(x, N, D, i8_tensor(net, "nf.weight")->f, h);
    int dp = net->policy_dim;
    quant_rows(h, N, D, hq, hs);
    lin_i8(hq, hs, N, D, i8_tensor(net, "pq.weight"), i8_tensor(net, "pq.bias")->f, dp, qp);
    lin_i8(hq, hs, N, D, i8_tensor(net, "pk.weight"), i8_tensor(net, "pk.bias")->f, dp, kp);
    float ps = 1.0f / sqrtf((float)dp);
    const float *pb = i8_tensor(net, "pbias")->f;
    for (int i = 0; i < N; i++) {
        const float *qi = qp + i * dp;
        for (int j = 0; j < N; j++) {
            const float *kj = kp + j * dp;
            float s = 0.0f;
            for (int k = 0; k < dp; k++) s += qi[k] * kj[k];
            logits[i * N + j] = s * ps + pb[i * N + j];
        }
    }

    /* value head (wdl) */
    float mean[256], mv[256], v1[256];
    for (int k = 0; k < D; k++) {
        float s = 0.0f;
        for (int i = 0; i < N; i++) s += h[i * D + k];
        mean[k] = s / N;
    }
    int8_t mq[256]; float ms1[1];
    quant_rows(mean, 1, D, mq, ms1);
    lin_i8(mq, ms1, 1, D, i8_tensor(net, "v1.weight"), i8_tensor(net, "v1.bias")->f, net->value_dim, mv);
    for (int o2i = 0; o2i < net->value_dim; o2i++) v1[o2i] = gelu(mv[o2i]);
    int8_t vq[256]; float vs1[1];
    quant_rows(v1, 1, net->value_dim, vq, vs1);
    lin_i8(vq, vs1, 1, net->value_dim, i8_tensor(net, "v2.weight"),
           i8_tensor(net, "v2.bias")->f, 3, wdl);
    XZ_TICK(7);
    #undef XZ_TICK
}
