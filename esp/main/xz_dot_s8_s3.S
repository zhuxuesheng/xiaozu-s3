/* ESP32-S3 PIE SIMD dot products (int8 and int16).
 *
 * int32_t xz_dot_s8_s3(const int8_t *a, const int8_t *b, int n);
 *   a, b: 16-byte aligned;  n: positive multiple of 16.
 *   returns sum_k a[k]*b[k]  (exact int32; PIE accx is 40-bit)
 *   NOTE: reads 16 bytes past a+n and b+n during the pipelined loop,
 *         callers must provide 16 bytes of tail padding (see xalloc16()).
 *
 * long long xz_dot_s16_s3(const int16_t *a, const int16_t *b, int n);
 *   a, b: 16-byte aligned;  n: positive multiple of 8.
 *   returns full 40-bit accx as long long (a2=low32, a3=bits 39..32).
 *   Same 16-byte tail padding rule.
 *
 * Pipeline pattern (from esp-dsp): the .ld.ip form of vmulas multiplies with
 * the CURRENT register content, THEN loads the next block into that register.
 */
    .text
    .align 4
    .global xz_dot_s8_s3
    .type xz_dot_s8_s3, @function

xz_dot_s8_s3:
    entry   a1, 16
    movi.n  a5, 0
    wur.accx_0  a5
    wur.accx_1  a5
    srli    a4, a4, 4               /* n / 16 iterations */
    ee.vld.128.ip  q0, a2, 16       /* preload a[0..15] */
    ee.vld.128.ip  q1, a3, 16       /* preload b[0..15] */
    loopnez a4, .Ldot8_end
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q0, q1   /* acc += a*b ; load b next */
    ee.vld.128.ip  q0, a2, 16                    /* load a next */
.Ldot8_end:
    rur.accx_0  a2                  /* return low 32 bits of accx */
    retw.n

    .align 4
    .global xz_dot_s16_s3
    .type xz_dot_s16_s3, @function

xz_dot_s16_s3:
    entry   a1, 16
    movi.n  a5, 0
    wur.accx_0  a5
    wur.accx_1  a5
    srli    a4, a4, 3               /* n / 8 int16 iterations */
    ee.vld.128.ip  q0, a2, 16       /* preload 8 x int16 of a */
    ee.vld.128.ip  q1, a3, 16       /* preload 8 x int16 of b */
    loopnez a4, .Ldot16_end
    ee.vmulas.s16.accx.ld.ip q1, a3, 16, q0, q1
    ee.vld.128.ip  q0, a2, 16
.Ldot16_end:
    rur.accx_0  a2                  /* low 32 bits */
    rur.accx_1  a3                  /* bits 39..32 in a byte */
    sext        a3, a3, 7           /* sign-extend bit 7 -> full 32-bit high word */
    retw.n
