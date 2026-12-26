/* Xiaozu-S3: UCI over USB-Serial-JTAG, int8 transformer on ESP32-S3.
 *
 * Commands: uci / isready / position [startpos|fen ...] [moves ...] / go / d / quit
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "rules.h"
#include "encode.h"
#include "infer_i8.h"

static const char *TAG = "xz";

static NetI8 g_net;
static Position g_pos;
static float g_logits[NMOVES];
static uint8_t g_tok[NSQ];
static uint8_t g_feats[NSQ][4];
static int g_quit = 0;
extern int xz_prof;
extern void xz_prof_reset(void);
extern void xz_prof_print(void);

static int norm_move(int m, int side) {
    if (side == RED) return m;
    return flip_square(m / 90) * 90 + flip_square(m % 90);
}

static int load_weights(void) {
    const esp_partition_t *part = esp_partition_find_first(
        (esp_partition_type_t)ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "weights");
    if (!part) {
        ESP_LOGE(TAG, "weights partition not found");
        return -1;
    }
    ESP_LOGI(TAG, "weights partition @ 0x%lx size %lu",
             (unsigned long)part->address, (unsigned long)part->size);
    const void *map = NULL;
    esp_partition_mmap_handle_t h;
    esp_err_t err = esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &map, &h);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "mmap err %d", (int)err);
        return -1;
    }
    int r = i8_load_mem(&g_net, (const uint8_t *)map, part->size, 1);
    if (r != 0) {
        ESP_LOGE(TAG, "i8_load_mem failed");
        return -1;
    }
    ESP_LOGI(TAG, "loaded D=%d layers=%d heads=%d", g_net.d_model, g_net.n_layers, g_net.n_heads);
    return 0;
}

static int32_t dot_ref(const int8_t *a, const int8_t *b, int n) {
    int32_t s = 0;
    for (int k = 0; k < n; k++) s += (int32_t)a[k] * (int32_t)b[k];
    return s;
}

extern int32_t xz_dot_s8_s3(const int8_t *a, const int8_t *b, int n);
extern long long xz_dot_s16_s3(const int16_t *a, const int16_t *b, int n);

static void dot_selftest(void) {
    static int8_t A[512] __attribute__((aligned(16)));
    static int8_t B[512] __attribute__((aligned(16)));
    uint32_t st = 0x12345678u;
    for (int i = 0; i < 512; i++) {
        st = st * 1664525u + 1013904223u; A[i] = (int8_t)(st >> 24);
        st = st * 1664525u + 1013904223u; B[i] = (int8_t)(st >> 24);
    }
    int fails = 0;
    for (int n = 16; n <= 512; n += 16) {
        int32_t r = xz_dot_s8_s3(A, B, n), e = dot_ref(A, B, n);
        if (r != e) { fails++; if (fails < 6) printf("DOT FAIL n=%d got=%d exp=%d\n", n, (int)r, (int)e); }
    }
    for (int i = 0; i < 64; i++) { A[i] = 1; B[i] = 1; }
    int32_t ones = xz_dot_s8_s3(A, B, 64);
    printf("dot selftest fails=%d ones64=%d (exp 64)\n", fails, (int)ones);
    /* s16 dot (64-bit accx return) */
    static int16_t A16[32] __attribute__((aligned(16)));
    static int16_t B16[32] __attribute__((aligned(16)));
    for (int i = 0; i < 32; i++) { A16[i] = (int16_t)(i * 977 - 15000); B16[i] = (int16_t)(i * 331 + 7000); }
    int fails16 = 0;
    for (int n = 8; n <= 32; n += 8) {
        long long r = xz_dot_s16_s3(A16, B16, n), e = 0;
        for (int k = 0; k < n; k++) e += (long long)A16[k] * (long long)B16[k];
        if (r != e) { fails16++; printf("S16 FAIL n=%d got=%lld exp=%lld\n", n, r, e); }
    }
    for (int i = 0; i < 32; i++) { A16[i] = 32767; B16[i] = 32767; }
    long long big = xz_dot_s16_s3(A16, B16, 24);
    printf("s16 selftest fails=%d big24=%lld (exp 25768230936)\n", fails16, big);
}

static void do_go(void) {
    encode_position(g_pos.board, g_pos.side, g_tok);
    attack_features(g_tok, g_feats);
    int64_t t0 = esp_timer_get_time();
    float wdl[3];
    i8_forward(&g_net, g_tok, g_feats, g_logits, wdl);
    int64_t t1 = esp_timer_get_time();
    int legal[200];
    int nl = legal_moves(&g_pos, legal);
    int best = -1;
    float bv = -1e30f;
    for (int i = 0; i < nl; i++) {
        float v = g_logits[norm_move(legal[i], g_pos.side)];
        if (v > bv) { bv = v; best = legal[i]; }
    }
    char u[16];
    move_to_uci(best, u);
    printf("info time %lld wdl %.2f %.2f %.2f\n",
           (long long)((t1 - t0) / 1000), wdl[0], wdl[1], wdl[2]);
    printf("bestmove %s\n", u);
    if (xz_prof) { xz_prof_print(); fflush(stdout); }
    fflush(stdout);
}

static void handle_line(char *line) {
    if (strncmp(line, "uci", 3) == 0) {
        printf("id name Xiaozu-S3 (xiaozu-L int8)\n");
        printf("id author xiaozu-s3 port\n");
        printf("uciok\n");
        fflush(stdout);
    } else if (strncmp(line, "isready", 7) == 0) {
        printf("readyok\n");
        fflush(stdout);
    } else if (strncmp(line, "ucinewgame", 10) == 0) {
        pos_set_fen(&g_pos, START_FEN);
    } else if (strncmp(line, "position", 8) == 0) {
        char *s = line + 8;
        while (*s == ' ') s++;
        if (strncmp(s, "startpos", 8) == 0) {
            pos_set_fen(&g_pos, START_FEN);
            s += 8;
        } else if (strncmp(s, "fen", 3) == 0) {
            s += 3;
            char fen[256];
            int fi = 0;
            while (*s == ' ') s++;
            while (*s && !(s[0] == ' ' && strncmp(s + 1, "moves", 5) == 0)) {
                if (fi < 255) fen[fi++] = *s;
                s++;
            }
            fen[fi] = 0;
            pos_set_fen(&g_pos, fen);
        }
        char *mv = strstr(s, "moves");
        if (mv) {
            mv += 5;
            while (*mv) {
                while (*mv == ' ') mv++;
                if (!*mv) break;
                char tok[8];
                int ti = 0;
                while (*mv && *mv != ' ' && ti < 7) tok[ti++] = *mv++;
                tok[ti] = 0;
                int m = uci_to_move(tok);
                if (m >= 0) pos_push(&g_pos, m);
            }
        }
    } else if (strcmp(line, "prof") == 0) {
        xz_prof = !xz_prof;
        xz_prof_reset();
        printf("prof %d\n", xz_prof); fflush(stdout);
    } else if (strncmp(line, "go", 2) == 0) {
        do_go();
    } else if (strcmp(line, "sf") == 0) {
        dot_selftest();
        fflush(stdout);
    } else if (strcmp(line, "d") == 0) {
        char fen[256];
        pos_fen(&g_pos, fen, sizeof(fen));
        printf("fen: %s\n", fen);
        fflush(stdout);
    } else if (strncmp(line, "quit", 4) == 0) {
        printf("bye\n");
        fflush(stdout);
        g_quit = 1;
    }
}

static int read_line(char *buf, int cap) {
    int n = 0;
    int c;
    while ((c = getchar()) != EOF) {
        if (c == '\r') continue;
        if (c == '\n') break;
        if (n < cap - 1) buf[n++] = (char)c;
    }
    buf[n] = 0;
    if (c == EOF && n == 0) return -1;
    return n;
}

void app_main(void) {
    /* Big RX ring buffer + ISR driver, otherwise fast UCI input over USB-Serial-JTAG drops chars */
    usb_serial_jtag_driver_config_t usj_cfg = { .tx_buffer_size = 1024, .rx_buffer_size = 2048 };
    if (usb_serial_jtag_driver_install(&usj_cfg) == ESP_OK) {
        usb_serial_jtag_vfs_use_driver();
    }
    rules_init();
    encode_init();
    dot_selftest();
    pos_set_fen(&g_pos, START_FEN);
    ESP_LOGI(TAG, "free internal=%u psram=%u",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    if (load_weights() != 0) {
        printf("weights load failed\n");
        return;
    }
    ESP_LOGI(TAG, "free internal=%u psram=%u after load",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    printf("Xiaozu-S3 ready. commands: uci / position / go\n");
    fflush(stdout);
    char line[512];
    while (!g_quit) {
        if (read_line(line, sizeof(line)) <= 0) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        handle_line(line);
    }
}
