/*
 * Differential vector generator for the Rust port of libavcodec/rle.c.
 * Built against the pinned upstream source (FFmpeg 9.1, 6f15ff6):
 *   gcc -O2 -I<stub> rle_harness.c rle.c -o rle_harness
 * where <stub>/libavutil/macros.h defines FFMIN/FFMAX.
 * Output: rle_vectors.txt, consumed by tests/oracle_img_batch17.rs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "rle.h"

static uint32_t seed = 0x12345678;
static uint32_t rnd(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed;
}

int main(void) {
    FILE *f = fopen("rle_vectors.txt", "w");
    if (!f) return 1;

    /* count vectors: params, result, and the first 128 pixels (the most the
     * C loop can ever inspect) */
    for (int t = 0; t < 200; t++) {
        int bpp = 1 + rnd() % 4;
        int len = rnd() % 160;
        unsigned char buf[1024];
        for (int i = 0; i < 1024; i++) buf[i] = rnd();
        int mode = rnd() % 4;
        if (mode == 0) for (int i = 0; i < 1024; i++) buf[i] = (rnd() % 7 == 0) ? rnd() : 0x42;
        if (mode == 1) { int run = 1 + rnd() % 9; for (int i = 0; i < 1024; i++) buf[i] = (i / run) % 256; }
        if (mode == 2) for (int i = 0; i < 1024; i++) buf[i] = (unsigned char)(i & 1);
        int same = rnd() & 1;
        int cnt = ff_rle_count_pixels(buf, len, bpp, same);
        fprintf(f, "count %d %d %d %d", bpp, len, same, cnt);
        for (int i = 0; i < 128 * bpp; i++) fprintf(f, " %02x", buf[i]);
        fprintf(f, "\n");
    }

    /* encode vectors */
    for (int t = 0; t < 200; t++) {
        int bpp = 1 + rnd() % 4;
        int w = rnd() % 130;
        unsigned char in[1024];
        for (int i = 0; i < 1024; i++) in[i] = rnd();
        int mode = rnd() % 4;
        if (mode == 0) for (int i = 0; i < 1024; i++) in[i] = (rnd() % 5 == 0) ? rnd() : 0x11;
        if (mode == 1) { int run = 1 + rnd() % 13; for (int i = 0; i < 1024; i++) in[i] = (i / run) % 7; }
        if (mode == 2) for (int i = 0; i < 1024; i++) in[i] = (unsigned char)(i & 1);
        int add_rep = (int)(rnd() % 256), xor_rep = (int)(rnd() % 256);
        int add_raw = (int)(rnd() % 256), xor_raw = (int)(rnd() % 256);
        int out_size = rnd() % 600;
        unsigned char out[2048];
        memset(out, 0xAA, sizeof out);
        int ret = ff_rle_encode(out, out_size, in, bpp, w,
                                add_rep, xor_rep, add_raw, xor_raw);
        fprintf(f, "in");
        for (int i = 0; i < w * bpp; i++) fprintf(f, " %02x", in[i]);
        fprintf(f, "\nenc %d %d %d %d %d %d %d %d", bpp, w, add_rep, xor_rep,
                add_raw, xor_raw, out_size, ret);
        if (ret > 0)
            for (int i = 0; i < ret; i++) fprintf(f, " %02x", out[i]);
        fprintf(f, "\n");
    }
    fclose(f);
    return 0;
}
