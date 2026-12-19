/*
 * Differential vector generator for the Rust port of libavcodec/mqc.c and
 * libavcodec/mqcenc.c. Built against the pinned upstream source (FFmpeg 9.1,
 * 6f15ff6):
 *   gcc -O2 -I<stub> mqc_harness.c mqc.c mqcenc.c -o mqc_harness
 * where <stub>/libavutil/avassert.h maps av_assert1 to assert().
 * Output: mqc_vectors.txt, consumed by tests/oracle_img_batch17.rs.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "mqc.h"

static uint32_t seed = 0xdeadbeef;
static uint32_t rnd(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed;
}

int main(void) {
    FILE *f = fopen("mqc_vectors.txt", "w");
    if (!f) return 1;

    fprintf(f, "tables\n");
    for (int i = 0; i < 94; i++) fprintf(f, "%04x ", ff_mqc_qe[i]);
    fprintf(f, "\n");
    for (int i = 0; i < 94; i++) fprintf(f, "%d ", ff_mqc_nlps[i]);
    fprintf(f, "\n");
    for (int i = 0; i < 94; i++) fprintf(f, "%d ", ff_mqc_nmps[i]);
    fprintf(f, "\n");

    MqcState s;
    memset(&s, 0, sizeof s);
    ff_mqc_init_contexts(&s);
    fprintf(f, "initctx");
    for (int i = 0; i < 19; i++) fprintf(f, " %d", s.cx_states[i]);
    fprintf(f, "\n");

    for (int t = 0; t < 40; t++) {
        int pre = (t % 5 == 0) ? 0xff : ((t % 3 == 0) ? 0 : (int)(rnd() % 256));
        int K = 50 + rnd() % 400;
        uint8_t buf[8192];
        memset(buf, 0, sizeof buf);
        buf[0] = (uint8_t)pre;
        MqcState enc;
        memset(&enc, 0, sizeof enc);
        ff_mqc_initenc(&enc, buf + 1);

        int cxs[1024], bits[1024];
        for (int i = 0; i < K; i++) {
            cxs[i] = rnd() % 19;
            bits[i] = rnd() & 1;
            ff_mqc_encode(&enc, enc.cx_states + cxs[i], bits[i]);
        }

        uint8_t dst[8192];
        memset(dst, 0, sizeof dst);
        int dst_len = 0;
        int rate = ff_mqc_flush_to(&enc, dst, &dst_len);
        fprintf(f, "enc %d %d %d %d", pre, K, rate, dst_len);
        for (int i = 0; i < dst_len; i++) fprintf(f, " %02x", dst[i]);
        fprintf(f, "\n");
        fprintf(f, "sym");
        for (int i = 0; i < K; i++) fprintf(f, " %d:%d", cxs[i], bits[i]);
        fprintf(f, "\n");
    }
    fclose(f);
    return 0;
}
