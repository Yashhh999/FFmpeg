#include <stdio.h>
#include <stdint.h>
#include "celp_math.h"

float ff_scalarproduct_float_c(const float *v1, const float *v2, int len)
{
    float p = 0;
    for (int i = 0; i < len; i++)
        p += v1[i] * v2[i];
    return p;
}

int main(void)
{
    static const uint32_t log_vals[] = {
        0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 255, 256, 257,
        1000, 0x7fffffff, 0x80000000u, 0xffffffffu, 123456789
    };
    uint32_t s = 0x12345678;
    for (unsigned i = 0; i < sizeof(log_vals) / sizeof(log_vals[0]); i++)
        printf("LOG2 %u %d\n", log_vals[i], ff_log2_q15(log_vals[i]));
    for (int i = 0; i < 200; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        printf("LOG2 %u %d\n", s, ff_log2_q15(s));
    }

#ifdef G729_BITEXACT
    for (int p = 0; p <= 0x7fff; p += 257)
        printf("EXP2 %d %d\n", p, ff_exp2(p));
    printf("EXP2 %d %d\n", 0x7fff, ff_exp2(0x7fff));
    s = 0x9e3779b9;
    for (int i = 0; i < 100; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        int p = (int)(s & 0x7fff);
        printf("EXP2 %d %d\n", p, ff_exp2(p));
    }
#endif

    s = 0xcafebabe;
    for (int t = 0; t < 40; t++) {
        int16_t a[64], b[64];
        int len = t % 65;
        for (int i = 0; i < len; i++) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            a[i] = (int16_t)s;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            b[i] = (int16_t)s;
        }
        printf("DOT %d %lld\n", len, (long long)ff_dot_product(a, b, len));
    }
    return 0;
}
