#ifndef STUB_CELP_MATH_H
#define STUB_CELP_MATH_H
#include <stdint.h>

typedef struct CELPMContext {
    float (*dot_productf)(const float *a, const float *b, int length);
} CELPMContext;

void ff_celp_math_init(CELPMContext *c);
int ff_exp2(uint16_t power);
int ff_log2_q15(uint32_t value);
int64_t ff_dot_product(const int16_t *a, const int16_t *b, int length);

static inline unsigned bidir_sal(unsigned value, int offset)
{
    if (offset < 0) return value >> -offset;
    else            return value << offset;
}
#endif
