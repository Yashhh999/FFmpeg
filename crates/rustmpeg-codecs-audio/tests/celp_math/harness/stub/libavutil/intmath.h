#ifndef STUB_INTMATH_H
#define STUB_INTMATH_H
/* same result as libavutil/intmath.h av_log2(), including av_log2(0) == 0 */
static inline int av_log2(unsigned v)
{
    int n = 0;
    if (v & 0xffff0000u) { v >>= 16; n += 16; }
    if (v & 0x0000ff00u) { v >>= 8;  n += 8;  }
    if (v & 0x000000f0u) { v >>= 4;  n += 4;  }
    if (v & 0x0000000cu) { v >>= 2;  n += 2;  }
    if (v & 0x00000002u) {           n += 1;  }
    return n;
}
#endif
