#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "kbdwin.h"

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int main(void)
{
    static const struct { int n; float alpha; } cases[] = {
        { 16, 2.0f }, { 64, 3.0f }, { 128, 3.5f }, { 256, 4.0f },
        { 640, 5.0f }, { 1024, 5.5f }, { 1024, 2.0f }, { 512, 1.0f },
    };
    for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        float w[FF_KBD_WINDOW_MAX];
        int32_t wi[FF_KBD_WINDOW_MAX];
        int n = cases[c].n;
        memset(w, 0, sizeof(w));
        memset(wi, 0, sizeof(wi));
        ff_kbd_window_init(w, cases[c].alpha, n);
        ff_kbd_window_init_fixed(wi, cases[c].alpha, n);
        printf("CASE %d %08x\n", n, fbits(cases[c].alpha));
        for (int i = 0; i < n; i++)
            printf("K %d %08x %d\n", i, fbits(w[i]), wi[i]);
    }
    return 0;
}

