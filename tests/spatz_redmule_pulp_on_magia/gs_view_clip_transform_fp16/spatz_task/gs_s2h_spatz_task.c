// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Spatz task of gs_view_clip_transform_fp16: near flag = (view z > near) for
// `count` Gaussians, on the fp16 bit patterns read as int16.
//
// A positive fp16 orders like its bits; a negative one has the sign bit set.
// Integer only, no masks (e16, LMUL = 2, 32 elements per strip):
//   z' = max(z, 0)            negative z -> 0 (never > near, since near > 0)
//   d  = near - z'            in [near - 0x7FFF, near]: no int16 overflow
//   flag = d >> 15 (logical)  1 iff z' > near
// Uses the vector integer unit only: no fp group, no SPATZ_FPU_FENCE needed.

#include "tile.h"
#include "gs_s2h_params.h"

static void s2h_near(const volatile gs_s2h_params_t *p)
{
    const uint32_t N = p->count, near = p->near16;
    const uint16_t *in = (const uint16_t *)p->in;
    uint16_t *out = (uint16_t *)p->out;

    for (uint32_t d = 0; d < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e16, m2, ta, ma" : "=r"(vl) : "r"(N - d));
        asm volatile("vle16.v v8, (%0)" :: "r"(in + d) : "v8", "memory");
        asm volatile("vmax.vx v8, v8, zero" ::: "v8");
        asm volatile("vrsub.vx v8, v8, %0" :: "r"(near) : "v8");
        asm volatile("vsrl.vi v8, v8, 15" ::: "v8");
        asm volatile("vse16.v v8, (%0)" :: "r"(out + d) : "memory");
        d += vl;
    }
}

int gs_s2h_spatz_task(void)
{
    const volatile gs_s2h_params_t *p = (const volatile gs_s2h_params_t *)mmio32(SPATZ_DATA);

    s2h_near(p);
    return 0;
}
