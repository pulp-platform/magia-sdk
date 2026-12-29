// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"
#include "../tile_stress.h"

int tile_stress_spatz_task(void)
{
    stress_params_t *p = (stress_params_t *)mmio32(SPATZ_DATA);
    uint32_t src       = p->src;
    uint32_t dst       = p->dst;
    size_t avl         = STRESS_WORDS;
    size_t vl;

    for (; avl > 0; avl -= vl) {
        asm volatile("vsetvli %0, %1, e32, m4, ta, ma" : "=r"(vl) : "r"(avl));
        asm volatile("vle32.v v0, (%0)" ::"r"(src));
        asm volatile("vse32.v v0, (%0)" SPATZ_VST_FENCE ::"r"(dst));
        src += 4 * vl;
        dst += 4 * vl;
    }
    return 0;
}
