// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA spatz/sw/tasks/vecsum16_task.c.

#include <stdint.h>
#include <stddef.h>
#include "tile.h"
#include "hetero_params.h"

/* Z[N] = X[N] + Y[N], FP16; parameters at the address in SPATZ_DATA */
int vecsum16_task(void)
{
    volatile vecsum_params_t *params = (volatile vecsum_params_t *)mmio32(SPATZ_DATA);

    const _Float16 *X = (const _Float16 *)params->x_addr;
    const _Float16 *Y = (const _Float16 *)params->y_addr;
    _Float16 *Z       = (_Float16 *)params->z_addr;
    size_t avl        = params->n_size;
    size_t vl;

    for (; avl > 0; avl -= vl) {
        asm volatile("vsetvli %0, %1, e16, m8, ta, ma" : "=r"(vl) : "r"(avl));

        asm volatile("vle16.v v0, (%0)" ::"r"(X));
        asm volatile("vle16.v v8, (%0)" ::"r"(Y));

        asm volatile("vfadd.vv v16, v0, v8");

        asm volatile("vse16.v v16, (%0)" SPATZ_VST_FENCE ::"r"(Z));

        X += vl;
        Y += vl;
        Z += vl;
    }

    return 0;
}
