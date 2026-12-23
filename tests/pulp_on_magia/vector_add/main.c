// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/vector_add.

/**
 * FP32 vector addition on all the PULP cores of every tile: the CV32 core fills A and B in its
 * L1, the cluster computes DST = A + B, the CV32 core checks every element.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "vector_add_params.h"
#include "test_vector_add_task_bin.h"

#define SRC_A_OFF  (0x00000000) ///< LEN * 4 = 8 KB
#define SRC_B_OFF  (0x00002000) ///< LEN * 4 = 8 KB
#define DST_OFF    (0x00004000) ///< LEN * 4 = 8 KB
#define PARAMS_OFF (0x00006000) ///< vector_add_params_t

/* Multiples of 0.25 well inside the float32 exact range: every sum is exact */
static inline float src_a_val(int i)
{
    return (float)i * 0.5f;
}
static inline float src_b_val(int i)
{
    return (float)(LEN - i) * 0.25f;
}

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t l1     = get_l1_base(hartid);

    volatile float *src_a = (volatile float *)(l1 + SRC_A_OFF);
    volatile float *src_b = (volatile float *)(l1 + SRC_B_OFF);
    volatile float *dst   = (volatile float *)(l1 + DST_OFF);
    for (int i = 0; i < LEN; i++) {
        src_a[i] = src_a_val(i);
        src_b[i] = src_b_val(i);
        dst[i]   = -1.0f;
    }

    volatile vector_add_params_t *params = (volatile vector_add_params_t *)(l1 + PARAMS_OFF);
    params->src_a                        = l1 + SRC_A_OFF;
    params->src_b                        = l1 + SRC_B_OFF;
    params->dst                          = l1 + DST_OFF;
    params->len                          = LEN;

    if (hartid == 0)
        printf("[vector_add] %d elements on %d PULP cores\n", LEN, PULP_CORE_COUNT);

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);
    pulp_run_task_with_params(VECTOR_ADD_TASK, l1 + PARAMS_OFF);
    eu_pulp_wait(WFE);

    if (pulp_task_crashed()) {
        printf("[vector_add] tile %d FAIL: cluster task trapped (mcause=0x%x)\n",
               hartid,
               pulp_get_mcause());
        return 1;
    }

    uint32_t errors = 0;
    for (int i = 0; i < LEN; i++) {
        if (dst[i] != src_a_val(i) + src_b_val(i)) {
            if (errors < 8)
                printf("[vector_add] tile %d dst[%d] mismatch\n", hartid, i);
            errors++;
        }
    }

    if (errors == 0)
        printf("[Main core %d] vector_add PASS (%d elements)\n", hartid, LEN);
    else
        printf("[Main core %d] vector_add FAIL (%d/%d mismatches)\n", hartid, errors, LEN);

    return (int)errors;
}
