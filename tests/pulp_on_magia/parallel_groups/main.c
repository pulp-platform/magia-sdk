// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/parallel_groups.

/**
 * Two independent groups of PULP cores run concurrently on every tile: the lower half of the
 * cluster computes OUT_A = X + Y, the upper half OUT_B = X - Y, each with its own hardware barrier.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "parallel_groups_params.h"
#include "test_parallel_groups_task_bin.h"

#define X_OFF      (0x00000000)
#define Y_OFF      (0x00001000)
#define OUT_A_OFF  (0x00002000)
#define OUT_B_OFF  (0x00003000)
#define PARAMS_OFF (0x00004000)

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t l1     = get_l1_base(hartid);

    printf("[Main core %d] Hello World!\n", hartid);

    volatile int32_t *X  = (volatile int32_t *)(l1 + X_OFF);
    volatile int32_t *Y  = (volatile int32_t *)(l1 + Y_OFF);
    volatile int32_t *OA = (volatile int32_t *)(l1 + OUT_A_OFF);
    volatile int32_t *OB = (volatile int32_t *)(l1 + OUT_B_OFF);
    for (int i = 0; i < N; i++) {
        X[i]  = i + 1;
        Y[i]  = 100;
        OA[i] = 0;
        OB[i] = 0;
    }

    volatile parallel_groups_params_t *params =
        (volatile parallel_groups_params_t *)(l1 + PARAMS_OFF);
    params->x     = l1 + X_OFF;
    params->y     = l1 + Y_OFF;
    params->out_a = l1 + OUT_A_OFF;
    params->out_b = l1 + OUT_B_OFF;

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);

    printf("[Main core %d] Dispatching parallel_groups_task (X+Y and X-Y groups, concurrently)\n",
           hartid);
    pulp_run_task_with_params(PARALLEL_GROUPS_TASK, l1 + PARAMS_OFF);
    eu_pulp_wait(WFE);

    if (pulp_task_crashed()) {
        printf(
            "[Main core %d] FAIL: cluster task trapped (mcause=0x%x)\n", hartid, pulp_get_mcause());
        return 1;
    }

    uint32_t errors = 0;
    for (int i = 0; i < N; i++) {
        if (OA[i] != X[i] + Y[i])
            errors++;
        if (OB[i] != X[i] - Y[i])
            errors++;
    }

    if (errors == 0)
        printf("[Main core %d] parallel_groups PASS (%d elements x 2 groups)\n", hartid, N);
    else
        printf("[Main core %d] parallel_groups FAIL (%d mismatches)\n", hartid, errors);

    return (int)errors;
}
