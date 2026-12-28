// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hello_pulp_barrier.

/**
 * Every tile boots its PULP cluster and dispatches a task that forks on all the cluster cores,
 * which meet on the cluster hardware barrier before core 0 returns.
 */

#include "tile.h"
#include "eventunit.h"
#include "test_hello_pulp_barrier_task_bin.h"

int main(void)
{
    uint32_t hartid = get_hartid();

    printf("[Main core %d] Hello World!\n", hartid);

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);
    pulp_run_task(HELLO_PULP_BARRIER_TASK);
    eu_pulp_wait(WFE);

    if (pulp_task_crashed()) {
        printf(
            "[Main core %d] FAIL: cluster task trapped (mcause=0x%x)\n", hartid, pulp_get_mcause());
        return 1;
    }
    return 0;
}
