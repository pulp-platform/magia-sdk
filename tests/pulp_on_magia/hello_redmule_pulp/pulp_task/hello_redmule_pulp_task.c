// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hello_redmule_pulp.

#include <stdint.h>
#include "tile.h"
#include "hello_redmule_params.h"

/* Do not include redmule_data.h here: its arrays would land in the PIC image. The CV32 core
 * passes the L1 addresses of X, W and Y instead. */

static void hello_redmule_pulp_fork_entry(void *data)
{
    hello_redmule_params_t *p = (hello_redmule_params_t *)data;

    uint32_t hartid   = get_hartid();
    uint32_t local_id = cl_core_id();
    uint32_t tile_id  = cl_tile_id();
    uint32_t my_y     = p->y + local_id * p->y_stride;

    /* Only core 0 of each tile prints, so the lines do not interleave */
    if (local_id == 0)
        printf("[Tile %d PULP-%d mhartid %d] entering RedMulE contention\n",
               tile_id,
               local_id,
               hartid);

    /* A negative ACQUIRE means the job queue is full: retry */
    while ((int32_t)HWPE_READ(REDMULE_REG_OFFS + REDMULE_ACQUIRE) < 0)
        ;

    /* Wait for RedMulE to be idle before configuring it */
    while (HWPE_READ(REDMULE_STATUS) != 0)
        ;
    asm volatile("fence" ::: "memory");

    redmule_mm_mcnfig(K_SIZE, M_SIZE, N_SIZE);
    redmule_mm_marith(my_y, p->w, p->x);
    redmule_mm_commit_trigger();

    while (HWPE_READ(REDMULE_STATUS) != 0)
        ;
    asm volatile("fence" ::: "memory");

    if (local_id == 0)
        printf("[Tile %d PULP-%d mhartid %d] RedMulE done, exiting\n", tile_id, local_id, hartid);
}

int hello_redmule_pulp_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, hello_redmule_pulp_fork_entry, data);
    return 0;
}
