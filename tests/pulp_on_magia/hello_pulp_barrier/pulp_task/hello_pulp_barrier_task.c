// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hello_pulp_barrier.

#include <stdint.h>
#include "tile.h"

/* Runs on every core: just the barrier rendez-vous */
static void barrier_entry(void *arg)
{
    (void)arg;
    cl_eu_team_barrier();
}

int hello_pulp_barrier_task(void *data)
{
    (void)data;

    uint32_t hartid   = get_hartid();
    uint32_t local_id = cl_core_id();
    uint32_t tile_id  = cl_tile_id();

    printf("[Tile %d PULP-%d mhartid %d] Hello World!\n", tile_id, local_id, hartid);
    printf("[Tile %d PULP-%d mhartid %d] Starting cluster-wide Barrier (%d cores)\n",
           tile_id,
           local_id,
           hartid,
           PULP_CORE_COUNT);

    /* cl_eu_team_fork() programs the barrier masks: it returns once every core reached it */
    cl_eu_team_fork(PULP_CORE_COUNT, barrier_entry, NULL);

    printf("[Tile %d PULP-%d mhartid %d] Barrier Complete\n", tile_id, local_id, hartid);
    return 0;
}
