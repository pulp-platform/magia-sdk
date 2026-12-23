// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/hetero_mesh_test.

#include <stdint.h>
#include "tile.h"
#include "hetero_params.h"

/* Every core sums its own slice and writes it to its tile's result area */
static void hetero_cluster_fork_entry(void *data)
{
    uint32_t results  = (uint32_t)data;
    uint32_t local_id = cl_core_id();

    /* Expected = CL_CHUNK * local_id + (0 + 1 + ... + CL_CHUNK - 1) */
    uint32_t acc = 0;
    for (uint32_t i = 0; i < CL_CHUNK; i++)
        acc += local_id + i;

    mmio32(results + 4 * local_id) = acc;
}

int hetero_cluster_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, hetero_cluster_fork_entry, data);
    return 0;
}
