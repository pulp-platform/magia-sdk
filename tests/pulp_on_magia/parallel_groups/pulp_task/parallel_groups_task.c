// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/parallel_groups.

#include <stdint.h>
#include "tile.h"
#include "parallel_groups_params.h"

#define GROUP_SIZE          (PULP_CORE_COUNT / 2)            ///< Cores per group.
#define GROUP_A_MASK        ((1u << GROUP_SIZE) - 1u)        ///< Lower half of the cluster.
#define GROUP_B_MASK        (GROUP_A_MASK << GROUP_SIZE)     ///< Upper half of the cluster.
#define GROUP_B_BASE_ID     (GROUP_SIZE)                     ///< Lowest core id in group B.
#define GROUP_B_LEADER_ID   (GROUP_SIZE)                     ///< Group B core reporting completion.
#define GROUP_B_BARRIER_ID  (1)                              ///< Barrier 0 is group A's (fork).
#define GROUP_B_DONE_SW_EVT (0)                              ///< SW event notifying core 0.
#define CORE0_MASK          (0x01)

static void group_a_entry(void *arg)
{
    parallel_groups_params_t *p = (parallel_groups_params_t *)arg;
    uint32_t local_id           = cl_core_id(); /* 0 .. GROUP_SIZE - 1 */
    uint32_t off                = cl_chunk_offset(N, GROUP_SIZE, local_id);
    uint32_t size               = cl_chunk_size(N, GROUP_SIZE, local_id);

    volatile int32_t *X   = (volatile int32_t *)p->x;
    volatile int32_t *Y   = (volatile int32_t *)p->y;
    volatile int32_t *OUT = (volatile int32_t *)p->out_a;

    for (uint32_t i = 0; i < size; i++)
        OUT[off + i] = X[off + i] + Y[off + i];
}

static void group_b_entry(void *arg)
{
    parallel_groups_params_t *p = (parallel_groups_params_t *)arg;
    uint32_t local_id           = cl_core_id() - GROUP_B_BASE_ID; /* 0 .. GROUP_SIZE - 1 */
    uint32_t off                = cl_chunk_offset(N, GROUP_SIZE, local_id);
    uint32_t size               = cl_chunk_size(N, GROUP_SIZE, local_id);

    volatile int32_t *X   = (volatile int32_t *)p->x;
    volatile int32_t *Y   = (volatile int32_t *)p->y;
    volatile int32_t *OUT = (volatile int32_t *)p->out_b;

    for (uint32_t i = 0; i < size; i++)
        OUT[off + i] = X[off + i] - Y[off + i];

    /* Barrier private to group B, distinct from group A's barrier 0 */
    cl_eu_team_barrier_id(GROUP_B_BARRIER_ID);

    if (cl_core_id() == GROUP_B_LEADER_ID)
        cl_eu_sw_event_trigger(GROUP_B_DONE_SW_EVT, CORE0_MASK);
}

int parallel_groups_task(void *data)
{
    /* Push group B first: core 0 is not a member, so its cores start right away */
    cl_eu_team_barrier_setup(GROUP_B_BARRIER_ID, GROUP_B_MASK);
    cl_eu_team_push_other(GROUP_B_MASK, group_b_entry, data);

    /* Group A, with barrier 0, while group B is still running */
    cl_eu_team_fork(GROUP_SIZE, group_a_entry, data);

    /* Two barriers share one completion bit per core: group B reports to core 0 with a SW event */
    cl_eu_sw_event_wait(GROUP_B_DONE_SW_EVT);
    return 0;
}
