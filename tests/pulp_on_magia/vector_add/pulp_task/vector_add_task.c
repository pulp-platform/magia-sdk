// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/vector_add.

#include <stdint.h>
#include "tile.h"
#include "vector_add_params.h"

static void vector_add_cluster(const float *src_a, const float *src_b, float *dst, int len)
{
    int id    = (int)cl_core_id();
    int block = len / PULP_CORE_COUNT;
    int left  = len % PULP_CORE_COUNT;
    int start = id * block + (id < left ? id : left);
    int end   = start + block + (id < left ? 1 : 0);

    /* Two elements per iteration, then the odd one out if the slice length is odd */
    int i;
    for (i = start; i + 1 < end; i += 2) {
        float a1 = src_a[i];
        float b1 = src_b[i];
        float a2 = src_a[i + 1];
        float b2 = src_b[i + 1];

        dst[i]     = a1 + b1;
        dst[i + 1] = a2 + b2;
    }
    if (i < end)
        dst[i] = src_a[i] + src_b[i];
}

static void vector_add_fork_entry(void *arg)
{
    vector_add_params_t *p = (vector_add_params_t *)arg;
    vector_add_cluster(
        (const float *)p->src_a, (const float *)p->src_b, (float *)p->dst, (int)p->len);
}

int vector_add_task(void *data)
{
    /* The fork returns once every core reached its closing barrier */
    cl_eu_team_fork(PULP_CORE_COUNT, vector_add_fork_entry, data);
    return 0;
}
