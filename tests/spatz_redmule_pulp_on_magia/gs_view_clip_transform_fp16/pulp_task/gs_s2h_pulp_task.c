// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// PULP cluster task of gs_view_clip_transform_fp16: near flag = (view z > near)
// for `count` Gaussians, as an int16 compare of the fp16 bit patterns (a
// positive fp16 orders like its bits, a negative one is a negative int16).
//
// Core c takes the 32-bit words c, c + 8, ... (two Gaussians per word): the 8
// cores read 8 different words, i.e. 8 different L1 banks, every iteration.

#include "tile.h"
#include "gs_s2h_params.h"

#define NB_CORES (8)

static void gs_s2h_entry(void *arg)
{
    const volatile gs_s2h_params_t *p = (const volatile gs_s2h_params_t *)arg;
    const uint32_t *z = (const uint32_t *)p->in;
    uint32_t *f = (uint32_t *)p->out;
    const int32_t near = (int32_t)p->near16;
    const uint32_t nw = p->count / 2;

    for (uint32_t w = cl_core_id(); w < nw; w += NB_CORES) {
        const uint32_t v = z[w];
        const int32_t lo = (int16_t)(v & 0xFFFFu), hi = (int16_t)(v >> 16);
        f[w] = (uint32_t)(lo > near) | ((uint32_t)(hi > near) << 16);
    }
}

int gs_s2h_pulp_task(void *data)
{
    cl_eu_team_fork(NB_CORES, gs_s2h_entry, data);
    return 0;
}
