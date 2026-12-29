// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"
#include "../tile_stress.h"

static void traffic(void *data)
{
    stress_params_t *p = (stress_params_t *)data;
    uint32_t core      = cl_core_id();
    uint32_t l2        = p->l2 + 4 * STRESS_WORDS * core;
    uint32_t remote    = p->remote + 64 * core;
    uint32_t errors    = 0;

    for (uint32_t i = 0; i < 16; i++) {
        mmio32(l2 + 4 * i)     = p->tag ^ (core << 8) ^ i;
        mmio32(remote + 4 * i) = p->tag ^ (core << 12) ^ i;
    }
    for (uint32_t i = 0; i < 16; i++) {
        errors += mmio32(l2 + 4 * i) != (p->tag ^ (core << 8) ^ i);
        errors += mmio32(remote + 4 * i) != (p->tag ^ (core << 12) ^ i);
    }
    p->errors[core] += errors;
}

void tile_stress_pulp_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, traffic, data);
}
