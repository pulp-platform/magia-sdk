// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"
#include "../jtag_debug.h"

static void count(void *data)
{
    debug_vars_t *vars = &((debug_vars_t *)data)[cl_core_id()];

    if (count_until_marked(vars) != 0)
        vars->mark = 0xBAD;
}

void jtag_debug_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, count, data);
}
