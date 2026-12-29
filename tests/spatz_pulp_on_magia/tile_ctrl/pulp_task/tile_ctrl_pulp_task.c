// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"

static void mark(void *words)
{
    ((volatile uint32_t *)words)[cl_core_id()] = 0xC0C0C000u | cl_core_id();
}

void tile_ctrl_pulp_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, mark, data);
}
