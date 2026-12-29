// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#ifndef JTAG_DEBUG_H
#define JTAG_DEBUG_H

#include <stdint.h>

// One for each debugged core, in L1
typedef struct {
    volatile uint32_t count;
    volatile uint32_t mark; // Written by the debugger while the core is halted
} debug_vars_t;

// Returns the errors: the registers of the core must survive the halt
static inline uint32_t count_until_marked(debug_vars_t *vars)
{
    uint32_t sum = 0;
    uint32_t loops;

    for (loops = 1; vars->mark == 0; loops++) {
        vars->count = loops;
        sum += loops;
    }
    return vars->count != loops - 1 || sum != loops * (loops - 1) / 2;
}

#endif /* JTAG_DEBUG_H */
