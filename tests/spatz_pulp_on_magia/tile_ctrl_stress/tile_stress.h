// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#ifndef TILE_STRESS_H
#define TILE_STRESS_H

#include <stdint.h>

#define STRESS_WORDS (128)

typedef struct {
    uint32_t src;    // STRESS_WORDS words in the L1 of the worker
    uint32_t dst;    // Same size, written by Spatz
    uint32_t l2;     // One block of STRESS_WORDS words for each PULP core
    uint32_t remote; // 16 words for each PULP core, in the L1 of the other tile
    uint32_t tag;
    volatile uint32_t errors[16]; // One for each PULP core
} stress_params_t;

#endif /* TILE_STRESS_H */
