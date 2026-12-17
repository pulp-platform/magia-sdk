// Copyright 2023-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Start-up initialization of the software-barrier counters (barrier_utils.h).
 *
 * amo_barrier_init() is called by crt0 on every tile before main(), with CV32E40X and CV32E40PX
 * and the build option `amo_barrier=1` (default); with `amo_barrier=0` the program calls it.
 * The flags it synchronizes on live here, in a single translation unit, so every tile uses the
 * same copy.
 */

#include <stdint.h>
#include "utils/barrier_utils.h"

/**
 * @brief Start-up flags of amo_barrier_init(), in L2: `amo_barrier_ready[t]` is set by tile `t`
 * once its counters are zeroed.
 *
 * Placed in `.data` on purpose: the zeros come from the program image, loaded before the cores
 * start. In `.bss` they could be cleared by hart 0 in crt0 after another tile already set its flag.
 */
static volatile uint32_t amo_barrier_ready[NUM_HARTS] __attribute__((section(".data"))) = {0};
/** @brief Set by tile 0 once every tile has set its amo_barrier_ready flag (see above). */
static volatile uint32_t amo_barrier_start __attribute__((section(".data"))) = 0;

void amo_barrier_init(void)
{
    uint32_t hartid = get_hartid();

    // 1. Zero tile counters
    uint32_t base = L1_FORWARD_BARRIER + hartid * L1_TILE_OFFSET;
    for (uint32_t i = 0; i < AMO_BARRIER_SIZE; i += 4)
        mmio32(base + i) = 0;
    asm volatile("fence rw, rw" ::: "memory");

    // 2. Raise the barrier ready and wait for the start
    if (hartid != 0) {
        amo_barrier_ready[hartid] = 1;
        while (amo_barrier_start == 0)
            ;
    } else {
        for (uint32_t t = 1; t < NUM_HARTS; t++)
            while (amo_barrier_ready[t] == 0)
                ;
        amo_barrier_start = 1;
    }
    asm volatile("fence rw, rw" ::: "memory");
}