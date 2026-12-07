// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#include <stdint.h>
#include "test.h"

#include "tile.h"
#include "fsync.h"
#include "eventunit.h"

#define INITIAL_VALUE 1234
#define N_ITERS       100

#define WAIT_MODE     POLLING

int main(void)
{
    /**
     * 0. Get the mesh-tile's hartid, mesh-tile coordinates and define its L1 base,
     * also initialize the controllers for the peripherals.
     */
    uint32_t hartid = get_hartid();

    fsync_init();

    uint32_t y_id         = GET_Y_ID(hartid);
    uint32_t x_id         = GET_X_ID(hartid);
    uint32_t l1_tile_base = get_l1_base(hartid);

#if STALLING == 0
    eu_init();
#endif

    /**
     * 1. Initialize the counter in L1
     */
    mmio32(l1_tile_base) = (uint32_t)INITIAL_VALUE;

    // Synch all the tiles
    fsync_sync_global();
#if STALLING == 0
    eu_fsync_wait(WAIT_MODE);
#endif

    /**
     * 2. Main loop.
     * Iterate N_ITERS times over the L1 counters of all the mesh tiles, increasing them by 1.
     * No errors and contention should occur by using AMO.
     */
    /**
     * amo_add_immediate() returns the counter value before the add: it must lie in
     * [INITIAL_VALUE, INITIAL_VALUE + N_ITERS * NUM_HARTS) and, for each counter, strictly grow
     * between two adds of this tile (the other tiles' adds only increase it further).
     */
    uint32_t amo_errors = 0;
    uint32_t last_old[NUM_HARTS];
    for (uint8_t j = 0; j < NUM_HARTS; j++)
        last_old[j] = INITIAL_VALUE - 1;

    for (uint32_t i = 0; i < N_ITERS; i++) {
        for (uint8_t j = 0; j < NUM_HARTS; j++) {
            uint32_t old = (uint32_t)amo_add_immediate(get_l1_base(j), 1);
            if (old < INITIAL_VALUE || old >= INITIAL_VALUE + N_ITERS * NUM_HARTS ||
                old <= last_old[j])
                amo_errors++;
            last_old[j] = old;
        }
    }

    // Synch all the tiles
    fsync_sync_global();
#if STALLING == 0
    eu_fsync_wait(WAIT_MODE);
#endif

    /**
     * 3. Check if the counter has the correct value, both read directly and as the old value
     * returned by an add of 0.
     */
    uint32_t final_old = (uint32_t)amo_add_immediate(l1_tile_base, 0);
    if (final_old != (INITIAL_VALUE + N_ITERS * NUM_HARTS))
        amo_errors++;

    if (amo_errors) {
        printf("Error: %d wrong amo_add_immediate return values (final old value %d)\n",
               amo_errors,
               final_old);
        return 1;
    }

    if (*(volatile uint32_t *)(l1_tile_base) != (INITIAL_VALUE + N_ITERS * NUM_HARTS)) {
#if EVAL == 1
        printf("Error: expected %d but got %d\n",
               (INITIAL_VALUE + N_ITERS * NUM_HARTS),
               *(volatile uint32_t *)(l1_tile_base));
#endif
        return 1;
    } else {
        printf("Correct value!\n");
    }

    return 0;
}