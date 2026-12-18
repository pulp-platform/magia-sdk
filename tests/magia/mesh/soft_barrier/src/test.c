// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#include <stdint.h>
#include "test.h"

#include "tile.h"

/**
 * Busy-wait a number of NOPs that changes with the tile and the round, so the tiles reach each
 * barrier in a different order every round.
 */
static inline void stagger(uint32_t hartid, uint32_t round)
{
    wait_nop(((hartid * 7 + round * 5) % NUM_HARTS) * (MAX_DELAY / NUM_HARTS));
}

/**
 * Check the word at @p offset in the L1 of tile @p other: it must hold @p lav.
 */
static inline uint32_t check(uint32_t other, uint32_t offset, uint32_t lav, const char *name)
{
    uint32_t val = mmio32(get_l1_base(other) + offset);
    if (val != lav) {
        printf("Error: %s barrier: tile %d reads %d from tile %d (expected %d)\n",
               name,
               get_hartid(),
               val,
               other,
               lav);
        return 1;
    }
    return 0;
}

/**
 * This test checks the software (AMO-based) fractal barriers of barrier_utils.h.
 *
 * The barrier counters are initialized by amo_barrier_init(), without FractalSync: by crt0 with
 * amo_barrier=1 (default), by this test with amo_barrier=0. Then, for
 * each of the global, row and column barriers, each tile writes 0xDEADBEEF in an L1 word of its
 * own, after a delay that changes with the tile and the barrier, enters the barrier, and reads the
 * word of every other tile the barrier synchronized it with. A tile leaving a barrier before all
 * its partners arrived reads a stale value (0). The three barriers are called back to back,
 * without any other synchronization in between.
 */
int main(void)
{
    /**
     * 0. Get the tile's hartid, coordinates and L1 base.
     */
    uint32_t hartid = get_hartid();
    uint32_t y_id   = GET_Y_ID(hartid);
    uint32_t x_id   = GET_X_ID(hartid);

    uint32_t l1_tile_base = get_l1_base(hartid);

    /**
     * 1. Clear the round words.
     */
    mmio32(l1_tile_base + GLOBAL_WORD) = 0;
    mmio32(l1_tile_base + ROW_WORD)    = 0;
    mmio32(l1_tile_base + COLUMN_WORD) = 0;

#if AMO_BARRIER != 1
    /**
     * 1b. Built with amo_barrier=0: crt0 did not initialize the barrier counters, do it here.
     */
    amo_barrier_init();
#endif

    /**
     * 2. Global, row and column barriers, back to back.
     */
    uint32_t errors = 0;
    uint32_t value  = 0xDEADBEEF;

    /**
     * 2a. Global barrier: every tile.
     */
    stagger(hartid, 0);
    mmio32(l1_tile_base + GLOBAL_WORD) = value;
    amo_barrier_global();
    for (uint32_t j = 0; j < NUM_HARTS; j++)
        errors += check(j, GLOBAL_WORD, value, "global");

    /**
     * 2b. Row barrier: the tiles with the same y.
     */
    stagger(hartid, 1);
    mmio32(l1_tile_base + ROW_WORD) = value;
    amo_barrier_row();
    for (uint32_t x = 0; x < MESH_X_TILES; x++)
        errors += check(GET_ID(y_id, x), ROW_WORD, value, "row");

    /**
     * 2c. Column barrier: the tiles with the same x.
     */
    stagger(hartid, 2);
    mmio32(l1_tile_base + COLUMN_WORD) = value;
    amo_barrier_column();
    for (uint32_t y = 0; y < MESH_Y_TILES; y++)
        errors += check(GET_ID(y, x_id), COLUMN_WORD, value, "column");

    /**
     * 3. Report.
     */
    if (errors) {
        printf("Error: %d stale values on tile %d\n", errors, hartid);
        return 1;
    }

    if (hartid == 0)
        printf("Software barriers without errors!\n");

    return 0;
}
