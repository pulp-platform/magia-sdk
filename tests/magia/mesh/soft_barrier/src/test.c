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

#define WAIT_MODE WFE

/**
 * Zero this tile's copy of the software-barrier counters, then wait (with the hardware fsync)
 * until every tile has done the same, so no tile increments a counter before its owner cleared it.
 */
static void soft_barrier_init(uint32_t hartid)
{
    uint32_t base = L1_FORWARD_BARRIER + hartid * L1_TILE_OFFSET;
    for (uint32_t off = 0; off < AMO_BARRIER_SIZE; off += 4)
        mmio32(base + off) = 0;
    asm volatile("fence rw, rw" ::: "memory");

    fsync_sync_global();
#if STALLING == 0
    eu_fsync_wait(WAIT_MODE);
#endif
}

/**
 * Busy-wait a number of NOPs that changes with the tile and the round, so the tiles reach each
 * barrier in a different order every round.
 */
static inline void stagger(uint32_t hartid, uint32_t round)
{
    wait_nop(((hartid * 7 + round * 5) % NUM_HARTS) * (MAX_DELAY / NUM_HARTS));
}

/**
 * Check the word at @p offset in the L1 of tile @p other: it must hold @p lo or @p hi.
 */
static inline uint32_t check(uint32_t other, uint32_t offset, uint32_t lo, uint32_t hi,
                             const char *name, uint32_t round)
{
    uint32_t val = mmio32(get_l1_base(other) + offset);
    if (val != lo && val != hi) {
        printf("Error: %s barrier, round %d: tile %d reads %d from tile %d (expected %d)\n",
               name, round, get_hartid(), val, other, lo);
        return 1;
    }
    return 0;
}

/**
 * This test checks the software (AMO-based) fractal barriers of barrier_utils.h.
 *
 * Every round, each tile writes the round number in an L1 word of its own, after a delay that
 * changes with the round, then enters a barrier, and then reads the word of every other tile the
 * barrier synchronized it with. A tile leaving a barrier before all its partners arrived reads a
 * stale value. The global, row and column barriers are called back to back, without any other
 * synchronization in between, so the counters are reused while slower tiles may still be spinning
 * on them.
 *
 * After the global barrier of round r a faster tile may already have written r + 1 for the next
 * round (it only needs its row and column partners to get there); after the row and column
 * barriers the partners cannot, as they need this tile in the next global barrier first.
 */
int main(void)
{
    /**
     * 0. Get the tile's hartid and coordinates, initialize fsync and the event unit.
     */
    uint32_t hartid = get_hartid();
    uint32_t y_id   = GET_Y_ID(hartid);
    uint32_t x_id   = GET_X_ID(hartid);

    fsync_init();

#if STALLING == 0
    eu_init();
#endif

    uint32_t l1_tile_base = get_l1_base(hartid);

    /**
     * 1. Clear the round words and the barrier counters, then synchronize with the hardware fsync.
     */
    mmio32(l1_tile_base + GLOBAL_WORD) = 0;
    mmio32(l1_tile_base + ROW_WORD)    = 0;
    mmio32(l1_tile_base + COLUMN_WORD) = 0;
    soft_barrier_init(hartid);

    /**
     * 2. Main loop: global, row and column barriers, back to back.
     */
    uint32_t errors = 0;
    for (uint32_t it = 0; it < N_ITERS; it++) {
        uint32_t round = it + 1; // 0 is the initial value

        /**
         * 2a. Global barrier: every tile.
         */
        stagger(hartid, it);
        mmio32(l1_tile_base + GLOBAL_WORD) = round;
        amo_barrier_global();
        for (uint32_t j = 0; j < NUM_HARTS; j++)
            errors += check(j, GLOBAL_WORD, round, round + 1, "global", round);

        /**
         * 2b. Row barrier: the tiles with the same y.
         */
        stagger(hartid, it + 1);
        mmio32(l1_tile_base + ROW_WORD) = round;
        amo_barrier_row();
        for (uint32_t x = 0; x < MESH_X_TILES; x++)
            errors += check(GET_ID(y_id, x), ROW_WORD, round, round, "row", round);

        /**
         * 2c. Column barrier: the tiles with the same x.
         */
        stagger(hartid, it + 2);
        mmio32(l1_tile_base + COLUMN_WORD) = round;
        amo_barrier_column();
        for (uint32_t y = 0; y < MESH_Y_TILES; y++)
            errors += check(GET_ID(y, x_id), COLUMN_WORD, round, round, "column", round);
    }

    /**
     * 3. Report.
     */
    if (errors) {
        printf("Error: %d stale values on tile %d\n", errors, hartid);
        return 1;
    }

    if (hartid == 0)
        printf("Software barriers: %d rounds without errors!\n", N_ITERS);

    return 0;
}
