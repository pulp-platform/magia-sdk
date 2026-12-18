// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#include <stdint.h>
#include "test.h"
#include "tile.h"

/**
 * Checks floo_narrow_barrier_mesh/row/column(): that no tile leaves before every tile of its group
 * has arrived, and that what a tile wrote before the barrier is visible to the others after it.
 *
 * In every round each tile writes the round number into its own L1 data word, enters the barrier,
 * then reads the data word of every tile of its group and counts the ones that do not hold the
 * round number. A barrier that releases a tile too early, or does not order memory, shows up as a
 * stale value.
 * - Delayed rounds: in round r, the tile of each group with index r in the group waits LATE_DELAY
 *   NOPs before writing its word, so that the others are already waiting; every tile is the late
 *   one once per barrier type.
 * - Back-to-back rounds: B2B_ROUNDS rounds without delay.
 *
 * Each tile prints its error count; the test returns it.
 *
 * Negative controls:
 * - -DNO_BARRIER_CONTROL removes the barrier: the test must then report errors.
 * - -DNO_FENCE_CONTROL replaces it with a bare floo_narrow_sync_*() store, without fences. This
 *   one passes as well: the data port returns responses in order, so the first load after the
 *   store waits for its write response, which arrives only once the whole group has stored.
 *   floo_narrow_barrier_*() fences so that the wait does not depend on the code that follows.
 */

enum { BAR_MESH, BAR_ROW, BAR_COLUMN, N_BAR };

static inline __attribute__((always_inline)) void barrier(int type, uint32_t addr)
{
#if defined(NO_BARRIER_CONTROL)
    (void)type;
    (void)addr;
    asm volatile("" ::: "memory");
#elif defined(NO_FENCE_CONTROL)
    if (type == BAR_MESH)
        floo_narrow_sync_mesh(1, addr);
    else if (type == BAR_ROW)
        floo_narrow_sync_row(1, addr);
    else
        floo_narrow_sync_column(1, addr);
#else
    if (type == BAR_MESH)
        floo_narrow_barrier_mesh(addr);
    else if (type == BAR_ROW)
        floo_narrow_barrier_row(addr);
    else
        floo_narrow_barrier_column(addr);
#endif
}

/** Hart id of member i of the calling tile's group. */
static inline uint32_t member(int type, uint32_t hartid, uint32_t i)
{
    if (type == BAR_MESH)
        return i;
    if (type == BAR_ROW)
        return GET_ID(GET_Y_ID(hartid), i);
    return GET_ID(i, GET_X_ID(hartid));
}

static inline void delay(uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        asm volatile("nop");
}

int main(void)
{
    static const char *const name[N_BAR] = {"mesh", "row", "column"};
    uint32_t hartid                      = get_hartid();
    uint32_t mine                        = get_l1_base(hartid) + DATA_OFFSET;
    uint32_t errors                      = 0;
    uint32_t round                       = 0;

    for (int type = 0; type < N_BAR; type++) {
        uint32_t n      = (type == BAR_MESH)  ? NUM_HARTS
                          : (type == BAR_ROW) ? MESH_X_TILES
                                              : MESH_Y_TILES;
        uint32_t me     = (type == BAR_MESH)  ? hartid
                          : (type == BAR_ROW) ? GET_X_ID(hartid)
                                              : GET_Y_ID(hartid);
        uint32_t addr   = get_l1_base(member(type, hartid, 0)) + BARRIER_OFFSET + 4 * type;
        uint32_t errs_t = 0;

        for (uint32_t r = 0; r < n + B2B_ROUNDS; r++) {
            round++;
            if (r < n && me == r)
                delay(LATE_DELAY);
            mmio32(mine) = round;
            barrier(type, addr);
            for (uint32_t i = 0; i < n; i++) {
                uint32_t v = mmio32(get_l1_base(member(type, hartid, i)) + DATA_OFFSET);
                if (v != round)
                    errs_t++;
            }
            // keep the next round's writes out of this round's reads
            barrier(type, addr);
        }
        if (errs_t)
            printf("%s barrier: %d stale values\n", name[type], errs_t);
        errors += errs_t;
    }

    printf("Finished test with %d errors\n", errors);
    return errors;
}
