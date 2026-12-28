// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#include <stdint.h>
#include "tile.h"

/**
 * Minimal check of the FlooNoC narrow reduction on a column: the tiles of column 0 each send
 * hartid + 1 with INT_ADD into the L1 of tile DEST_HART_ID, which polls the result and compares it
 * with the expected sum. One mesh barrier makes sure the destination has cleared the result word
 * before anyone reduces into it.
 */

#define RESULT_OFFSET (0x1000)
#define EMPTY_WORD    (0xDEADBEEF)
#define DEST_HART_ID  (GET_ID(MESH_Y_TILES - 1, 0)) ///< Destination: bottom tile of column 0.

int main(void)
{
    uint32_t hartid      = get_hartid();
    uint32_t result_addr = get_l1_base(DEST_HART_ID) + RESULT_OFFSET;

    mesh_sync_init();

    if (hartid == DEST_HART_ID) {
        mmio32(result_addr) = EMPTY_WORD;
        asm volatile("fence rw, rw" ::: "memory");
    }
    mesh_sync_global(WFE);

    if (GET_X_ID(hartid) != 0)
        return 0;

    printf("tile %d: reducing %d\n", hartid, hartid + 1);
    floo_narrow_reduce_column(hartid + 1, result_addr, INT_ADD);
    printf("tile %d: reduction issued\n", hartid);

    if (hartid != DEST_HART_ID)
        return 0;

    uint32_t expected = 0;
    for (uint32_t y = 0; y < MESH_Y_TILES; y++)
        expected += GET_ID(y, 0) + 1;

    uint32_t result;
    while ((result = mmio32(result_addr)) == EMPTY_WORD)
        ;

    if (result != expected) {
        printf("NARROW COLUMN INT_ADD ERROR: detected %d, expected %d\n", result, expected);
        return 1;
    }
    printf("NARROW COLUMN INT_ADD OK: %d\n", result);
    return 0;
}
