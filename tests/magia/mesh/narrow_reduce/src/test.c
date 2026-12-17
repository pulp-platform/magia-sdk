// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Carlotta Chiarini, Fondazione Chips-IT

#include <stdint.h>
#include "test.h"
#include "tile.h"
#include "fsync.h"
#include "eventunit.h"

#define WAIT_MODE WFE

/**
 * This test verifies the integer reductions over the FlooNoC narrow channel through the
 * collective driver (floo_narrow_reduce_row/column). For every integer opcode, every tile of the
 * selected group (ROW, COLUMN, MESH) sends a different 32-bit operand to the destination tile,
 * which checks the result against the one computed in software.
 *
 * The hardware cannot reduce over the whole mesh in one operation, so the MESH reduction is done
 * in two steps: each column reduces into its tile on the destination's row, then that row reduces
 * the partial results into the destination tile.
 *
 * Each result word is set to EMPTY_WORD before the reduction, and the receiver polls it until it
 * changes, so a wrong result is reported instead of hanging the test.
 */

#define N_OPS (6)

static const uint32_t ops[N_OPS]      = {INT_ADD, INT_MUL, INT_MINS, INT_MINU, INT_MAXS, INT_MAXU};
static const char *const op_names[N_OPS] = {"INT_ADD",  "INT_MUL",  "INT_MINS",
                                            "INT_MINU", "INT_MAXS", "INT_MAXU"};

/** Operand of tile h: odd (so that products never become 0), negative for odd h. */
static inline uint32_t operand(uint32_t h)
{
    int32_t v = 2 * (int32_t)h + 3;
    return (h & 1) ? (uint32_t)(-v) : (uint32_t)v;
}

/** Software reference of one reduction step. */
static uint32_t reduce_sw(uint32_t op, uint32_t a, uint32_t b)
{
    switch (op) {
        case INT_ADD:
            return a + b;
        case INT_MUL:
            return a * b;
        case INT_MINS:
            return ((int32_t)a < (int32_t)b) ? a : b;
        case INT_MINU:
            return (a < b) ? a : b;
        case INT_MAXS:
            return ((int32_t)a > (int32_t)b) ? a : b;
        default: // INT_MAXU
            return (a > b) ? a : b;
    }
}

static inline void sync_all(void)
{
    fsync_sync_global();
#if STALLING == 0
    eu_fsync_wait(WAIT_MODE);
#endif
}

/** Sets a result word to EMPTY_WORD, visible before the next barrier (fsync does not fence). */
static inline void clear_word(uint32_t addr)
{
    mmio32(addr) = EMPTY_WORD;
    asm volatile("fence rw,rw" ::: "memory");
}

static inline uint32_t wait_word(uint32_t addr)
{
    uint32_t v;
    while ((v = mmio32(addr)) == EMPTY_WORD)
        ;
    return v;
}

static uint32_t check(const char *group, uint32_t op_idx, uint32_t detected, uint32_t expected)
{
    if (expected == EMPTY_WORD) {
        printf("NARROW %s %s: expected result equals EMPTY_WORD, change the operands\n", group,
               op_names[op_idx]);
        return 1;
    }
    if (detected != expected) {
        printf("NARROW %s %s ERROR: detected 0x%x, expected 0x%x\n", group, op_names[op_idx],
               detected, expected);
        return 1;
    }
    return 0;
}

int main(void)
{
    /**
     * 0. Get the mesh-tile's hartid and initialize the controllers for the fsync and
     * the collectives.
     */
    uint32_t hartid = get_hartid();
    uint32_t x      = GET_X_ID(hartid);
    uint32_t y      = GET_Y_ID(hartid);

    uint32_t receiver_x = GET_X_ID(DESTINATION_HART_ID);
    uint32_t receiver_y = GET_Y_ID(DESTINATION_HART_ID);

    fsync_init();

#if STALLING == 0
    eu_init();
    eu_clear_events(0xFFFFFFFF);
#endif

    /**
     * 1. Result addresses: the final result in the destination tile's L1, the partial results of
     * the mesh reduction in the L1 of the tile of this column on the destination's row.
     */
    uint32_t result_addr  = get_l1_base(DESTINATION_HART_ID) + MEM_OFFSET;
    uint32_t partial_addr = get_l1_base(GET_ID(receiver_y, x)) + PARTIAL_OFFSET;
    uint32_t my_operand   = operand(hartid);
    uint32_t n_errors     = 0;

    for (uint32_t i = 0; i < N_OPS; i++) {
        uint32_t op = ops[i];

        /**
         * 2. ROW reduction: the tiles of the destination's row.
         */
        if (hartid == DESTINATION_HART_ID)
            clear_word(result_addr);
        sync_all();

        if (y == receiver_y)
            floo_narrow_reduce_row(my_operand, result_addr, op);
        if (hartid == DESTINATION_HART_ID) {
            uint32_t expected = operand(GET_ID(receiver_y, 0));
            for (uint32_t j = 1; j < MESH_X_TILES; j++)
                expected = reduce_sw(op, expected, operand(GET_ID(receiver_y, j)));
            n_errors += check("ROW", i, wait_word(result_addr), expected);
        }
        sync_all();

        /**
         * 3. COLUMN reduction: the tiles of the destination's column.
         */
        if (hartid == DESTINATION_HART_ID)
            clear_word(result_addr);
        sync_all();

        if (x == receiver_x)
            floo_narrow_reduce_column(my_operand, result_addr, op);
        if (hartid == DESTINATION_HART_ID) {
            uint32_t expected = operand(GET_ID(0, receiver_x));
            for (uint32_t j = 1; j < MESH_Y_TILES; j++)
                expected = reduce_sw(op, expected, operand(GET_ID(j, receiver_x)));
            n_errors += check("COLUMN", i, wait_word(result_addr), expected);
        }
        sync_all();

        /**
         * 4. MESH reduction: every column into its tile on the destination's row, then that row
         * into the destination.
         */
        if (y == receiver_y)
            clear_word(partial_addr);
        if (hartid == DESTINATION_HART_ID)
            clear_word(result_addr);
        sync_all();

        floo_narrow_reduce_column(my_operand, partial_addr, op);
        if (y == receiver_y)
            floo_narrow_reduce_row(wait_word(partial_addr), result_addr, op);
        if (hartid == DESTINATION_HART_ID) {
            uint32_t expected = operand(0);
            for (uint32_t j = 1; j < NUM_HARTS; j++)
                expected = reduce_sw(op, expected, operand(j));
            n_errors += check("MESH", i, wait_word(result_addr), expected);
        }
        sync_all();
    }

    printf("Finished test with %d errors\n", n_errors);

    return n_errors;
}
