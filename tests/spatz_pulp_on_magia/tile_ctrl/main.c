// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"

#include "tile_ctrl_spatz_task_bin.h"
#include "tile_ctrl_pulp_task_bin.h"

/**
 * Tile control and print addresses, used by every tile on itself and on the next one: registers,
 * boot of the control cores, of Spatz and of the PULP cluster, end of computation, clock gate.
 * It also passes when the testbench starts only tile 0 (+TILE0_BOOT): tile 0 starts the others.
 */

// Words in the L1 of each tile
#define SYNC_WORD  (0x1000)
#define COUNT_WORD (0x1004) // Written by a running tile, read by tile 0
#define GO_WORD    (0x1008)
#define SELF_WORD  (0x100C)
#define MARK_WORDS (0x1010) // One for each PULP core, then Spatz

#define STOP_NOPS  (3000)

#define TILE_L1(tile, off) mmio32(L1_BASE + (tile) * L1_TILE_OFFSET + (off))

static int check(const char *what, uint32_t got, uint32_t expected)
{
    if (got == expected)
        return 0;
    printf("%s: read 0x%08x, expected 0x%08x\n", what, got, expected);
    return 1;
}

// No FractalSync here: it is an option of the RTL
static void sync_tiles(uint32_t round)
{
    TILE_L1(get_hartid(), SYNC_WORD) = 0x600D0000u | round;
    for (uint32_t i = 0; i < NUM_HARTS; i++)
        while (TILE_L1(i, SYNC_WORD) < (0x600D0000u | round))
            ;
}

static int check_registers(uint32_t tile, uint32_t tag)
{
    int errors = 0;

    mmio32(TILE_CRT0_CC(tile)) = tag | 1;
    mmio32(TILE_CRT0_SC(tile)) = tag | 2;
    mmio32(TILE_CRT0_PC(tile)) = tag | 3;
    for (uint32_t i = 0; i < TILE_NUM_PRINT_ADDR; i++) {
        errors += check("PRINT_ADDR after reset", tile_get_print_addr(tile, i), PRINT_ADDR);
        tile_set_print_addr(tile, i, tag | (i << 4));
    }

    errors += check("CRT0_CC", mmio32(TILE_CRT0_CC(tile)), tag | 1);
    errors += check("CRT0_SC", mmio32(TILE_CRT0_SC(tile)), tag | 2);
    errors += check("CRT0_PC", mmio32(TILE_CRT0_PC(tile)), tag | 3);
    for (uint32_t i = 0; i < TILE_NUM_PRINT_ADDR; i++) {
        errors += check("PRINT_ADDR", tile_get_print_addr(tile, i), tag | (i << 4));
        tile_set_print_addr(tile, i, PRINT_ADDR);
    }
    return errors;
}

// Spatz and the cluster of the next tile start from here, their own tile only gives them a task
static int check_boot(uint32_t hartid, uint32_t next)
{
    int      errors = 0;
    uint32_t marks  = L1_LOCAL_BASE + MARK_WORDS;
    uint32_t cc     = mmio32(TILE_FETCH_EN(next)) & TILE_CC;

    tile_boot(next, TILE_SC, SPATZ_BINARY_START);
    tile_boot(next, TILE_PC, PULP_BINARY_START);

    while (mmio32(SPATZ_READY) == 0)
        ;
    while ((mmio32(PULP_READY) & 1u) == 0)
        ;
    errors += check("PULP_BINARY", mmio32(PULP_BINARY), PULP_BINARY_START);
    sync_tiles(3);
    errors += check("EOC before the tasks", mmio32(TILE_EOC(next)), 0);
    sync_tiles(4);

    spatz_run_task_with_params(TILE_CTRL_SPATZ_TASK, marks + 4 * PULP_CORE_COUNT);
    tile_wait_eoc(next, TILE_SC);
    sync_tiles(5);
    errors += check("EOC after Spatz", mmio32(TILE_EOC(next)), TILE_SC);
    sync_tiles(6);

    pulp_run_task_with_params(TILE_CTRL_PULP_TASK, marks);
    tile_wait_eoc(next, TILE_PC);
    sync_tiles(7);
    errors += check("Spatz task", mmio32(marks + 4 * PULP_CORE_COUNT), 0x5C5C5C5C);
    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++)
        errors += check("PULP task", mmio32(marks + 4 * i), 0xC0C0C000u | i);

    // The same value again clears the end of computation and does not start the cores twice
    mmio32(TILE_FETCH_EN(next)) = cc | TILE_SC | TILE_PC;
    errors += check("EOC cleared", mmio32(TILE_EOC(next)), 0);
    sync_tiles(8);
    errors += check("PULP_READY", mmio32(PULP_READY) & 1u, 1);
    tile_signal_eoc(hartid);
    tile_wait_eoc(next, TILE_CC);
    return errors;
}

// Tile 0 stops tile 1 while it counts, then tile 1 stops itself; the others do not touch it
static int check_clock_gate(uint32_t hartid)
{
    int errors = 0;

    if (hartid == 0) {
        while (TILE_L1(1, COUNT_WORD) < 10)
            ;
        uint32_t before = TILE_L1(1, COUNT_WORD);
        tile_stop(1);
        wait_nop(STOP_NOPS);
        errors += check("CLK_GATE",
                        mmio32(TILE_CLK_GATE(1)),
                        TILE_CLK_GATE_STOP | TILE_CLK_GATE_GATED);
        tile_resume(1);
        while (mmio32(TILE_CLK_GATE(1)) != 0)
            ;
        uint32_t stopped = TILE_L1(1, COUNT_WORD);
        wait_nop(STOP_NOPS);
        uint32_t running = TILE_L1(1, COUNT_WORD);
        printf("Tile 1 counted %d while stopped, %d while running\n", stopped - before,
               running - stopped);
        if (running == stopped || 4 * (stopped - before) > running - stopped)
            errors += check("Clock of tile 1 stopped", 0, 1);

        TILE_L1(1, GO_WORD) = 1;
        while (!(mmio32(TILE_CLK_GATE(1)) & TILE_CLK_GATE_GATED))
            ;
        wait_nop(STOP_NOPS);
        tile_resume(1);
        while (TILE_L1(1, SELF_WORD) != 1)
            ;
        for (uint32_t i = 2; i < NUM_HARTS; i++)
            TILE_L1(i, GO_WORD) = 1;
    } else if (hartid == 1) {
        for (uint32_t i = 1; TILE_L1(1, GO_WORD) == 0; i++)
            TILE_L1(1, COUNT_WORD) = i;
        mmio32(TILE_CLK_GATE(1)) = TILE_CLK_GATE_STOP;
        errors += check("CLK_GATE after a stop", mmio32(TILE_CLK_GATE(1)), 0);
        TILE_L1(1, SELF_WORD) = 1;
    } else {
        while (TILE_L1(hartid, GO_WORD) == 0)
            ;
    }
    return errors;
}

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t next   = (hartid + 1) % NUM_HARTS;
    int      errors = 0;

    TILE_L1(hartid, COUNT_WORD) = 0;
    TILE_L1(hartid, GO_WORD)    = 0;
    TILE_L1(hartid, SELF_WORD)  = 0;

    if (hartid == 0)
        for (uint32_t i = 1; i < NUM_HARTS; i++)
            mmio32(TILE_FETCH_EN(i)) = TILE_CC;
    sync_tiles(1);

    errors += check_registers(hartid, 0xA5000000u | (hartid << 16));
    sync_tiles(2);
    errors += check_registers(next, 0x5A000000u | (hartid << 16));
    errors += check_boot(hartid, next);
    sync_tiles(9);
    if (NUM_HARTS > 1)
        errors += check_clock_gate(hartid);
    sync_tiles(10);

    printf("Tile control finished with %d errors\n", errors);
    return errors;
}
