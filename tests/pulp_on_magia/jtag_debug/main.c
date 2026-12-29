// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"
#include "eventunit.h"
#include "jtag_debug.h"

#include "test_jtag_debug_task_bin.h"

/**
 * Debug module: the JTAG debugger of the RTL testbench halts, inspects and resumes the control core
 * and two PULP cores, in the first and in the last tile, then also while they sleep. Every tile
 * reads the debug ROM in its own slot and in the one of the next tile. Only for the RTL platforms.
 */

#define VARS_WORDS     (0x1000)
#define TURN_WORD      (0x1100)
#define TURN           (0x600D600D)

#define COUNTS         (0xDB000000u)
#define SLEEPS         (0xDC000000u)
#define OFF            (0xDD000000u)

// Request read by the testbench in L2: COUNTS, SLEEPS or OFF, debug hart, tile (16 bits)
#define DEBUGGER_REQ   (0xCCFE0000)
#define DEBUGGER_VARS  (0xCCFE0004)
#define DM_HART_CC     (0)
#define DM_HART_PC(n)  (4 + (n))

#define DEBUG_ROM_WORD (0x0180006F) // jal at the halt address

static void
ask_debugger(uint32_t state, uint32_t tile, uint32_t dm_hart, debug_vars_t *vars)
{
    mmio32(DEBUGGER_VARS) = (uint32_t)vars;
    mmio32(DEBUGGER_REQ)  = state | (dm_hart << 16) | tile;
}

static int check_mark(const char *what, uint32_t mark)
{
    if ((mark & 0xFFFFFF00u) == 0xDEB06E00u)
        return 0;
    printf("%s: the debugger left 0x%08x\n", what, mark);
    return 1;
}

static int debug_tile(uint32_t hartid)
{
    debug_vars_t *vars      = (debug_vars_t *)(L1_LOCAL_BASE + VARS_WORDS);
    const uint32_t cores[2] = {1 % PULP_CORE_COUNT, PULP_CORE_COUNT - 1};
    int            errors   = 0;

    // A halt request before the start of the cluster must not stop it later
    ask_debugger(OFF, hartid, DM_HART_PC(0), &vars[0]);
    while (mmio32(DEBUGGER_REQ) >> 24)
        ;

    vars[0].count = 0;
    vars[0].mark  = 0;
    ask_debugger(COUNTS, hartid, DM_HART_CC, &vars[0]);
    if (count_until_marked(&vars[0]) != 0) {
        printf("The control core lost its registers\n");
        errors++;
    }
    errors += check_mark("Control core", vars[0].mark);

    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++) {
        vars[i].count = 0;
        vars[i].mark  = 0;
    }
    pulp_init(PULP_BINARY_START);
    pulp_run_task_with_params(JTAG_DEBUG_TASK, (uint32_t)vars);
    for (uint32_t i = 0; i < 2; i++) {
        while (vars[cores[i]].count == 0)
            ;
        ask_debugger(COUNTS, hartid, DM_HART_PC(cores[i]), &vars[cores[i]]);
        while (vars[cores[i]].mark == 0)
            ;
    }
    // The other cores were never halted: they stop here
    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++)
        if (vars[i].mark == 0)
            vars[i].mark = 1;
    tile_wait_eoc(hartid, TILE_PC);
    for (uint32_t i = 0; i < 2; i++)
        errors += check_mark("PULP core", vars[cores[i]].mark);

    // The cluster has no task: this core sleeps in its Event Unit
    vars[cores[0]].mark = 0;
    ask_debugger(SLEEPS, hartid, DM_HART_PC(cores[0]), &vars[cores[0]]);
    while (vars[cores[0]].mark == 0)
        ;
    errors += check_mark("Sleeping PULP core", vars[cores[0]].mark);

    // The control core sleeps until the end of a task, which ends when the debugger writes the mark
    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++) {
        vars[i].count = 0;
        vars[i].mark  = i;
    }
    eu_init();
    pulp_run_task_with_params(JTAG_DEBUG_TASK, (uint32_t)vars);
    ask_debugger(SLEEPS, hartid, DM_HART_CC, &vars[0]);
    eu_pulp_wait(WFE);
    errors += check_mark("Sleeping control core", vars[0].mark);
    return errors;
}

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t next   = (hartid + 1) % NUM_HARTS;
    uint32_t last   = NUM_HARTS - 1;
    uint32_t own_rom  = mmio32(TILE_DEBUG_ROM(hartid));
    uint32_t next_rom = mmio32(TILE_DEBUG_ROM(next));
    int      errors   = 0;

    if (own_rom != DEBUG_ROM_WORD || next_rom != DEBUG_ROM_WORD) {
        printf("Debug ROM 0x%08x, next tile 0x%08x\n", own_rom, next_rom);
        errors++;
    }

    if (hartid == 0) {
        errors += debug_tile(hartid);
        mmio32(L1_BASE + last * L1_TILE_OFFSET + TURN_WORD) = TURN;
    } else if (hartid == last) {
        while (mmio32(L1_BASE + last * L1_TILE_OFFSET + TURN_WORD) != TURN)
            ;
        errors += debug_tile(hartid);
    }

    printf("Debug module finished with %d errors\n", errors);
    return errors;
}
