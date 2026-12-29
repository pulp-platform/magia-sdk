// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"
#include "eventunit.h"
#include "idma.h"
#include "tile_stress.h"

#include "tile_stress_spatz_task_bin.h"
#include "tile_stress_pulp_task_bin.h"

/**
 * Clock gate of the tiles under traffic. Every odd tile works, with its iDMA, Spatz, PULP cluster
 * and control core on L1, L2, the L1 of the tile before and its own global registers, and checks
 * all the data. The tile before stops and starts it again at every phase of that work.
 */

#define ROUNDS       (12)

// Words in the L1 of the even tile, which never stops
#define READY_WORD   (0x1000)
#define ROUND_WORD   (0x1004)
#define DONE_WORD    (0x1008) // 1 + errors of the worker
#define REMOTE_BLOCK (0x2000)

// Words in the L1 of the worker
#define GO_WORD      (0x1000)
#define PARAMS       (0x1100)
#define SRC_BLOCK    (0x3000)
#define DST_BLOCK    (0x4000)

#define L2_BLOCK(tile) (0xA0000000 + (tile) * 0x10000)
#define GO             (0x600D600D)

#define TILE_L1(tile, off) mmio32(L1_BASE + (tile) * L1_TILE_OFFSET + (off))

static uint32_t compare(uint32_t a, uint32_t b)
{
    uint32_t errors = 0;
    for (uint32_t i = 0; i < STRESS_WORDS; i++)
        errors += mmio32(a + 4 * i) != mmio32(b + 4 * i);
    return errors;
}

static int work(uint32_t hartid)
{
    stress_params_t *p  = (stress_params_t *)(L1_LOCAL_BASE + PARAMS);
    uint32_t master     = hartid - 1;
    uint32_t l2_dma     = L2_BLOCK(hartid) + 0x8000;
    uint32_t dma_errors = 0, spatz_errors = 0, pulp_errors = 0, reg_errors = 0;
    int errors;

    eu_init();
    idma_init();
    p->src    = L1_LOCAL_BASE + SRC_BLOCK;
    p->dst    = L1_LOCAL_BASE + DST_BLOCK;
    p->l2     = L2_BLOCK(hartid);
    p->remote = L1_BASE + master * L1_TILE_OFFSET + REMOTE_BLOCK;
    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++)
        p->errors[i] = 0;
    while (mmio32(SPATZ_READY) == 0)
        ;
    while ((mmio32(PULP_READY) & 1u) == 0)
        ;
    TILE_L1(hartid, GO_WORD)    = 0;
    TILE_L1(master, READY_WORD) = GO;
    while (TILE_L1(hartid, GO_WORD) != GO)
        ;

    for (uint32_t r = 0; r < ROUNDS; r++) {
        p->tag = 0x5A000000u ^ (hartid << 16) ^ (r << 20);
        for (uint32_t i = 0; i < STRESS_WORDS; i++) {
            mmio32(p->src + 4 * i) = p->tag ^ (i * 0x01010101u);
            mmio32(p->dst + 4 * i) = 0;
        }

        // The iDMA and both accelerators work at the same time
        spatz_run_task_with_params(TILE_STRESS_SPATZ_TASK, (uint32_t)p);
        pulp_run_task_with_params(TILE_STRESS_PULP_TASK, (uint32_t)p);
        idma_memcpy_1d(1, l2_dma, p->src, 4 * STRESS_WORDS);
        eu_idma_wait_o2a(WFE);
        idma_memcpy_1d(0, l2_dma, p->dst + 4 * STRESS_WORDS, 4 * STRESS_WORDS);

        // Own registers, through the router
        for (uint32_t i = 0; i < TILE_NUM_PRINT_ADDR; i++)
            tile_set_print_addr(hartid, i, p->tag + i);
        for (uint32_t i = 0; i < TILE_NUM_PRINT_ADDR; i++)
            reg_errors += tile_get_print_addr(hartid, i) != p->tag + i;

        eu_idma_wait_a2o(WFE);
        eu_spatz_wait(WFE);
        eu_pulp_wait(WFE);
        spatz_errors += compare(p->src, p->dst);
        dma_errors += compare(p->src, p->dst + 4 * STRESS_WORDS);
        TILE_L1(master, ROUND_WORD) = r + 1;
    }

    for (uint32_t i = 0; i < TILE_NUM_PRINT_ADDR; i++)
        tile_set_print_addr(hartid, i, PRINT_ADDR);
    for (uint32_t i = 0; i < PULP_CORE_COUNT; i++)
        pulp_errors += p->errors[i];
    errors = dma_errors + spatz_errors + pulp_errors + reg_errors;
    if (errors != 0)
        printf("Errors: iDMA %d, Spatz %d, PULP %d, registers %d\n", dma_errors, spatz_errors,
               pulp_errors, reg_errors);
    TILE_L1(master, DONE_WORD) = 1 + errors;
    return errors;
}

static int torment(uint32_t hartid)
{
    uint32_t worker = hartid + 1;
    uint32_t stops  = 0;
    int errors      = 0;

    tile_boot(worker, TILE_SC, SPATZ_BINARY_START);
    tile_boot(worker, TILE_PC, PULP_BINARY_START);
    while (TILE_L1(hartid, READY_WORD) != GO)
        ;
    TILE_L1(worker, GO_WORD) = GO;

    // The worker writes DONE_WORD while it runs: it is always started again before the exit
    for (uint32_t k = 0; TILE_L1(hartid, DONE_WORD) == 0; k++) {
        wait_nop(1 + (k * 37) % 211);
        if (k % 4 == 0) {
            // Request withdrawn before the isle stops
            mmio32(TILE_CLK_GATE(worker)) = TILE_CLK_GATE_STOP;
            mmio32(TILE_CLK_GATE(worker)) = 0;
            continue;
        }
        tile_stop(worker);
        stops++;
        if (k % 4 == 1) {
            // Nothing ends in a stopped tile, not even a task that was ending when it stopped
            mmio32(TILE_FETCH_EN(worker)) = TILE_SC | TILE_PC;
            wait_nop(20);
            if (mmio32(TILE_EOC(worker)) != 0) {
                printf("EOC 0x%08x in a stopped tile\n", mmio32(TILE_EOC(worker)));
                errors++;
            }
        } else if (k % 4 == 2) {
            uint32_t round = TILE_L1(hartid, ROUND_WORD);
            wait_nop(300);
            if (TILE_L1(hartid, ROUND_WORD) != round ||
                !(mmio32(TILE_CLK_GATE(worker)) & TILE_CLK_GATE_GATED)) {
                printf("The stopped tile works\n");
                errors++;
            }
        } else {
            // Stopped again right after the start
            tile_resume(worker);
            tile_stop(worker);
            tile_stop(worker);
            stops++;
        }
        tile_resume(worker);
    }
    printf("Tile %d stopped %d times\n", worker, stops);
    if (stops < 10)
        errors++;
    return errors;
}

int main(void)
{
    uint32_t hartid = get_hartid();
    int errors      = 0;

    if (hartid % 2 == 0) {
        TILE_L1(hartid, READY_WORD) = 0;
        TILE_L1(hartid, ROUND_WORD) = 0;
        TILE_L1(hartid, DONE_WORD)  = 0;
    }
    // The even tiles clear their words before the workers write them
    wait_nop(2000);

    if (hartid % 2 == 1)
        errors = work(hartid);
    else if (hartid + 1 < NUM_HARTS)
        errors = torment(hartid);

    printf("Tile control stress finished with %d errors\n", errors);
    return errors;
}
