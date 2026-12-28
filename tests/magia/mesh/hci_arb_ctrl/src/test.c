// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT
// Alberto Dequino (chips-it)

/**
 * HCI arbiter control registers: register file checks and QoS checks under L1 contention.
 *
 * Port of MAGIA's sw/tests/hci_arb_ctrl_test.c to magia-sdk (mglib for RedMulE and iDMA).
 *
 * Every tile checks its own ARB_CTRL registers (reset value, distinct write/read-back, restore).
 * Tile QOS_HART_ID then races two L1 agents against each other on one arbiter, once with each of
 * them given priority, and checks that each finishes sooner when it has priority:
 * - wide vs narrow arbiter (HCI_ARB_CTRL): RedMulE (wide) against the core's loads (narrow);
 * - wide tree node HCI_ARB_TREE_REDMULE: the iDMA L2 -> L1 channel against RedMulE.
 * The other tiles stay idle meanwhile, so nothing else touches that tile's L1.
 */

#include <stdint.h>
#include "test.h"

#include "tile.h"
#include "eventunit.h"
#include "mg_event.h"
#include "mg_idma.h"
#include "mg_redmule.h"
#include "utils/hci_arbiter_utils.h"

/* Agents racing for the L1 banks */
enum { AG_CORE, AG_REDMULE, AG_DMA, AG_NUM };
#define AG(a) (1u << (a))

static const char *const ag_name[AG_NUM] = {"core", "redmule", "dma"};

/* L2 source of the iDMA transfers (globals live in L2) */
static uint8_t dma_src[DMA_BYTES] __attribute__((aligned(64)));

/* Distinct per arbiter, so a write landing on the wrong register shows up */
static uint32_t arb_value(int a)
{
    return HCI_ARB_PRIO_DEN(4 + a) | HCI_ARB_PRIO_NUM(1 + a);
}

static void expect_reg(uint32_t hartid, int a, uint32_t expected, uint32_t *errors)
{
    uint32_t got = mmio32(hci_arb_addr(a));
    if (got != expected) {
        printf("tile %d: ARB_CTRL[%d] got 0x%08x expected 0x%08x\n",
               hartid,
               a,
               (unsigned int)got,
               (unsigned int)expected);
        (*errors)++;
    }
}

static void check_registers(uint32_t hartid, uint32_t *errors)
{
    for (int a = 0; a < N_ARB; a++)
        expect_reg(hartid, a, HCI_ARB_CTRL_DEFAULT, errors);
    for (int a = 0; a < N_ARB; a++)
        mmio32(hci_arb_addr(a)) = arb_value(a);
    for (int a = 0; a < N_ARB; a++)
        expect_reg(hartid, a, arb_value(a), errors);
    for (int a = 0; a < N_ARB; a++)
        hci_arb_default_prio(hci_arb_addr(a));
}

/* Back-to-back loads: the densest narrow traffic one core issues */
static void core_burst(uint32_t l1)
{
    volatile uint32_t *p = (volatile uint32_t *)(l1 + CORE_OFF);
#pragma GCC unroll 32
    for (int i = 0; i < BURST_WORDS; i++)
        (void)p[i];
}

/*
 * Starts the agents of mask together; cycles[a] is when agent a finished, within a core burst.
 * Completions are polled on the Event Unit buffer (eu_*_is_done(), which do not clear) and each
 * done event is cleared as soon as it is seen, so it cannot satisfy the next race.
 */
static void race(uint32_t l1, uint32_t mask, uint32_t cycles[AG_NUM])
{
    mg_event_t rm_evt, dma_evt;
    uint32_t bursts = 0, running = mask;

    // Nothing left over from earlier jobs may count as a completion of this race
    eu_clear_events(EU_REDMULE_DONE_MASK | EU_IDMA_A2O_DONE_MASK);

    if (mask & AG(AG_REDMULE))
        mg_redmule_gemm_enqueue(POLLING,
                                l1 + X_OFF,
                                l1 + W_OFF,
                                l1 + Y_OFF,
                                GEMM_DIM,
                                GEMM_DIM,
                                GEMM_DIM,
                                &rm_evt,
                                NULL);

    uint32_t t0 = perf_get_cycles();
    if (mask & AG(AG_REDMULE))
        mg_redmule_gemm_commit_start();
    if (mask & AG(AG_DMA))
        mg_idma_memcpy_1d(POLLING, 0, (uint32_t)dma_src, l1 + DMA_OFF, DMA_BYTES, &dma_evt, NULL);

    while (running) {
        uint32_t done = 0;
        if (running & AG(AG_CORE)) {
            core_burst(l1);
            if (++bursts == CORE_BURSTS)
                done |= AG(AG_CORE);
        }
        if ((running & AG(AG_REDMULE)) && eu_redmule_is_done()) {
            eu_clear_events(EU_REDMULE_DONE_MASK);
            done |= AG(AG_REDMULE);
        }
        if ((running & AG(AG_DMA)) && eu_idma_a2o_is_done()) {
            eu_clear_events(EU_IDMA_A2O_DONE_MASK);
            done |= AG(AG_DMA);
        }

        uint32_t now = perf_get_cycles() - t0;
        for (int a = 0; a < AG_NUM; a++)
            if (done & AG(a))
                cycles[a] = now;
        running &= ~done;
    }
}

/* Races high against low on the arbiter at addr: each must finish sooner when it has priority */
static void qos_check(uint32_t l1, uint32_t addr, int high, int low, uint32_t *errors)
{
    uint32_t high_first[AG_NUM], low_first[AG_NUM];

    hci_arb_high_prio(addr); // Numerator 0: high always wins
    race(l1, AG(high) | AG(low), high_first);
    hci_arb_invert_prio(addr); // Inverted: low always wins
    race(l1, AG(high) | AG(low), low_first);
    hci_arb_default_prio(addr);

    printf("%s first: %s %d, %s %d cycles\n",
           ag_name[high],
           ag_name[high],
           high_first[high],
           ag_name[low],
           high_first[low]);
    printf("%s first: %s %d, %s %d cycles\n",
           ag_name[low],
           ag_name[high],
           low_first[high],
           ag_name[low],
           low_first[low]);

    if (high_first[high] >= low_first[high] || low_first[low] >= high_first[low]) {
        printf(
            "ARB 0x%x does not steer %s vs %s\n", (unsigned int)addr, ag_name[high], ag_name[low]);
        (*errors)++;
    }
}

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t errors = 0;

    check_registers(hartid, &errors);

    if (hartid == QOS_HART_ID) {
        uint32_t l1 = get_l1_base(hartid);

        redmule_init();
        idma_init();
        eu_init();

        // FP16 zeros: RedMulE timing does not depend on the values and nothing overflows
        for (uint32_t i = 0; i < 3 * MAT_BYTES / 4 + BURST_WORDS; i++)
            mmio32(l1 + X_OFF + 4 * i) = 0;

        ccount_en();

        // Warms the instruction cache, else the first measured race pays its misses
        uint32_t warmup[AG_NUM];
        race(l1, AG(AG_CORE) | AG(AG_REDMULE) | AG(AG_DMA), warmup);

        qos_check(l1, HCI_ARB_CTRL, AG_REDMULE, AG_CORE, &errors);
        qos_check(l1, HCI_ARB_CTRL_TREE(HCI_ARB_TREE_REDMULE), AG_DMA, AG_REDMULE, &errors);
    }

    if (errors)
        printf("tile %d: Test FAILED (%d errors)\n", hartid, errors);
    else if (hartid == QOS_HART_ID)
        printf("Test PASSED\n");
    return errors;
}
