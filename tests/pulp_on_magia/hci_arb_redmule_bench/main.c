// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hci_arb_redmule_bench.

/**
 * RedMulE cycles under two settings of the HCI wide-vs-narrow arbiter, while the PULP cores keep
 * the narrow branch busy with L1 loads and stores. Tile 0 only (the other tiles return at once).
 * Prints the cycles; it has no pass/fail criterion.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "mg_event.h"
#include "mg_redmule.h"
#include "utils/hci_arbiter_utils.h"
#include "hci_bench_params.h"
#include "test_hci_arb_redmule_bench_task_bin.h"

#define BENCH_HART_ID        (0)

#define M_SIZE               (16)
#define N_SIZE               (16)
#define K_SIZE               (16)

#define X_OFF                (0x00012048)
#define W_OFF                (0x00016048)
#define Y_OFF                (0x0001A048)

/* Narrow branch on in_low: it wins (DEN - NUM) / DEN of the conflict cycles */
#define HCI_ARB_NARROW75_NUM (1)
#define HCI_ARB_NARROW75_DEN (4)
#define HCI_ARB_WIDE75_NUM   (3)
#define HCI_ARB_WIDE75_DEN   (4)

static uint32_t run_redmule_once(uint32_t l1)
{
    mg_event_t evt;

    for (int i = 0; i < M_SIZE * K_SIZE; i++)
        mmio16(l1 + Y_OFF + 2 * i) = 0;

    mg_redmule_gemm_enqueue(
        POLLING, l1 + X_OFF, l1 + W_OFF, l1 + Y_OFF, M_SIZE, N_SIZE, K_SIZE, &evt, NULL);

    uint32_t start = perf_get_cycles();
    mg_redmule_gemm_commit_start();
    mg_redmule_wait(POLLING, &evt);
    return perf_get_cycles() - start;
}

/* RedMulE cycles under the given arbitration, while the cluster stresses L1 */
static uint32_t bench_arb(uint32_t l1, uint32_t num, uint32_t den)
{
    hci_arb_set(HCI_ARB_CTRL, num, den, 0);

    pulp_run_task_with_params(HCI_ARB_REDMULE_BENCH_TASK, l1 + HCI_STRESS_OFF);
    uint32_t redmule_cycles = run_redmule_once(l1);
    eu_pulp_wait(WFE);

    return redmule_cycles;
}

int main(void)
{
    uint32_t hartid = get_hartid();
    if (hartid != BENCH_HART_ID)
        return 0;

    uint32_t l1 = get_l1_base(hartid);

    /* FP16 zeros: RedMulE timing does not depend on the values */
    for (int i = 0; i < M_SIZE * N_SIZE; i++)
        mmio16(l1 + X_OFF + 2 * i) = 0;
    for (int i = 0; i < N_SIZE * K_SIZE; i++)
        mmio16(l1 + W_OFF + 2 * i) = 0;

    eu_init(); // No stale event may count as the cluster's DONE
    redmule_init();
    ccount_en();

    pulp_init(PULP_BINARY_START);

    uint32_t cycles_narrow75 = bench_arb(l1, HCI_ARB_NARROW75_NUM, HCI_ARB_NARROW75_DEN);
    uint32_t cycles_wide75   = bench_arb(l1, HCI_ARB_WIDE75_NUM, HCI_ARB_WIDE75_DEN);
    hci_arb_default_prio(HCI_ARB_CTRL);

    if (pulp_task_crashed()) {
        printf("FAIL: cluster task trapped (mcause=0x%x)\n", pulp_get_mcause());
        return 1;
    }

    printf("RedMulE cycles, narrow 75%% / wide 25%% HCI arbitration: %d\n", cycles_narrow75);
    printf("RedMulE cycles, narrow 25%% / wide 75%% HCI arbitration: %d\n", cycles_wide75);

    return 0;
}
