// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/fpu_cluster_test.

/**
 * Every PULP core of every tile checks fadd.s, fsub.s and fmul.s and writes its number of
 * mismatches to its tile's result area in L2; core 0 also returns the total through PULP_RETURN.
 * The CV32 core checks both.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "fpu_cluster_params.h"
#include "test_fpu_cluster_task_bin.h"

/* Result area in L2 (globals live in L2): one word per cluster core, one row per tile */
static uint32_t fpu_result[NUM_HARTS][PULP_CORE_COUNT];

int main(void)
{
    uint32_t hartid   = get_hartid();
    int print_summary = (hartid == 0);
    uint32_t results  = (uint32_t)fpu_result[hartid];

    for (int c = 0; c < PULP_CORE_COUNT; c++)
        mmio32(results + 4 * c) = 0;

    if (print_summary)
        printf("[fpu_cluster_test] running %d PULP cores\n", PULP_CORE_COUNT);

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);
    pulp_run_task_with_params(FPU_CLUSTER_TEST_TASK, results);
    eu_pulp_wait(WFE);

    if (pulp_task_crashed()) {
        printf("[fpu_cluster_test] tile %d FAIL: cluster task trapped (mcause=0x%x)\n",
               hartid,
               pulp_get_mcause());
        return 1;
    }

    unsigned int total_errors = 0;
    unsigned int passed_cores = 0;
    for (int c = 0; c < PULP_CORE_COUNT; c++) {
        uint32_t word = mmio32(results + 4 * c);
        if ((word & FPU_RESULT_MASK) != FPU_RESULT_MAGIC) {
            printf("[fpu_cluster_test] tile %d core %d MISSING slot=0x%x\n", hartid, c, word);
            total_errors++;
        } else if ((word & 0xFFFFu) != 0) {
            printf("[fpu_cluster_test] tile %d core %d FAIL %d mismatches\n",
                   hartid,
                   c,
                   word & 0xFFFFu);
            total_errors += word & 0xFFFFu;
        } else {
            passed_cores++;
        }
    }

    /* Cross-check with the total error count the cluster returns through PULP_RETURN */
    int returned_errors  = pulp_get_return_value();
    unsigned int counted = 0;
    for (int c = 0; c < PULP_CORE_COUNT; c++)
        counted += mmio32(results + 4 * c) & 0xFFFFu;
    if (returned_errors != (int)counted) {
        printf("[fpu_cluster_test] tile %d PULP_RETURN=%d != L2 total=%d FAIL\n",
               hartid,
               returned_errors,
               counted);
        total_errors++;
    }

    if (print_summary) {
        if (total_errors == 0)
            printf("[fpu_cluster_test] PASS: %d/%d cores, 3 ops/core\n",
                   passed_cores,
                   PULP_CORE_COUNT);
        else
            printf("[fpu_cluster_test] FAIL: %d errors, %d/%d cores passed\n",
                   total_errors,
                   passed_cores,
                   PULP_CORE_COUNT);
    }

    return (int)total_errors;
}
