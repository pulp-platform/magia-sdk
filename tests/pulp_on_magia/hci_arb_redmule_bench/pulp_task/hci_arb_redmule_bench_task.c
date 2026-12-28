// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hci_arb_redmule_bench.

#include <stdint.h>
#include "tile.h"
#include "hci_bench_params.h"

#define HCI_STRESS_WORDS (HCI_STRESS_STRIDE / 4)

/* Each core loads and stores its own L1 slice, keeping the narrow branch busy */
static void hci_stress_worker(void *arg)
{
    volatile uint32_t *p = (volatile uint32_t *)((uint32_t)arg + cl_core_id() * HCI_STRESS_STRIDE);
    for (uint32_t i = 0; i < HCI_STRESS_ITERS; i++) {
        p[i % HCI_STRESS_WORDS] = i;
        (void)p[i % HCI_STRESS_WORDS];
    }
}

int hci_arb_redmule_bench_task(void *data)
{
    cl_eu_team_fork(PULP_CORE_COUNT, hci_stress_worker, data);
    return 0;
}
