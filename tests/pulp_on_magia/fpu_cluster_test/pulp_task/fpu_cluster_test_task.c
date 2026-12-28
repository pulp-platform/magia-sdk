// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/fpu_cluster_test.

#include <stdint.h>
#include "tile.h"
#include "fpu_cluster_params.h"

#define A_VAL          (12.34f)
#define B_VAL          (56.78f)
#define ADD_EXP        (69.12f)
#define SUB_EXP        (44.44f)
#define MUL_EXP        (24.68f)
#define FP_TH          (0.1f)

#define abs_diff(x, y) (((x) > (y)) ? ((x) - (y)) : ((y) - (x)))

/* The FPU is enabled by pulp_crt0.S (mstatus.FS) */
static void fpu_cluster_test_fork_entry(void *data)
{
    uint32_t results    = (uint32_t)data;
    uint32_t local_id   = cl_core_id();
    unsigned int errors = 0;

    volatile float a = A_VAL;
    volatile float b = B_VAL;

    /* fadd.s: a + b ~ 69.12 */
    float c_add = a + b;
    if (abs_diff(c_add, ADD_EXP) > FP_TH)
        errors++;

    /* fsub.s: b - a ~ 44.44 */
    float c_sub = b - a;
    if (abs_diff(c_sub, SUB_EXP) > FP_TH)
        errors++;

    /* fmul.s: a * 2.0 ~ 24.68 */
    volatile float two = 2.0f;
    float c_mul        = a * two;
    if (abs_diff(c_mul, MUL_EXP) > FP_TH)
        errors++;

    if (errors != 0) {
        printf("[PULP FPU] core %d: %d errors (add=%s sub=%s mul=%s)\n",
               local_id,
               errors,
               (abs_diff(c_add, ADD_EXP) <= FP_TH) ? "OK" : "FAIL",
               (abs_diff(c_sub, SUB_EXP) <= FP_TH) ? "OK" : "FAIL",
               (abs_diff(c_mul, MUL_EXP) <= FP_TH) ? "OK" : "FAIL");
    }

    mmio32(results + 4 * local_id) = FPU_RESULT_MAGIC | (errors & 0xFFFFu);
}

int fpu_cluster_test_task(void *data)
{
    uint32_t results = (uint32_t)data;

    cl_eu_team_fork(PULP_CORE_COUNT, fpu_cluster_test_fork_entry, data);

    /* The fork's barrier guarantees every core has written its slot */
    unsigned int total_errors = 0;
    for (int i = 0; i < PULP_CORE_COUNT; i++)
        total_errors += mmio32(results + 4 * i) & 0xFFFFu;
    return (int)total_errors;
}
