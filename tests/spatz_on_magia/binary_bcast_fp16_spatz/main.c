// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/*
 * Test for the FP16 binary_bcast Spatz task (kernels/binary_bcast/fp16/spatz): Y = A - B and
 * Y = A / B with B broadcast per row (ROW) or per element of a column (SCALAR), on the vector
 * path (even rows, aligned) and the scalar path (odd rows, or A/Y off a 4-byte boundary).
 * The goldens replay the division sequences bit-exactly (test_data/generator.py).
 *
 * Every tile runs every case on its own L1 copy of the inputs, and must write all of Y.
 */

#include <stdbool.h>
#include <stdint.h>

#include "tile.h"
#include "eventunit.h"

#include "binary_bcast_fp16_spatz_params.h"
#include "binary_bcast_fp16_spatz_task_bin.h"
#include "data.h"
#include "kernel_test_utils.h"
#include "utils/performance_utils.h"

#define HID get_hartid()
#define MAX_ELEMS (EVEN_ROWS * EVEN_COLS)

typedef struct {
    const char *name;
    int even;
    uint32_t mode;
    uint32_t operation;
    int misaligned;
    const float16 *golden;
} bb_case_t;

static const bb_case_t cases[NUM_CASES] = {BB_CASES};

extern uint32_t _spatz_binary_start;

static int wait_for_spatz(void)
{
    if (eu_spatz_wait(WFE) == 0)
        return -1;
    return (int)spatz_get_exit_code();
}

static void copy_f16(float16 *dst, const float16 *src, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
        dst[i] = src[i];
}

/* kt_check skips unwritten elements; here every tile must write the whole output. */
static bool all_written(const float16 *y, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
        if (kt_bits(y[i]) == KT_UNWRITTEN)
            return false;
    return true;
}

int main(void)
{
    bool ok = true;

    perf_init(); /* mcycle is inhibited out of reset on CV32E40P */
    if (HID == 0)
        printf("\n########## BINARY_BCAST_FP16_SPATZ TASK TEST (%d cases) on %d Tiles ##########\n\n",
               NUM_CASES, NUM_HARTS);

    l1_alloc_init();
    /* One element of slack in A and Y for the misaligned cases. */
    float16 *a = l1_alloc((MAX_ELEMS + 1u) * sizeof(float16));
    float16 *b_row = l1_alloc(EVEN_COLS * sizeof(float16));
    float16 *b_scalar = l1_alloc(EVEN_ROWS * sizeof(float16));
    float16 *y = l1_alloc((MAX_ELEMS + 1u) * sizeof(float16));
    binary_bcast_fp16_spatz_params_t *params = l1_alloc(sizeof(binary_bcast_fp16_spatz_params_t));

    kt_spatz_init((uint32_t)&_spatz_binary_start);

    for (uint32_t c = 0; c < NUM_CASES; c++) {
        if (!KT_CASE_ENABLED(c))
            continue;

        const bb_case_t *tc = &cases[c];
        const uint32_t rows = tc->even ? EVEN_ROWS : ODD_ROWS;
        const uint32_t cols = tc->even ? EVEN_COLS : ODD_COLS;
        const uint32_t elems = rows * cols;
        float16 *a_c = a + (tc->misaligned ? 1u : 0u);
        float16 *y_c = y + (tc->misaligned ? 1u : 0u);

        copy_f16(a_c, tc->even ? A_EVEN : A_ODD, elems);
        copy_f16(b_row, tc->even ? B_ROW_EVEN : B_ROW_ODD, cols);
        copy_f16(b_scalar, tc->even ? B_SCALAR_EVEN : B_SCALAR_ODD, rows);
        kt_mark_unwritten(y, MAX_ELEMS + 1u);

        params->shard_A = (uintptr_t)a_c;
        params->shard_B = (uintptr_t)(tc->mode == BINARY_BCAST_ROW ? b_row : b_scalar);
        params->shard_Y = (uintptr_t)y_c;
        params->rows = rows;
        params->row_len = cols;
        params->mode = tc->mode;
        params->operation = tc->operation;

        const uint32_t start = perf_get_cycles();
        spatz_run_task_with_params(BINARY_BCAST_FP16_SPATZ_TASK, (uint32_t)params);
        const int rc = wait_for_spatz();
        const uint32_t cycles = perf_get_cycles() - start;

        const bool written = all_written(y_c, elems);
        const bool case_ok = rc == 0 && written && kt_check(y_c, tc->golden, elems, 0);
        printf("[CV32 (%d)] %s (%ux%u): %u cycles, exit %d%s - %s\n", HID, tc->name, rows, cols,
               cycles, rc, written ? "" : ", output not fully written",
               case_ok ? "SUCCESS" : "FAILED");
        ok &= case_ok;
    }

    spatz_clk_dis();
    printf("[CV32 (%d)] Test %s\n", HID, ok ? "SUCCESS" : "FAILED");
    if (HID == 0)
        printf("\n##########################################################################\n\n");
    return ok ? 0 : -1;
}
