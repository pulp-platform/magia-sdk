// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/* Test for the FP16 reducesum Spatz kernel in kernels/reducesum/fp16/spatz. */

#include "tile.h"

#include "eventunit.h"

#include "data.h"
#include "kernel_test_utils.h"
#include "reducesum_fp16_spatz.h"

#define HID get_hartid()

/*
 * One output buffer per tile: each tile pre-fills its own with NaN and only
 * checks what it wrote. The non-zero initializer keeps the object in .data,
 * since crt0 clears .bss from hart 0 only, while the other tiles already run.
 */
static float16 Y[NUM_HARTS][MAX_OUT_LEN] = {{1.0f}};

/* Defined by the CV32 linker script; the Spatz blob is embedded by the kernel */
extern uint32_t _spatz_binary_start;

/* Case 0 has an odd inner length and takes the kernel's scalar fallback, case 1 an even one and
 * takes the vector path: see test_data/generator.py. */
static const struct {
    const float16 *X, *G;
    uint32_t outer, reduce, inner, out_len;
    const char *path;
} cases[NUM_CASES] = {
    {X0, G0, OUTER_DIM_0, REDUCE_DIM_0, INNER_DIM_0, OUT_LEN_0, "scalar"},
    {X1, G1, OUTER_DIM_1, REDUCE_DIM_1, INNER_DIM_1, OUT_LEN_1, "vector"},
};

int main(void)
{
    bool ok = true;

    if (HID == 0)
        printf("\n########## REDUCESUM_FP16_SPATZ KERNEL TEST on %d Tiles ##########\n\n", NUM_HARTS);

    kt_spatz_init((uint32_t)&_spatz_binary_start);

    for (int c = 0; c < NUM_CASES; c++) {
        bool case_ok;

        if (!KT_CASE_ENABLED(c))
            continue;

        kt_mark_unwritten(Y[HID], cases[c].out_len);
        MAGIA_reducesum_fp16_spatz(cases[c].X, Y[HID], cases[c].outer, cases[c].reduce, cases[c].inner);

        case_ok = kt_check(Y[HID], cases[c].G, cases[c].out_len, ULP_TOLL);
        printf("[CV32 (%d)] Case %d (%dx%dx%d, %s path) %s\n", HID, c, cases[c].outer, cases[c].reduce,
               cases[c].inner, cases[c].path, case_ok ? "SUCCESS" : "FAILED");
        ok = ok && case_ok;
    }

    spatz_clk_dis();

    printf("[CV32 (%d)] Test %s\n", HID, ok ? "SUCCESS" : "FAILED");

    if (HID == 0)
        printf("\n##########################################################################\n\n");

    return ok ? 0 : -1;
}
