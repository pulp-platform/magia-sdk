// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/*
 * Test for the FP16 globalaveragepool Spatz kernel in kernels/globalaveragepool/fp16/spatz.
 *
 * Two cases: an odd H*W, where every other channel starts on a 2-byte address and goes through
 * the kernel's scalar fallback (so a fallback bug shows as wrong odd channels only), and an even
 * H*W, which runs the vector path alone. See test_data/generator.py.
 */

#include "tile.h"

#include "eventunit.h"

#include "data.h"
#include "kernel_test_utils.h"
#include "globalaveragepool_fp16_spatz.h"

#define HID get_hartid()

/*
 * One output buffer per tile: each tile pre-fills its own with NaN and only
 * checks what it wrote. The non-zero initializer keeps the object in .data,
 * since crt0 clears .bss from hart 0 only, while the other tiles already run.
 */
static float16 Y[NUM_HARTS][OUT_LEN] = {{1.0f}};

/* Defined by the CV32 linker script; the Spatz blob is embedded by the kernel */
extern uint32_t _spatz_binary_start;

static bool run_case(const char *name, const float16 *x, uint32_t in_w, const float16 *golden)
{
    uint32_t in_shape[4] = {IN_N, IN_C, IN_H, in_w};

    if (!kt_case_begin(name))
        return false;

    kt_mark_unwritten(Y[HID], OUT_LEN);

    MAGIA_globalaveragepool_fp16_spatz(x, Y[HID], in_shape);

    return kt_case_end(name, Y[HID], golden, OUT_LEN, ULP_TOLL);
}

int main(void)
{
    bool ok;

    if (HID == 0)
        printf("\n########## GLOBALAVERAGEPOOL_FP16_SPATZ KERNEL TEST (%dx%dx%dx%d and %dx%dx%dx%d) "
               "on %d Tiles ##########\n\n",
               IN_N,
               IN_C,
               IN_H,
               IN_W_S,
               IN_N,
               IN_C,
               IN_H,
               IN_W_V,
               NUM_HARTS);

    kt_spatz_init((uint32_t)&_spatz_binary_start);

    ok = run_case("odd H*W (odd channels via scalar fallback)", X_S, IN_W_S, G_S);
    ok &= run_case("even H*W (vector)", X_V, IN_W_V, G_V);

    spatz_clk_dis();

    printf("[CV32 (%d)] Test %s\n", HID, ok ? "SUCCESS" : "FAILED");

    if (HID == 0)
        printf("\n##########################################################################\n\n");

    return ok ? 0 : -1;
}
