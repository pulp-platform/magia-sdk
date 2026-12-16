// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/*
 * Test for the FP16 gemm Spatz kernel in kernels/gemm/fp16/spatz.
 *
 * Two cases, so that a failure says which path is wrong: an odd N, whose rows are not 4-byte
 * aligned, so the kernel's alignment guard sends the whole shard to its scalar fallback, and
 * an even N, which runs the vector path. See test_data/generator.py.
 */

#include "tile.h"

#include "eventunit.h"

#include "data.h"
#include "kernel_test_utils.h"
#include "gemm_fp16_spatz.h"

#define HID get_hartid()

/*
 * One output buffer per tile: each tile pre-fills its own with NaN and only
 * checks what it wrote. The non-zero initializer keeps the object in .data,
 * since crt0 clears .bss from hart 0 only, while the other tiles already run.
 */
static float16 Y[NUM_HARTS][OUT_LEN_MAX] = {{1.0f}};

/* Defined by the CV32 linker script; the Spatz blob is embedded by the kernel */
extern uint32_t _spatz_binary_start;

static bool run_case(const char *name,
                     const float16 *a,
                     const float16 *b,
                     const float16 *c,
                     uint32_t n,
                     uint32_t out_len,
                     const float16 *golden)
{
    uint32_t a_shape[2] = {DIM_M, DIM_K};
    uint32_t b_shape[2] = {DIM_K, n};
    uint32_t c_shape[2] = {DIM_M, n};
    uint32_t y_shape[2] = {DIM_M, n};

    if (!kt_case_begin(name))
        return false;

    kt_mark_unwritten(Y[HID], out_len);

    MAGIA_gemm_fp16_spatz(a,
                          b,
                          c,
                          (float16)ALPHA,
                          (float16)BETA,
                          TRANS_A,
                          TRANS_B,
                          a_shape,
                          b_shape,
                          c_shape,
                          y_shape,
                          Y[HID]);

    return kt_case_end(name, Y[HID], golden, out_len, ULP_TOLL);
}

int main(void)
{
    bool ok;

    if (HID == 0)
        printf("\n########## GEMM_FP16_SPATZ KERNEL TEST (%dx%d by %dx%d and %dx%d) on %d Tiles "
               "##########\n\n",
               DIM_M,
               DIM_K,
               DIM_K,
               DIM_N_S,
               DIM_K,
               DIM_N_V,
               NUM_HARTS);

    kt_spatz_init((uint32_t)&_spatz_binary_start);

    ok = run_case("odd N (scalar fallback)", A_S, B_S, C_S, DIM_N_S, OUT_LEN_S, G_S);
    ok &= run_case("even N (vector)", A_V, B_V, C_V, DIM_N_V, OUT_LEN_V, G_V);

    spatz_clk_dis();

    printf("[CV32 (%d)] Test %s\n", HID, ok ? "SUCCESS" : "FAILED");

    if (HID == 0)
        printf("\n##########################################################################\n\n");

    return ok ? 0 : -1;
}
