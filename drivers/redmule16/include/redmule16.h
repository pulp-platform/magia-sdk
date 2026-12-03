// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Authors: Viviane Potocnik <vivianep@iis.ee.ethz.ch>
//          Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief redmule16 driver: static inline FP16 job enqueue / commit / start helpers.
 *
 * These helpers split a RedMulE job launch into separate steps (enqueue the configuration, then
 * commit and/or trigger it), which is only meaningful with the memory-mapped HWPE interface
 * (`REDMULE_MM=1`). With `REDMULE_MM=0` the commit/start helpers are no-ops and the enqueue helper
 * issues the custom instructions directly. The out-of-line driver functions and the HAL aliases
 * are in drivers/redmule16/src/redmule16.c.
 */

#pragma once

#include <stdint.h>
#include "redmule.h"
#include "utils/redmule_isa_utils.h" // redmule_mcnfig/marith, redmule_mm_* helpers

// The enqueue/commit/start helpers live here as static inline (rather than
// out-of-line in redmule16.c) so they fold into their mglib call sites
// (mg_redmule.c), which are compiled -O2 -flto: redmule16.c is not built with
// LTO, so an out-of-line definition there could not be inlined into mglib. This
// mirrors the eventunit32.h pattern (eu32_redmule_wait etc.).

/**
 * @brief Configure and enqueue an FP16 GEMM on the RedMulE accelerator.
 *
 * Computes: Y = X * W + Y  where X is [M x N], W is [N x K], Y is [M x K].
 *
 * The function issues the configuration and arithmetic commands to RedMulE
 * via custom RISC-V instructions (REDMULE_MM=0) or memory-mapped HWPE
 * registers (REDMULE_MM=1), then returns immediately. The caller must wait
 * for completion (e.g. via eu_redmule_wait).
 *
 * This variant enqueues the job without triggering it: with REDMULE_MM=1 it must be followed by
 * redmule16_gemm_commit(), redmule16_gemm_commit_start() and/or redmule16_gemm_start(). With
 * REDMULE_MM=0 those helpers are no-ops and only the custom instructions are issued here.
 *
 * @param[in] x  OBI (L1) address of input matrix X [M x N].
 * @param[in] w  OBI (L1) address of weight matrix W [N x K].
 * @param[in] y  OBI (L1) address of bias/output matrix Y [M x K]. Accumulated in-place.
 * @param[in] m  Number of rows of X and Y.
 * @param[in] n  Number of columns of X / rows of W (inner dimension).
 * @param[in] k  Number of columns of W and Y.
 *
 * @return 0 on successful dispatch (always 0).
 */
static inline __attribute__((always_inline)) int
redmule16_gemm_enqueue(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k)
{
#if REDMULE_MM == 0
    redmule_mcnfig(k, m, n); // Set GEMM dimensions via custom RISC-V instruction
    redmule_marith(y, w, x); // Launch GEMM with matrix addresses via custom RISC-V instruction
#else
    redmule_mm_mcnfig(k, m, n); // Set GEMM dimensions via memory-mapped HWPE registers
    redmule_mm_marith(
        y, w, x); // Launch GEMM with matrix addresses via memory-mapped HWPE registers
#endif

    return 0;
}

#if REDMULE_MM != 0
/**
 * @brief Configure an FP16 MATMUL on the RedMulE accelerator, without triggering it.
 *
 * Computes: Y = X * W  where X is [M x N], W is [N x K], Y is [M x K].
 *
 * Unlike redmule16_gemm_enqueue, Y is not read: its previous content does not
 * matter. Only available on the memory-mapped HWPE registers (REDMULE_MM=1):
 * the custom-instruction path has no way to select the operation.
 *
 * @param[in] x  OBI (L1) address of input matrix X [M x N].
 * @param[in] w  OBI (L1) address of weight matrix W [N x K].
 * @param[in] y  OBI (L1) address of output matrix Y [M x K].
 * @param[in] m  Number of rows of X and Y.
 * @param[in] n  Number of columns of X / rows of W (inner dimension).
 * @param[in] k  Number of columns of W and Y.
 *
 * @return 0 on successful dispatch (always 0).
 */
static inline __attribute__((always_inline)) int
redmule16_matmul_enqueue(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k)
{
    redmule_mm_mcnfig_op(k, m, n, REDMULE_OP_MATMUL);
    redmule_mm_marith(y, w, x);

    return 0;
}
#endif

/**
 * @brief Commit an enqueued job on the HW queue, without starting it.
 *
 * With REDMULE_MM=1 writes 1 to the RedMulE TRIGGER register (redmule_mm_commit()); no-op with
 * REDMULE_MM=0.
 *
 * @return 0 on successful dispatch (always 0).
 */
static inline __attribute__((always_inline)) int redmule16_gemm_commit()
{
#if REDMULE_MM != 0
    redmule_mm_commit();
#endif
    return 0;
}

/**
 * @brief Commit and start execution of an enqueued job on the HW queue.
 *
 * With REDMULE_MM=1 writes 0 to the RedMulE TRIGGER register (redmule_mm_commit_trigger());
 * no-op with REDMULE_MM=0.
 *
 * @return 0 on successful dispatch (always 0).
 */
static inline __attribute__((always_inline)) int redmule16_gemm_commit_start()
{
#if REDMULE_MM != 0
    redmule_mm_commit_trigger();
#endif
    return 0;
}

/**
 * @brief Start execution of an enqueued set of jobs.
 *
 * Triggers without committing (mglib calls it after redmule16_gemm_commit()). With REDMULE_MM=1
 * writes 2 to the RedMulE TRIGGER register (redmule_mm_trigger()); no-op with REDMULE_MM=0.
 *
 * @return 0 on successful dispatch (always 0).
 */
static inline __attribute__((always_inline)) int redmule16_gemm_start()
{
#if REDMULE_MM != 0
    redmule_mm_trigger();
#endif
    return 0;
}
