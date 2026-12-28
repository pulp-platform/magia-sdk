// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public HAL API of the RedMulE matrix-multiplication accelerator.
 *
 * This header only declares the HAL symbols. The weak stubs in hal/src/redmule.c are all
 * commented out, so the HAL itself defines nothing: on the `magia` target the `hal` library links
 * `redmule_lib` (drivers/redmule16), whose redmule16.c defines the `redmule16_*` functions and
 * exports each HAL name as a GCC alias of them (`__attribute__((alias("redmule16_...")))`).
 *
 * `REDMULE_MM` selects how the accelerator is driven: 0 = custom RISC-V instructions (no hardware
 * job queue), 1 = memory-mapped HWPE registers. With `STALLING=1` the job launch busy-waits on the
 * RedMulE status register; otherwise completion must be awaited, e.g. with eu_redmule_wait().
 */

#ifndef HAL_REDMULE_H
#define HAL_REDMULE_H

#include <stdint.h>

/**
 * @brief Initialize the RedMulE interface.
 *
 * Enables the RedMulE event-0 interrupt line in the core's `mie` CSR.
 *
 * @return Always 0.
 */
extern int redmule_init();

/* extern void redmule_wait(); */

/**
 * @brief Acquire the RedMulE controller and get a new job id.
 *
 * Reads the hardware ACQUIRE register, which locks the controller and
 * returns a fresh job id. Returns -1 if the hardware job queue (depth 2)
 * is already full. With REDMULE_MM=0 there is no hardware job queue and 0 is always returned.
 *
 * @return The new job id, -1 if the queue is full, or 0 with REDMULE_MM=0.
 */
extern int32_t redmule_acquire();

/**
 * @brief Get the id of the running (or last run) RedMulE job.
 *
 * Reads the hardware RUNNING_JOB register, which returns the job ID
 * of the currently running job, or the last run job if Redmule is currently idle.
 *
 * @return The job id, or 0 with REDMULE_MM=0.
 */
extern int32_t redmule_running_job();

/**
 * @brief Prepare and execute an accelerated FP16 generic matrix multiplication.
 *
 * Computes Y = X * W + Y, where X is [m x n], W is [n x k] and Y is [m x k]. The configuration
 * and arithmetic commands are issued (via custom instructions or HWPE registers depending on
 * REDMULE_MM), the job is committed and triggered, and the function returns without waiting for
 * completion (unless STALLING=1).
 *
 * @param[in] x  OBI (L1) address of the first input matrix X [m x n].
 * @param[in] w  OBI (L1) address of the second input matrix W [n x k].
 * @param[in] y  OBI (L1) address of the bias matrix Y [m x k]; the GEMM output is also stored
 *               here.
 * @param[in] m  Number of rows of x and y.
 * @param[in] n  Number of columns of x, and number of rows of w.
 * @param[in] k  Number of columns of w and y.
 * @return Always 0.
 */
extern int redmule_gemm(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k);

/**
 * @brief Redmule API function table (WIP).
 *
 * Not referenced anywhere in the SDK: the drivers bind the HAL symbols with aliases instead.
 */
struct redmule_controller_api {
    int (*init)(); ///< See redmule_init().
    /*     void (*wait)(); */
    int32_t (*acquire)(); ///< See redmule_acquire().
    /** @brief See redmule_gemm(). */
    int (*gemm)(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k);
    int32_t (*running_job)(); ///< See redmule_running_job().
};

#endif // HAL_REDMULE_H