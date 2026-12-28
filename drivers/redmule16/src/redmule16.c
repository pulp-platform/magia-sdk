// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>
//
// This file provides the strong (driver-specific) implementations for the
// RedmulE functions on FP16 vector data.
// These functions override the weak HAL symbols.
// This is a WIP and might be redundant, as the moment of writing there is only one RedmulE
// configuration tested on MAGIA.

/**
 * @file
 * @brief redmule16 driver: implementation of the HAL RedMulE API (redmule.h) for FP16 data.
 *
 * Defines the out-of-line `redmule16_*` functions and, at the end of the file, exports
 * redmule_init(), redmule_acquire(), redmule_running_job() and redmule_gemm() as GCC aliases of
 * them (`__attribute__((alias("redmule16_...")))`, also marked `used` and with default
 * visibility). The weak stubs in hal/src/redmule.c are commented out, so these aliases are the
 * only definitions of the HAL symbols; `redmule_lib` is linked into `hal` on the `magia` target.
 * The split enqueue/commit/start helpers are `static inline` in redmule16.h.
 *
 * `REDMULE_MM` selects custom RISC-V instructions (0) or memory-mapped HWPE registers (1).
 */

#include <stdint.h>
#include "redmule16.h"
#include "regs/tile_ctrl.h"
#include "utils/redmule_isa_utils.h"
#include "utils/magia_utils.h"
#include "utils/printf.h"

/**
 * @brief Driver implementation of redmule_init().
 *
 * Enables the IRQ_REDMULE_EVT_0 interrupt line in the core's `mie` CSR.
 *
 * @return Always 0.
 */
int redmule16_init()
{
    irq_en(1 << IRQ_REDMULE_EVT_0);
    return 0;
}

/**
 * @brief Driver implementation of redmule_acquire().
 *
 * Reads the hardware ACQUIRE register, which locks the controller and
 * returns a fresh job id (the model's job_id_counter only advances on this
 * read). Returns -1 if the hardware job queue (depth 2) is already full.
 *
 * Only meaningful over the memory-mapped HWPE register interface: the
 * custom-instruction path has no hardware job queue, so it always reports
 * job id 0 (single job in flight).
 *
 * @return The new job id, -1 if the queue is full, or 0 with REDMULE_MM != 1.
 */
int32_t redmule16_acquire()
{
#if REDMULE_MM == 1
    return (int32_t)HWPE_READ(REDMULE_REG_OFFS + REDMULE_ACQUIRE);
#else
    return 0;
#endif
}

/**
 * @brief Driver implementation of redmule_running_job().
 *
 * Reads the hardware RUNNING_JOB register, which returns the job ID
 * of the currently running job, or the last run job if Redmule is currently idle.
 *
 * @return The job id, or 0 with REDMULE_MM != 1.
 */
int32_t redmule16_running_job()
{
#if REDMULE_MM == 1
    return (int32_t)HWPE_READ(REDMULE_REG_OFFS + REDMULE_RUNNING_JOB);
#else
    return 0;
#endif
}

/**
 * @brief Trigger the RedMulE job queue.
 *
 * Originally described as writing the hardware COMMIT_TRIGGER register, which commits and
 * triggers a hardware job. The code calls redmule_mm_trigger(), which writes 2 to the TRIGGER
 * register (the trigger-only command, as in redmule16_gemm_start()), with REDMULE_MM == 1;
 * otherwise it does nothing. Not declared in any header and not exported under a HAL name.
 *
 * @return 0 with REDMULE_MM != 1, non-zero otherwise.
 */
int32_t redmule16_trigger()
{
#if REDMULE_MM == 1
    redmule_mm_trigger();
    return 0;
#else
    return 1;
#endif
}

/**
 * @brief Configure and launch an FP16 GEMM on the RedMulE accelerator.
 *
 * Driver implementation of redmule_gemm().
 * Computes: Y = X * W + Y  where X is [M x N], W is [N x K], Y is [M x K].
 *
 * The function issues the configuration and arithmetic commands to RedMulE
 * via custom RISC-V instructions (REDMULE_MM=0) or memory-mapped HWPE
 * registers (REDMULE_MM=1), then commits and triggers the job by writing 0 to the TRIGGER
 * register (redmule_mm_commit_trigger(), done for both REDMULE_MM values) and returns
 * immediately. The caller must wait for completion (e.g. via eu_redmule_wait).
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
int redmule16_gemm(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k)
{
#if REDMULE_MM == 0
    redmule_mcnfig(k, m, n); // Set GEMM dimensions via custom RISC-V instruction
    redmule_marith(y, w, x); // Launch GEMM with matrix addresses via custom RISC-V instruction
#else
    redmule_mm_mcnfig(k, m, n); // Set GEMM dimensions via memory-mapped HWPE registers
    redmule_mm_marith(
        y, w, x); // Launch GEMM with matrix addresses via memory-mapped HWPE registers
#endif
    redmule_mm_commit_trigger();

    return 0;
}

// redmule16_gemm_enqueue / _commit / _start are defined as static inline in
// redmule16.h so they fold into their mglib call sites (see the note there).

// HAL bindings: the public HAL names (documented in the HAL header) are defined here as
// aliases of / wrappers around the driver functions above. They are hidden from Doxygen so
// that these re-declarations do not appear as separate, undocumented members.
/// @cond HAL_ALIASES
extern int redmule_init() __attribute__((alias("redmule16_init"), used, visibility("default")));

extern int32_t redmule_acquire()
    __attribute__((alias("redmule16_acquire"), used, visibility("default")));

extern int32_t redmule_running_job()
    __attribute__((alias("redmule16_running_job"), used, visibility("default")));

extern int redmule_gemm(uint32_t x, uint32_t w, uint32_t y, uint16_t m, uint16_t n, uint16_t k)
    __attribute__((alias("redmule16_gemm"), used, visibility("default")));
/// @endcond
