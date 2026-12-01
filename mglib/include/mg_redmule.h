// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Conti <f.conti@unibo.it>

/**
 * @file
 * @brief mglib RedMulE API: asynchronous FP16 GEMM / MATMUL jobs tracked through ::mg_event_t.
 *
 * Each job-issuing call acquires a hardware job id (redmule_acquire()), stamps the given event
 * with it and programs the job. RedMulE queues up to 2 jobs; when the queue is full the issuing
 * call waits for a completion before retrying. mg_redmule_wait() blocks until the job has
 * finished and fires the event's callback.
 *
 * Programming sequence:
 * - mg_redmule_gemm() / mg_redmule_matmul() program and start a job in one call.
 * - mg_redmule_gemm_enqueue() / mg_redmule_matmul_enqueue() only program it; then either
 *   mg_redmule_gemm_commit_start() (commit and start), or mg_redmule_gemm_commit() followed later
 *   by mg_redmule_gemm_start().
 *
 * GEMM computes `y = x @ w + y` (y must hold the bias or zeroes beforehand); MATMUL computes
 * `y = x @ w` and never reads `y`. Both kinds share the hardware queue and can be mixed. With `m`
 * not a multiple of 8, RedMulE overwrites with zeroes the rows up to the next multiple of 8 past
 * the end of `y`.
 *
 * Call redmule_init() before the first job. The MATMUL calls, and hardware job ids in general,
 * need the memory-mapped RedMulE registers (`REDMULE_MM=1`).
 */

#pragma once

#include <stdint.h>
#include "eventunit32.h"
#include "redmule.h"
#include "redmule16.h"
#include "mg_event.h"

/**
 * @brief Issue and start an asynchronous RedMulE GEMM job: y = x @ w + y.
 *
 * Stamps `event` with the id needed to later wait for its completion via mg_redmule_wait().
 * The event id is the real hardware-issued job id, obtained by reading the ACQUIRE register
 * (redmule_acquire()). If the hardware's job queue (depth 2) is already full, this call blocks -
 * waiting on RedMulE completion events per `mode`, as mg_redmule_wait() does - until a slot
 * frees and a fresh id can be acquired. The job is then programmed and started with
 * redmule_gemm().
 *
 * @param[in]  mode      Event Unit wait mode used while the queue is full (WFE or POLLING).
 * @param[in]  x         L1 address of input matrix X [m x n] (FP16).
 * @param[in]  w         L1 address of weight matrix W [n x k] (FP16).
 * @param[in]  y         L1 address of matrix Y [m x k] (FP16): bias in, result out.
 * @param[in]  m         Rows of X and Y.
 * @param[in]  n         Columns of X / rows of W.
 * @param[in]  k         Columns of W and Y.
 * @param[out] event     Event stamped with the job id.
 * @param[in]  callback  Callback run by mg_redmule_wait() on completion; NULL for none.
 */
extern void mg_redmule_gemm(eu_wait_mode_t mode,
                            uint32_t x,
                            uint32_t w,
                            uint32_t y,
                            uint16_t m,
                            uint16_t n,
                            uint16_t k,
                            mg_event_t *event,
                            mg_event_callback_t callback);

/**
 * @brief Enqueue an asynchronous RedMulE GEMM job (y = x @ w + y) without committing it.
 *
 * Acquires a job id like mg_redmule_gemm(), then only programs the job
 * (redmule16_gemm_enqueue()). It must be followed by mg_redmule_gemm_commit_start(), or by
 * mg_redmule_gemm_commit() and mg_redmule_gemm_start().
 *
 * @param[in]  mode      Event Unit wait mode used while the queue is full (WFE or POLLING).
 * @param[in]  x         L1 address of input matrix X [m x n] (FP16).
 * @param[in]  w         L1 address of weight matrix W [n x k] (FP16).
 * @param[in]  y         L1 address of matrix Y [m x k] (FP16): bias in, result out.
 * @param[in]  m         Rows of X and Y.
 * @param[in]  n         Columns of X / rows of W.
 * @param[in]  k         Columns of W and Y.
 * @param[out] event     Event stamped with the job id.
 * @param[in]  callback  Callback run by mg_redmule_wait() on completion; NULL for none.
 */
extern void mg_redmule_gemm_enqueue(eu_wait_mode_t mode,
                                    uint32_t x,
                                    uint32_t w,
                                    uint32_t y,
                                    uint16_t m,
                                    uint16_t n,
                                    uint16_t k,
                                    mg_event_t *event,
                                    mg_event_callback_t callback);
#if REDMULE_MM != 0
/**
 * @brief Issue and start an asynchronous RedMulE MATMUL job: y = x @ w (no accumulation).
 *
 * Same as mg_redmule_gemm(), but for a MATMUL. The previous content of `y` is not read, so it
 * needs no initialization. Jobs of both kinds share the hardware queue: they are committed,
 * started and waited with the same calls.
 *
 * Only available with the memory-mapped HWPE registers (REDMULE_MM=1).
 *
 * @param[in]  mode      Event Unit wait mode used while the queue is full (WFE or POLLING).
 * @param[in]  x         L1 address of input matrix X [m x n] (FP16).
 * @param[in]  w         L1 address of weight matrix W [n x k] (FP16).
 * @param[in]  y         L1 address of output matrix Y [m x k] (FP16).
 * @param[in]  m         Rows of X and Y.
 * @param[in]  n         Columns of X / rows of W.
 * @param[in]  k         Columns of W and Y.
 * @param[out] event     Event stamped with the job id.
 * @param[in]  callback  Callback run by mg_redmule_wait() on completion; NULL for none.
 */
extern void mg_redmule_matmul(eu_wait_mode_t mode,
                              uint32_t x,
                              uint32_t w,
                              uint32_t y,
                              uint16_t m,
                              uint16_t n,
                              uint16_t k,
                              mg_event_t *event,
                              mg_event_callback_t callback);

/**
 * @brief Enqueue an asynchronous RedMulE MATMUL job (y = x @ w) without committing it.
 *
 * Same as mg_redmule_gemm_enqueue(), but for a MATMUL. Only available with REDMULE_MM=1.
 *
 * @param[in]  mode      Event Unit wait mode used while the queue is full (WFE or POLLING).
 * @param[in]  x         L1 address of input matrix X [m x n] (FP16).
 * @param[in]  w         L1 address of weight matrix W [n x k] (FP16).
 * @param[in]  y         L1 address of output matrix Y [m x k] (FP16).
 * @param[in]  m         Rows of X and Y.
 * @param[in]  n         Columns of X / rows of W.
 * @param[in]  k         Columns of W and Y.
 * @param[out] event     Event stamped with the job id.
 * @param[in]  callback  Callback run by mg_redmule_wait() on completion; NULL for none.
 */
extern void mg_redmule_matmul_enqueue(eu_wait_mode_t mode,
                                      uint32_t x,
                                      uint32_t w,
                                      uint32_t y,
                                      uint16_t m,
                                      uint16_t n,
                                      uint16_t k,
                                      mg_event_t *event,
                                      mg_event_callback_t callback);
#endif
/** @brief Commit the enqueued job and start it (redmule16_gemm_commit_start()). */
extern void mg_redmule_gemm_commit_start();
/** @brief Start the committed job(s) without committing (redmule16_gemm_start()). */
extern void mg_redmule_gemm_start();
/** @brief Commit the enqueued job without starting it (redmule16_gemm_commit()). */
extern void mg_redmule_gemm_commit();

/**
 * @brief Wait for a RedMulE event to complete, then run its callback.
 *
 * Blocks (per `mode`) until `event` (as produced by mg_redmule_gemm and friends) has completed,
 * then runs its callback if set.
 *
 * RedMulE jobs complete strictly in issue order, so the job is done once RUNNING_JOB (the count
 * of finished jobs) has caught up with `event`'s id. That may hold immediately, if the job
 * already completed while waiting on a later event; otherwise this sleeps on the completion
 * event and reads RUNNING_JOB again. Completions are counted only from RUNNING_JOB, never from
 * the pulses: a pulse left latched by a job already counted would otherwise count a job still
 * running. A stale pulse only costs one more read, and a completion between the read and the
 * sleep leaves its pulse latched, so it is not lost.
 *
 * Defined here as a static inline (rather than out-of-line in mg_redmule.c) so it folds into its
 * call sites under -O/-flto.
 *
 * @param[in] mode   Event Unit wait mode used while the job is pending (WFE or POLLING).
 * @param[in] event  Event returned by the issuing call; its callback is run on completion.
 */
static inline __ALWAYS_INLINE_ void mg_redmule_wait(eu_wait_mode_t mode, mg_event_t *event)
{
    uint8_t target = (uint8_t)(event->id + 1);

    // RUNNING_JOB and the job ids wrap at 8 bits: compared modulo 256 (see mg_seq_ge())
    while (!mg_seq_ge((uint8_t)HWPE_READ(REDMULE_REG_OFFS + REDMULE_RUNNING_JOB), target))
        eu32_redmule_wait(mode);

    mg_event_trigger(event);
}
