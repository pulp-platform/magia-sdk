// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public HAL API of the tile Event Unit (waiting on / querying accelerator events).
 *
 * This header only declares the HAL symbols. hal/src/eventunit.c contains no definitions: on the
 * `magia` target the `hal` library links `eu_lib` (drivers/eventunit32). Its eventunit32.c
 * defines the `eu32_*` functions and exports most HAL names as GCC aliases of them
 * (`__attribute__((alias("eu32_...")))`). eu_redmule_wait(), eu_idma_wait(), eu_idma_wait_a2o()
 * and eu_idma_wait_o2a() are instead thin out-of-line wrappers around the `static inline`
 * eu32_redmule_wait(), eu32_idma_wait(), eu32_idma_wait_a2o() and eu32_idma_wait_o2a() of
 * eventunit32.h (an alias cannot target an inline function). The driver marks
 * eu_idma_wait_direction() as a legacy API ("DO NOT USE"); the non-wait query functions are the
 * non-blocking way to poll completions.
 *
 * Semantics of the driver implementation:
 * - The `*_wait()` functions enable the event bits in the core event mask, then wait according
 *   to `mode`. Once an event is seen they clear it from the event buffer and disable it again.
 *   They return 1 on success; 0 on timeout (POLLING only, after about 1M cycles counted in steps
 *   of 10 nops) or on an unrecognized mode (both print an error).
 * - The `*_is_done()`, `*_is_busy()` and `*_has_error()` functions read the raw (unmasked) event
 *   buffer, AND it with the relevant event bits and return the result; they do not clear
 *   anything.
 * - With `MESH_2_POWER == 0` (single tile, no FractalSync) eu_fsync_wait() and
 *   eu_fsync_is_done() return 1 and eu_fsync_has_error() returns 0 immediately.
 * - `PROFILE_CMP`, `PROFILE_CMI`, `PROFILE_CMO`, `PROFILE_SNC` add an end-of-phase timestamp
 *   after the corresponding wait (see eventunit32.c / eventunit32.h for which wait uses which).
 */

#ifndef HAL_EU_H
#define HAL_EU_H

/** @brief Wait strategy used by the eu_*_wait() functions. */
typedef enum {
    POLLING = 0, ///< Busy wait polling (on the event buffer, with a timeout).
    WFE,         ///< Wait For Event (RISC-V): sleep on the Event Unit until the event fires.
} eu_wait_mode_t;

/**
 * @brief Initialize Event Unit with default configuration.
 *
 * Clears all pending events in the event buffer and resets the event mask and the IRQ mask to
 * 0 (all events disabled).
 */
extern void eu_init();

//=============================================================================
// PULP-cluster-specific Event Functions
//=============================================================================

/**
 * @brief Wait for Pulp cluster completion specifically.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if Pulp cluster completed, 0 if timeout/error.
 */
extern uint32_t eu_pulp_wait(eu_wait_mode_t mode);

/**
 * @brief Check if PULP Cluster has completed, non-blocking.
 * @return Non-zero if PULP Cluster completed.
 */
extern uint32_t eu_pulp_is_done();

//=============================================================================
// RedMulE-specific Event Functions
//=============================================================================

/**
 * @brief Wait for RedMulE completion using specified mode.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if RedMulE completed, 0 if timeout/error.
 */
extern uint32_t eu_redmule_wait(eu_wait_mode_t mode);

/**
 * @brief Check if RedMulE is currently busy.
 * @return Non-zero if RedMulE is busy.
 */
extern uint32_t eu_redmule_is_busy();

/**
 * @brief Check if RedMulE has completed, non-blocking.
 * @return Non-zero if RedMulE completed.
 */
extern uint32_t eu_redmule_is_done();

//=============================================================================
// iDMA-specific Event Functions
//=============================================================================

/**
 * @brief Wait for specific iDMA direction completion.
 * @param[in] direction  0 = L2->L1 (A2O), non-zero = L1->L2 (O2A).
 * @param[in] mode       Wait mode (polling, WFE, etc.).
 * @return Non-zero if specified direction completed, 0 if timeout/error.
 */
extern uint32_t eu_idma_wait_direction(uint32_t direction, eu_wait_mode_t mode);

/**
 * @brief Wait for an iDMA completion in either direction.
 *
 * Returns on the first A2O-done or O2A-done event, then clears both events: a completion in the
 * other direction that is already pending is cleared too.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if an iDMA transfer completed, 0 if timeout/error.
 */
extern uint32_t eu_idma_wait(eu_wait_mode_t mode);

/**
 * @brief Wait for L2->L1 (AXI2OBI) completion specifically.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if L2->L1 completed, 0 if timeout/error.
 */
extern uint32_t eu_idma_wait_a2o(eu_wait_mode_t mode);

/**
 * @brief Wait for L1->L2 (OBI2AXI) completion specifically.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if L1->L2 completed, 0 if timeout/error.
 */
extern uint32_t eu_idma_wait_o2a(eu_wait_mode_t mode);

/**
 * @brief Check if any iDMA transfer has completed.
 * @return Non-zero if any iDMA completed.
 */
extern uint32_t eu_idma_is_done();

/**
 * @brief Check if L2->L1 (AXI2OBI) transfer has completed.
 * @return Non-zero if L2->L1 completed.
 */
extern uint32_t eu_idma_a2o_is_done();

/**
 * @brief Check if L1->L2 (OBI2AXI) transfer has completed.
 * @return Non-zero if L1->L2 completed.
 */
extern uint32_t eu_idma_o2a_is_done();

/**
 * @brief Check if iDMA has error (using cluster events), in either direction.
 * @return Non-zero if iDMA error occurred.
 */
extern uint32_t eu_idma_has_error();

/**
 * @brief Check if L2->L1 (AXI2OBI) has error.
 * @return Non-zero if L2->L1 error occurred.
 */
extern uint32_t eu_idma_a2o_has_error();

/**
 * @brief Check if L1->L2 (OBI2AXI) has error.
 * @return Non-zero if L1->L2 error occurred.
 */
extern uint32_t eu_idma_o2a_has_error();

/**
 * @brief Check if any iDMA transfer is busy.
 * @return Non-zero if any iDMA busy.
 */
extern uint32_t eu_idma_is_busy();

/**
 * @brief Check if L2->L1 (AXI2OBI) transfer is busy.
 * @return Non-zero if L2->L1 busy.
 */
extern uint32_t eu_idma_a2o_is_busy();

/**
 * @brief Check if L1->L2 (OBI2AXI) transfer is busy.
 * @return Non-zero if L1->L2 busy.
 */
extern uint32_t eu_idma_o2a_is_busy();

//=============================================================================
// FSync-specific Event Functions
//=============================================================================

/**
 * @brief Wait for FSync completion using specified mode.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if FSync completed, 0 if timeout/error (always 1 with MESH_2_POWER == 0).
 */
extern uint32_t eu_fsync_wait(eu_wait_mode_t mode);

/**
 * @brief Check if FSync has completed.
 * @return Non-zero if FSync completed (always 1 with MESH_2_POWER == 0).
 */
extern uint32_t eu_fsync_is_done();

/**
 * @brief Check if FSync has error.
 * @return Non-zero if FSync error occurred (always 0 with MESH_2_POWER == 0).
 */
extern uint32_t eu_fsync_has_error();

//=============================================================================
// Spatz-specific Event Functions
//=============================================================================

/**
 * @brief Wait for Spatz completion using specified mode.
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if Spatz completed, 0 if timeout/error.
 */
extern uint32_t eu_spatz_wait(eu_wait_mode_t mode);

/**
 * @brief Check if Spatz has completed, non-blocking.
 * @return Non-zero if Spatz completed.
 */
extern uint32_t eu_spatz_is_done();

#endif // HAL_EU_H
