// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Authors: Viviane Potocnik <vivianep@iis.ee.ethz.ch>
//          Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief eventunit32 driver: static inline wait helpers for RedMulE and iDMA completion.
 *
 * The hot-path wait functions live here as `static inline` so they can be inlined at their call
 * sites (e.g. in mglib). Because an alias cannot target an inline function,
 * drivers/eventunit32/src/eventunit32.c exports eu_redmule_wait(), eu_idma_wait_a2o() and
 * eu_idma_wait_o2a() as thin out-of-line wrappers around them; eu32_idma_wait() has no exported
 * counterpart.
 *
 * All waits call eu_wait_events() with a 1M-cycle timeout (used only in POLLING mode); see
 * eventunit.h for the return-value semantics. `PROFILE_CMP` (RedMulE), `PROFILE_CMI` (L2->L1)
 * and `PROFILE_CMO` (L1->L2) add an end-of-phase timestamp after the corresponding wait.
 */

#pragma once

#include <stdint.h>
#include "eventunit.h"
#include "regs/tile_ctrl.h"          // EU_*_MASK
#include "utils/eu_isa_utils.h"      // eu_wait_events()
#include "utils/performance_utils.h" // stnl_cmp_f()

/**
 * @brief Wait for RedMulE completion using specified mode.
 *
 * Driver implementation behind eu_redmule_wait(). Waits on the RedMulE-done event; with
 * PROFILE_CMP == 1 records the end-of-compute timestamp afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if RedMulE completed, 0 if timeout/error.
 */
static inline __attribute__((always_inline)) uint32_t eu32_redmule_wait(eu_wait_mode_t mode)
{
    uint32_t retval = eu_wait_events(EU_REDMULE_DONE_MASK, mode, 1000000);
#if PROFILE_CMP == 1
    stnl_cmp_f();
#endif
    return retval; // 1M cycle timeout
}

/**
 * @brief Wait for any iDMA completion using specified mode.
 *
 * Waits on the A2O-done or O2A-done event, whichever comes first. Not exported as eu_idma_wait().
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if any iDMA completed, 0 if timeout/error.
 */
static inline __attribute__((always_inline)) uint32_t eu32_idma_wait(eu_wait_mode_t mode)
{
    return eu_wait_events(EU_IDMA_ALL_DONE_MASK, mode, 1000000); // 1M cycle timeout
}

/**
 * @brief Wait for L2->L1 (AXI2OBI) completion specifically.
 *
 * Driver implementation behind eu_idma_wait_a2o(). With PROFILE_CMI == 1 records the end
 * timestamp of the L2->L1 transfer afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if L2->L1 completed, 0 if timeout/error.
 */
static inline __attribute__((always_inline)) uint32_t eu32_idma_wait_a2o(eu_wait_mode_t mode)
{
    uint32_t retval = eu_wait_events(EU_IDMA_A2O_DONE_MASK, mode, 1000000);
#if PROFILE_CMI == 1
    stnl_cmi_f();
#endif
    return retval; // 1M cycle timeout
}

/**
 * @brief Wait for L1->L2 (OBI2AXI) completion specifically.
 *
 * Driver implementation behind eu_idma_wait_o2a(). With PROFILE_CMO == 1 records the end
 * timestamp of the L1->L2 transfer afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if L1->L2 completed, 0 if timeout/error.
 */
static inline __attribute__((always_inline)) uint32_t eu32_idma_wait_o2a(eu_wait_mode_t mode)
{
    uint32_t retval = eu_wait_events(EU_IDMA_O2A_DONE_MASK, mode, 1000000);
#if PROFILE_CMO == 1
    stnl_cmo_f();
#endif
    return retval; // 1M cycle timeout
}