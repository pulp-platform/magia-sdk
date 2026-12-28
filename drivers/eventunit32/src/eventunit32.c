// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>
// Luca Balboni <luca.balboni10@studio.unibo.it>
//
// This file provides the implementations for the Event Unit.

/**
 * @file
 * @brief eventunit32 driver: implementation of the HAL Event Unit API (eventunit.h).
 *
 * Defines the out-of-line `eu32_*` functions and, at the end of the file, binds the HAL names of
 * eventunit.h to them: most are GCC aliases (`__attribute__((alias("eu32_...")))`, marked `used`
 * with default visibility); eu_redmule_wait(), eu_idma_wait_a2o(), eu_idma_wait_o2a() and
 * eu_idma_wait() are wrappers of the `static inline` versions in eventunit32.h. The HAL has no weak
 * defaults for these symbols; `eu_lib` is linked into `hal` on the `magia` target.
 *
 * Waits use eu_wait_events() with a 1M-cycle timeout (POLLING mode only); queries read the raw
 * event buffer with eu_get_events() / eu_check_events_buffer(). The FSync functions short-circuit
 * when `MESH_2_POWER == 0` as it is a standalone tile without a fractal tree.
 * `PROFILE_CMI`, `PROFILE_CMO` and `PROFILE_SNC` add end-of-phase timestamps after the waits noted
 * below.
 */

#include <stdint.h>
#include "eventunit32.h"
#include "regs/tile_ctrl.h"
#include "addr_map/tile_addr_map.h"
#include "utils/eu_isa_utils.h"
#include "utils/magia_utils.h"
// #include "utils/tinyprintf.h"
#include "utils/printf.h"
#include "utils/performance_utils.h"

/**
 * @brief Initialize Event Unit with default configuration (driver implementation of eu_init()).
 *
 * Writes all ones to EU_CORE_BUFFER_CLEAR and zero to EU_CORE_MASK and EU_CORE_IRQ_MASK.
 */
void eu32_init()
{
    // Clear all pending events
    mmio32(EU_CORE_BUFFER_CLEAR) = 0xFFFFFFFF;

    // Reset masks to default (disabled)
    mmio32(EU_CORE_MASK)     = 0x00000000;
    mmio32(EU_CORE_IRQ_MASK) = 0x00000000;
}

//=============================================================================
// PULP-Cluster specific Event Functions
//=============================================================================

/**
 * @brief Wait for Pulp cluster completion specifically.
 *
 * Driver implementation of eu_pulp_wait(). With PROFILE_CMI == 1 records the PROFILE_CMI end
 * timestamp afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if Pulp cluster completed, 0 if timeout/error.
 */
uint32_t eu32_pulp_wait(eu_wait_mode_t mode)
{
    uint32_t retval = eu_wait_events(EU_PULP_DONE_MASK, mode, 1000000);
    return retval;
}

/**
 * @brief Check if the PULP cluster has completed, non-blocking.
 * @return Non-zero if PULP cluster completed.
 */
uint32_t eu32_pulp_is_done()
{
    return eu_check_events_buffer(EU_PULP_DONE_MASK);
}

//=============================================================================
// RedMulE-specific Event Functions
//=============================================================================

/**
 * @brief Check if RedMulE is currently busy.
 * @return Non-zero if RedMulE is busy.
 */
uint32_t eu32_redmule_is_busy()
{
    return eu_check_events_buffer(EU_REDMULE_BUSY_MASK);
}

/**
 * @brief Check if RedMulE has completed, non-blocking.
 * @return Non-zero if RedMulE completed.
 */
uint32_t eu32_redmule_is_done()
{
    return eu_check_events_buffer(EU_REDMULE_DONE_MASK);
}

//=============================================================================
// iDMA-specific Event Functions
//=============================================================================

/**
 * @brief Wait for specific iDMA direction completion.
 *
 * Driver implementation of eu_idma_wait_direction(). Records the PROFILE_CMO (direction 1) or
 * PROFILE_CMI (direction 0) end timestamp when the corresponding switch is 1.
 *
 * @param[in] direction  0 = L2->L1 (A2O), 1 (any non-zero) = L1->L2 (O2A).
 * @param[in] mode       Wait mode (polling, WFE, etc.).
 * @return Non-zero if specified direction completed, 0 if timeout/error.
 */
uint32_t eu32_idma_wait_direction(uint32_t direction, eu_wait_mode_t mode)
{
    uint32_t wait_mask = direction ? EU_IDMA_O2A_DONE_MASK : EU_IDMA_A2O_DONE_MASK;
    uint32_t retval    = eu_wait_events(wait_mask, mode, 1000000);
#if PROFILE_CMO == 1
    if (direction == 1)
        stnl_cmo_f();
#endif
#if PROFILE_CMI == 1
    if (direction == 0)
        stnl_cmi_f();
#endif
    return retval; // 1M cycle timeout
}

// eu32_idma_wait / eu32_idma_wait_a2o / eu32_idma_wait_o2a are static inline (see
// eventunit32.h), so they cannot be alias targets; the HAL symbols are exported
// through thin wrappers at the end of this file.

/**
 * @brief Check if any iDMA transfer has completed.
 * @return Non-zero if any iDMA completed.
 */
uint32_t eu32_idma_is_done()
{
    return eu_check_events_buffer(EU_IDMA_ALL_DONE_MASK);
}

/**
 * @brief Check if L2->L1 (AXI2OBI) transfer has completed.
 * @return Non-zero if L2->L1 completed.
 */
uint32_t eu32_idma_a2o_is_done()
{
    return eu_check_events_buffer(EU_IDMA_A2O_DONE_MASK);
}

/**
 * @brief Check if L1->L2 (OBI2AXI) transfer has completed.
 * @return Non-zero if L1->L2 completed.
 */
uint32_t eu32_idma_o2a_is_done()
{
    return eu_check_events_buffer(EU_IDMA_O2A_DONE_MASK);
}

/**
 * @brief Check if iDMA has error (using cluster events).
 * @return Non-zero if iDMA error occurred.
 */
uint32_t eu32_idma_has_error()
{
    uint32_t events = eu_get_events();
    return events & (EU_IDMA_A2O_ERROR_MASK | EU_IDMA_O2A_ERROR_MASK);
}

/**
 * @brief Check if L2->L1 (AXI2OBI) has error.
 * @return Non-zero if L2->L1 error occurred.
 */
uint32_t eu32_idma_a2o_has_error()
{
    return eu_check_events_buffer(EU_IDMA_A2O_ERROR_MASK);
}

/**
 * @brief Check if L1->L2 (OBI2AXI) has error.
 * @return Non-zero if L1->L2 error occurred.
 */
uint32_t eu32_idma_o2a_has_error()
{
    return eu_check_events_buffer(EU_IDMA_O2A_ERROR_MASK);
}

/**
 * @brief Check if any iDMA transfer is busy.
 * @return Non-zero if any iDMA busy.
 */
uint32_t eu32_idma_is_busy()
{
    uint32_t events = eu_get_events();
    return events & (EU_IDMA_A2O_BUSY_MASK | EU_IDMA_O2A_BUSY_MASK);
}

/**
 * @brief Check if L2->L1 (AXI2OBI) transfer is busy.
 * @return Non-zero if L2->L1 busy.
 */
uint32_t eu32_idma_a2o_is_busy()
{
    return eu_check_events_buffer(EU_IDMA_A2O_BUSY_MASK);
}

/**
 * @brief Check if L1->L2 (OBI2AXI) transfer is busy.
 * @return Non-zero if L1->L2 busy.
 */
uint32_t eu32_idma_o2a_is_busy()
{
    return eu_check_events_buffer(EU_IDMA_O2A_BUSY_MASK);
}

//=============================================================================
// FSync-specific Event Functions
//=============================================================================

/**
 * @brief Wait for FSync completion using specified mode.
 *
 * Driver implementation of eu_fsync_wait(). Returns 1 immediately when MESH_2_POWER == 0; with
 * PROFILE_SNC == 1 records the synchronization end timestamp afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if FSync completed, 0 if timeout/error.
 */
uint32_t eu32_fsync_wait(eu_wait_mode_t mode)
{
    if (MESH_2_POWER == 0)
        return 1;
    uint32_t retval = eu_wait_events(EU_FSYNC_DONE_MASK, mode, 1000000);
#if PROFILE_SNC == 1
    stnl_snc_f();
#endif
    return retval; // 1M cycle timeout
}

/**
 * @brief Check if FSync has completed.
 * @return Non-zero if FSync completed (always 1 when MESH_2_POWER == 0).
 */
uint32_t eu32_fsync_is_done()
{
    if (MESH_2_POWER == 0)
        return 1;
    return eu_check_events_buffer(EU_FSYNC_DONE_MASK);
}

/**
 * @brief Check if FSync has error.
 * @return Non-zero if FSync error occurred (always 0 when MESH_2_POWER == 0).
 */
uint32_t eu32_fsync_has_error()
{
    if (MESH_2_POWER == 0)
        return 0;
    return eu_check_events_buffer(EU_FSYNC_ERROR_MASK);
}

//=============================================================================
// Spatz-specific Event Functions
//=============================================================================

/**
 * @brief Wait for Spatz completion using specific mode.
 *
 * Driver implementation of eu_spatz_wait(). With PROFILE_SNC == 1 records the PROFILE_SNC end
 * timestamp afterwards.
 *
 * @param[in] mode  Wait mode (polling, WFE, etc.).
 * @return Non-zero if Spatz completed, 0 if timeout/error.
 */
uint32_t eu32_spatz_wait(eu_wait_mode_t mode)
{
    uint32_t retval = eu_wait_events(EU_SPATZ_DONE_MASK, mode, 1000000);
    return retval; // 1M cycle timeout
}

/**
 * @brief Check if Spatz has completed, non-blocking.
 * @return Non-zero if Spatz completed.
 */
uint32_t eu32_spatz_is_done()
{
    return eu_check_events_buffer(EU_SPATZ_DONE_MASK);
}

// HAL bindings: the public HAL names (documented in the HAL header) are defined here as
// aliases of / wrappers around the driver functions above. They are hidden from Doxygen so
// that these re-declarations do not appear as separate, undocumented members.
/// @cond HAL_ALIASES
uint32_t __attribute__((used, visibility("default"))) eu_redmule_wait(eu_wait_mode_t mode)
{
    return eu32_redmule_wait(mode);
}
// eu32_redmule_wait and the eu32_idma_wait* functions are static inline (see
// eventunit32.h), so they cannot be alias targets: the HAL symbols are thin
// wrappers around them.
uint32_t __attribute__((used, visibility("default"))) eu_idma_wait_a2o(eu_wait_mode_t mode)
{
    return eu32_idma_wait_a2o(mode);
}
uint32_t __attribute__((used, visibility("default"))) eu_idma_wait_o2a(eu_wait_mode_t mode)
{
    return eu32_idma_wait_o2a(mode);
}
uint32_t __attribute__((used, visibility("default"))) eu_idma_wait(eu_wait_mode_t mode)
{
    return eu32_idma_wait(mode);
}
extern void eu_init() __attribute__((alias("eu32_init"), used, visibility("default")));
extern uint32_t eu_pulp_wait(eu_wait_mode_t mode)
    __attribute__((alias("eu32_pulp_wait"), used, visibility("default")));
extern uint32_t eu_fsync_wait(eu_wait_mode_t mode)
    __attribute__((alias("eu32_fsync_wait"), used, visibility("default")));
extern uint32_t eu_spatz_wait(eu_wait_mode_t mode)
    __attribute__((alias("eu32_spatz_wait"), used, visibility("default")));

// LEGACY API, DO NOT USE: eu_idma_wait_a2o() / eu_idma_wait_o2a() replace it
extern uint32_t eu_idma_wait_direction(uint32_t direction, eu_wait_mode_t mode)
    __attribute__((alias("eu32_idma_wait_direction"), used, visibility("default")));

// Non-blocking queries: they read the raw event buffer and do not clear it. A caller that
// consumes an event clears it itself with eu_clear_events() (see eu_isa_utils.h).
extern uint32_t eu_redmule_is_busy()
    __attribute__((alias("eu32_redmule_is_busy"), used, visibility("default")));
extern uint32_t eu_redmule_is_done()
    __attribute__((alias("eu32_redmule_is_done"), used, visibility("default")));
extern uint32_t eu_idma_is_done()
    __attribute__((alias("eu32_idma_is_done"), used, visibility("default")));
extern uint32_t eu_idma_a2o_is_done()
    __attribute__((alias("eu32_idma_a2o_is_done"), used, visibility("default")));
extern uint32_t eu_idma_o2a_is_done()
    __attribute__((alias("eu32_idma_o2a_is_done"), used, visibility("default")));
extern uint32_t eu_idma_has_error()
    __attribute__((alias("eu32_idma_has_error"), used, visibility("default")));
extern uint32_t eu_idma_a2o_has_error()
    __attribute__((alias("eu32_idma_a2o_has_error"), used, visibility("default")));
extern uint32_t eu_idma_o2a_has_error()
    __attribute__((alias("eu32_idma_o2a_has_error"), used, visibility("default")));
extern uint32_t eu_idma_is_busy()
    __attribute__((alias("eu32_idma_is_busy"), used, visibility("default")));
extern uint32_t eu_idma_a2o_is_busy()
    __attribute__((alias("eu32_idma_a2o_is_busy"), used, visibility("default")));
extern uint32_t eu_idma_o2a_is_busy()
    __attribute__((alias("eu32_idma_o2a_is_busy"), used, visibility("default")));
extern uint32_t eu_fsync_is_done()
    __attribute__((alias("eu32_fsync_is_done"), used, visibility("default")));
extern uint32_t eu_fsync_has_error()
    __attribute__((alias("eu32_fsync_has_error"), used, visibility("default")));
extern uint32_t eu_spatz_is_done()
    __attribute__((alias("eu32_spatz_is_done"), used, visibility("default")));
extern uint32_t eu_pulp_is_done()
    __attribute__((alias("eu32_pulp_is_done"), used, visibility("default")));
/// @endcond
