/*
 * Copyright (C) 2024 ETH Zurich and University of Bologna
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Authors: Luca Balboni <luca.balboni10@studio.unibo.it>
 * Alberto Dequino <alberto.dequino@unibo.it>
 *
 * MAGIA Event Unit - Generic utilities for all accelerators
 * Supports RedMulE, FSync, iDMA and custom events
 */

/**
 * @file
 * @brief Low-level Event Unit (EU) helpers for MAGIA tiles.
 *
 * Memory-mapped accessors for the tile Event Unit registers (event/IRQ masks, event buffer,
 * software events) plus the wait strategies used by the eventunit32 driver: busy-wait polling on
 * the event buffer and sleeping on the EU wait register through evt_read32().
 *
 * evt_read32() depends on build switches: with `STALLING == 0` it uses `cv.elw` when
 * `CV32E40P == 1` or a plain `lw` when `CV32E40X == 1`; with any other core selection, or with
 * `STALLING != 0`, it prints an error and does not access the Event Unit.
 */

#ifndef EVENT_UNIT_UTILS_H
#define EVENT_UNIT_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"

//=============================================================================
// Basic Event Unit Control Functions
//=============================================================================

/**
 * @brief Enable specific event types in the Event Unit mask.
 *
 * Writes @p event_mask to EU_CORE_MASK_OR (sets the given bits, leaves the others unchanged).
 *
 * @param[in] event_mask  Bitmask of events to enable.
 */
static inline void eu_enable_events(uint32_t event_mask)
{
    mmio32(EU_CORE_MASK_OR) = event_mask;
}

/**
 * @brief Disable specific event types in the Event Unit mask.
 *
 * Writes @p event_mask to EU_CORE_MASK_AND, which clears the given bits of the mask.
 *
 * @param[in] event_mask  Bitmask of events to disable.
 */
static inline void eu_disable_events(uint32_t event_mask)
{
    mmio32(EU_CORE_MASK_AND) = event_mask;
}

/**
 * @brief Enable IRQ for specific event types.
 *
 * Writes @p irq_mask to EU_CORE_IRQ_MASK_OR (sets the given bits of the IRQ mask).
 *
 * @param[in] irq_mask  Bitmask of events that should trigger an IRQ.
 */
static inline void eu_enable_irq(uint32_t irq_mask)
{
    mmio32(EU_CORE_IRQ_MASK_OR) = irq_mask;
}

/**
 * @brief Disable IRQ for specific event types.
 *
 * Writes @p irq_mask to EU_CORE_IRQ_MASK_AND, which clears the given bits of the IRQ mask.
 *
 * @param[in] irq_mask  Bitmask of events that should no longer trigger an IRQ.
 */
static inline void eu_disable_irq(uint32_t irq_mask)
{
    mmio32(EU_CORE_IRQ_MASK_AND) = irq_mask;
}

/**
 * @brief Clear specific events from the event buffer.
 * @param[in] event_mask  Bitmask of events to clear (written to EU_CORE_BUFFER_CLEAR).
 */
static inline void eu_clear_events(uint32_t event_mask)
{
    mmio32(EU_CORE_BUFFER_CLEAR) = event_mask;
}

/**
 * @brief Get the current event buffer (all events).
 * @return 32-bit event buffer value (EU_CORE_BUFFER).
 */
static inline uint32_t eu_get_events(void)
{
    return mmio32(EU_CORE_BUFFER);
}

/**
 * @brief Get the current event buffer with the event mask applied.
 * @return 32-bit masked event buffer value (EU_CORE_BUFFER_MASKED).
 */
static inline uint32_t eu_get_events_masked(void)
{
    return mmio32(EU_CORE_BUFFER_MASKED);
}

/**
 * @brief Get the current event buffer with the IRQ mask applied.
 * @return 32-bit IRQ-masked event buffer value (EU_CORE_BUFFER_IRQ_MASKED).
 */
static inline uint32_t eu_get_events_irq_masked(void)
{
    return mmio32(EU_CORE_BUFFER_IRQ_MASKED);
}

/**
 * @brief Check if specific events are present in the masked event buffer.
 *
 * Only events currently enabled in the event mask can be reported.
 *
 * @param[in] event_mask  Bitmask of events to check.
 * @return EU_CORE_BUFFER_MASKED & @p event_mask: non-zero if any of the specified events are
 *         present.
 */
static inline uint32_t eu_check_events(uint32_t event_mask)
{
    uint32_t retval = (mmio32(EU_CORE_BUFFER_MASKED) & event_mask);
    return retval;
}

/**
 * @brief Check if specific events are present in the full unmasked event buffer.
 * @param[in] event_mask  Bitmask of events to check.
 * @return EU_CORE_BUFFER & @p event_mask: non-zero if any of the specified events are present.
 */
static inline uint32_t eu_check_events_buffer(uint32_t event_mask)
{
    return mmio32(EU_CORE_BUFFER) & event_mask;
}

//=============================================================================
// Wait Functions - Different waiting strategies
//=============================================================================

/**
 * @brief Wait for events using polling mode.
 *
 * Polls the unmasked event buffer, executing wait_nop(10) between checks and counting 10
 * "cycles" per iteration (the count is in units of NOPs, not exact clock cycles). On detection
 * the events are cleared from the buffer and disabled in the mask; on timeout they are only
 * disabled.
 *
 * @param[in] event_mask      Bitmask of events to wait for.
 * @param[in] timeout_cycles  Maximum cycles to wait (0 = infinite).
 * @return The detected events (non-zero) if events were detected, 0 on timeout.
 */
static inline uint32_t eu_wait_events_polling(uint32_t event_mask, uint32_t timeout_cycles)
{
    uint32_t cycles = 0;
    uint32_t detected_events;

    do {
        detected_events = eu_check_events_buffer(event_mask);
        if (detected_events) {
            eu_clear_events(event_mask);
            eu_disable_events(event_mask);
            return detected_events;
        }

        wait_nop(10);
        cycles += 10;

    } while (timeout_cycles == 0 || cycles < timeout_cycles);

    eu_disable_events(event_mask);
    return 0; // Timeout
}

//=============================================================================
// LOW-LEVEL HAL (PULP-compatible evt_read32)
//=============================================================================

/**
 * @brief Read an Event Unit register with a load that may put the core to sleep.
 *
 * PULP-compatible low-level accessor used on the EU "wait" registers (e.g. EU_CORE_EVENT_WAIT),
 * whose read sleeps the core until an event arrives. Variants:
 *  - `STALLING == 0`, `CV32E40P == 1`: `cv.elw` (event load word);
 *  - `STALLING == 0`, `CV32E40X == 1`: plain `lw`;
 *  - `STALLING == 0`, any other core: prints "ERROR: Unrecognized control core selected." and
 *    returns @p addr without accessing it;
 *  - `STALLING != 0`: prints "ERROR: Do not use events in stalling mode!" and returns @p addr
 *    without accessing it.
 *
 * @param[in] addr  Address of the Event Unit register to read.
 * @return Value read from @p addr, or @p addr itself in the error variants.
 */
static inline unsigned int evt_read32(unsigned int addr)
{
    unsigned int value = 0;
#if STALLING == 0
#if defined(CV32E40P) || defined(CV32E40PX)
    __asm__ __volatile__("cv.elw %0, 0(%1)" : "=r"(value) : "r"(addr) : "memory");
#elif defined(CV32E40X)
    __asm__ __volatile__("lw %0, 0(%1)" : "=r"(value) : "r"(addr) : "memory");
#else
    printf("ERROR: Unrecognized control core selected.\n");
    return addr;
#endif
#else
    printf("ERROR: Do not use events in stalling mode!\n");
    return addr;
#endif
    return value;
}

/**
 * @brief Wait for events by sleeping on the Event Unit (WFE mode).
 *
 * While none of the events is present in the unmasked event buffer, reads EU_CORE_EVENT_WAIT via
 * evt_read32() to sleep until an event arrives. Then clears the events from the buffer and
 * disables them in the mask. There is no timeout.
 *
 * @param[in] event_mask  Bitmask of events to wait for.
 * @return Always 1.
 */
static inline uint32_t eu_wait_events_wfe(uint32_t event_mask)
{
    while (eu_check_events_buffer(event_mask) == 0) {
        evt_read32(EU_CORE_EVENT_WAIT);
    }

    eu_clear_events(event_mask);
    eu_disable_events(event_mask);
    return 1;
}

/**
 * @brief Generic wait function with selectable mode.
 *
 * Enables @p event_mask in the event mask, then waits with eu_wait_events_polling() (mode 0) or
 * eu_wait_events_wfe() (mode 1). Prints an error on polling timeout or on an unrecognized mode
 * (in which case the events are disabled again).
 *
 * @param[in] event_mask      Bitmask of events to wait for.
 * @param[in] mode            Wait mode: 0 = polling, 1 = WFE (see eu_wait_mode_t).
 * @param[in] timeout_cycles  Timeout in cycles (polling mode only, 0 = infinite).
 * @return 1 if events were detected, 0 on timeout or unrecognized mode.
 */
static inline uint32_t eu_wait_events(uint32_t event_mask, int mode, uint32_t timeout_cycles)
{
    eu_enable_events(event_mask);
    switch (mode) {
    case 0:
        if (eu_wait_events_polling(event_mask, timeout_cycles) == 0) {
            printf("ERROR: TIMEOUT ON POLLING EVENT!\n");
            return 0;
        }
        return 1;

    case 1:
        return eu_wait_events_wfe(event_mask);

    default:
        eu_disable_events(event_mask);
        printf("ERROR: Unrecognized wait mode.\n");
        return 0;
    }
}

//=============================================================================
// Clock Status Function
//=============================================================================

/**
 * @brief Check the Event Unit core clock status.
 * @return Bit 0 of EU_CORE_STATUS: non-zero if the clock is enabled.
 */
static inline uint32_t eu_clock_is_enabled(void)
{
    return mmio32(EU_CORE_STATUS) & 0x1;
}

//=============================================================================
// Software Event Functions
//=============================================================================

/**
 * @brief Trigger a software event.
 *
 * Writes 1 to EU_CORE_TRIGG_SW_EVENT + 4 * @p sw_event_id. IDs >= 8 are silently ignored.
 *
 * @param[in] sw_event_id  Software event ID (0-7).
 */
static inline void eu_trigger_sw_event(uint32_t sw_event_id)
{
    if (sw_event_id < 8) {
        mmio32(EU_CORE_TRIGG_SW_EVENT + (sw_event_id * 4)) = 1;
    }
}

/**
 * @brief Trigger a software event and wait for a response.
 *
 * Reads EU_CORE_TRIGG_SW_EVENT_WAIT + 4 * @p sw_event_id (generate event + sleep) with a plain
 * MMIO load. IDs >= 8 are ignored.
 *
 * @param[in] sw_event_id  Software event ID (0-7).
 * @return Event buffer value after wake-up, or 0 if @p sw_event_id >= 8.
 */
static inline uint32_t eu_trigger_sw_event_wait(uint32_t sw_event_id)
{
    if (sw_event_id < 8) {
        return mmio32(EU_CORE_TRIGG_SW_EVENT_WAIT + (sw_event_id * 4));
    }
    return 0;
}

//=============================================================================
// Cluster Event Functions
//=============================================================================

#endif /*EVENT_UNIT_UTILS_H*/