// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Conti <f.conti@unibo.it>

/**
 * @file
 * @brief mglib software events: an id plus a completion callback.
 *
 * Every asynchronous operation issued through mglib (mg_idma_*(), mg_redmule_*()) stamps an
 * ::mg_event_t with the hardware job id it was assigned. The matching wait call
 * (mg_idma_wait(), mg_redmule_wait()) blocks until that job has completed and then fires the
 * event's callback through mg_event_trigger().
 *
 * An event can be reused once its operation has been waited on; one instance per in-flight
 * operation is needed to enqueue or overlap several operations.
 *
 * Also provides the wrap-around sequence comparisons (mg_seq_ge(), mg_seq_ge32()) used to compare
 * job ids against hardware completion counters.
 */

#pragma once

#include <stdint.h>

#ifndef __ALWAYS_INLINE_
/** @brief Function attribute forcing inlining of the mglib static inline helpers. */
#define __ALWAYS_INLINE_ __attribute__((always_inline))
#endif

/** @brief Software event type (forward declaration, so the callback can reference it). */
typedef struct mg_event mg_event_t;

/**
 * @brief Callback invoked when an event is triggered.
 *
 * @param[in] event  The event being triggered.
 */
typedef void (*mg_event_callback_t)(mg_event_t *event);

/**
 * @brief Generic event record: an identifier plus the callback to run for it.
 */
struct mg_event {
    int32_t id;                   /**< Event identifier (hardware job id for iDMA / RedMulE). */
    mg_event_callback_t callback; /**< Handler invoked when the event fires (may be NULL). */
};

/**
 * @brief Initialize an event with an id and callback.
 *
 * @param[out] event     Event to initialize.
 * @param[in]  id        Event identifier (typically the hardware job id).
 * @param[in]  callback  Handler run by mg_event_trigger(); NULL for none.
 */
static inline __ALWAYS_INLINE_ void
mg_event_init(mg_event_t *event, int32_t id, mg_event_callback_t callback)
{
    event->id       = id;
    event->callback = callback;
}

/**
 * @brief Trigger an event, invoking its callback if set.
 *
 * @param[in] event  Event to trigger; its callback is called with `event` as argument.
 */
static inline __ALWAYS_INLINE_ void mg_event_trigger(mg_event_t *event)
{
    if (event->callback) {
        event->callback(event);
    }
}

/**
 * @brief Circular "at or after" comparison on an 8-bit wrapping counter.
 *
 * True if `a` has occurred at or after `b` on an 8-bit wrapping counter (e.g. a
 * hardware-issued/completed job or transfer counter). Only valid while the two are never more
 * than 127 apart.
 *
 * @param[in] a  Counter value to test.
 * @param[in] b  Reference counter value.
 * @return Non-zero if `a` is at or after `b` (modulo 256), 0 otherwise.
 */
static inline int mg_seq_ge(uint8_t a, uint8_t b)
{
    return (int8_t)(a - b) >= 0;
}

/**
 * @brief Circular "at or after" comparison on a 32-bit wrapping counter.
 *
 * As mg_seq_ge(), on a 32-bit wrapping counter (e.g. the iDMA job ids). Only valid while the two
 * are never more than 2^31 - 1 apart.
 *
 * @param[in] a  Counter value to test.
 * @param[in] b  Reference counter value.
 * @return Non-zero if `a` is at or after `b` (modulo 2^32), 0 otherwise.
 */
static inline int mg_seq_ge32(uint32_t a, uint32_t b)
{
    return (int32_t)(a - b) >= 0;
}
