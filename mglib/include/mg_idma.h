// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Conti <f.conti@unibo.it>

/**
 * @file
 * @brief mglib iDMA API: asynchronous L2 <-> L1 transfers tracked through ::mg_event_t.
 *
 * Thin wrappers over the iDMA HAL (idma.h). Each launch call issues one (or, for multicast, up
 * to two) iDMA jobs and stamps the given event with the hardware job id returned by the HAL;
 * mg_idma_wait() then blocks until the channel's DONE_ID register has reached that id and fires
 * the event's callback.
 *
 * Each direction (`dir` = 0: AXI -> OBI, L2 -> L1; `dir` = 1: OBI -> AXI, L1 -> L2) queues up to
 * 16 launched jobs in hardware; launching on a full queue stalls until a slot frees. Jobs of the
 * same direction complete in issue order, so events can be waited in any order.
 *
 * Job ids, and therefore this API, require the memory-mapped iDMA registers (`IDMA_MM=1`, the
 * default). Call idma_init() before the first transfer.
 */

#pragma once

#include <stdint.h>
#include "eventunit32.h"
#include "idma.h"
#include "addr_map/tile_addr_map.h"
#include "regs/tile_ctrl.h"
#include "mg_event.h"

/**
 * @brief Issue an asynchronous 1D iDMA transfer.
 *
 * Stamps `event` with the id needed to later wait for its completion via mg_idma_wait().
 * The event id is the real hardware-issued job id, returned by the NEXT_ID read that launches
 * the transfer. Each direction queues its jobs in hardware (depth 16): if that queue is full, the
 * launch stalls until a slot frees.
 *
 * @param[in]  mode      Unused here; kept for symmetry with mg_idma_wait().
 * @param[in]  dir       Direction: 0 = AXI to OBI (L2 to L1), 1 = OBI to AXI (L1 to L2).
 * @param[in]  axi_addr  AXI (L2 / remote) address of the first byte.
 * @param[in]  obi_addr  OBI (local L1) address of the first byte.
 * @param[in]  len       Number of bytes to transfer.
 * @param[out] event     Event stamped with the transfer's job id.
 * @param[in]  callback  Callback run by mg_idma_wait() on completion; NULL for none.
 */
extern void mg_idma_memcpy_1d(eu_wait_mode_t mode,
                              uint8_t dir,
                              uint32_t axi_addr,
                              uint32_t obi_addr,
                              uint32_t len,
                              mg_event_t *event,
                              mg_event_callback_t callback);

/**
 * @brief Issue an asynchronous 2D iDMA transfer.
 *
 * Stamps `event` with the id needed to later wait for its completion via mg_idma_wait().
 * Queued in hardware like mg_idma_memcpy_1d(). Copies `reps` blocks of `len` bytes; the AXI
 * address advances by `std` bytes after each block, the OBI address by `len` (see
 * idma_memcpy_2d()).
 *
 * @param[in]  mode      Unused here; kept for symmetry with mg_idma_wait().
 * @param[in]  dir       Direction: 0 = AXI to OBI (L2 to L1), 1 = OBI to AXI (L1 to L2).
 * @param[in]  axi_addr  AXI (L2 / remote) address of the first block.
 * @param[in]  obi_addr  OBI (local L1) address of the first block.
 * @param[in]  len       Bytes per contiguous block.
 * @param[in]  std       AXI-side stride in bytes between block starts (len + gap).
 * @param[in]  reps      Number of blocks.
 * @param[out] event     Event stamped with the transfer's job id.
 * @param[in]  callback  Callback run by mg_idma_wait() on completion; NULL for none.
 */
extern void mg_idma_memcpy_2d(eu_wait_mode_t mode,
                              uint8_t dir,
                              uint32_t axi_addr,
                              uint32_t obi_addr,
                              uint32_t len,
                              uint32_t std,
                              uint32_t reps,
                              mg_event_t *event,
                              mg_event_callback_t callback);

/**
 * @brief Issue an asynchronous 2D iDMA transfer with a stride on both sides.
 *
 * As mg_idma_memcpy_2d(), but after each block of `len` bytes the AXI address advances by
 * `axi_std` and the L1 address by `obi_std`, e.g. rows loaded into an L1 buffer with wider rows
 * (zero padding around them).
 *
 * @param[in]  mode      Unused here; kept for symmetry with mg_idma_wait().
 * @param[in]  dir       Direction: 0 = AXI to OBI (L2 to L1), 1 = OBI to AXI (L1 to L2).
 * @param[in]  axi_addr  AXI (L2 / remote) address of the first block.
 * @param[in]  obi_addr  OBI (local L1) address of the first block.
 * @param[in]  len       Bytes per contiguous block.
 * @param[in]  axi_std   AXI-side stride in bytes between block starts.
 * @param[in]  obi_std   OBI-side stride in bytes between block starts.
 * @param[in]  reps      Number of blocks.
 * @param[out] event     Event stamped with the transfer's job id.
 * @param[in]  callback  Callback run by mg_idma_wait() on completion; NULL for none.
 */
extern void mg_idma_memcpy_2d_strided(eu_wait_mode_t mode,
                                      uint8_t dir,
                                      uint32_t axi_addr,
                                      uint32_t obi_addr,
                                      uint32_t len,
                                      uint32_t axi_std,
                                      uint32_t obi_std,
                                      uint32_t reps,
                                      mg_event_t *event,
                                      mg_event_callback_t callback);

/**
 * @brief Multicast an L1 block to every other tile of this tile's mesh row.
 *
 * Native row multicast: copy `len` bytes from this tile's L1 at `obi_addr` to the same L1 offset
 * as `dst_addr` (an address in this tile's L1) on every other tile of this tile's row. Each
 * contiguous run of destination tiles (before and after this tile) is one 2D iDMA job reading
 * the source with stride 0 and writing with the L1 stride between the tiles, so the bursts
 * towards successive tiles overlap in the NoC instead of each unicast paying the full pipeline
 * fill. Same-direction jobs complete in order, so waiting on `event` waits for all of them.
 *
 * @param[in]  mode      Unused here; kept for symmetry with mg_idma_wait().
 * @param[in]  dir       Ignored: the transfer is always L1 -> remote L1 (pass 1, and wait on
 *                       direction 1).
 * @param[in]  dst_addr  Destination, given as an address in this tile's L1; the same offset is
 *                       written in every destination tile's L1.
 * @param[in]  obi_addr  Source address in this tile's L1.
 * @param[in]  len       Number of bytes to copy to each tile.
 * @param[out] event     Event stamped with the id of the last job issued. Left untouched if no
 *                       job is issued (single-tile row).
 * @param[in]  callback  Callback run by mg_idma_wait() on completion; NULL for none.
 */
extern void mg_idma_mcast_row(eu_wait_mode_t mode,
                              uint8_t dir,
                              uint32_t dst_addr,
                              uint32_t obi_addr,
                              uint32_t len,
                              mg_event_t *event,
                              mg_event_callback_t callback);

/**
 * @brief Multicast an L1 block to every other tile of this tile's mesh column.
 *
 * Column counterpart of mg_idma_mcast_row(); see it for the mechanism and the meaning of the
 * arguments.
 *
 * @param[in]  mode      Unused here; kept for symmetry with mg_idma_wait().
 * @param[in]  dir       Ignored: the transfer is always L1 -> remote L1 (pass 1, and wait on
 *                       direction 1).
 * @param[in]  dst_addr  Destination, given as an address in this tile's L1; the same offset is
 *                       written in every destination tile's L1.
 * @param[in]  obi_addr  Source address in this tile's L1.
 * @param[in]  len       Number of bytes to copy to each tile.
 * @param[out] event     Event stamped with the id of the last job issued. Left untouched if no
 *                       job is issued (single-tile column).
 * @param[in]  callback  Callback run by mg_idma_wait() on completion; NULL for none.
 */
extern void mg_idma_mcast_col(eu_wait_mode_t mode,
                              uint8_t dir,
                              uint32_t dst_addr,
                              uint32_t obi_addr,
                              uint32_t len,
                              mg_event_t *event,
                              mg_event_callback_t callback);

/**
 * @brief Wait for an iDMA event to complete, then run its callback.
 *
 * Blocks (per `mode`) until `event` (as produced by mg_idma_memcpy_1d/2d for direction `dir`)
 * has completed, then runs its callback if set.
 *
 * iDMA transfers on the same direction complete strictly in issue order, so the transfer is
 * done once the channel's DONE_ID (the id of the last completed job) has caught up with
 * `event`'s id. That may hold immediately, if the transfer already completed while waiting on a
 * later event; otherwise this sleeps on the direction's completion event and reads DONE_ID
 * again. Completions are counted only from DONE_ID, never from the pulses: a pulse left latched
 * by a transfer already counted would otherwise count one still running. A stale pulse only
 * costs one more read, and a completion between the read and the sleep leaves its pulse
 * latched, so it is not lost.
 *
 * Defined here as a static inline (rather than out-of-line in mg_idma.c) so it folds into its
 * call sites under -O/-flto.
 *
 * @param[in] dir    Direction the transfer was issued on (0 = L2 -> L1, 1 = L1 -> L2).
 * @param[in] mode   Event Unit wait mode used while the transfer is pending (WFE or POLLING).
 * @param[in] event  Event returned by the launch call; its callback is run on completion.
 */
static inline __ALWAYS_INLINE_ void
mg_idma_wait(uint8_t dir, eu_wait_mode_t mode, mg_event_t *event)
{
    uint32_t target = (uint32_t)event->id;

    // DONE_ID and the job ids wrap at 32 bits: compared modulo 2^32 (see mg_seq_ge32())
    while (!mg_seq_ge32(*(volatile uint32_t *)IDMA_DONE_ID_ADDR(dir, 0), target)) {
        if (dir) {
            eu32_idma_wait_o2a(mode);
        } else {
            eu32_idma_wait_a2o(mode);
        }
    }

    mg_event_trigger(event);
}
