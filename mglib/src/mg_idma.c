// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Conti <f.conti@unibo.it>

/**
 * @file
 * @brief mglib iDMA wrappers: launch transfers through the iDMA HAL and stamp the events.
 *
 * The id returned by the HAL launch is the hardware job id (NEXT_ID); a full hardware job queue
 * stalls the launch itself, so no software backpressure is needed here. mg_idma_wait() lives in
 * mg_idma.h as a static inline.
 */

#include <stdint.h>
#include "mg_idma.h"
#include "addr_map/tile_addr_map.h"

// Launch a 1D transfer with idma_memcpy_1d() and stamp `event` with its job id.
void mg_idma_memcpy_1d(eu_wait_mode_t mode,
                       uint8_t dir,
                       uint32_t axi_addr,
                       uint32_t obi_addr,
                       uint32_t len,
                       mg_event_t *event,
                       mg_event_callback_t callback)
{
    (void)mode;
    mg_event_init(event, idma_memcpy_1d(dir, axi_addr, obi_addr, len), callback);
}

// Launch a 2D transfer with idma_memcpy_2d() and stamp `event` with its job id.
void mg_idma_memcpy_2d(eu_wait_mode_t mode,
                       uint8_t dir,
                       uint32_t axi_addr,
                       uint32_t obi_addr,
                       uint32_t len,
                       uint32_t std,
                       uint32_t reps,
                       mg_event_t *event,
                       mg_event_callback_t callback)
{
    (void)mode;
    mg_event_init(event, idma_memcpy_2d(dir, axi_addr, obi_addr, len, std, reps), callback);
}

/*
 * Launch a two-stride 2D transfer with idma_memcpy_2d_strided() and stamp `event` with
 * its job id.
 */
void mg_idma_memcpy_2d_strided(eu_wait_mode_t mode,
                               uint8_t dir,
                               uint32_t axi_addr,
                               uint32_t obi_addr,
                               uint32_t len,
                               uint32_t axi_std,
                               uint32_t obi_std,
                               uint32_t reps,
                               mg_event_t *event,
                               mg_event_callback_t callback)
{
    (void)mode;
    mg_event_init(event,
                  idma_memcpy_2d_strided(dir, axi_addr, obi_addr, len, axi_std, obi_std, reps),
                  callback);
}

/**
 * @brief Push one L1 block to all tiles of a row or column except this one.
 *
 * Pushes the block to the `n` tiles (of this tile's row or column) at mesh positions 0..n-1
 * except `me`, which are `tile_std` bytes of L1 apart starting at `first`: one 2D L1 -> remote
 * job (source stride 0) for the tiles before `me` and one for those after it. `event` ends up
 * holding the id of the last job issued, and is left untouched if neither job is issued.
 *
 * @param[in]  mode      Unused.
 * @param[in]  first     Destination address in the tile at position 0.
 * @param[in]  tile_std  Distance in bytes between the destination addresses of adjacent tiles.
 * @param[in]  me        Position of this tile in the row / column (skipped).
 * @param[in]  n         Number of tiles in the row / column.
 * @param[in]  obi_addr  Source address in this tile's L1.
 * @param[in]  len       Bytes to copy to each tile.
 * @param[out] event     Event stamped with the last issued job id.
 * @param[in]  callback  Callback stored in `event`.
 */
static void mg_idma_mcast(eu_wait_mode_t mode,
                          uint32_t first,
                          uint32_t tile_std,
                          uint32_t me,
                          uint32_t n,
                          uint32_t obi_addr,
                          uint32_t len,
                          mg_event_t *event,
                          mg_event_callback_t callback)
{
    (void)mode;
    if (me > 0) {
        mg_event_init(
            event, idma_memcpy_2d_strided(1, first, obi_addr, len, tile_std, 0, me), callback);
    }
    if (me + 1 < n) {
        mg_event_init(event,
                      idma_memcpy_2d_strided(
                          1, first + (me + 1) * tile_std, obi_addr, len, tile_std, 0, n - me - 1),
                      callback);
    }
}

/**
 * @brief Read the `mhartid` CSR (the global tile id of this core).
 *
 * @return The hart id.
 */
static inline __ALWAYS_INLINE_ uint32_t mg_idma_hartid(void)
{
    uint32_t hartid;
    asm volatile("csrr %0, mhartid" : "=r"(hartid));
    return hartid;
}

/*
 * Row multicast: compute the row's destination addresses and call mg_idma_mcast().
 *
 * The destination offset is `dst_addr` relative to this tile's L1 base; the stride is the L1
 * distance between tiles (0, y) and (1, y).
 */
void mg_idma_mcast_row(eu_wait_mode_t mode,
                       uint8_t dir,
                       uint32_t dst_addr,
                       uint32_t obi_addr,
                       uint32_t len,
                       mg_event_t *event,
                       mg_event_callback_t callback)
{
    (void)dir;
    uint32_t hartid = mg_idma_hartid();
    uint32_t y = GET_Y_ID(hartid), x = GET_X_ID(hartid);
    uint32_t off   = dst_addr - (L1_BASE + hartid * L1_TILE_OFFSET);
    uint32_t first = L1_BASE + GET_ID(y, 0) * L1_TILE_OFFSET + off;
    uint32_t std   = (GET_ID(y, 1) - GET_ID(y, 0)) * L1_TILE_OFFSET;
    mg_idma_mcast(mode, first, std, x, MESH_X_TILES, obi_addr, len, event, callback);
}

/*
 * Column multicast: compute the column's destination addresses and call mg_idma_mcast().
 *
 * The destination offset is `dst_addr` relative to this tile's L1 base; the stride is the L1
 * distance between tiles (0, x) and (1, x).
 */
void mg_idma_mcast_col(eu_wait_mode_t mode,
                       uint8_t dir,
                       uint32_t dst_addr,
                       uint32_t obi_addr,
                       uint32_t len,
                       mg_event_t *event,
                       mg_event_callback_t callback)
{
    (void)dir;
    uint32_t hartid = mg_idma_hartid();
    uint32_t y = GET_Y_ID(hartid), x = GET_X_ID(hartid);
    uint32_t off   = dst_addr - (L1_BASE + hartid * L1_TILE_OFFSET);
    uint32_t first = L1_BASE + GET_ID(0, x) * L1_TILE_OFFSET + off;
    uint32_t std   = (GET_ID(1, x) - GET_ID(0, x)) * L1_TILE_OFFSET;
    mg_idma_mcast(mode, first, std, y, MESH_Y_TILES, obi_addr, len, event, callback);
}

// mg_idma_wait() is defined as a static inline in mg_idma.h so it folds into
// its call sites (removing the call/return and the one-time cold I-cache miss,
// and letting constant-propagation drop the callback tail where it is NULL).
