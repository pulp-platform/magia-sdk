/*
 * Copyright (C) 2026 ETH Zurich and University of Bologna and ChipsIT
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
 * Authors: Carlotta Chiarini (chips-it)
 * Alberto Dequino <alberto.dequino@unibo.it>
 *
 * MAGIA Collectives - Generic utilities for FlooNoC collective functionalities
 */

#ifndef COLLECTIVE_UTILS_H
#define COLLECTIVE_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"

static inline void floo_set_collective_mask(uint32_t collective_mask)
{
    mmio32(COLLECTIVE_MASK_OFFSET) = collective_mask;
}

static inline void floo_set_collective_op(uint32_t collective_op)
{
    mmio32(COLLECTIVE_OP_OFFSET) = collective_op;
}

/*
 * Narrow collectives: a collective write goes to the page of the narrow
 * collectives of a tile, get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off,
 * with the mask and the op of the Collective ctrl. The NoC delivers it to
 * every tile of the group, each in its own L1 at
 * get_l1_base(own tile) + NARROW_COLL_L1_OFFSET + off. off is below
 * NARROW_COLL_SIZE (4 KiB): only that part of the L1 is reachable by a
 * narrow collective. The page is for collectives only: never read it, read
 * the data in the L1.
 */

/**
 * Broadcast word on a single row
 *
 * @param collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param tile Tile whose page is written (the row of the group)
 * @param off Offset in the page
 */
static inline void floo_narrow_mcast_row(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * Broadcast word on a single column
 *
 * @param collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param tile Tile whose page is written (the column of the group)
 * @param off Offset in the page
 */
static inline void floo_narrow_mcast_column(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * Broadcast word on the entire mesh
 *
 * @param collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param tile Tile whose page is written
 * @param off Offset in the page
 */
static inline void floo_narrow_mcast_mesh(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(MESH_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * Syncronization on single row
 *
 * @param collective_word Tile-local word participating in the collective AND operation
 * @param tile Destination tile (its page is written; the result lands in its L1)
 * @param off Offset in the page
 */
static inline void floo_narrow_sync_row(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * Syncronization on single column
 *
 * @param collective_word Tile-local word participating in the collective AND operation
 * @param tile Destination tile (its page is written; the result lands in its L1)
 * @param off Offset in the page
 */
static inline void floo_narrow_sync_column(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * Syncronization on entire mesh
 *
 * @param collective_word Tile-local word participating in the collective AND operation
 * @param tile Destination tile (its page is written; the result lands in its L1)
 * @param off Offset in the page
 */
static inline void floo_narrow_sync_mesh(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(MESH_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

#endif