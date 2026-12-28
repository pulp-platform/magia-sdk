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

/**
 * @file
 * @brief MAGIA Collectives - Generic utilities for FlooNoC collective functionalities.
 *
 * Narrow (single 32-bit word) multicast and AND-synchronization over a row, a column or the
 * whole mesh. Each operation programs the collective mask (ROW_MASK / COLUMN_MASK / MESH_MASK)
 * and opcode (MULTICAST / LSBAND) registers, then stores the word to the collective page of a
 * tile. Every tile of the group finds it in its own L1, at
 * get_l1_base(own tile) + NARROW_COLL_L1_OFFSET + off. The page is never read. The register and mask macros come from
 * addr_map/tile_addr_map.h and regs/tile_ctrl.h, which this header does not include itself
 * (include tile.h).
 */

#ifndef COLLECTIVE_UTILS_H
#define COLLECTIVE_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"

/**
 * @brief Program the collective mask register (COLLECTIVE_MASK_OFFSET).
 *
 * @param[in] collective_mask Mask selecting the communication group, e.g. ROW_MASK,
 *                            COLUMN_MASK or MESH_MASK.
 */
static inline void floo_set_collective_mask(uint32_t collective_mask)
{
    mmio32(COLLECTIVE_MASK_OFFSET) = collective_mask;
}

/**
 * @brief Program the collective opcode register (COLLECTIVE_OP_OFFSET).
 *
 * @param[in] collective_op Collective opcode, e.g. MULTICAST or LSBAND.
 */
static inline void floo_set_collective_op(uint32_t collective_op)
{
    mmio32(COLLECTIVE_OP_OFFSET) = collective_op;
}

/**
 * @brief Broadcast word on a single row (ROW_MASK, MULTICAST).
 *
 * @param[in] collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param[in] tile            Tile whose page is written, a member of the group
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
 */
static inline void floo_narrow_mcast_row(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * @brief Broadcast word on a single column (COLUMN_MASK, MULTICAST).
 *
 * @param[in] collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param[in] tile            Tile whose page is written, a member of the group
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
 */
static inline void floo_narrow_mcast_column(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * @brief Broadcast word on the entire mesh (MESH_MASK, MULTICAST).
 *
 * @param[in] collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param[in] tile            Tile whose page is written, a member of the group
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
 */
static inline void floo_narrow_mcast_mesh(uint32_t collective_word, uint32_t tile, uint32_t off)
{
    floo_set_collective_mask(MESH_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(get_l1_base(tile) + NARROW_COLL_PAGE_OFFSET + off) = collective_word;
}

/**
 * @brief Synchronization on single row (ROW_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] tile            Destination tile, the result lands in its L1
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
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
 * @brief Synchronization on single column (COLUMN_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] tile            Destination tile, the result lands in its L1
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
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
 * @brief Synchronization on entire mesh (MESH_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] tile            Destination tile, the result lands in its L1
 * @param[in] off             Offset in the page, below NARROW_COLL_SIZE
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