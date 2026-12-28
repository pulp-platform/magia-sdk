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
 * whole mesh, and integer reductions over a row or a column. Each operation programs the
 * collective mask (ROW_MASK / COLUMN_MASK / MESH_MASK) and opcode (MULTICAST / LSBAND / INT_*)
 * registers, then stores the word to COLLECTIVE_ADDR_OFFSET + addr_offset.
 *
 * The hardware cannot reduce over the whole mesh in one operation: reduce over the columns, then
 * over the row of the results (see tests/magia/mesh/noc/narrow_reduce).
 *
 * floo_narrow_barrier_row/column/mesh() turn the AND-synchronization into a barrier: the write
 * response of a synchronization store reaches each sender only once every tile of the group has
 * stored, so a fence after the store holds each tile until the whole group has arrived.
 *
 * The register and mask macros come from addr_map/tile_addr_map.h and regs/tile_ctrl.h, which this
 * header does not include itself (include tile.h).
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
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_mcast_row(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
}

/**
 * @brief Broadcast word on a single column (COLUMN_MASK, MULTICAST).
 *
 * @param[in] collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_mcast_column(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
}

/**
 * @brief Broadcast word on the entire mesh (MESH_MASK, MULTICAST).
 *
 * @param[in] collective_word 32-bit word broadcasted to all the tiles in the comm_group
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_mcast_mesh(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(MESH_MASK);
    floo_set_collective_op(MULTICAST);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
}

/**
 * @brief Synchronization on single row (ROW_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_sync_row(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * @brief Synchronization on single column (COLUMN_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_sync_column(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * @brief Synchronization on entire mesh (MESH_MASK, LSBAND).
 *
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local word participating in the collective AND operation
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET)
 */
static inline void floo_narrow_sync_mesh(uint32_t collective_word, uint32_t addr_offset)
{
    floo_set_collective_mask(MESH_MASK);
    floo_set_collective_op(LSBAND);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * @brief Reduction on a single row (ROW_MASK, reduce_op).
 *
 * Every tile of the destination tile's row calls this with the same addr_offset and reduce_op;
 * the routers combine the words on their way, and a single word, the result, is written at
 * addr_offset. There is no completion notification: the destination tile must know when the
 * result has arrived, e.g. by polling a word it previously set to a value the result cannot take.
 * Followed by a compiler memory barrier.
 *
 * @param[in] collective_word Tile-local 32-bit operand of the reduction
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET): the
 *                            address of the result in the destination tile's L1
 * @param[in] reduce_op       Reduction opcode: INT_ADD, INT_MUL, INT_MINS, INT_MINU, INT_MAXS or
 *                            INT_MAXU (32-bit integers). The FP_* opcodes are disabled in the
 *                            current RTL configuration.
 */
static inline void
floo_narrow_reduce_row(uint32_t collective_word, uint32_t addr_offset, uint32_t reduce_op)
{
    floo_set_collective_mask(ROW_MASK);
    floo_set_collective_op(reduce_op);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * @brief Reduction on a single column (COLUMN_MASK, reduce_op).
 *
 * Same as floo_narrow_reduce_row(), over the destination tile's column.
 *
 * @param[in] collective_word Tile-local 32-bit operand of the reduction
 * @param[in] addr_offset     Destination address offset (added to COLLECTIVE_ADDR_OFFSET): the
 *                            address of the result in the destination tile's L1
 * @param[in] reduce_op       Reduction opcode, see floo_narrow_reduce_row()
 */
static inline void
floo_narrow_reduce_column(uint32_t collective_word, uint32_t addr_offset, uint32_t reduce_op)
{
    floo_set_collective_mask(COLUMN_MASK);
    floo_set_collective_op(reduce_op);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = collective_word;
    // Compiler barrier
    asm volatile("" ::: "memory");
}

/**
 * @brief Issue an AND-synchronization store and wait for the whole group (internal helper).
 *
 * The first fence completes the tile's earlier memory accesses, so that what a tile wrote before
 * the barrier is visible to the others after it. The second fence waits for the write response of
 * the synchronization store, which the NoC returns only once every tile of the group has stored.
 */
static inline void floo_narrow_barrier(uint32_t collective_mask, uint32_t addr_offset)
{
    asm volatile("fence rw, rw" ::: "memory");
    floo_set_collective_mask(collective_mask);
    floo_set_collective_op(LSBAND);
    mmio32(COLLECTIVE_ADDR_OFFSET + addr_offset) = 1;
    asm volatile("fence rw, rw" ::: "memory");
}

/**
 * @brief Barrier on a single row, over the narrow NoC (ROW_MASK, LSBAND, then fence).
 *
 * Every tile of the row calls it with the same addr_offset; each returns once all the tiles of
 * the row have called it. It also orders memory, like the AMO barriers.
 *
 * The latency grows with the number of hops between the last tile to arrive and the tile holding
 * the word: a tile in the middle of the group is the best choice, a tile at its ends the slowest.
 *
 * @param[in] addr_offset Address of a word in the L1 of a tile of the row (added to
 *                        COLLECTIVE_ADDR_OFFSET), e.g. get_l1_base(GET_ID(y, 0)) + offset. The
 *                        word is overwritten by every barrier: do not keep data there.
 */
static inline void floo_narrow_barrier_row(uint32_t addr_offset)
{
    floo_narrow_barrier(ROW_MASK, addr_offset);
}

/**
 * @brief Barrier on a single column, over the narrow NoC (COLUMN_MASK, LSBAND, then fence).
 *
 * Same as floo_narrow_barrier_row(), over the tiles of a column.
 *
 * @param[in] addr_offset Address of a word in the L1 of a tile of the column (added to
 *                        COLLECTIVE_ADDR_OFFSET), e.g. get_l1_base(GET_ID(0, x)) + offset. The
 *                        word is overwritten by every barrier: do not keep data there.
 */
static inline void floo_narrow_barrier_column(uint32_t addr_offset)
{
    floo_narrow_barrier(COLUMN_MASK, addr_offset);
}

/**
 * @brief Barrier on the entire mesh, over the narrow NoC (MESH_MASK, LSBAND, then fence).
 *
 * Same as floo_narrow_barrier_row(), over every tile of the mesh.
 *
 * @param[in] addr_offset Address of a word in the L1 of any tile (added to
 *                        COLLECTIVE_ADDR_OFFSET), e.g. get_l1_base(0) + offset. The word is
 *                        overwritten by every barrier: do not keep data there.
 */
static inline void floo_narrow_barrier_mesh(uint32_t addr_offset)
{
    floo_narrow_barrier(MESH_MASK, addr_offset);
}

#endif
