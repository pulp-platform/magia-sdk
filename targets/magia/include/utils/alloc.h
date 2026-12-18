/*
 * Copyright (C) 2023-2026 ETH Zurich and University of Bologna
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
 * Authors: Alberto Dequino <alberto.dequino@unibo.it>
 *
 * MAGIA Attention ISA Utils
 */

/**
 * @file
 * @brief Simple bump allocator for the calling tile's L1 memory.
 *
 * The allocator state (current tail address) is stored in the first word of the tile's L1
 * region (L1_TAIL); allocations start right after it (L1_TAIL_START) and grow towards
 * L1_TILE_END. Allocations are 4-byte aligned and cannot be freed individually; calling
 * l1_alloc_init() again resets the allocator. The tile's L1 base is derived from
 * get_hartid().
 */
#ifndef ALLOC_H_
#define ALLOC_H_

#include "magia_utils.h"
#include <stdbool.h>

#define ALIGNMENT      (4) ///< Allocation alignment in bytes.
/**
 * @brief Round @p addr up to the next multiple of ALIGNMENT.
 * @param addr Address or size to align.
 */
#define ALIGN_4B(addr) (((addr) + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1))

/** @brief Base address of the calling tile's L1 memory. */
#define L1_TILE_BASE   (L1_BASE + (get_hartid() * L1_TILE_OFFSET))
/**
 * @brief Upper bound (L1_TILE_BASE + L1_NOC_BARRIER_OFFSET) accepted for allocations in the
 * tile's L1.
 *
 * The top AMO_BARRIER_SIZE bytes of the L1 hold the software-barrier counters (barrier_utils.h),
 * and the NOC_BARRIER_SIZE bytes below them the FlooNoC barrier words (mesh_sync.h): they are
 * never allocated.
 */
#define L1_TILE_END    (L1_TILE_BASE + L1_NOC_BARRIER_OFFSET)

/** @brief Address of the word holding the allocator's current tail (next free address). */
#define L1_TAIL        (L1_TILE_BASE)
/** @brief First allocatable address: after the 4-byte L1_TAIL word, 4-byte aligned. */
#define L1_TAIL_START                                                                              \
    ALIGN_4B(L1_TILE_BASE + (sizeof(uint32_t))) /* Reserves 4 Bytes for L1_TAIL                    \
                                                 */

/**
 * @brief Initialize (or reset) the L1 allocator of the calling tile.
 *
 * Sets the stored tail to L1_TAIL_START, discarding all previous allocations.
 */
static inline void l1_alloc_init(void)
{
    mmio32(L1_TAIL) = L1_TAIL_START;
}

/**
 * @brief Allocate @p size bytes from the calling tile's L1 memory.
 *
 * Returns the current tail and advances it by @p size rounded up to 4 bytes. There is no
 * free(); use l1_alloc_init() to reset. l1_alloc_init() must have been called first.
 *
 * @param[in] size Number of bytes to allocate.
 * @return Pointer to the allocated block, or NULL if it does not fit before L1_TILE_END
 *         (or if the size computation overflows).
 */
static inline void *l1_alloc(size_t size)
{
    uint32_t current_offset = mmio32(L1_TAIL);
    uint32_t next_offset    = ALIGN_4B(current_offset + size);

    /* check: out-of-memory || overflow (if 'size' is too big) */
    if (next_offset > L1_TILE_END || next_offset < current_offset) {
        return NULL;
    }

    mmio32(L1_TAIL) = next_offset;

    return (void *)(current_offset);
}

#endif /* ALLOG_H_ */