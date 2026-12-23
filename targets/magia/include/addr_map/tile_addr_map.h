/*
 * Copyright (C) 2025 ETH Zurich and University of Bologna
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
 * Authors: Victor Isachi <victor.isachi@unibo.it>
 * Alberto Dequino <alberto.dequino@unibo.it>
 * Luca Balboni <luca.balboni10@studio.unibo.it>
 *
 * MAGIA Tile Address Map
 */

/**
 * @file
 * @brief MAGIA tile address map: L1 geometry, peripheral windows, memory regions and IDs.
 *
 * Defines the tile-local MMIO windows of the accelerators/peripherals (RedMulE, iDMA,
 * FractalSync, Event Unit, Spatz and PULP control, collective control, cluster Event Unit),
 * the stack / L1 / L2 regions, the hart-id and mesh-coordinate helpers, the PULP cluster
 * hart-id mapping and the Event Unit register map. The mesh size (MESH_X_TILES, MESH_Y_TILES)
 * and PULP_CORE_COUNT come from the auto-generated tile_config.h included below; when
 * PULP_CLUSTER is defined, PULP_CORE_COUNT must be in [1, PULP_STACK_MAX_CORES].
 */

#ifndef _TILE_ADDR_MAP_INCLUDE_GUARD_
#define _TILE_ADDR_MAP_INCLUDE_GUARD_

/** @name L1 memory geometry
 *  @{ */
#define NUM_L1_BANKS                (32)   ///< Number of L1 memory banks.
#define WORDS_BANK                  (8192) ///< Words per L1 bank.
#define BITS_WORD                   (32)   ///< Bits per word.
#define BITS_BYTE                   (8)    ///< Bits per byte.
/** @} */

/** @name iDMA per-direction register bases
 *  @{ */
#define IDMA_BASE_AXI2OBI           (IDMA_BASE)         ///< iDMA AXI->OBI: direction=0, L2 to L1.
#define IDMA_BASE_OBI2AXI           (IDMA_BASE + 0x200) ///< iDMA OBI->AXI: direction=1, L1 to L2.
/** @} */

/** @name Tile-local peripheral windows (inclusive base / end addresses)
 *  @{ */
#define REDMULE_BASE                (0x00000100) ///< RedMulE register window base.
#define REDMULE_END                 (0x000001FF) ///< RedMulE register window end.
#define IDMA_BASE                   (0x00000200) ///< iDMA register window base (both directions).
#define IDMA_END                    (0x000005FF) ///< iDMA register window end.
#define FSYNC_BASE                  (0x00000600) ///< FractalSync register window base.
#define FSYNC_END                   (0x000006FF) ///< FractalSync register window end.
#define EU_BASE                     (0x00000700) ///< Event Unit register window base.
#define EU_END                      (0x000016FF) ///< Event Unit register window end.
#define SPATZ_CTRL_BASE             (0x00001700) ///< Spatz control register window base.
#define SPATZ_CTRL_END              (0x0000173F) ///< Spatz control register window end.
#define PULP_CTRL_BASE              (0x00001740) ///< PULP cluster control window base.
#define PULP_CTRL_END               (0x000017BF) ///< PULP cluster control window end.
#define HCI_ARB_CTRL_BASE           (0x000017C0) ///< HCI arbiter control window base.
#define HCI_ARB_CTRL_END            (0x000017FF) ///< HCI arbiter control window end.
#define COLLECTIVE_CTRL_BASE        (0x00001800) ///< FlooNoC collective control window base.
#define COLLECTIVE_CTRL_END         (0x000018FF) ///< FlooNoC collective control window end.
#define CLUSTER_EU_DIRECT_BASE      (0x00001900) ///< PULP cluster Event Unit (direct) base.
#define CLUSTER_EU_DIRECT_END       (0x000028FF) ///< PULP cluster Event Unit (direct) end.
#define CLUSTER_EU_BASE             (0x00002900) ///< PULP cluster Event Unit window base.
#define CLUSTER_EU_END              (0x000038FF) ///< PULP cluster Event Unit window end.
/** @} */

/** @brief Address offset added to a destination offset to issue a FlooNoC collective access. */
#define COLLECTIVE_ADDR_OFFSET      (0xB0000000)

// PULP hart ID helpers
/**
 * @brief Global PULP core index (across all tiles) of a PULP hart.
 * @param mhartid Hart id (mhartid CSR) of a PULP core.
 */
#define GET_PULP_GLOBAL_ID(mhartid) ((mhartid) - PULP_HARTID_BASE)
/**
 * @brief Index of a PULP hart within its tile's cluster (0 .. NUM_PULP_CORES-1).
 * @param mhartid Hart id (mhartid CSR) of a PULP core.
 */
#define GET_PULP_LOCAL_ID(mhartid)  (GET_PULP_GLOBAL_ID(mhartid) % NUM_PULP_CORES)
/**
 * @brief Tile index that a PULP hart belongs to.
 * @param mhartid Hart id (mhartid CSR) of a PULP core.
 */
#define GET_PULP_TILE_ID(mhartid)   (GET_PULP_GLOBAL_ID(mhartid) / NUM_PULP_CORES)
/** @name Tile memory regions and special addresses
 *  @{ */
#define RESERVED_START              (0x00003900) ///< Start of the reserved region (STR/SYNC).
#define RESERVED_END                (0x0000FFFF) ///< End of the reserved region.
#define STACK_START                 (0x00010000) ///< Start of the stack region.
#define STACK_END                   (0x0001FFFF) ///< End of the stack region.
#define L1_BASE                     (0x00020000) ///< Base of tile 0's L1 data region.
/** @brief L1 data region extent: offset of its last byte from L1_BASE (size - 1). */
#define L1_SIZE                     (0x000DFFFF)
#define L1_TILE_OFFSET              (0x00100000) ///< Address stride between tiles' L1 regions.
#define L2_BASE                     (0xCC000000) ///< Base address of L2 memory.
#define TEST_END_ADDR               (0xCCFF0000) ///< Test-end (exit) address.
#define PRINT_ADDR                  (0xFFFF0004) ///< Memory-mapped print port (one char/write).
#define MHARTID_OFFSET              (0x00100000) ///< Hart-id address offset (= L1_TILE_OFFSET).
/** @} */
#include "tile_config.h"

// PULP cluster configuration
#define PULP_STACK_SLICE_SIZE (0x800) ///< PULP stack slice: 2 KB per hart.
#define PULP_STACK_MAX_CORES  (16)    ///< Maximum PULP cores per cluster.

// PULP hart ID mapping (CV32 tiles occupy [0, NUM_HARTS), Spatz [NUM_HARTS, 2*NUM_HARTS), PULP
// starts after)
#define NUM_PULP_CORES        (PULP_CORE_COUNT)            ///< PULP cores per tile cluster.
#define PULP_HARTID_BASE      (2 * NUM_HARTS)              ///< First PULP hart id.
#define TOTAL_PULP_HARTS      (NUM_HARTS * NUM_PULP_CORES) ///< PULP harts across the mesh.

#if ((PULP_CORE_COUNT < 1) || (PULP_CORE_COUNT > PULP_STACK_MAX_CORES))
#ifdef PULP_CLUSTER
#error "PULP_CORE_COUNT must be between 1 and 16"
#endif
#endif

/** @brief Number of tiles (CV32 harts) in the mesh. */
#define NUM_HARTS                         (MESH_X_TILES * MESH_Y_TILES)

/** @name Reserved-region sub-areas
 *  @{ */
#define STR_OFFSET                        (0x00000000) ///< STR area offset in reserved region.
#define STR_BASE                          (RESERVED_START + STR_OFFSET) ///< STR area base.
#define SYNC_OFFSET                       (0x0000F000) ///< SYNC area offset in reserved region.
#define SYNC_BASE                         (RESERVED_START + SYNC_OFFSET) ///< SYNC area base.
#define SYNC_EN                           (SYNC_BASE + 0x4)              ///< SYNC_BASE + 0x4.
/** @} */

/**
 * @brief X coordinate of a tile in the mesh, computed as `mhartid % MESH_Y_TILES`.
 * @param mhartid Tile hart id.
 */
#define GET_X_ID(mhartid)                 ((mhartid) % MESH_Y_TILES)
/**
 * @brief Y coordinate of a tile in the mesh, computed as `mhartid / MESH_Y_TILES`.
 * @param mhartid Tile hart id.
 */
#define GET_Y_ID(mhartid)                 ((mhartid) / MESH_Y_TILES)
/**
 * @brief Tile hart id from mesh coordinates (inverse of GET_X_ID() / GET_Y_ID()).
 * @param y_id Y coordinate of the tile.
 * @param x_id X coordinate of the tile.
 */
#define GET_ID(y_id, x_id)                (((y_id) * MESH_Y_TILES) + (x_id))

//=============================================================================
// Event Unit Register Map - Base addresses and offsets
//=============================================================================

// Core Event Unit registers - Main control and status
/** @brief R/W: Event mask (enables event lines). */
#define EU_CORE_MASK                      (EU_BASE + 0x00)
#define EU_CORE_MASK_AND                  (EU_BASE + 0x04) ///< W: Clear bits in mask.
#define EU_CORE_MASK_OR                   (EU_BASE + 0x08) ///< W: Set bits in mask.
#define EU_CORE_IRQ_MASK                  (EU_BASE + 0x0C) ///< R/W: IRQ event mask.
#define EU_CORE_IRQ_MASK_AND              (EU_BASE + 0x10) ///< W: Clear IRQ mask bits.
#define EU_CORE_IRQ_MASK_OR               (EU_BASE + 0x14) ///< W: Set IRQ mask bits.
#define EU_CORE_STATUS                    (EU_BASE + 0x18) ///< R: Core clock status.
#define EU_CORE_BUFFER                    (EU_BASE + 0x1C) ///< R: Event buffer.
#define EU_CORE_BUFFER_MASKED             (EU_BASE + 0x20) ///< R: Buffer with mask applied.
#define EU_CORE_BUFFER_IRQ_MASKED         (EU_BASE + 0x24) ///< R: Buffer with IRQ mask.
#define EU_CORE_BUFFER_CLEAR              (EU_BASE + 0x28) ///< W: Clear received events.
#define EU_CORE_SW_EVENTS_MASK            (EU_BASE + 0x2C) ///< R/W: SW event target mask.
#define EU_CORE_SW_EVENTS_MASK_AND        (EU_BASE + 0x30) ///< W: Clear SW target bits.
#define EU_CORE_SW_EVENTS_MASK_OR         (EU_BASE + 0x34) ///< W: Set SW target bits.

// Core Event Unit wait registers - Sleep functionality
#define EU_CORE_EVENT_WAIT                (EU_BASE + 0x38) ///< R: Sleep until event.
#define EU_CORE_EVENT_WAIT_CLEAR          (EU_BASE + 0x3C) ///< R: Sleep + clear buffer.

// Hardware barrier registers (0x20 * barr_id offset)
#define HW_BARR_TRIGGER_MASK              (EU_BASE + 0x400) ///< R/W: Barrier trigger mask.
#define HW_BARR_STATUS                    (EU_BASE + 0x404) ///< R: Barrier status.
#define HW_BARR_TARGET_MASK               (EU_BASE + 0x40C) ///< R/W: Barrier target mask.
#define HW_BARR_TRIGGER                   (EU_BASE + 0x410) ///< W: Manual barrier trigger.
#define HW_BARR_TRIGGER_SELF              (EU_BASE + 0x414) ///< R: Automatic trigger.
#define HW_BARR_TRIGGER_WAIT              (EU_BASE + 0x418) ///< R: Trigger + sleep.
#define HW_BARR_TRIGGER_WAIT_CLEAR        (EU_BASE + 0x41C) ///< R: Trigger + sleep + clear.

// Software event trigger registers (0x04 * sw_event_id offset)
#define EU_CORE_TRIGG_SW_EVENT            (EU_BASE + 0x600) ///< W: Generate SW event.
#define EU_CORE_TRIGG_SW_EVENT_WAIT       (EU_BASE + 0x640) ///< R: Generate event + sleep.
/** @brief R: Generate event + sleep + clear. */
#define EU_CORE_TRIGG_SW_EVENT_WAIT_CLEAR (EU_BASE + 0x680)

// SoC event FIFO register
#define EU_CORE_CURRENT_EVENT             (EU_BASE + 0x700) ///< R: SoC event FIFO.

// Hardware mutex registers (0x04 * mutex_id offset)
#define EU_CORE_HW_MUTEX                  (EU_BASE + 0x0C0) ///< R/W: HW mutex management.

//=============================================================================
// Collective Register Map - Base addresses and offsets
//=============================================================================
/** @brief Collective mask register (address; see floo_set_collective_mask()). */
#define COLLECTIVE_MASK_OFFSET            (COLLECTIVE_CTRL_BASE + 0x00)
/** @brief Collective opcode register (address; see floo_set_collective_op()). */
#define COLLECTIVE_OP_OFFSET              (COLLECTIVE_CTRL_BASE + 0x04)

//=======================================================================
// Software amo barriers (initialized in runtime atm...)
//=======================================================================

/** @name Software (AMO) barrier counters, see utils/barrier_utils.h
 *  Reserved at the top of every tile's L1 (the L1 is the only tile memory other tiles can access;
 *  the reserved and stack regions are private to each tile). The L1 allocator stops below it
 *  (L1_TILE_END). Initialized by amo_barrier_init(): from crt0 with amo_barrier=1
 * (barrier_utils.h).
 *  @{ */
#define AMO_BARRIER_IDS                   (32)             ///< Number of barrier ids.
#define AMO_BARRIER_SLOTS (AMO_BARRIER_IDS * MAX_SYNC_LVL) ///< One counter per (id, level).
#define AMO_BARRIER_SIZE                                                                           \
    (2 * AMO_BARRIER_SLOTS * 4) ///< Forward + wakeup counters, 32-bit each, in bytes.
#define L1_BARRIER_OFFSET                                                                          \
    (L1_SIZE + 1 - AMO_BARRIER_SIZE) ///< Offset of the counters from a tile's L1 base.
#define L1_FORWARD_BARRIER                                                                         \
    (L1_BASE + L1_BARRIER_OFFSET) ///< Tile 0's forward counters; add `hartid * L1_TILE_OFFSET` for
                                  ///< another tile.
#define L1_WAKEUP_BARRIER                                                                          \
    (L1_FORWARD_BARRIER +                                                                          \
     AMO_BARRIER_SLOTS *                                                                           \
         4) ///< Tile 0's wakeup counters; add `hartid * L1_TILE_OFFSET` for another tile.
/** @} */

/** @name FlooNoC barrier words, see utils/mesh_sync.h
 *  Reserved in every tile's L1, right below the AMO barrier counters: the address of the
 *  floo_narrow_barrier_*() calls of mesh_sync_global/row/col(). Overwritten by every barrier, no
 *  initialization needed. The L1 allocator stops below them (L1_TILE_END).
 *  @{ */
#define NOC_BARRIER_SIZE (16) ///< Mesh, row and column word, plus one spare, in bytes.
#define L1_NOC_BARRIER_OFFSET                                                                      \
    (L1_BARRIER_OFFSET - NOC_BARRIER_SIZE) ///< Offset of the words from a tile's L1 base.
#define NOC_BARRIER_MESH (0x0)             ///< Offset of the mesh barrier word.
#define NOC_BARRIER_ROW  (0x4)             ///< Offset of the row barrier word.
#define NOC_BARRIER_COL  (0x8)             ///< Offset of the column barrier word.
/** @} */
#endif // _TILE_ADDR_MAP_INCLUDE_GUARD_
