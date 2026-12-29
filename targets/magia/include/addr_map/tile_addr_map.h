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

/**
 * @name MAGIA v4 address map
 *
 * Local region, 0x0000_0000 - 0x001F_FFFF: the same addresses in every tile, reachable only from
 * inside the tile.
 *   - 0x0000_0000 - 0x000E_FFFF: alias of the L1 of the tile (960 KiB)
 *   - 0x000F_0000 - 0x000F_FFFF: private stack (64 KiB)
 *   - 0x0018_0000 - 0x001A_4FFF: private peripherals (below)
 *   - 0x001C_0000 - 0x001C_00FF: Spatz boot ROM
 *
 * Mesh window of tile t, T = MESH_BASE + t * L1_TILE_OFFSET (2 MiB), from every tile:
 *   - T + 0x00_0000 - 0x0E_FFFF: L1
 *   - T + 0x10_0000 - 0x10_0017: tile control (address reserved, no hardware yet)
 *   - T + 0x11_0000 - 0x11_00FF: mailbox
 *   - T + 0x11_1000 - 0x11_1FFF: page of the narrow collectives
 *   - T + 0x12_0000 - 0x12_0FFF: debug module (address reserved, no hardware yet)
 *   - T + 0x12_1000 - 0x12_1027: print addresses (address reserved, no hardware yet)
 *
 * L2: 0x8000_0000 - 0xFFFF_FFFF. Every other address is an error.
 */

/** @name iDMA per-direction register bases
 *  @{ */
#define IDMA_BASE_AXI2OBI           (IDMA_BASE)         ///< iDMA AXI->OBI: direction=0, L2 to L1.
#define IDMA_BASE_OBI2AXI           (IDMA_BASE + 0x200) ///< iDMA OBI->AXI: direction=1, L1 to L2.
/** @} */

/** @name Tile-local peripheral windows (inclusive base / end addresses)
 *  @{ */
#define IDMA_BASE                   (0x00180000) ///< iDMA register window base (both directions).
#define IDMA_END                    (0x001803FF) ///< iDMA register window end (both directions).
#define HCI_CTRL_BASE               (0x00181000) ///< HCI arbiter control window base.
#define HCI_CTRL_END                (0x0018103F) ///< HCI arbiter control window end.
#define PULP_CTRL_BASE              (0x00190000) ///< PULP cluster control window base.
#define PULP_CTRL_END               (0x0019007F) ///< PULP cluster control window end.
#define SPATZ_CTRL_BASE             (0x00191000) ///< Spatz control register window base.
#define SPATZ_CTRL_END              (0x001910FF) ///< Spatz control register window end.
#define REDMULE_BASE                (0x00192000) ///< RedMulE register window base.
#define REDMULE_END                 (0x001920FF) ///< RedMulE register window end.
#define EU_BASE                     (0x001A0000) ///< Event Unit register window base.
#define EU_END                      (0x001A0FFF) ///< Event Unit register window end.
#define CLUSTER_EU_DIRECT_BASE      (0x001A1000) ///< PULP cluster Event Unit (direct) base.
#define CLUSTER_EU_DIRECT_END       (0x001A1FFF) ///< PULP cluster Event Unit (direct) end.
#define CLUSTER_EU_BASE             (0x001A2000) ///< PULP cluster Event Unit window base.
#define CLUSTER_EU_END              (0x001A2FFF) ///< PULP cluster Event Unit window end.
#define COLLECTIVE_CTRL_BASE        (0x001A3000) ///< FlooNoC collective control window base.
#define COLLECTIVE_CTRL_END         (0x001A30FF) ///< FlooNoC collective control window end.
#define FSYNC_BASE                  (0x001A4000) ///< FractalSync register window base.
#define FSYNC_END                   (0x001A40FF) ///< FractalSync register window end.
#define SPATZ_BOOTROM_BASE          (0x001C0000) ///< Spatz boot ROM base.
#define SPATZ_BOOTROM_END           (0x001C00FF) ///< Spatz boot ROM end.
/** @} */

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
#define L1_LOCAL_BASE               (0x00000000) ///< Local alias of the tile's own L1.
#define STACK_START                 (0x000F0000) ///< Start of the stack region (local alias only).
#define STACK_END                   (0x000FFFFF) ///< End of the stack region.
#define MESH_BASE                   (0x20000000) ///< Mesh window of tile 0.
#define L1_BASE                     (MESH_BASE)  ///< Base of tile 0's L1 data region.
#define L1_TILE_OFFSET              (0x00200000) ///< Address stride between tiles' mesh windows.
/** @brief Usable L1 extent, size - 1: it stops below NARROW_COLL_L1_OFFSET. */
#define L1_SIZE                     (0x000EEFFF)
#define MAILBOX_OFFSET              (0x00110000) ///< Mailbox offset in a mesh window.
#define L2_BASE                     (0x8C000000) ///< Base of the software image in L2.
#define TEST_END_ADDR               (0xCCFF0000) ///< Test-end (exit) address.
#define PRINT_ADDR                  (0xFFFF0004) ///< Memory-mapped print port (one char/write).
/** @} */

/**
 * @name Global registers without hardware yet
 *
 * Offsets in a mesh window, fixed by the address map. Any access is an error until the hardware
 * lands: the boot, the end of the test and the prints use the testbench, TEST_END_ADDR and
 * PRINT_ADDR. CC is the control core, SC the Spatz core, PC the PULP cluster.
 *  @{ */
#define TILE_CLK_GATE_OFFSET        (0x00100000) ///< Clock gate of the tile, router excluded.
#define TILE_CRT0_CC_OFFSET         (0x00100004) ///< Boot address of the control core.
#define TILE_CRT0_SC_OFFSET         (0x00100008) ///< Boot address of the Spatz core.
#define TILE_CRT0_PC_OFFSET         (0x0010000C) ///< Boot address of the PULP cluster.
#define TILE_FETCH_EN_OFFSET        (0x00100010) ///< Fetch enable of CC, SC and PC, one-hot.
#define TILE_EOC_OFFSET             (0x00100014) ///< End of computation of CC, SC and PC, one-hot.
#define DEBUG_MODULE_OFFSET         (0x00120000) ///< Debug module, 4 KiB.
#define PRINT_ADDR_CC_OFFSET        (0x00121000) ///< Print address of the control core.
#define PRINT_ADDR_SC_OFFSET        (0x00121004) ///< Print address of the Spatz core.
/** @brief Print address of core n of the PULP cluster, n from 0 to 7. */
#define PRINT_ADDR_PC_OFFSET(n)     (0x00121008 + 4 * (n))
/** @} */

/**
 * @name Narrow collectives
 *
 * A collective write to the page of a tile, T + NARROW_COLL_PAGE_OFFSET + off with off below
 * NARROW_COLL_SIZE, lands in the L1 of every tile of the group at NARROW_COLL_L1_OFFSET + off.
 * A plain write or a read of a page is an error: read the data in the L1.
 *  @{ */
#define NARROW_COLL_PAGE_OFFSET     (0x00111000) ///< Collective page offset in a mesh window.
#define NARROW_COLL_L1_OFFSET       (0x000EF000) ///< Landing offset in the L1.
#define NARROW_COLL_SIZE            (0x00001000) ///< Size of the page.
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

#endif // _TILE_ADDR_MAP_INCLUDE_GUARD_
