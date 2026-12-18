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

#ifndef _TILE_ADDR_MAP_INCLUDE_GUARD_
#define _TILE_ADDR_MAP_INCLUDE_GUARD_

#define NUM_L1_BANKS                (32)
#define WORDS_BANK                  (8192)
#define BITS_WORD                   (32)
#define BITS_BYTE                   (8)

/*
 * MAGIA v4 address map
 *
 * Local region, 0x0000_0000 - 0x001F_FFFF: the same addresses in every tile,
 * reachable only from inside the tile.
 *   0x0000_0000 - 0x000E_FFFF  alias of the L1 of the tile (960 KiB)
 *   0x000F_0000 - 0x000F_FFFF  private stack (64 KiB, real storage)
 *   0x0010_0000 - 0x0017_FFFF  reserved
 *   0x0018_0000 - 0x001A_4FFF  private peripherals (4 KiB slots, below)
 *   0x001C_0000 - 0x001C_00FF  Spatz boot ROM
 *   0x001C_1000 - 0x001F_FFFF  reserved
 *
 * Mesh window of tile t, T = MESH_BASE + t * L1_TILE_OFFSET (2 MiB), from
 * every tile:
 *   T + 0x00_0000 - 0x0E_FFFF  L1 (global)
 *   T + 0x0F_0000 - 0x0F_FFFF  stack (blocked: use the alias)
 *   T + 0x11_1000              page of the narrow collectives (4 KiB)
 *
 * L2: 0x8000_0000 - 0xFFFF_FFFF.
 */

#define IDMA_BASE_AXI2OBI           (IDMA_BASE)         // direction=0, L2 to L1
#define IDMA_BASE_OBI2AXI           (IDMA_BASE + 0x200) // direction=1, L1 to L2

// Private peripherals (local region)
#define IDMA_BASE                   (0x00180000)
#define IDMA_END                    (0x001803FF)
#define HCI_CTRL_BASE               (0x00181000)
#define HCI_CTRL_END                (0x0018103F)
#define PULP_CTRL_BASE              (0x00190000)
#define PULP_CTRL_END               (0x0019007F)
#define SPATZ_CTRL_BASE             (0x00191000)
#define SPATZ_CTRL_END              (0x001910FF)
#define REDMULE_BASE                (0x00192000)
#define REDMULE_END                 (0x001920FF)
#define EU_BASE                     (0x001A0000)
#define EU_END                      (0x001A0FFF)
#define CLUSTER_EU_DIRECT_BASE      (0x001A1000)
#define CLUSTER_EU_DIRECT_END       (0x001A1FFF)
#define CLUSTER_EU_BASE             (0x001A2000)
#define CLUSTER_EU_END              (0x001A2FFF)
#define COLLECTIVE_CTRL_BASE        (0x001A3000)
#define COLLECTIVE_CTRL_END         (0x001A30FF)
#define FSYNC_BASE                  (0x001A4000)
#define FSYNC_END                   (0x001A40FF)
#define SPATZ_BOOTROM_BASE          (0x001C0000)
#define SPATZ_BOOTROM_END           (0x001C00FF)

// PULP hart ID helpers
#define GET_PULP_GLOBAL_ID(mhartid) ((mhartid) - PULP_HARTID_BASE)
#define GET_PULP_LOCAL_ID(mhartid)  (GET_PULP_GLOBAL_ID(mhartid) % NUM_PULP_CORES)
#define GET_PULP_TILE_ID(mhartid)   (GET_PULP_GLOBAL_ID(mhartid) / NUM_PULP_CORES)

// L1 and stack: the local alias and the mesh windows
#define L1_LOCAL_BASE               (0x00000000)
#define STACK_START                 (0x000F0000)
#define STACK_END                   (0x000FFFFF)
#define MESH_BASE                   (0x20000000)
#define L1_BASE                     (MESH_BASE)
#define L1_TILE_OFFSET              (0x00200000)
// Usable L1 of a tile, size - 1: up to NARROW_COLL_L1_OFFSET, the top 4 KiB
// below the stack is where the narrow collectives land.
#define L1_SIZE                     (0x000EEFFF)

// Narrow collectives: a collective write to the page of a tile,
// T + NARROW_COLL_PAGE_OFFSET + off (off below NARROW_COLL_SIZE), lands in
// the L1 of every tile of the collective at NARROW_COLL_L1_OFFSET + off
// (fixed in this map; the RTL may make it a register). Collectives only: a
// plain access or a read of a page is an error. Read the data in the L1.
#define NARROW_COLL_PAGE_OFFSET     (0x00111000)
#define NARROW_COLL_L1_OFFSET       (0x000EF000)
#define NARROW_COLL_SIZE            (0x00001000)

// Software layout in the L2 (code, data) and the testbench windows
#define L2_BASE                     (0x8C000000)
#define TEST_END_ADDR               (0xCCFF0000)
#define PRINT_ADDR                  (0xFFFF0004)
#include "tile_config.h"

// PULP cluster configuration
#define PULP_STACK_SLICE_SIZE (0x800) /* 2 KB per hart */
#define PULP_STACK_MAX_CORES  (16)

// PULP hart ID mapping (CV32 tiles occupy [0, NUM_HARTS), Spatz [NUM_HARTS, 2*NUM_HARTS), PULP
// starts after)
#define NUM_PULP_CORES        (PULP_CORE_COUNT)
#define PULP_HARTID_BASE      (2 * NUM_HARTS)
#define TOTAL_PULP_HARTS      (NUM_HARTS * NUM_PULP_CORES)

#if ((PULP_CORE_COUNT < 1) || (PULP_CORE_COUNT > PULP_STACK_MAX_CORES))
#if PULP_CLUSTER
#error "PULP_CORE_COUNT must be between 1 and 16"
#endif
#endif

#define NUM_HARTS                         (MESH_X_TILES * MESH_Y_TILES)

#define GET_X_ID(mhartid)                 ((mhartid) % MESH_Y_TILES)
#define GET_Y_ID(mhartid)                 ((mhartid) / MESH_Y_TILES)
#define GET_ID(y_id, x_id)                (((y_id) * MESH_Y_TILES) + (x_id))

//=============================================================================
// Event Unit Register Map - Base addresses and offsets
//=============================================================================

// Core Event Unit registers - Main control and status
#define EU_CORE_MASK                      (EU_BASE + 0x00) // R/W: Event mask (enables event lines)
#define EU_CORE_MASK_AND                  (EU_BASE + 0x04) // W: Clear bits in mask
#define EU_CORE_MASK_OR                   (EU_BASE + 0x08) // W: Set bits in mask
#define EU_CORE_IRQ_MASK                  (EU_BASE + 0x0C) // R/W: IRQ event mask
#define EU_CORE_IRQ_MASK_AND              (EU_BASE + 0x10) // W: Clear IRQ mask bits
#define EU_CORE_IRQ_MASK_OR               (EU_BASE + 0x14) // W: Set IRQ mask bits
#define EU_CORE_STATUS                    (EU_BASE + 0x18) // R: Core clock status
#define EU_CORE_BUFFER                    (EU_BASE + 0x1C) // R: Event buffer
#define EU_CORE_BUFFER_MASKED             (EU_BASE + 0x20) // R: Buffer with mask applied
#define EU_CORE_BUFFER_IRQ_MASKED         (EU_BASE + 0x24) // R: Buffer with IRQ mask
#define EU_CORE_BUFFER_CLEAR              (EU_BASE + 0x28) // W: Clear received events
#define EU_CORE_SW_EVENTS_MASK            (EU_BASE + 0x2C) // R/W: SW event target mask
#define EU_CORE_SW_EVENTS_MASK_AND        (EU_BASE + 0x30) // W: Clear SW target bits
#define EU_CORE_SW_EVENTS_MASK_OR         (EU_BASE + 0x34) // W: Set SW target bits

// Core Event Unit wait registers - Sleep functionality
#define EU_CORE_EVENT_WAIT                (EU_BASE + 0x38) // R: Sleep until event
#define EU_CORE_EVENT_WAIT_CLEAR          (EU_BASE + 0x3C) // R: Sleep + clear buffer

// Hardware barrier registers (0x20 * barr_id offset)
#define HW_BARR_TRIGGER_MASK              (EU_BASE + 0x400) // R/W: Barrier trigger mask
#define HW_BARR_STATUS                    (EU_BASE + 0x404) // R: Barrier status
#define HW_BARR_TARGET_MASK               (EU_BASE + 0x40C) // R/W: Barrier target mask
#define HW_BARR_TRIGGER                   (EU_BASE + 0x410) // W: Manual barrier trigger
#define HW_BARR_TRIGGER_SELF              (EU_BASE + 0x414) // R: Automatic trigger
#define HW_BARR_TRIGGER_WAIT              (EU_BASE + 0x418) // R: Trigger + sleep
#define HW_BARR_TRIGGER_WAIT_CLEAR        (EU_BASE + 0x41C) // R: Trigger + sleep + clear

// Software event trigger registers (0x04 * sw_event_id offset)
#define EU_CORE_TRIGG_SW_EVENT            (EU_BASE + 0x600) // W: Generate SW event
#define EU_CORE_TRIGG_SW_EVENT_WAIT       (EU_BASE + 0x640) // R: Generate event + sleep
#define EU_CORE_TRIGG_SW_EVENT_WAIT_CLEAR (EU_BASE + 0x680) // R: Generate event + sleep + clear

// SoC event FIFO register
#define EU_CORE_CURRENT_EVENT             (EU_BASE + 0x700) // R: SoC event FIFO

// Hardware mutex registers (0x04 * mutex_id offset)
#define EU_CORE_HW_MUTEX                  (EU_BASE + 0x0C0) // R/W: HW mutex management

//=============================================================================
// Collective Register Map - Base addresses and offsets
//=============================================================================
#define COLLECTIVE_MASK_OFFSET            (COLLECTIVE_CTRL_BASE + 0x00)
#define COLLECTIVE_OP_OFFSET              (COLLECTIVE_CTRL_BASE + 0x04)

#endif // _TILE_ADDR_MAP_INCLUDE_GUARD_
