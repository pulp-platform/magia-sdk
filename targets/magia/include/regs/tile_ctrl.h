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
 * MAGIA Tile Control registers and IRQ
 */

/**
 * @file
 * @brief MAGIA tile control definitions: exit codes, IRQ lines, Event Unit event bits and
 *        accelerator / peripheral register layouts.
 *
 * Contains the core IRQ line indices (bits of the mie/mip CSRs), the Event Unit event-bit map
 * (based on cluster_event_map.sv and magia_tile.sv), the iDMA register offsets and
 * direction-aware register-address macros, the RedMulE hwpe-ctrl and configuration register
 * offsets, the FractalSync register offsets, the FlooNoC collective opcodes / communication
 * groups / masks, and the PULP cluster Event Unit register offsets. Base addresses come from
 * addr_map/tile_addr_map.h.
 */

#ifndef _TILE_REG_DEFS_
#define _TILE_REG_DEFS_

#define DEFAULT_EXIT_CODE             (0x0) ///< Default program exit code.
#define PASS_EXIT_CODE                (0x0) ///< Exit code reporting success.
#define FAIL_EXIT_CODE                (0x1) ///< Exit code reporting failure.
#define IRQ_REDMULE_EVT_0             (31)  ///< IRQ line (mie/mip bit) of RedMulE event 0.
#define IRQ_REDMULE_EVT_1             (30)  ///< IRQ line of RedMulE event 1.
#define IRQ_A2O_ERROR                 (29)  ///< IRQ line of the iDMA AXI2OBI (L2->L1) error.
#define IRQ_O2A_ERROR                 (28)  ///< IRQ line of the iDMA OBI2AXI (L1->L2) error.
#define IRQ_A2O_DONE                  (27)  ///< IRQ line of the iDMA AXI2OBI (L2->L1) completion.
#define IRQ_O2A_DONE                  (26)  ///< IRQ line of the iDMA OBI2AXI (L1->L2) completion.
#define IRQ_A2O_START                 (25)  ///< IRQ line of the iDMA AXI2OBI (L2->L1) start.
#define IRQ_O2A_START                 (24)  ///< IRQ line of the iDMA OBI2AXI (L1->L2) start.
#define IRQ_A2O_BUSY                  (23)  ///< IRQ line of the iDMA AXI2OBI (L2->L1) busy.
#define IRQ_O2A_BUSY                  (22)  ///< IRQ line of the iDMA OBI2AXI (L1->L2) busy.
#define IRQ_REDMULE_BUSY              (21)  ///< IRQ line of RedMulE busy.
#define IRQ_FSYNC_DONE                (20)  ///< IRQ line of FractalSync completion.
#define IRQ_FSYNC_ERROR               (19)  ///< IRQ line of FractalSync error.

//=============================================================================
// Event Bit Mapping - Based on cluster_event_map.sv
//=============================================================================

// DMA Events [3:2] - dma_events_i mapping
#define EU_DMA_EVT_0_BIT              (2)          ///< DMA event 0 (completion).
#define EU_DMA_EVT_1_BIT              (3)          ///< DMA event 1 (error/status).
#define EU_DMA_EVT_MASK               (0x0000000C) ///< DMA events mask: bits 3:2.

// Timer Events [5:4] - timer_events_i mapping
#define EU_TIMER_EVT_0_BIT            (4)          ///< Timer event 0.
#define EU_TIMER_EVT_1_BIT            (5)          ///< Timer event 1.
#define EU_TIMER_EVT_MASK             (0x00000030) ///< Timer events mask: bits 5:4.

// Accelerator Events [11:8] - acc_events_i mapping
#define EU_ACC_EVT_1_BIT              (9)          ///< Accelerator event 1 (busy).
#define EU_ACC_EVT_2_BIT              (10)         ///< Accelerator event 2 (completion).
#define EU_ACC_EVT_3_BIT              (11)         ///< Accelerator event 3 (additional).
#define EU_ACC_EVT_MASK               (0x00000F00) ///< Accelerator events mask: bits 11:9.

// Pulp cluster Events [13:12] - pulp_events_i mapping
#define EU_PULP_DONE_BIT              (12)                    ///< Pulp end of compute.
#define EU_PULP_START_BIT             (13)                    ///< Pulp task dispatch IRQ.
#define EU_PULP_DONE_MASK             (1 << EU_PULP_DONE_BIT) ///< Pulp end of compute (mask).
#define EU_PULP_EVT_MASK              (0x00003000)            ///< Pulp events mask: bits 13:12.

// RedMulE specific event mapping (within accelerator events)
#define EU_REDMULE_BUSY_BIT           EU_ACC_EVT_1_BIT ///< bit 9 - RedMulE busy.
#define EU_REDMULE_DONE_BIT           EU_ACC_EVT_2_BIT ///< bit 10 - RedMulE completion.
#define EU_REDMULE_EVT1_BIT           EU_ACC_EVT_3_BIT ///< bit 11 - RedMulE additional event.
#define EU_REDMULE_DONE_MASK          (1 << EU_REDMULE_DONE_BIT) ///< RedMulE done mask: 0x400.
#define EU_REDMULE_BUSY_MASK          (1 << EU_REDMULE_BUSY_BIT) ///< RedMulE busy mask: 0x200.
#define EU_REDMULE_EVT1_MASK          (1 << EU_REDMULE_EVT1_BIT) ///< RedMulE evt1 mask: 0x800.
#define EU_REDMULE_ALL_MASK           (EU_ACC_EVT_MASK)          ///< All RedMulE events: 0xF00.

// iDMA specific event mapping (within DMA events)
// Based on magia_tile.sv: assign dma_events_array[0] = {idma_o2a_done, idma_a2o_done};
/** @brief bit 2 - iDMA AXI2OBI (L2->L1) completion. */
#define EU_IDMA_A2O_DONE_BIT          EU_DMA_EVT_0_BIT
/** @brief bit 3 - iDMA OBI2AXI (L1->L2) completion. */
#define EU_IDMA_O2A_DONE_BIT          EU_DMA_EVT_1_BIT
#define EU_IDMA_A2O_DONE_MASK         (1 << EU_IDMA_A2O_DONE_BIT) ///< 0x04 - L2->L1 done.
#define EU_IDMA_O2A_DONE_MASK         (1 << EU_IDMA_O2A_DONE_BIT) ///< 0x08 - L1->L2 done.
/** @brief Both iDMA directions done: 0x0C. */
#define EU_IDMA_ALL_DONE_MASK         (EU_IDMA_A2O_DONE_MASK | EU_IDMA_O2A_DONE_MASK)
/** @brief All iDMA events (whole DMA event field): 0x0C. */
#define EU_IDMA_ALL_MASK              (EU_DMA_EVT_MASK)

// Legacy compatibility (uses A2O done by default)
#define EU_IDMA_DONE_BIT              EU_IDMA_A2O_DONE_BIT ///< bit 2 - Default to A2O done.
/** @brief bit 3 - Legacy "error" was O2A done. */
#define EU_IDMA_ERROR_BIT             EU_IDMA_O2A_DONE_BIT
#define EU_IDMA_DONE_MASK             EU_IDMA_A2O_DONE_MASK ///< 0x04 - Legacy compatibility.
#define EU_IDMA_ERROR_MASK            EU_IDMA_O2A_DONE_MASK ///< 0x08 - Legacy compatibility.

// iDMA extended status via cluster events [31:26]
#define EU_IDMA_A2O_ERROR_BIT         (26)                         ///< iDMA AXI2OBI error.
#define EU_IDMA_O2A_ERROR_BIT         (27)                         ///< iDMA OBI2AXI error.
#define EU_IDMA_A2O_START_BIT         (28)                         ///< iDMA AXI2OBI start.
#define EU_IDMA_O2A_START_BIT         (29)                         ///< iDMA OBI2AXI start.
#define EU_IDMA_A2O_BUSY_BIT          (30)                         ///< iDMA AXI2OBI busy.
#define EU_IDMA_O2A_BUSY_BIT          (31)                         ///< iDMA OBI2AXI busy.
#define EU_IDMA_A2O_ERROR_MASK        (1 << EU_IDMA_A2O_ERROR_BIT) ///< A2O error mask: 0x04000000.
#define EU_IDMA_O2A_ERROR_MASK        (1 << EU_IDMA_O2A_ERROR_BIT) ///< O2A error mask: 0x08000000.
#define EU_IDMA_A2O_START_MASK        (1 << EU_IDMA_A2O_START_BIT) ///< A2O start mask: 0x10000000.
#define EU_IDMA_O2A_START_MASK        (1 << EU_IDMA_O2A_START_BIT) ///< O2A start mask: 0x20000000.
#define EU_IDMA_A2O_BUSY_MASK         (1 << EU_IDMA_A2O_BUSY_BIT)  ///< A2O busy mask: 0x40000000.
#define EU_IDMA_O2A_BUSY_MASK         (1 << EU_IDMA_O2A_BUSY_BIT)  ///< O2A busy mask: 0x80000000.
/** @brief All iDMA status bits [31:26]. */
#define EU_IDMA_STATUS_MASK           (0xFC000000)

// FSync specific event mapping (via cluster_events_i[25:24])
// Based on magia_tile.sv: fsync_error, fsync_done at bits [25:24]
#define EU_FSYNC_DONE_BIT             (24)                      ///< FSync completion event.
#define EU_FSYNC_ERROR_BIT            (25)                      ///< FSync error event.
#define EU_FSYNC_DONE_MASK            (1 << EU_FSYNC_DONE_BIT)  ///< FSync done mask: 0x01000000.
#define EU_FSYNC_ERROR_MASK           (1 << EU_FSYNC_ERROR_BIT) ///< FSync error mask: 0x02000000.
#define EU_FSYNC_ALL_MASK             (EU_FSYNC_DONE_MASK | EU_FSYNC_ERROR_MASK) ///< 0x03000000.

// Legacy compatibility - use DONE by default
#define EU_FSYNC_EVT_BIT              EU_FSYNC_DONE_BIT  ///< bit 24 - Legacy compatibility.
#define EU_FSYNC_EVT_MASK             EU_FSYNC_DONE_MASK ///< 0x01000000 - Legacy compatibility.

// Synchronization and barrier events [1:0]
#define EU_SYNC_EVT_BIT               (0)          ///< Synchronization/barrier event.
#define EU_DISPATCH_EVT_BIT           (1)          ///< Dispatch event.
#define EU_SYNC_EVT_MASK              (0x00000001) ///< Sync event mask: bit 0.
#define EU_DISPATCH_EVT_MASK          (0x00000002) ///< Dispatch event mask: bit 1.

// Spatz events (accelerator events [8] + cluster events [23])
#define EU_SPATZ_DONE_BIT             (8) ///< Spatz completion event (acc_events_array[0][0]).
/** @brief Spatz start trigger event (other_events_array[0][23]). */
#define EU_SPATZ_START_BIT            (23)
/** @brief Spatz done mask: 0x100. */
#define EU_SPATZ_DONE_MASK            (1 << EU_SPATZ_DONE_BIT)
/** @brief Spatz start mask: 0x800000. */
#define EU_SPATZ_START_MASK           (1 << EU_SPATZ_START_BIT)
/** @brief All Spatz events (done | start): 0x800100. */
#define EU_SPATZ_ALL_MASK             (EU_SPATZ_DONE_MASK | EU_SPATZ_START_MASK)

//=============================================================================
// IDMA Register Addresses
//=============================================================================

#define IDMA_CONF_OFFSET              (0x00) ///< Configuration register.
#define IDMA_STATUS_OFFSET            (0x04) ///< First status register (one per id, 4-byte stride).
/** @brief First next-id register (one per id, 4-byte stride). */
#define IDMA_NEXT_ID_OFFSET           (0x44)
/** @brief First done-id register (one per id, 4-byte stride). */
#define IDMA_DONE_ID_OFFSET           (0x84)
#define IDMA_MULTICAST_MASK_OFFSET    (0xC4)  ///< Multicast mask register.
#define IDMA_COLLECTIVE_SEL_OFFSET    (0xC8)  ///< Collective operation select register.
#define IDMA_DST_ADDR_LOW_OFFSET      (0xD0)  ///< Destination address (low word).
#define IDMA_SRC_ADDR_LOW_OFFSET      (0xD8)  ///< Source address (low word).
#define IDMA_LENGTH_LOW_OFFSET        (0xE0)  ///< Transfer length in bytes (low word).
#define IDMA_DST_STRIDE_2_LOW_OFFSET  (0xE8)  ///< Destination stride, 2nd dimension (low word).
#define IDMA_SRC_STRIDE_2_LOW_OFFSET  (0xF0)  ///< Source stride, 2nd dimension (low word).
#define IDMA_REPS_2_LOW_OFFSET        (0xF8)  ///< Repetitions, 2nd dimension (low word).
#define IDMA_DST_STRIDE_3_LOW_OFFSET  (0x100) ///< Destination stride, 3rd dimension (low word).
#define IDMA_SRC_STRIDE_3_LOW_OFFSET  (0x108) ///< Source stride, 3rd dimension (low word).
#define IDMA_REPS_3_LOW_OFFSET        (0x110) ///< Repetitions, 3rd dimension (low word).
/** @brief Bit shift of the destination protocol in the conf register. */
#define IDMA_CONF_DST_PROTOCOL_OFFSET (0x0F)
/** @brief Bit shift of the source protocol in the conf register. */
#define IDMA_CONF_SRC_PROTOCOL_OFFSET (0x0C)

// Register Addresses - now direction-aware
/**
 * @name Direction-aware iDMA register addresses
 * Each macro selects the OBI2AXI (L1->L2) register bank when @c is_l1_to_l2 is non-zero and the
 * AXI2OBI (L2->L1) bank otherwise. Per-id registers (status, next id, done id) are laid out at a
 * 4-byte stride.
 * @{
 */
/**
 * @brief Address of the configuration register.
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_CONF_ADDR(is_l1_to_l2)                                                                \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_CONF_OFFSET)                                        \
                   : (IDMA_BASE_AXI2OBI + IDMA_CONF_OFFSET))
/**
 * @brief Address of the status register of transfer slot @p id.
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 * @param id          Transfer slot index.
 */
#define IDMA_STATUS_ADDR(is_l1_to_l2, id)                                                          \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_STATUS_OFFSET + ((id) * 4))                         \
                   : (IDMA_BASE_AXI2OBI + IDMA_STATUS_OFFSET + ((id) * 4)))
/**
 * @brief Address of the next-id register of slot @p id (read to launch a transfer).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 * @param id          Transfer slot index.
 */
#define IDMA_NEXT_ID_ADDR(is_l1_to_l2, id)                                                         \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_NEXT_ID_OFFSET + ((id) * 4))                        \
                   : (IDMA_BASE_AXI2OBI + IDMA_NEXT_ID_OFFSET + ((id) * 4)))
/**
 * @brief Address of the done-id register of slot @p id.
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 * @param id          Transfer slot index.
 */
#define IDMA_DONE_ID_ADDR(is_l1_to_l2, id)                                                         \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_DONE_ID_OFFSET + ((id) * 4))                        \
                   : (IDMA_BASE_AXI2OBI + IDMA_DONE_ID_OFFSET + ((id) * 4)))
/**
 * @brief Address of the destination address register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_DST_ADDR_LOW_ADDR(is_l1_to_l2)                                                        \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_DST_ADDR_LOW_OFFSET)                                \
                   : (IDMA_BASE_AXI2OBI + IDMA_DST_ADDR_LOW_OFFSET))
/**
 * @brief Address of the source address register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_SRC_ADDR_LOW_ADDR(is_l1_to_l2)                                                        \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_SRC_ADDR_LOW_OFFSET)                                \
                   : (IDMA_BASE_AXI2OBI + IDMA_SRC_ADDR_LOW_OFFSET))
/**
 * @brief Address of the transfer length register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_LENGTH_LOW_ADDR(is_l1_to_l2)                                                          \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_LENGTH_LOW_OFFSET)                                  \
                   : (IDMA_BASE_AXI2OBI + IDMA_LENGTH_LOW_OFFSET))
/**
 * @brief Address of the 2nd-dimension destination stride register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_DST_STRIDE_2_LOW_ADDR(is_l1_to_l2)                                                    \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_DST_STRIDE_2_LOW_OFFSET)                            \
                   : (IDMA_BASE_AXI2OBI + IDMA_DST_STRIDE_2_LOW_OFFSET))
/**
 * @brief Address of the 2nd-dimension source stride register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_SRC_STRIDE_2_LOW_ADDR(is_l1_to_l2)                                                    \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_SRC_STRIDE_2_LOW_OFFSET)                            \
                   : (IDMA_BASE_AXI2OBI + IDMA_SRC_STRIDE_2_LOW_OFFSET))
/**
 * @brief Address of the 2nd-dimension repetitions register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_REPS_2_LOW_ADDR(is_l1_to_l2)                                                          \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_REPS_2_LOW_OFFSET)                                  \
                   : (IDMA_BASE_AXI2OBI + IDMA_REPS_2_LOW_OFFSET))
/**
 * @brief Address of the 3rd-dimension destination stride register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_DST_STRIDE_3_LOW_ADDR(is_l1_to_l2)                                                    \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_DST_STRIDE_3_LOW_OFFSET)                            \
                   : (IDMA_BASE_AXI2OBI + IDMA_DST_STRIDE_3_LOW_OFFSET))
/**
 * @brief Address of the 3rd-dimension source stride register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_SRC_STRIDE_3_LOW_ADDR(is_l1_to_l2)                                                    \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_SRC_STRIDE_3_LOW_OFFSET)                            \
                   : (IDMA_BASE_AXI2OBI + IDMA_SRC_STRIDE_3_LOW_OFFSET))
/**
 * @brief Address of the 3rd-dimension repetitions register (low word).
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_REPS_3_LOW_ADDR(is_l1_to_l2)                                                          \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_REPS_3_LOW_OFFSET)                                  \
                   : (IDMA_BASE_AXI2OBI + IDMA_REPS_3_LOW_OFFSET))
/**
 * @brief Address of the multicast mask register.
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_MULTICAST_MASK_ADDR(is_l1_to_l2)                                                      \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_MULTICAST_MASK_OFFSET)                              \
                   : (IDMA_BASE_AXI2OBI + IDMA_MULTICAST_MASK_OFFSET))
/**
 * @brief Address of the collective operation select register.
 * @param is_l1_to_l2 Non-zero for the L1->L2 (OBI2AXI) bank, zero for L2->L1 (AXI2OBI).
 */
#define IDMA_COLLECTIVE_SEL_ADDR(is_l1_to_l2)                                                      \
    ((is_l1_to_l2) ? (IDMA_BASE_OBI2AXI + IDMA_COLLECTIVE_SEL_OFFSET)                              \
                   : (IDMA_BASE_AXI2OBI + IDMA_COLLECTIVE_SEL_OFFSET))
/** @} */

// Status Register Bit Fields
#define IDMA_CONF_DECOUPLE_AW_BIT    (0) ///< Conf bit: decouple AW.
#define IDMA_CONF_DECOUPLE_RW_BIT    (1) ///< Conf bit: decouple read/write.
#define IDMA_CONF_SRC_REDUCE_LEN_BIT (2) ///< Conf bit: source reduce-length.
#define IDMA_CONF_DST_REDUCE_LEN_BIT (3) ///< Conf bit: destination reduce-length.
#define IDMA_CONF_SRC_MAX_LLEN_SHIFT (4) ///< Conf field shift: source max log-length (3 bits).
#define IDMA_CONF_DST_MAX_LLEN_SHIFT (7) ///< Conf field shift: destination max log-length (3 bits).
#define IDMA_CONF_ENABLE_ND_SHIFT    (10)    ///< Conf field shift: N-D transfer enable (2 bits).
#define IDMA_STATUS_BUSY_MASK        (0x3FF) ///< Status busy bits 9:0.

// Enum IDMA Transfer protocols
/** @brief iDMA transfer protocol selector (source/destination protocol fields of the conf reg). */
typedef enum {
    IDMA_PROT_AXI = 0, ///< AXI protocol: L2 memory.
    IDMA_PROT_OBI = 1, ///< OBI protocol: L1 memory.
} idma_prot_t;

//=============================================================================
// RedMule Register Addresses
//=============================================================================

/* Register offsets (RedMulE hwpe-ctrl) */
#define REDMULE_REG_OFFS         0x00 ///< Base offset of the register file within REDMULE_BASE.
#define REDMULE_TRIGGER          0x00 ///< Trigger (start) register.
#define REDMULE_ACQUIRE          0x04 ///< Acquire register.
#define REDMULE_EVT_ENABLE       0x08 ///< Event enable register.
#define REDMULE_STATUS           0x0C ///< Status register.
#define REDMULE_RUNNING_JOB      0x10 ///< Running job id register.
#define REDMULE_SOFT_CLEAR       0x14 ///< Soft clear register.

/* RedMulE configuration registers */
#define REDMULE_REG_X_PTR        0x2C ///< X operand pointer.
#define REDMULE_REG_W_PTR        0x30 ///< W operand pointer.
#define REDMULE_REG_Z_PTR        0x34 ///< Z (result) operand pointer.
#define REDMULE_MCFG0_PTR        0x20 ///< Matrix configuration register 0.
#define REDMULE_MCFG1_PTR        0x24 ///< Matrix configuration register 1.
#define REDMULE_MCFG2_PTR        0x28 ///< Matrix configuration register 2.

/* MCFG1 operation field (gemm_ops, bits [22:20]) */
#define REDMULE_MCFG1_OP_SHIFT   20   ///< Bit shift of the operation field in MCFG1.
#define REDMULE_OP_MATMUL        0x0  ///< Z = X * W.
#define REDMULE_OP_GEMM          0x1  ///< Z = X * W + Z.
#define REDMULE_ARITH_PTR        0x54 ///< Arithmetic configuration register.

#define REDMULE_STATUS_BUSY_MASK (0xFFFFFFFF) ///< Status bits meaning busy (any non-zero value).

//=============================================================================
// FractalSync Register Addresses
//=============================================================================

#define FSYNC_AGGR_REG_OFFSET    (0x00) ///< Aggregate register.
#define FSYNC_ID_REG_OFFSET      (0x04) ///< Synchronization id register.
#define FSYNC_CONTROL_REG_OFFSET (0x08) ///< Control register (write 1 to start).
#define FSYNC_STATUS_REG_OFFSET  (0x0C) ///< Status register.

/* Status register bits */
#define FSYNC_STATUS_BUSY_MASK   (1 << 2) ///< Status register busy bit.

//=============================================================================
// Collective Utility defines
//=============================================================================

#define MASK_OFFSET              20 ///< Bit position of the coordinate fields in collective masks.

#define MULTICAST                1  ///< Collective op: multicast.
#define LSBAND                   2  ///< Collective op: AND reduction (used for barriers).
#define FP_ADD                   3  ///< Collective op: floating-point add.
#define FP_MUL                   4  ///< Collective op: floating-point multiply.
#define FP_MIN                   5  ///< Collective op: floating-point min.
#define FP_MAX                   6  ///< Collective op: floating-point max.
#define INT_ADD                  7  ///< Collective op: integer add.
#define INT_MUL                  8  ///< Collective op: integer multiply.
#define INT_MINS                 9  ///< Collective op: signed integer min.
#define INT_MINU                 10 ///< Collective op: unsigned integer min.
#define INT_MAXS                 11 ///< Collective op: signed integer max.
#define INT_MAXU                 12 ///< Collective op: unsigned integer max.

#define NUM_COMM_GROUPS          (3) ///< Number of communication groups (MESH, COLUMN, ROW).

#define MESH                     1 ///< Communication group: whole mesh.
#define COLUMN                   2 ///< Communication group: column.
#define ROW                      3 ///< Communication group: row.

/** @brief Width of the X-coordinate mask field: ctz(MESH_Y_TILES) (log2 for a power of two). */
#define X_BITS                   (__builtin_ctz(MESH_Y_TILES))
/** @brief Collective mask for the whole mesh: X and Y coordinate fields set. */
#define MESH_MASK ((MESH_Y_TILES - 1) << MASK_OFFSET | (MESH_X_TILES - 1) << (MASK_OFFSET + X_BITS))
/** @brief Collective mask for a row: X-coordinate field set. */
#define ROW_MASK  ((MESH_Y_TILES - 1) << MASK_OFFSET)
/** @brief Collective mask for a column: Y-coordinate field set. */
#define COLUMN_MASK                   ((MESH_X_TILES - 1) << (MASK_OFFSET + X_BITS))

//=============================================================================
// Cluster Event Unit registers
//=============================================================================

#define CLUSTER_EU_DISPATCH_OFFSET    (0x80) ///< Dispatch block offset in the cluster EU.
/** @brief Dispatch FIFO (entry PC, then argument). */
#define CLUSTER_EU_DISPATCH_FIFO      (CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_DISPATCH_OFFSET + 0x00)
/** @brief Dispatch team configuration (core mask). */
#define CLUSTER_EU_DISPATCH_TEAM_CFG  (CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_DISPATCH_OFFSET + 0x04)

#define CLUSTER_EU_BARRIER_OFFSET     (0x200) ///< Hardware barrier block offset in the cluster EU.
#define CLUSTER_EU_BARRIER_SIZE       (0x20)  ///< Address stride between barriers.
/** @brief Address of barrier 0. */
#define CLUSTER_EU_BARRIER0_ADDR      (CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_BARRIER_OFFSET)
/** @brief Barrier trigger-mask register (offset in a barrier). */
#define CLUSTER_EU_BARR_TRIGGER_MASK  (0x00)
/** @brief Barrier target-mask register (offset in a barrier). */
#define CLUSTER_EU_BARR_TARGET_MASK   (0x0C)
/** @brief Barrier trigger + wait + clear register (offset in a barrier). */
#define CLUSTER_EU_BARR_WAIT_CLEAR    (0x1C)

#define CLUSTER_EU_MUTEX_OFFSET       (0xC0) ///< Hardware mutex block offset in the cluster EU.
/** @brief Address of mutex 0. */
#define CLUSTER_EU_MUTEX0_ADDR        (CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_MUTEX_OFFSET)

#define CLUSTER_EU_SW_EVT_TRIG_OFFSET (0x100) ///< SW event trigger block offset in the cluster EU.
/**
 * @brief Address of the cluster EU software-event trigger register for event @p id.
 * @param id Software event id (registers at a 4-byte stride).
 */
#define CLUSTER_EU_SW_EVT_TRIG(id)                                                                 \
    (CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_SW_EVT_TRIG_OFFSET + ((id) << 2))

/**
 * @brief Cluster EU event-mask bit of software event @p id (bit 4 + id).
 * @param id Software event id.
 */
#define CLUSTER_EU_SW_EVT_BIT(id) (4u + (id))

//=============================================================================
// HCI Arbiter registers
//=============================================================================

#define HCI_ARB_CTRL              (HCI_ARB_CTRL_BASE + 0x00)           /* Wide-vs-narrow arbiter */
#define HCI_ARB_CTRL_TREE(n)      (HCI_ARB_CTRL_BASE + 0x04 + 4 * (n)) /* Wide tree node n, below */
#define HCI_ARB_TREE_DMA_OUT      (0) /* DMA out read (high) vs out write */
#define HCI_ARB_TREE_DMA_IN       (1) /* DMA in read (high) vs in write */
#define HCI_ARB_TREE_DMA          (2) /* DMA out channels (high) vs in channels */
#define HCI_ARB_TREE_REDMULE      (3) /* DMA (high) vs RedMulE, only with RedMulE */
#define HCI_ARB_CTRL_DEFAULT                                                                       \
    (0x00000000u) /* Denominator 0: default ratio of magia_hci_interconnect */
#define HCI_ARB_INVERT_PRIO (1u << 0)
#define HCI_ARB_PRIO_NUM(n) (((n) & 0xFFu) << 8)
#define HCI_ARB_PRIO_DEN(n) (((n) & 0xFFu) << 16)

#endif // _TILE_REG_DEFS_
