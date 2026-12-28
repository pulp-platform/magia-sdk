/*
 * Copyright (C) 2023-2024 ETH Zurich and University of Bologna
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
 *
 * MAGIA iDMA ISA Utils
 */

/**
 * @file
 * @brief Low-level iDMA ISA and memory-mapped helpers for MAGIA tiles.
 *
 * The tile iDMA has two channels selected by the direction:
 *  - 0 = AXI2OBI (L2 to L1), registers at ::IDMA_BASE_AXI2OBI ("in" helpers);
 *  - 1 = OBI2AXI (L1 to L2), registers at ::IDMA_BASE_OBI2AXI ("out" helpers).
 *
 * Two interfaces are provided:
 *  - custom RISC-V instructions emitted as `.word` encodings (idma_conf_*(), idma_set_*(),
 *    idma_start_*()), with operands passed through the t0/t1/t2 registers;
 *  - memory-mapped register accesses (idma_mm_*()), used by the drivers when `IDMA_MM` is set.
 *
 * A transfer is set up with a conf, an address/length set, the 2nd and 3rd dimension
 * stride/repetition sets, and then a start. With `STALLING == 1` the start helpers busy-wait on
 * the channel status register until the transfer completes; with `PROFILE_CMI == 1` /
 * `PROFILE_CMO == 1` they emit stnl_cmi_s()/stnl_cmi_f() resp. stnl_cmo_s()/stnl_cmo_f()
 * profiling markers for the L2->L1 resp. L1->L2 direction.
 */

#ifndef IDMA_ISA_UTILS_H
#define IDMA_ISA_UTILS_H

#include "addr_map/tile_addr_map.h"
#include "regs/tile_ctrl.h"
#include "magia_tile_utils.h"
#include "performance_utils.h"

/** @brief Put the core to sleep with `wfi` (Wait For Interrupt) until the iDMA wakes it. */
#define idma_wait() __asm__ __volatile__("wfi" ::: "memory")

/* conf instruction */
// asm volatile(
//      ".word (0x0       << 27) | \     /* Reserved - 0x0 */
//             (0b11      << 26) | \     /* Enable ND extension - see iDMA documentation */
//             (0b0       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b000     << 22) | \     /* Destination maximum logarithmic length - see
//             iDMA documentation */ (0b000     << 19) | \     /* Source maximum logarithmic length
//             - see iDMA documentation */ (0b0       << 18) | \     /* Destination reduce length -
//             see iDMA documentation */ (0b0       << 17) | \     /* Source reduce length - see
//             iDMA documentation */ (0b0       << 16) | \     /* Decouple R/W - see iDMA
//             documentation */ (0b0       << 15) | \     /* Decouple R/AW - see iDMA documentation
//             */ (0b000     << 12) | \     /* FUNC3 */ (0x0       <<  7) | \     /* Reserved - 0x0
//             */ (0b1011011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Configure the L2 to L1 (AXI2OBI) iDMA channel with the custom `conf` instruction.
 *
 * Emits `conf` (opcode 0b1011011, FUNC3 0b000) with direction bit 25 = 0, ND extension enable
 * = 0b11, source/destination maximum logarithmic length = 0, source/destination reduce length = 0
 * and R/W, R/AW decoupling disabled.
 */
static inline void idma_conf_in()
{
    asm volatile(".word (0x0       << 27) | \
              (0b11      << 26) | \
              (0b0       << 25) | \
              (0b000     << 22) | \
              (0b000     << 19) | \
              (0b0       << 18) | \
              (0b0       << 17) | \
              (0b0       << 16) | \
              (0b0       << 15) | \
              (0b000     << 12) | \
              (0x0       <<  7) | \
              (0b1011011 <<  0)   \n");
}

/* conf instruction */
// asm volatile(
//      ".word (0x0       << 27) | \     /* Reserved - 0x0 */
//             (0b11      << 26) | \     /* Enable ND extension - see iDMA documentation */
//             (0b1       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b000     << 22) | \     /* Destination maximum logarithmic length - see
//             iDMA documentation */ (0b000     << 19) | \     /* Source maximum logarithmic length
//             - see iDMA documentation */ (0b0       << 18) | \     /* Destination reduce length -
//             see iDMA documentation */ (0b0       << 17) | \     /* Source reduce length - see
//             iDMA documentation */ (0b0       << 16) | \     /* Decouple R/W - see iDMA
//             documentation */ (0b0       << 15) | \     /* Decouple R/AW - see iDMA documentation
//             */ (0b000     << 12) | \     /* FUNC3 */ (0x0       <<  7) | \     /* Reserved - 0x0
//             */ (0b1011011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Configure the L1 to L2 (OBI2AXI) iDMA channel with the custom `conf` instruction.
 *
 * Emits `conf` (opcode 0b1011011, FUNC3 0b000) with direction bit 25 = 1, ND extension enable
 * = 0b11, source/destination maximum logarithmic length = 0, source/destination reduce length = 0
 * and R/W, R/AW decoupling disabled.
 */
static inline void idma_conf_out()
{
    asm volatile(".word (0x0       << 27) | \
              (0b11      << 26) | \
              (0b1       << 25) | \
              (0b000     << 22) | \
              (0b000     << 19) | \
              (0b0       << 18) | \
              (0b0       << 17) | \
              (0b0       << 16) | \
              (0b0       << 15) | \
              (0b000     << 12) | \
              (0x0       <<  7) | \
              (0b1011011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b0       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b000     << 12) | \     /* FUNC3 - ADDR/LEN */ (0x0       <<  7) | \     /*
//             Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the destination/source addresses and length of the L2 to L1 transfer.
 *
 * Loads t2 = @p dst_addr, t1 = @p src_addr, t0 = @p len and emits the custom `set` instruction
 * (opcode 0b1111011, FUNC3 0b000 = ADDR/LEN, direction bit 25 = 0, R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_addr  Destination address (L1).
 * @param[in] src_addr  Source address (L2).
 * @param[in] len       Transfer length in bytes (innermost dimension).
 */
static inline void
idma_set_addr_len_in(volatile uint32_t dst_addr, volatile uint32_t src_addr, volatile uint32_t len)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_addr));
    asm volatile("addi t1, %0, 0" ::"r"(src_addr));
    asm volatile("addi t0, %0, 0" ::"r"(len));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b0       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b000     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b1       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b000     << 12) | \     /* FUNC3 - ADDR/LEN */ (0x0       <<  7) | \     /*
//             Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the destination/source addresses and length of the L1 to L2 transfer.
 *
 * Loads t2 = @p dst_addr, t1 = @p src_addr, t0 = @p len and emits the custom `set` instruction
 * (opcode 0b1111011, FUNC3 0b000 = ADDR/LEN, direction bit 25 = 1, R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_addr  Destination address (L2).
 * @param[in] src_addr  Source address (L1).
 * @param[in] len       Transfer length in bytes (innermost dimension).
 */
static inline void
idma_set_addr_len_out(volatile uint32_t dst_addr, volatile uint32_t src_addr, volatile uint32_t len)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_addr));
    asm volatile("addi t1, %0, 0" ::"r"(src_addr));
    asm volatile("addi t0, %0, 0" ::"r"(len));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b1       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b000     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b0       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b001     << 12) | \     /* FUNC3 - STD_2/REP_2 */ (0x0       <<  7) |
//             \     /* Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the dimension-2 strides and repetitions of the L2 to L1 transfer.
 *
 * Loads t2 = @p dst_std_2, t1 = @p src_std_2, t0 = @p reps_2 and emits the custom `set`
 * instruction (opcode 0b1111011, FUNC3 0b001 = STD_2/REP_2, direction bit 25 = 0,
 * R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_std_2  Destination stride of dimension 2.
 * @param[in] src_std_2  Source stride of dimension 2.
 * @param[in] reps_2     Number of repetitions of dimension 2.
 */
static inline void idma_set_std2_rep2_in(volatile uint32_t dst_std_2,
                                         volatile uint32_t src_std_2,
                                         volatile uint32_t reps_2)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_std_2));
    asm volatile("addi t1, %0, 0" ::"r"(src_std_2));
    asm volatile("addi t0, %0, 0" ::"r"(reps_2));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b0       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b001     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b1       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b001     << 12) | \     /* FUNC3 - STD_2/REP_2 */ (0x0       <<  7) |
//             \     /* Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the dimension-2 strides and repetitions of the L1 to L2 transfer.
 *
 * Loads t2 = @p dst_std_2, t1 = @p src_std_2, t0 = @p reps_2 and emits the custom `set`
 * instruction (opcode 0b1111011, FUNC3 0b001 = STD_2/REP_2, direction bit 25 = 1,
 * R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_std_2  Destination stride of dimension 2.
 * @param[in] src_std_2  Source stride of dimension 2.
 * @param[in] reps_2     Number of repetitions of dimension 2.
 */
static inline void idma_set_std2_rep2_out(volatile uint32_t dst_std_2,
                                          volatile uint32_t src_std_2,
                                          volatile uint32_t reps_2)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_std_2));
    asm volatile("addi t1, %0, 0" ::"r"(src_std_2));
    asm volatile("addi t0, %0, 0" ::"r"(reps_2));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b1       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b001     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b0       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b010     << 12) | \     /* FUNC3 - STD_3/REP_3 */ (0x0       <<  7) |
//             \     /* Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the dimension-3 strides and repetitions of the L2 to L1 transfer.
 *
 * Loads t2 = @p dst_std_3, t1 = @p src_std_3, t0 = @p reps_3 and emits the custom `set`
 * instruction (opcode 0b1111011, FUNC3 0b010 = STD_3/REP_3, direction bit 25 = 0,
 * R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_std_3  Destination stride of dimension 3.
 * @param[in] src_std_3  Source stride of dimension 3.
 * @param[in] reps_3     Number of repetitions of dimension 3.
 */
static inline void idma_set_std3_rep3_in(volatile uint32_t dst_std_3,
                                         volatile uint32_t src_std_3,
                                         volatile uint32_t reps_3)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_std_3));
    asm volatile("addi t1, %0, 0" ::"r"(src_std_3));
    asm volatile("addi t0, %0, 0" ::"r"(reps_3));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b0       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b010     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* set instruction */
// asm volatile(
//      ".word (0b00111   << 27) | \     /* R3 - t2 */
//             (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b1       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0b00110   << 20) | \     /* R2 - t1 */ (0b00101   << 15) | \     /* R1 -
//             t0 */ (0b010     << 12) | \     /* FUNC3 - STD_3/REP_3 */ (0x0       <<  7) |
//             \     /* Reserved - 0x0 */ (0b1111011 <<  0)   \n"); /* OPCODE */
/**
 * @brief Set the dimension-3 strides and repetitions of the L1 to L2 transfer.
 *
 * Loads t2 = @p dst_std_3, t1 = @p src_std_3, t0 = @p reps_3 and emits the custom `set`
 * instruction (opcode 0b1111011, FUNC3 0b010 = STD_3/REP_3, direction bit 25 = 1,
 * R3 = t2, R2 = t1, R1 = t0).
 *
 * @param[in] dst_std_3  Destination stride of dimension 3.
 * @param[in] src_std_3  Source stride of dimension 3.
 * @param[in] reps_3     Number of repetitions of dimension 3.
 */
static inline void idma_set_std3_rep3_out(volatile uint32_t dst_std_3,
                                          volatile uint32_t src_std_3,
                                          volatile uint32_t reps_3)
{
    asm volatile("addi t2, %0, 0" ::"r"(dst_std_3));
    asm volatile("addi t1, %0, 0" ::"r"(src_std_3));
    asm volatile("addi t0, %0, 0" ::"r"(reps_3));
    asm volatile(".word (0b00111   << 27) | \
              (0x0       << 26) | \
              (0b1       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b010     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
}

/* start instruction */
// asm volatile(
//      ".word (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b0       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0x0       << 15) | \     /* Reserved - 0x0 */ (0b111     << 12) | \     /*
//             FUNC3 - START */ (0x0       <<  7) | \     /* Reserved - 0x0 */ (0b1111011 <<  0)
//             \n"); /* OPCODE */
/**
 * @brief Start the configured L2 to L1 transfer with the custom `start` instruction.
 *
 * Emits `start` (opcode 0b1111011, FUNC3 0b111, direction bit 25 = 0). With `STALLING == 1` it
 * then busy-waits while the busy bits (IDMA_STATUS_BUSY_MASK) of the ::IDMA_BASE_AXI2OBI status
 * register are set. With `PROFILE_CMI == 1` the transfer is bracketed by stnl_cmi_s() and
 * (only when stalling) stnl_cmi_f() profiling markers.
 */
static inline void idma_start_in()
{
#if PROFILE_CMI == 1
    stnl_cmi_s();
#endif
    asm volatile(".word (0x0       << 26) | \
              (0b0       << 25) | \
              (0x0       << 15) | \
              (0b111     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
#if STALLING == 1
    // Polling mode - wait for completion
    volatile uint32_t status;
    do {
        status = *(volatile uint32_t *)(IDMA_BASE_AXI2OBI + IDMA_STATUS_OFFSET);
    } while (status & IDMA_STATUS_BUSY_MASK);
#if PROFILE_CMI == 1
    stnl_cmi_f();
#endif
#endif
}

/* start instruction */
// asm volatile(
//      ".word (0x0       << 26) | \     /* Reserved - 0x0 */
//             (0b1       << 25) | \     /* Direction - 0 for AXI2OBI (L2 to L1), 1 for OBI2AXI (L1
//             to L2) */ (0x0       << 15) | \     /* Reserved - 0x0 */ (0b111     << 12) | \     /*
//             FUNC3 - START */ (0x0       <<  7) | \     /* Reserved - 0x0 */ (0b1111011 <<  0)
//             \n"); /* OPCODE */
/**
 * @brief Start the configured L1 to L2 transfer with the custom `start` instruction.
 *
 * Emits `start` (opcode 0b1111011, FUNC3 0b111, direction bit 25 = 1). With `STALLING == 1` it
 * then busy-waits while the busy bits (IDMA_STATUS_BUSY_MASK) of the ::IDMA_BASE_OBI2AXI status
 * register are set. With `PROFILE_CMO == 1` the transfer is bracketed by stnl_cmo_s() and
 * (only when stalling) stnl_cmo_f() profiling markers.
 */
static inline void idma_start_out()
{
#if PROFILE_CMO == 1
    stnl_cmo_s();
#endif
    asm volatile(".word (0x0       << 26) | \
              (0b1       << 25) | \
              (0x0       << 15) | \
              (0b111     << 12) | \
              (0x0       <<  7) | \
              (0b1111011 <<  0)   \n");
#if STALLING == 1
    // Polling mode - wait for completion
    volatile uint32_t status;
    do {
        status = *(volatile uint32_t *)(IDMA_BASE_OBI2AXI + IDMA_STATUS_OFFSET);
    } while (status & IDMA_STATUS_BUSY_MASK);
#if PROFILE_CMO == 1
    stnl_cmo_f();
#endif
#endif
}

//=============================================================================
// Memory Mapped IDMA ISAs
//=============================================================================

/**
 * @brief Configure an iDMA channel through its memory-mapped CONF register.
 *
 * Builds the CONF value (source/destination protocols from @p dir, decoupling and reduce-length
 * flags, maximum logarithmic lengths and ND enable) and writes it to the CONF register of the
 * channel selected by @p dir.
 *
 * @param[in] dir             Direction: 0 = L2->L1 (AXI source, OBI destination),
 *                            non-zero = L1->L2 (OBI source, AXI destination).
 * @param[in] decouple_aw     Non-zero to set the decouple R/AW bit.
 * @param[in] decouple_rw     Non-zero to set the decouple R/W bit.
 * @param[in] src_reduce_len  Non-zero to set the source reduce-length bit.
 * @param[in] dst_reduce_len  Non-zero to set the destination reduce-length bit.
 * @param[in] src_max_llen    Source maximum logarithmic length (3 bits).
 * @param[in] dst_max_llen    Destination maximum logarithmic length (3 bits).
 * @param[in] enable_nd       ND extension enable field (2 bits).
 */
static inline void idma_mm_conf(uint32_t dir,
                                uint32_t decouple_aw,
                                uint32_t decouple_rw,
                                uint32_t src_reduce_len,
                                uint32_t dst_reduce_len,
                                uint32_t src_max_llen,
                                uint32_t dst_max_llen,
                                uint32_t enable_nd)
{
    uint32_t conf_val = 0;

    if (dir) {
        conf_val |= (IDMA_PROT_OBI << IDMA_CONF_SRC_PROTOCOL_OFFSET);
        conf_val |= (IDMA_PROT_AXI << IDMA_CONF_DST_PROTOCOL_OFFSET);
    } else {
        conf_val |= (IDMA_PROT_AXI << IDMA_CONF_SRC_PROTOCOL_OFFSET);
        conf_val |= (IDMA_PROT_OBI << IDMA_CONF_DST_PROTOCOL_OFFSET);
    }

    if (decouple_aw)
        conf_val |= (1 << IDMA_CONF_DECOUPLE_AW_BIT);
    if (decouple_rw)
        conf_val |= (1 << IDMA_CONF_DECOUPLE_RW_BIT);
    if (src_reduce_len)
        conf_val |= (1 << IDMA_CONF_SRC_REDUCE_LEN_BIT);
    if (dst_reduce_len)
        conf_val |= (1 << IDMA_CONF_DST_REDUCE_LEN_BIT);

    conf_val |= ((src_max_llen & 0x7) << IDMA_CONF_SRC_MAX_LLEN_SHIFT);
    conf_val |= ((dst_max_llen & 0x7) << IDMA_CONF_DST_MAX_LLEN_SHIFT);
    conf_val |= ((enable_nd & 0x3) << IDMA_CONF_ENABLE_ND_SHIFT);

    mmio32(IDMA_CONF_ADDR(dir)) = conf_val;
    return;
}

/**
 * @brief Set destination/source addresses and length through the memory-mapped registers.
 *
 * Writes the low 32 bits of the destination address, source address and length registers of the
 * channel selected by @p dir.
 *
 * @param[in] dir  Direction: 0 = L2->L1, non-zero = L1->L2.
 * @param[in] dst  Destination address.
 * @param[in] src  Source address.
 * @param[in] len  Transfer length in bytes (innermost dimension).
 */
static inline void idma_mm_set_addr_len(uint32_t dir, uint32_t dst, uint32_t src, uint32_t len)
{
    mmio32(IDMA_DST_ADDR_LOW_ADDR(dir)) = dst;
    mmio32(IDMA_SRC_ADDR_LOW_ADDR(dir)) = src;
    mmio32(IDMA_LENGTH_LOW_ADDR(dir))   = len;
}

/**
 * @brief Set the dimension-2 strides and repetitions through the memory-mapped registers.
 *
 * @param[in] dir           Direction: 0 = L2->L1, non-zero = L1->L2.
 * @param[in] dst_stride_2  Destination stride of dimension 2.
 * @param[in] src_stride_2  Source stride of dimension 2.
 * @param[in] reps_2        Number of repetitions of dimension 2.
 */
static inline void
idma_mm_set_std2_rep2(uint32_t dir, uint32_t dst_stride_2, uint32_t src_stride_2, uint32_t reps_2)
{
    mmio32(IDMA_DST_STRIDE_2_LOW_ADDR(dir)) = dst_stride_2;
    mmio32(IDMA_SRC_STRIDE_2_LOW_ADDR(dir)) = src_stride_2;
    mmio32(IDMA_REPS_2_LOW_ADDR(dir))       = reps_2;
}

/**
 * @brief Set the dimension-3 strides and repetitions through the memory-mapped registers.
 *
 * @param[in] dir           Direction: 0 = L2->L1, non-zero = L1->L2.
 * @param[in] dst_stride_3  Destination stride of dimension 3.
 * @param[in] src_stride_3  Source stride of dimension 3.
 * @param[in] reps_3        Number of repetitions of dimension 3.
 */
static inline void
idma_mm_set_std3_rep3(uint32_t dir, uint32_t dst_stride_3, uint32_t src_stride_3, uint32_t reps_3)
{
    mmio32(IDMA_DST_STRIDE_3_LOW_ADDR(dir)) = dst_stride_3;
    mmio32(IDMA_SRC_STRIDE_3_LOW_ADDR(dir)) = src_stride_3;
    mmio32(IDMA_REPS_3_LOW_ADDR(dir))       = reps_3;
}

/**
 * @brief Start the configured transfer by reading the memory-mapped NEXT_ID register.
 *
 * With `STALLING == 1` it then busy-waits while the busy bits (IDMA_STATUS_BUSY_MASK) of the
 * channel status register are set. With `PROFILE_CMI == 1` (dir == 0) or `PROFILE_CMO == 1`
 * (dir == 1) it emits the matching stnl_cmi_s()/stnl_cmo_s() marker before the start and, only
 * when stalling, stnl_cmi_f()/stnl_cmo_f() after completion.
 *
 * @param[in] dir  Direction: 0 = L2->L1, non-zero = L1->L2.
 * @return Value read from the NEXT_ID register, i.e. the ID of the issued transfer.
 */
static inline uint32_t idma_mm_start(uint32_t dir)
{
#if PROFILE_CMI == 1
    if (dir == 0)
        stnl_cmi_s();
#endif
#if PROFILE_CMO == 1
    if (dir == 1)
        stnl_cmo_s();
#endif
    uint32_t transfer_id = mmio32(IDMA_NEXT_ID_ADDR(dir, 0));
#if STALLING == 1
    // Polling mode - wait for completion
    volatile uint32_t status;
    if (dir) {
        do {
            status = *(volatile uint32_t *)(IDMA_BASE_OBI2AXI + IDMA_STATUS_OFFSET);
        } while (status & IDMA_STATUS_BUSY_MASK);
#if PROFILE_CMO == 1
        stnl_cmo_f();
#endif
    } else {
        do {
            status = *(volatile uint32_t *)(IDMA_BASE_AXI2OBI + IDMA_STATUS_OFFSET);
        } while (status & IDMA_STATUS_BUSY_MASK);
#if PROFILE_CMI == 1
        stnl_cmi_f();
#endif
    }
#endif
    return transfer_id;
}

//=====================================================================
// Collective Memory Mapped Utils
//=====================================================================

/**
 * @brief Write the multicast mask register of the channel selected by @p dir.
 *
 * @param[in] dir   Direction: 0 = L2->L1, non-zero = L1->L2.
 * @param[in] mask  Multicast mask selecting the destination tiles.
 */
static inline void idma_mm_set_multicast_mask(uint32_t dir, uint32_t mask)
{
    mmio32(IDMA_MULTICAST_MASK_ADDR(dir)) = mask;
}

/**
 * @brief Write the collective operation select register of the channel selected by @p dir.
 *
 * @param[in] dir            Direction: 0 = L2->L1, non-zero = L1->L2.
 * @param[in] collective_op  Collective operation selector (0 = none / unicast).
 */
static inline void idma_mm_set_collective_sel(uint32_t dir, uint32_t collective_op)
{
    mmio32(IDMA_COLLECTIVE_SEL_ADDR(dir)) = collective_op;
}

/**
 * @brief Reset the collective select and multicast mask registers of a channel to 0.
 *
 * @param[in] dir  Direction: 0 = L2->L1, non-zero = L1->L2.
 */
static inline void idma_mm_collective_clean(uint32_t dir)
{
    idma_mm_set_collective_sel(dir, 0);
    idma_mm_set_multicast_mask(dir, 0);
}

#endif /*IDMA_ISA_UTILS_H*/