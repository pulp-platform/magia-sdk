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
 * MAGIA RedMulE ISA Utils
 */

/**
 * @file
 * @brief Low-level RedMulE (GEMM accelerator) ISA and memory-mapped helpers for MAGIA tiles.
 *
 * Two interfaces are provided:
 *  - custom RISC-V instructions emitted as `.word` encodings (redmule_mcnfig(),
 *    redmule_marith()), with operands passed through the t0/t1/t2 registers;
 *  - memory-mapped HWPE register accesses at ::REDMULE_BASE (redmule_mm_*()), used by the
 *    drivers when `REDMULE_MM` is set.
 *
 * With `STALLING == 1` the arithmetic helpers busy-wait on the RedMulE status register after
 * issuing the job; with `PROFILE_CMP == 1` they bracket the job with stnl_cmp_s() /
 * stnl_cmp_f() profiling markers.
 */

#ifndef REDMULE_ISA_UTILS_H
#define REDMULE_ISA_UTILS_H

#include "addr_map/tile_addr_map.h"
#include "regs/tile_ctrl.h"
#include "performance_utils.h"

/**
 * @brief Write a 32-bit RedMulE HWPE register.
 * @param value   Value to write.
 * @param offset  Register offset from ::REDMULE_BASE.
 */
#define HWPE_WRITE(value, offset) *(volatile uint32_t *)(REDMULE_BASE + offset) = value
/**
 * @brief Read a 32-bit RedMulE HWPE register.
 * @param offset  Register offset from ::REDMULE_BASE.
 */
#define HWPE_READ(offset)         *(volatile uint32_t *)(REDMULE_BASE + offset)

/** @brief Put the core to sleep with `wfi` (Wait For Interrupt) until RedMulE wakes it. */
#define redmule_wait()            __asm__ __volatile__("wfi" ::: "memory")

/* mcnfig instruction */
// asm volatile(
//      ".word (0x0       << 25) | \     /* Empty */
//             (0b00110   << 20) | \     /* Rs2 - t1 */
//             (0b00101   << 15) | \     /* Rs1 - t0 */
//             (0x00      <<  7) | \     /* Empty */
//             (0b0001011 <<  0)   \n"); /* OpCode */
/**
 * @brief Configure the GEMM sizes with the custom `mcnfig` instruction.
 *
 * Loads t0 = (@p k_size << 16) | @p m_size and t1 = @p n_size, then emits `mcnfig`
 * (opcode 0b0001011, rs1 = t0, rs2 = t1, other fields empty).
 *
 * @param[in] k_size  K dimension.
 * @param[in] m_size  M dimension.
 * @param[in] n_size  N dimension.
 */
static inline void
redmule_mcnfig(volatile uint16_t k_size, volatile uint16_t m_size, volatile uint16_t n_size)
{
    uint32_t cfg_reg0 = (k_size << 16) | (m_size << 0);
    uint32_t cfg_reg1 = n_size << 0;
    asm volatile("addi t0, %0, 0" ::"r"(cfg_reg0));
    asm volatile("addi t1, %0, 0" ::"r"(cfg_reg1));
    asm volatile(".word (0x0       << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0x00      <<  7) | \
              (0b0001011 <<  0)   \n");
}

/* marith instruction */
// asm volatile(
//     ".word (0b00111   << 27) | \     /* Rs3 - t2 */
//            (0b00      << 25) | \     /* Empty */
//            (0b00110   << 20) | \     /* Rs2 - t1 */
//            (0b00101   << 15) | \     /* Rs1 - t0 */
//            (0b0       << 14) | \     /* Custom format enable/disable */
//            (0b0       << 13) | \     /* Widening enable/disable */
//            (0b001     << 10) | \     /* Operation selection */
//            (0b001     <<  7) | \     /* Data format */
//            (0b0101011 <<  0)   \n"); /* OpCode */
/**
 * @brief Start a GEMM job with the custom `marith` instruction.
 *
 * Loads t2 = @p y_base, t1 = @p w_base, t0 = @p x_base, then emits `marith` (opcode 0b0101011,
 * rs1 = t0, rs2 = t1, rs3 = t2, custom format disabled, widening disabled, operation selection
 * 0b001, data format 0b001).
 *
 * With `STALLING == 1` it then busy-waits until the RedMulE status register reads zero
 * (REDMULE_STATUS_BUSY_MASK).
 *
 * @param[in] y_base  Address of the Y/Z (accumulator/output) matrix.
 * @param[in] w_base  Address of the W matrix.
 * @param[in] x_base  Address of the X matrix.
 */
static inline void
redmule_marith(volatile uint32_t y_base, volatile uint32_t w_base, volatile uint32_t x_base)
{
    asm volatile("addi t2, %0, 0" ::"r"(y_base));
    asm volatile("addi t1, %0, 0" ::"r"(w_base));
    asm volatile("addi t0, %0, 0" ::"r"(x_base));
#if PROFILE_CMP == 1
    stnl_cmp_s();
#endif
    asm volatile(".word (0b00111   << 27) | \
              (0b00      << 25) | \
              (0b00110   << 20) | \
              (0b00101   << 15) | \
              (0b0       << 14) | \
              (0b0       << 13) | \
              (0b001     << 10) | \
              (0b001     <<  7) | \
              (0b0101011 <<  0)   \n");
#if STALLING == 1
    volatile uint32_t status;
    do {
        status = *(volatile uint32_t *)(REDMULE_BASE + REDMULE_STATUS);
    } while (status & REDMULE_STATUS_BUSY_MASK);
#if PROFILE_CMP == 1
    stnl_cmp_f();
#endif
#endif
}

/**
 * @brief Configure the GEMM sizes and operation through the memory-mapped HWPE registers.
 *
 * Writes MCFG0 = (@p k_size << 16) | @p m_size, MCFG1 = bit 25 | bit 23 |
 * (@p op << REDMULE_MCFG1_OP_SHIFT) | @p n_size, and MCFG2 = 0.
 *
 * @param[in] k_size  K dimension.
 * @param[in] m_size  M dimension.
 * @param[in] n_size  N dimension.
 * @param[in] op      REDMULE_OP_GEMM (Z = X * W + Z) or REDMULE_OP_MATMUL (Z = X * W).
 * @return Always 0.
 */
static inline int redmule_mm_mcnfig_op(volatile uint16_t k_size,
                                       volatile uint16_t m_size,
                                       volatile uint16_t n_size,
                                       uint32_t op)
{
    volatile uint32_t mcfg_reg0 = (k_size << 16) | (m_size << 0);
    volatile uint32_t mcfg_reg1 =
        (0x1 << 25) | (0x1 << 23) | (op << REDMULE_MCFG1_OP_SHIFT) | (n_size << 0);
    volatile uint32_t mcfg_reg2 = 0;
    HWPE_WRITE(mcfg_reg0, REDMULE_REG_OFFS + REDMULE_MCFG0_PTR);
    HWPE_WRITE(mcfg_reg1, REDMULE_REG_OFFS + REDMULE_MCFG1_PTR);
    HWPE_WRITE(mcfg_reg2, REDMULE_REG_OFFS + REDMULE_MCFG2_PTR);
    return 0;
}

/**
 * @brief Configure the GEMM sizes through the memory-mapped registers (GEMM operation).
 *
 * Equivalent to redmule_mm_mcnfig_op() with REDMULE_OP_GEMM (Z = X * W + Z).
 *
 * @param[in] k_size  K dimension.
 * @param[in] m_size  M dimension.
 * @param[in] n_size  N dimension.
 * @return Always 0.
 */
static inline int
redmule_mm_mcnfig(volatile uint16_t k_size, volatile uint16_t m_size, volatile uint16_t n_size)
{
    return redmule_mm_mcnfig_op(k_size, m_size, n_size, REDMULE_OP_GEMM);
}

/**
 * @brief Program the matrix pointers and arithmetic register through the memory-mapped registers.
 *
 * Writes the X, W and Z pointer registers and the ARITH register (operation selection 0b001 in
 * bits [12:10], data format 0b001 in bits [9:7], i.e. the same values as redmule_marith()).
 * It does not write the trigger register: the job is started with redmule_mm_commit_trigger()
 * (or redmule_mm_commit() / redmule_mm_trigger()).
 *
 * With `STALLING == 1` it then busy-waits until the RedMulE status register reads zero.
 *
 * @param[in] y_base  Address of the Y/Z matrix (written to the Z pointer register).
 * @param[in] w_base  Address of the W matrix.
 * @param[in] x_base  Address of the X matrix.
 * @return Always 0.
 */
static inline int
redmule_mm_marith(volatile uint32_t y_base, volatile uint32_t w_base, volatile uint32_t x_base)
{
    volatile uint32_t arith_reg = (0b001 << 10) | (0b001 << 7);
    HWPE_WRITE(x_base, REDMULE_REG_OFFS + REDMULE_REG_X_PTR);
    HWPE_WRITE(w_base, REDMULE_REG_OFFS + REDMULE_REG_W_PTR);
    HWPE_WRITE(y_base, REDMULE_REG_OFFS + REDMULE_REG_Z_PTR);
    HWPE_WRITE(arith_reg, REDMULE_REG_OFFS + REDMULE_ARITH_PTR);
#if PROFILE_CMP == 1
    stnl_cmp_s();
#endif
#if STALLING == 1
    volatile uint32_t status;
    do {
        status = *(volatile uint32_t *)(REDMULE_BASE + REDMULE_STATUS);
    } while (status & REDMULE_STATUS_BUSY_MASK);
#if PROFILE_CMP == 1
    stnl_cmp_f();
#endif
#endif
    return 0;
}

/** @brief Write 0 to the RedMulE trigger register (commit the configured job and trigger it). */
static inline void redmule_mm_commit_trigger()
{
    HWPE_WRITE(0, REDMULE_TRIGGER);
}

/** @brief Write 1 to the RedMulE trigger register (commit the configured job). */
static inline void redmule_mm_commit()
{
    HWPE_WRITE(1, REDMULE_TRIGGER);
}

/** @brief Write 2 to the RedMulE trigger register (trigger committed jobs). */
static inline void redmule_mm_trigger()
{
    HWPE_WRITE(2, REDMULE_TRIGGER);
}

#endif /*REDMULE_ISA_UTILS_H*/