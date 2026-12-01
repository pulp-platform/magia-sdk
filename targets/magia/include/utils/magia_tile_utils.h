/*
 * Copyright (C) 2023-2025 ETH Zurich and University of Bologna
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
 *
 * MAGIA Tile Utils
 */

/**
 * @file
 * @brief Low-level tile helpers: MMIO / lvalue reinterpretation macros and CSR / NOP helpers.
 *
 * The mmio* macros dereference an address as a volatile integer or floating-point object; the
 * addr* macros reinterpret an existing lvalue as an unsigned integer of the given width. The
 * inline functions enable IRQs (mie), read pending IRQs (mip), insert NOPs and "sentinel"
 * instructions, and enable/disable the cycle counter via CSR 0x320 (mcountinhibit).
 */

#ifndef MAGIA_TILE_UTILS_H
#define MAGIA_TILE_UTILS_H

#include "printf.h"

/**
 * @name MMIO accessors
 * Each macro expands to a volatile lvalue of the given type located at address @c x, usable for
 * both reads and writes.
 * @{
 */
/** @brief 64-bit volatile access. @param x Address. */
#define mmio64(x)    (*(volatile uint64_t *)(x))
/** @brief 32-bit volatile access. @param x Address. */
#define mmio32(x)    (*(volatile uint32_t *)(x))
/** @brief 16-bit volatile access. @param x Address. */
#define mmio16(x)    (*(volatile uint16_t *)(x))
/** @brief 8-bit volatile access. @param x Address. */
#define mmio8(x)     (*(volatile uint8_t *)(x))

/** @brief float64 volatile access. @param x Address. */
#define mmio_fp64(x) (*(volatile float64 *)(x))
/** @brief float32 volatile access. @param x Address. */
#define mmio_fp32(x) (*(volatile float32 *)(x))
/** @brief float16 volatile access. @param x Address. */
#define mmio_fp16(x) (*(volatile float16 *)(x))
/** @} */

/**
 * @name Lvalue reinterpretation
 * Each macro takes the address of the lvalue @c x and accesses it (non-volatile) as an unsigned
 * integer of the given width, e.g. to obtain the bit pattern of a floating-point variable.
 * @{
 */
/** @brief Access lvalue as uint64_t. @param x Lvalue. */
#define addr64(x)    (*(uint64_t *)(&x))
/** @brief Access lvalue as uint32_t. @param x Lvalue. */
#define addr32(x)    (*(uint32_t *)(&x))
/** @brief Access lvalue as uint16_t. @param x Lvalue. */
#define addr16(x)    (*(uint16_t *)(&x))
/** @brief Access lvalue as uint8_t. @param x Lvalue. */
#define addr8(x)     (*(uint8_t *)(&x))
/** @} */

/**
 * @brief Enable interrupts by setting bits in the mie CSR (csrrs).
 *
 * @param[in] index_oh One-hot (or multi-hot) mask of IRQ lines to enable, e.g.
 *                     `1 << IRQ_FSYNC_DONE`.
 */
inline void irq_en(volatile uint32_t index_oh)
{
    asm volatile("addi t0, %0, 0\n\t"
                 "csrrs zero, mie, t0" ::"r"(index_oh));
}

/**
 * @brief Read the pending-interrupt CSR (mip).
 *
 * @return Current value of mip.
 */
inline uint32_t irq_st()
{
    uint32_t irq_status;
    asm volatile("csrr %0, mip" : "=r"(irq_status) :);
    return irq_status;
}

/**
 * @brief Busy-wait by executing a number of NOP instructions (`addi x0, x0, 0`).
 *
 * @param[in] nops Number of NOPs to execute.
 */
inline void wait_nop(uint32_t nops)
{
    for (unsigned int i = 0; i < nops; i++)
        asm volatile("addi x0, x0, 0" ::);
}

/** @brief Emit the sentinel NOP `addi x0, x0, 0x404` (distinctive marker NOP). */
inline void sentinel_instr_id()
{
    asm volatile("addi x0, x0, 0x404" ::);
}

/** @brief Emit the sentinel NOP `addi x0, x0, 0x505` (distinctive marker NOP). */
inline void sentinel_instr_ex()
{
    asm volatile("addi x0, x0, 0x505" ::);
}

/** @brief Enable the cycle counter: clear bit 0 (CY) of CSR 0x320 (mcountinhibit). */
inline void ccount_en()
{
    asm volatile("csrrci zero, 0x320, 0x1" ::);
}

/** @brief Disable the cycle counter: set bit 0 (CY) of CSR 0x320 (mcountinhibit). */
inline void ccount_dis()
{
    asm volatile("csrrsi zero, 0x320, 0x1" ::);
}

#endif /* MAGIA_TILE_UTILS_H */
