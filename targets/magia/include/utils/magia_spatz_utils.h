/*
 * Copyright (C) 2024 ETH Zurich and University of Bologna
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
 * Authors: Luca Balboni <luca.balboni10@studio.unibo.it>
 *
 *  Spatz Utility Functions
 */

/**
 * @file
 * @brief CV32-side control of the tile's Spatz vector core through its control registers.
 *
 * Typical flow: spatz_init() once (sets the boot entry point, enables the clock and waits for
 * SPATZ_READY), then spatz_run_task() / spatz_run_task_with_params() per task. The Spatz runtime
 * (spatz_crt0.S) clears SPATZ_START when it picks a task up, writes the exit code to
 * SPATZ_RETURN and sets SPATZ_DONE on completion (or on an exception, with bit 8 set in the
 * exit code); the event unit driver waits for completion on the EU_SPATZ_DONE_BIT event.
 */
#ifndef MAGIA_SPATZ_UTILS_H
#define MAGIA_SPATZ_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"
#include "addr_map/tile_addr_map.h"

/** @name Spatz control registers
 *  @{ */
#define SPATZ_CLK_EN  (SPATZ_CTRL_BASE + 0x00) ///< Clock enable (1 = on, 0 = off).
#define SPATZ_READY   (SPATZ_CTRL_BASE + 0x04) ///< Non-zero once Spatz has booted.
#define SPATZ_START   (SPATZ_CTRL_BASE + 0x08) ///< Write 1 to trigger; Spatz clears on pickup.
#define SPATZ_TASKBIN (SPATZ_CTRL_BASE + 0x0C) ///< Task (or boot entry) function address.
#define SPATZ_DATA    (SPATZ_CTRL_BASE + 0x10) ///< Parameter pointer passed to the task.
#define SPATZ_RETURN  (SPATZ_CTRL_BASE + 0x14) ///< Task exit code written by Spatz.
#define SPATZ_DONE    (SPATZ_CTRL_BASE + 0x18) ///< Task-completion register.
/** @} */

/** @brief Enable the Spatz clock (write 1 to SPATZ_CLK_EN). */
static inline void spatz_clk_en(void)
{
    mmio32(SPATZ_CLK_EN) = 1;
}

/** @brief Disable the Spatz clock (write 0 to SPATZ_CLK_EN). */
static inline void spatz_clk_dis(void)
{
    mmio32(SPATZ_CLK_EN) = 0;
}

/**
 * @brief Set the function address Spatz will execute (write to SPATZ_TASKBIN).
 *
 * @param[in] addr Address of the task function (or of the boot entry, see spatz_init()).
 */
static inline void spatz_set_func(uint32_t addr)
{
    mmio32(SPATZ_TASKBIN) = addr;
}

/** @brief Trigger Spatz by writing 1 to SPATZ_START. */
static inline void spatz_trigger_en_irq(void)
{
    mmio32(SPATZ_START) = 1;
}

/** @brief Write 0 to SPATZ_START (de-assert the trigger). */
static inline void spatz_trigger_dis_irq(void)
{
    mmio32(SPATZ_START) = 0;
}

/** @brief Write 1 to SPATZ_DONE. */
static inline void spatz_done(void)
{
    mmio32(SPATZ_DONE) = 1;
}

/**
 * @brief Read the exit code of the last Spatz task.
 *
 * @return Value of SPATZ_RETURN (0 when the task returned normally; on an exception the Spatz
 *         runtime writes the mcause exception code with bit 8 set).
 */
static inline uint32_t spatz_get_exit_code(void)
{
    return mmio32(SPATZ_RETURN);
}

/**
 * @brief Dispatch a task to Spatz.
 *
 * Writes the task address, triggers SPATZ_START and busy-waits until Spatz clears SPATZ_START,
 * i.e. until it has picked the task up. Does not wait for task completion (use the Event Unit
 * EU_SPATZ_DONE_BIT event for that).
 *
 * @param[in] spatz_task_addr Address of the task function.
 */
static inline void spatz_run_task(uint32_t spatz_task_addr)
{
    spatz_set_func(spatz_task_addr);
    spatz_trigger_en_irq();
    while (mmio32(SPATZ_START) != 0)
        ;
}

/**
 * @brief Set the parameter pointer for the next Spatz task (write to SPATZ_DATA).
 *
 * @param[in] params_ptr Address of the task's parameter block.
 */
static inline void spatz_pass_params(uint32_t params_ptr)
{
    mmio32(SPATZ_DATA) = params_ptr;
}

/**
 * @brief Set the parameter pointer, then dispatch a task (see spatz_run_task()).
 *
 * @param[in] spatz_task_addr Address of the task function.
 * @param[in] params_ptr      Address of the task's parameter block.
 */
static inline void spatz_run_task_with_params(uint32_t spatz_task_addr, uint32_t params_ptr)
{
    spatz_pass_params(params_ptr);
    spatz_run_task(spatz_task_addr);
}

/**
 * @brief Boot Spatz.
 *
 * Writes the start address to SPATZ_TASKBIN, enables the Spatz clock and busy-waits until
 * SPATZ_READY is non-zero, printing a "Waiting for Spatz to be ready" message on every poll.
 *
 * @param[in] spatz_start_addr Entry point of the Spatz runtime.
 */
static inline void spatz_init(uint32_t spatz_start_addr)
{
    spatz_set_func(spatz_start_addr);
    spatz_clk_en();
    while (mmio32(SPATZ_READY) == 0) {
        printf("[CV32] Waiting for Spatz to be ready...\n");
    };
}

#endif
