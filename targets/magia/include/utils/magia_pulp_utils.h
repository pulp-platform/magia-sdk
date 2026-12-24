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
 *
 * PULP Cluster Utility Functions (CV32 control side)
 */

/**
 * @file
 * @brief PULP cluster utility functions (CV32 control side): boot, task dispatch and result.
 *
 * Typical flow: pulp_init() once (sets the binary entry point, enables fetch for all cores and
 * waits for PULP_READY), then pulp_run_task() / pulp_run_task_with_params() per task. On the
 * PULP side (pulp_crt0.S), core 0 reads PULP_DATA and PULP_TASKBIN, acknowledges by writing 0 to
 * PULP_START, runs the task, writes its return value to PULP_RETURN and writes PULP_DONE, which
 * pulses Event Unit bit 12 (EU_PULP_DONE_BIT) on the CV32. If a PULP core traps, the trap handler
 * writes mcause | PULP_RETURN_CRASHED_BIT to PULP_RETURN and writes PULP_DONE.
 */
#ifndef MAGIA_PULP_UTILS_H
#define MAGIA_PULP_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"
#include "addr_map/tile_addr_map.h"

/* NOTE: the offset table below does not match the PULP_* macros that follow (e.g. it lists
 * PULP_CLK_EN / PULP_NB_CORES_TO_WAIT, and places DONE / TASKBIN / DATA / START / READY at
 * different offsets). The macros agree with targets/magia/pulp/src/pulp_crt0.S.
 *
 * ClusterRegs PULP offsets from PULP_CTRL_BASE (0x190000)
 *   0x00: PULP_CLK_EN           — broadcast enable: write 1 starts ALL cores, 0 stops all
 *   0x04: PULP_BINARY           — binary entry point address
 *   0x08: PULP_NB_CORES_TO_WAIT — number of PULP cores participating in this task run
 *   0x0C: PULP_DONE             — (legacy) fired by ClusterRegs when all ACKs received
 *   0x10: PULP_TASKBIN          — task function address; all cores read this via MMIO
 *   0x14: PULP_DATA             — context pointer passed to the task function
 *   0x18: PULP_START            — CV32 writes one-hot core_mask → per-core IRQ edge pulse;
 *                                 PULP cores write 0 to ack; register clears when all done
 *   0x1C: PULP_READY            — each PULP hart writes 1 when booted; CV32 polls until all ready
 */
/** @name PULP cluster control registers
 *  @{ */
#define PULP_FETCH_EN           (PULP_CTRL_BASE + 0x00) ///< Write 1: enable fetch on all cores.
#define PULP_BINARY             (PULP_CTRL_BASE + 0x04) ///< Binary entry point address.
#define PULP_DONE               (PULP_CTRL_BASE + 0x08) ///< Written by PULP core 0 on completion.
#define PULP_TASKBIN            (PULP_CTRL_BASE + 0x0C) ///< Task function address.
#define PULP_DATA               (PULP_CTRL_BASE + 0x10) ///< Context pointer passed to the task.
#define PULP_START              (PULP_CTRL_BASE + 0x14) ///< CV32 writes 1; core 0 acks with 0.
#define PULP_READY              (PULP_CTRL_BASE + 0x18) ///< Written to 1 by each booted PULP hart.
#define PULP_RETURN             (PULP_CTRL_BASE + 0x1C) ///< Task return value or tagged mcause.
#define PULP_RETURN_CRASHED_BIT (0x80000000u) ///< Set when core 0 trapped instead of returning.
/** @} */

/** @brief Enable instruction fetch on all PULP cores (write 1 to PULP_FETCH_EN). */
static inline void pulp_fetch_en(void)
{
    mmio32(PULP_FETCH_EN) = 1;
}

/**
 * @brief Set the PULP binary entry point (write to PULP_BINARY).
 *
 * @param[in] addr Entry point address of the PULP binary.
 */
static inline void pulp_set_binary(uint32_t addr)
{
    mmio32(PULP_BINARY) = addr;
}

/**
 * @brief Set the task function address (write to PULP_TASKBIN).
 *
 * @param[in] addr Address of the task function.
 */
static inline void pulp_set_func(uint32_t addr)
{
    mmio32(PULP_TASKBIN) = addr;
}

/**
 * @brief Set the context pointer passed to the next task (write to PULP_DATA).
 *
 * @param[in] params_ptr Address of the task's context / parameter block.
 */
static inline void pulp_pass_params(uint32_t params_ptr)
{
    mmio32(PULP_DATA) = params_ptr;
}

/**
 * @brief Write entry point, broadcast clock enable to ALL cores, poll until all booted.
 *
 * Busy-waits until bit 0 of PULP_READY is set.
 *
 * @param[in] binary_start Entry point address of the PULP binary.
 */
static inline void pulp_init(uint32_t binary_start)
{
    pulp_set_binary(binary_start);
    pulp_fetch_en();
    while ((mmio32(PULP_READY) & 1u) == 0u) {
    }
}

/**
 * @brief Dispatch a task to core 0, returns once core 0 acknowledges PULP_START.
 *
 * Writes the task address and 1 to PULP_START, then busy-waits until PULP_START reads 0. Does
 * not wait for task completion (signalled through PULP_DONE / EU_PULP_DONE_BIT).
 *
 * @param[in] task_addr Address of the task function.
 */
static inline void pulp_run_task(uint32_t task_addr)
{
    pulp_set_func(task_addr);
    mmio32(PULP_START) = 1;
    while (mmio32(PULP_START) != 0u) {
    }
}

/**
 * @brief Pass context pointer and dispatch task in one call.
 *
 * @param[in] task_addr  Address of the task function.
 * @param[in] params_ptr Context pointer passed to the task.
 */
static inline void pulp_run_task_with_params(uint32_t task_addr, uint32_t params_ptr)
{
    pulp_pass_params(params_ptr);
    pulp_run_task(task_addr);
}

/**
 * @brief Read the last task's result register.
 *
 * @return PULP_RETURN as a signed value (task return value, or mcause with
 *         PULP_RETURN_CRASHED_BIT set if core 0 trapped).
 */
static inline int32_t pulp_get_return_value(void)
{
    return (int32_t)mmio32(PULP_RETURN);
}

/**
 * @brief Check whether the last task trapped instead of returning.
 *
 * @return Non-zero if PULP_RETURN_CRASHED_BIT is set in PULP_RETURN, 0 otherwise.
 */
static inline int pulp_task_crashed(void)
{
    return (mmio32(PULP_RETURN) & PULP_RETURN_CRASHED_BIT) != 0;
}

/**
 * @brief Get the trap cause reported by the PULP trap handler.
 *
 * @return PULP_RETURN with PULP_RETURN_CRASHED_BIT cleared (meaningful only if
 *         pulp_task_crashed() is true).
 */
static inline uint32_t pulp_get_mcause(void)
{
    return mmio32(PULP_RETURN) & ~PULP_RETURN_CRASHED_BIT;
}

#endif /* MAGIA_PULP_UTILS_H */
