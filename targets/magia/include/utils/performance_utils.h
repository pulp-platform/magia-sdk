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
 * MAGIA Utils
 */

/**
 * @file
 * @brief Cycle-counter and testbench "sentinel" profiling helpers.
 *
 * Two families of helpers:
 * - perf_init() / perf_get_cycles(): read the core cycle counter through CSRs. At the time of
 *   writing these only work on GVSoC; use the testbench utilities when profiling on RTL.
 * - sentinel_*() / stnl_*(): emit special no-op instructions (`addi x0, x0, <imm>`) that the
 *   RTL testbench recognises to start, stop and report cycle measurements. They have no
 *   architectural effect and do nothing on GVSoC.
 *
 * The functions themselves are always compiled; callers elsewhere in the SDK (e.g. the iDMA,
 * RedMulE and FSync ISA utils) wrap the stnl_*() calls in `PROFILE_CMI`, `PROFILE_CMO`,
 * `PROFILE_CMP` and `PROFILE_SNC` build switches.
 */

#ifndef PERFORMANCE_UTILS_H
#define PERFORMANCE_UTILS_H

/**
 * @brief Returns the cycles of the performance counter
 *
 * Reads CSR 0xB00 (mcycle, lower 32 bits).
 *
 * !! WARNING !! AT THE MOMENT OF WRITING (06/05/2026) THIS PROFILING UTILITY ONLY WORKS ON GVSOC.
 * PLEASE USE THE TESTBENCH UTILITIES WHEN PROFILING ON RTL.
 *
 * @return Current cycle count.
 */
static inline unsigned int perf_get_cycles()
{
    unsigned int value = 0;
    asm volatile("csrr %0, 0xB00" : "=r"(value));
    return value;
}

/**
 * @brief Enable the hardware performance counters.
 *
 * Writes 0 to CSR 0x320 (mcountinhibit), so that no counter is inhibited. Like
 * perf_get_cycles(), this is meant for GVSoC profiling.
 */
static inline void perf_init()
{
    asm volatile("csrw 0x320, zero" ::: "memory");
}

///////////// TESTBENCH PROFILING UTILITIES //////////////
/*
 * This utilities ONLY work on RTL emulation, since they trigger specific behaviour of the
 * TestBench. Using these utilities on GVSOC will do nothing.
 */

/**
 * @brief Triggers the testbench on saving the current cycle count in a FILO buffer.
 */
static inline void sentinel_start()
{
    asm volatile("addi x0, x0, 0x5AA" ::);
}

/**
 * @brief Triggers the testbench on subtracting the current cycle count with the last saved value in
 * the FILO buffer, popping it from the buffer. If no value is stored (I.E. sentinel_end is called
 * without calling sentinel_start before), an error message is printed instead.
 */
static inline void sentinel_end()
{
    asm volatile("addi x0, x0, 0x5FF" ::);
}

/** @brief Emit the sentinel NOP `addi x0, x0, 0x404` (distinctive marker NOP). */
static inline void sentinel_instr_id()
{
    asm volatile("addi x0, x0, 0x404" ::);
}

/** @brief Emit the sentinel NOP `addi x0, x0, 0x505` (distinctive marker NOP). */
static inline void sentinel_instr_ex()
{
    asm volatile("addi x0, x0, 0x505" ::);
}

/** @brief Enable the cycle counter: clear bit 0 (CY) of CSR 0x320 (mcountinhibit). */
static inline void ccount_en()
{
    asm volatile("csrrci zero, 0x320, 0x1" ::);
}

/** @brief Disable the cycle counter: set bit 0 (CY) of CSR 0x320 (mcountinhibit). */
static inline void ccount_dis()
{
    asm volatile("csrrsi zero, 0x320, 0x1" ::);
}

/**
 * @name Categorised sentinel accumulators
 *
 * There are specific FILO buffers that can be used to more easily distinguish the profiled
 * code. Their behaviour is the exact same as the normal sentinels, the only difference is the
 * message printed.
 *
 * Naming: `stnl_<category>_<s|f|r>()` where category is `cmi` (input communication), `cmo`
 * (output communication), `cmp` (computation), `snc` (synchronization) or `ts` (timeslot), and
 * the suffix selects start (`s`), finish/record (`f`) or report (`r`).
 * @{
 */
/// @brief Start input communication sentinel accumulator.
static inline void stnl_cmi_s()
{
    asm volatile("addi x0, x0, 0x50B" ::);
}

/// @brief Start output communication sentinel accumulator.
static inline void stnl_cmo_s()
{
    asm volatile("addi x0, x0, 0x51B" ::);
}

/// @brief Start computation sentinel accumulator.
static inline void stnl_cmp_s()
{
    asm volatile("addi x0, x0, 0x52B" ::);
}

/// @brief Start synchronization sentinel accumulator.
static inline void stnl_snc_s()
{
    asm volatile("addi x0, x0, 0x53B" ::);
}

/// @brief Start timeslot sentinel accumulator.
static inline void stnl_ts_s()
{
    asm volatile("addi x0, x0, 0x5FB" ::);
}

/// @brief Finish (record) input communication sentinel accumulator.
static inline void stnl_cmi_f()
{
    asm volatile("addi x0, x0, 0x50C" ::);
}

/// @brief Finish (record) output communication sentinel accumulator.
static inline void stnl_cmo_f()
{
    asm volatile("addi x0, x0, 0x51C" ::);
}

/// @brief Finish (record) computation sentinel accumulator.
static inline void stnl_cmp_f()
{
    asm volatile("addi x0, x0, 0x52C" ::);
}

/// @brief Finish (record) synchronization sentinel accumulator.
static inline void stnl_snc_f()
{
    asm volatile("addi x0, x0, 0x53C" ::);
}

/// @brief Finish (record) timeslot sentinel accumulator.
static inline void stnl_ts_f()
{
    asm volatile("addi x0, x0, 0x5FC" ::);
}

/// @brief Report input communication sentinel accumulator.
static inline void stnl_cmi_r()
{
    asm volatile("addi x0, x0, 0x50D" ::);
}

/// @brief Report output communication sentinel accumulator.
static inline void stnl_cmo_r()
{
    asm volatile("addi x0, x0, 0x51D" ::);
}

/// @brief Report computation sentinel accumulator.
static inline void stnl_cmp_r()
{
    asm volatile("addi x0, x0, 0x52D" ::);
}

/// @brief Report synchronization sentinel accumulator.
static inline void stnl_snc_r()
{
    asm volatile("addi x0, x0, 0x53D" ::);
}

/// @brief Report timeslot sentinel accumulator.
static inline void stnl_ts_r()
{
    asm volatile("addi x0, x0, 0x5FD" ::);
}

/// @brief Report global input communication, output communication and computation overheads.
static inline void stnl_r()
{
    asm volatile("addi x0, x0, 0x5EE" ::);
}
/** @} */

// LEGACY PROFILING UTILITIES //
// /**
//  * @brief Starts all performance counters
//  */
// static inline void perf_start(void) {
//     // enable all counters
//     asm volatile("csrw 0x7E0, %0" :: "r"(0x1));  // Enable PCCR[0]
//     asm volatile("csrw 0x7E1, %0" :: "r"(0x1));  // Enable counting, , no saturation
// }

// /**
//  * @brief Stops all performance counters
//  */
// static inline void perf_stop(void) {
//     asm volatile("csrw 0x320, %0" : : "r"(0xffffffff));
// }

// /**
//  * @brief Resets all performance counters to 0 without stopping them
//  */
// static inline void perf_reset(void) {
//     asm volatile("csrw 0xB00, %0" : : "r"(0));
// }
// /**
//  * @brief Returns the n. instructions of the performance counter
//  */
// static inline unsigned int perf_get_instr(){
//     unsigned int value = 0;
//     asm volatile ("csrr %0, 0xB02" : "=r" (value));
//     return value;
// }

#endif