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
 * @brief Performance counter and testbench "sentinel" profiling helpers.
 *
 * Two families of helpers:
 * - Counter CSRs of the control core, on RTL and GVSoC: perf_get_cycles() (mcycle),
 *   perf_get_instr() (minstret), ccount_en() / ccount_dis(), perf_init(), and the event counters
 *   hpmevent_*() / hpmcounter_*() / hpmcount_ext_en() / hpmcount_ext_dis().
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
 * Reads CSR 0xB00 (mcycle, lower 32 bits). Works on RTL and GVSoC. mcycle counts only while bit 0
 * of mcountinhibit (CSR 0x320) is clear, and it is set out of reset: call ccount_en() (or
 * perf_init()) first, otherwise the value does not move.
 *
 * @return Current cycle count.
 */
static inline unsigned int perf_get_cycles(void)
{
    unsigned int value = 0;
    asm volatile("csrr %0, 0xB00" : "=r"(value));
    return value;
}

/**
 * @brief Read the number of retired instructions.
 *
 * Reads CSR 0xB02 (minstret, lower 32 bits). Works on RTL and GVSoC. minstret counts only while
 * bit 2 of mcountinhibit (CSR 0x320) is clear, and it is set out of reset: call perf_init() first
 * (it clears every inhibit bit). Neither ccount_en() (bit 0) nor hpmcount_ext_en() (bits 3 .. 11)
 * starts it.
 *
 * @return Retired instruction count.
 */
static inline uint32_t perf_get_instr(void)
{
    uint32_t v = 0;
    asm volatile("csrr %0, 0xB02" : "=r"(v));
    return v;
}

/**
 * @brief Enable the hardware performance counters.
 *
 * Writes 0 to CSR 0x320 (mcountinhibit), so that no counter is inhibited: mcycle, minstret and all
 * the mhpmcounters start. To start only some of them use ccount_en() (mcycle) or
 * hpmcount_ext_en() (counters 3 .. 11).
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
 * @name Hardware performance counters (CV32E40PX control core)
 *
 * Besides `mcycle` (counter 0, see ccount_en() and perf_get_cycles()) the control core has 29
 * programmable 64-bit counters, `mhpmcounter3` .. `mhpmcounter31` (CSRs 0xB03 .. 0xB1F, MAGIA
 * builds the core with `NUM_MHPMCOUNTERS = 29`). Counter N counts when it is not inhibited (bit N
 * of `mcountinhibit`, CSR 0x320) and one of the events selected in its `mhpmeventN` CSR
 * (0x320 + N) is active in that cycle. Everything starts inhibited out of reset.
 *
 * These helpers give each of the nine events below its own counter, 3 .. 11:
 *
 * | Counter | Event CSR | Counter CSR | Event        | Counts                                   |
 * |---------|-----------|-------------|--------------|------------------------------------------|
 * | 3       | 0x323     | 0xB03       | EVT_LD_STALL | cycles stalled on a load-use hazard      |
 * | 4       | 0x324     | 0xB04       | EVT_JR_STALL | cycles stalled on a jump-register hazard |
 * | 5       | 0x325     | 0xB05       | EVT_IMISS    | cycles waiting for an instruction fetch  |
 * | 6       | 0x326     | 0xB06       | EVT_LD       | retired loads                            |
 * | 7       | 0x327     | 0xB07       | EVT_ST       | retired stores                           |
 * | 8       | 0x328     | 0xB08       | EVT_JUMP     | retired unconditional jumps (jal, jalr)  |
 * | 9       | 0x329     | 0xB09       | EVT_BRANCH   | retired conditional branches             |
 * | 10      | 0x32A     | 0xB0A       | EVT_BTAKEN   | retired taken conditional branches       |
 * | 11      | 0x32B     | 0xB0B       | EVT_RVC      | retired compressed (16-bit) instructions |
 *
 * EVT_IMISS excludes the fetch bubbles of jumps and branches. The event bit positions are the
 * core's `hpm_events[]` (cv32e40px_cs_registers.sv); bits 0 (cycles), 1 (retired instructions) and
 * 11 (extra cycles of cv.elw) exist too but have no helper here: for cycles and retired
 * instructions use the dedicated counters, perf_get_cycles() (mcycle) and perf_get_instr()
 * (minstret).
 *
 * For each event NAME the following functions are defined:
 * - hpmevent_set_NAME(): select the event in its counter's mhpmevent CSR;
 * - hpmcounter_reset_NAME(): clear the counter (lower 32 bits);
 * - hpmcounter_get_NAME(): read the counter (lower 32 bits).
 *
 * Usage:
 * @code
 * hpmevent_configure_all(); // counter 3 + i counts event i
 * hpmcounter_reset_all();
 * ccount_en();              // also run mcycle, if cycles are wanted
 * hpmcount_ext_en();        // start counters 3 .. 11
 * uint32_t c0 = perf_get_cycles();
 *
 * kernel();
 *
 * hpmcount_ext_dis();       // freeze counters 3 .. 11
 * uint32_t cycles = perf_get_cycles() - c0;
 * printf("cycles %d loads %d ld-stalls %d imiss %d\n", cycles, hpmcounter_get_ld(),
 *        hpmcounter_get_ld_stall(), hpmcounter_get_imiss());
 * @endcode
 *
 * Notes:
 * - The counters run between hpmcount_ext_en() and hpmcount_ext_dis() only, so the CSR writes of
 *   those two calls are the only code counted outside the measured region. Freeze before reading:
 *   the printf() above would otherwise be counted while the values are read one by one.
 * - Only the lower 32 bits are read and cleared (the upper halves, 0xB83 .. 0xB8B, are not used):
 *   a measurement must stay below 2^32 events.
 * - The counters are per core: each tile counts its own control core only.
 * - GVSoC models the same 29 counters but only the instruction events (EVT_LD, EVT_ST, EVT_JUMP,
 *   EVT_BRANCH, EVT_BTAKEN, EVT_RVC): the EVT_LD_STALL, EVT_JR_STALL and EVT_IMISS counters stay at
 *   0 there.
 * @{
 */

#define EVT_LD_STALL         (1u << 2)  ///< Load-use hazard stall cycles.
#define EVT_JR_STALL         (1u << 3)  ///< Jump-register hazard stall cycles.
#define EVT_IMISS            (1u << 4)  ///< Instruction-fetch wait cycles (not jumps/branches).
#define EVT_LD               (1u << 5)  ///< Retired loads.
#define EVT_ST               (1u << 6)  ///< Retired stores.
#define EVT_JUMP             (1u << 7)  ///< Retired unconditional jumps.
#define EVT_BRANCH           (1u << 8)  ///< Retired conditional branches.
#define EVT_BTAKEN           (1u << 9)  ///< Retired conditional branches taken.
#define EVT_RVC              (1u << 10) ///< Retired compressed instructions.

/** @brief mcountinhibit bits of counters 3 .. 11 (the ones the helpers below program). */
#define MHPMCTR_INHIBIT_MASK (0xFF8u)

/** @brief Start counters 3 .. 11: clear their bits in mcountinhibit (mcycle is left as it is). */
static inline void hpmcount_ext_en(void)
{
    uint32_t mask = MHPMCTR_INHIBIT_MASK;
    asm volatile("csrrc zero, 0x320, %0" ::"r"(mask));
}

/** @brief Freeze counters 3 .. 11: set their bits in mcountinhibit (values are kept). */
static inline void hpmcount_ext_dis(void)
{
    uint32_t mask = MHPMCTR_INHIBIT_MASK;
    asm volatile("csrrs zero, 0x320, %0" ::"r"(mask));
}

/*
 * Defines hpmevent_set_NAME(), hpmcounter_get_NAME() and hpmcounter_reset_NAME() for the counter
 * whose event CSR is EVENT_CSR and counter CSR is COUNTER_CSR, counting EVENT_MASK.
 */
#define DECL_MHPMCTR(NAME, EVENT_CSR, COUNTER_CSR, EVENT_MASK)                                     \
    static inline void hpmevent_set_##NAME(void)                                                   \
    {                                                                                              \
        asm volatile("csrw " #EVENT_CSR ", %0" ::"r"((uint32_t)(EVENT_MASK)));                     \
    }                                                                                              \
    static inline uint32_t hpmcounter_get_##NAME(void)                                             \
    {                                                                                              \
        uint32_t v;                                                                                \
        asm volatile("csrr %0, " #COUNTER_CSR : "=r"(v));                                          \
        return v;                                                                                  \
    }                                                                                              \
    static inline void hpmcounter_reset_##NAME(void)                                               \
    {                                                                                              \
        asm volatile("csrw " #COUNTER_CSR ", zero");                                               \
    }

DECL_MHPMCTR(ld_stall, 0x323, 0xB03, EVT_LD_STALL)
DECL_MHPMCTR(jr_stall, 0x324, 0xB04, EVT_JR_STALL)
DECL_MHPMCTR(imiss, 0x325, 0xB05, EVT_IMISS)
DECL_MHPMCTR(ld, 0x326, 0xB06, EVT_LD)
DECL_MHPMCTR(st, 0x327, 0xB07, EVT_ST)
DECL_MHPMCTR(jump, 0x328, 0xB08, EVT_JUMP)
DECL_MHPMCTR(branch, 0x329, 0xB09, EVT_BRANCH)
DECL_MHPMCTR(btaken, 0x32A, 0xB0A, EVT_BTAKEN)
DECL_MHPMCTR(rvc, 0x32B, 0xB0B, EVT_RVC)

#undef DECL_MHPMCTR

/** @brief Select the event of each of counters 3 .. 11, as in the table above. */
static inline void hpmevent_configure_all(void)
{
    hpmevent_set_ld_stall();
    hpmevent_set_jr_stall();
    hpmevent_set_imiss();
    hpmevent_set_ld();
    hpmevent_set_st();
    hpmevent_set_jump();
    hpmevent_set_branch();
    hpmevent_set_btaken();
    hpmevent_set_rvc();
}

/** @brief Clear counters 3 .. 11 (lower 32 bits). */
static inline void hpmcounter_reset_all(void)
{
    hpmcounter_reset_ld_stall();
    hpmcounter_reset_jr_stall();
    hpmcounter_reset_imiss();
    hpmcounter_reset_ld();
    hpmcounter_reset_st();
    hpmcounter_reset_jump();
    hpmcounter_reset_branch();
    hpmcounter_reset_btaken();
    hpmcounter_reset_rvc();
}
/** @} */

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

#endif