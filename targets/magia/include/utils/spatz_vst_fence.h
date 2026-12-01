// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Conti <f.conti@unibo.it>
//
/**
 * @file
 * @brief SPATZ_VST_FENCE: a workaround for a Spatz RTL deadlock with vector stores.
 *
 * This header is force-included in every Spatz task (see spatz_helpers.cmake; the flags are set
 * in cmake/spatz_config.cmake).
 *
 * @par How to use it
 * Put SPATZ_VST_FENCE right after every vector store. Example:
 * @code
 * asm volatile("vse32.v v0, (%0)" SPATZ_VST_FENCE ...);
 * @endcode
 *
 * @par The bug
 * If Snitch offloads an instruction to Spatz (e.g. a scalar mul) while a vector store is still
 * in flight, the VFU and the VLSU can deadlock.
 *
 * @par How it works
 * The fence is a dummy scalar load: "lw zero, 0(sp)". Snitch does not issue a scalar load while
 * a vector store is still in flight (it stalls on acc_mem_str_cnt_q != 0, see snitch.sv). So the
 * load, and everything after it, waits until the store has finished. A plain `fence` instruction
 * does not work here: it only waits for the scalar LSU, not for Spatz.
 *
 * @par Enabling / disabling
 * On by default. Turn it off (the macro becomes empty) with
 * `make build spatz_vst_fence=0` (CMake: `-DSPATZ_VST_FENCE=0`), which compiles the tasks with
 * SPATZ_VST_FENCE_EN=0.
 */

#ifndef SPATZ_VST_FENCE_H
#define SPATZ_VST_FENCE_H

#if defined(SPATZ_VST_FENCE_EN) && SPATZ_VST_FENCE_EN
/** @brief Store fence (enabled): appends `lw zero, 0(sp)` to an asm string. */
#define SPATZ_VST_FENCE "\n\tlw zero, 0(sp)"
#else
/** @brief Store fence (disabled by SPATZ_VST_FENCE_EN == 0): empty string. */
#define SPATZ_VST_FENCE ""
#endif

#endif // SPATZ_VST_FENCE_H
