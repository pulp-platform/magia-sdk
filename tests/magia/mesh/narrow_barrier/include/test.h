// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#ifndef _TEST_NARROW_BARRIER_INCLUDE_GUARD_
#define _TEST_NARROW_BARRIER_INCLUDE_GUARD_

#include <stdint.h>

#define LATE_DELAY     (1000)   ///< NOPs the late tile waits before writing its word.
#define B2B_ROUNDS     (64)     ///< Back-to-back rounds (no delay) per barrier type.
#define BARRIER_OFFSET (0x1000) ///< L1 offset of the barrier words (one per barrier type).
#define DATA_OFFSET    (0x1100) ///< L1 offset of each tile's data word.

#endif
