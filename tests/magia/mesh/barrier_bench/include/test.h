// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#ifndef TEST_H
#define TEST_H

#define WARMUP     (4)    ///< Untimed barriers before each measurement (code and data warm-up).
#define N_ITERS    (32)   ///< Timed back-to-back barriers.
#define LATE_DELAY (4000) ///< NOPs the late tile waits, so that the others are already waiting.

#define NOC_GATHER_OFFSET  (0x1000) ///< L1 offset of the NoC barrier gather words (one per type).
#define NOC_RELEASE_OFFSET (0x1040) ///< L1 offset of the NoC barrier release words (one per type).
#define NOC_BARRIER_OFFSET (0x1080) ///< L1 offset of the floo_narrow_barrier_*() words (per type).

#endif // TEST_H
