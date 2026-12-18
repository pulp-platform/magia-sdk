// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#ifndef _TEST_SOFT_BARRIER_INCLUDE_GUARD_
#define _TEST_SOFT_BARRIER_INCLUDE_GUARD_

#include "utils/barrier_utils.h"

#define MAX_DELAY   (400) ///< Upper bound of the per-round arrival delay, in NOPs.

/** @name Per-tile L1 words (offsets from the tile's L1 base) written before each barrier.
 *  @{ */
#define GLOBAL_WORD (0x100)
#define ROW_WORD    (0x104)
#define COLUMN_WORD (0x108)
/** @} */

#endif //_TEST_SOFT_BARRIER_INCLUDE_GUARD_
