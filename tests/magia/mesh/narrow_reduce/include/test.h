// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Carlotta Chiarini, Fondazione Chips-IT

#ifndef _TEST_NARROW_REDUCE_INCLUDE_GUARD_
#define _TEST_NARROW_REDUCE_INCLUDE_GUARD_

#include <stdint.h>

#define MEM_OFFSET          (0x1000) ///< Result of the row / column reductions (and of the mesh one).
#define PARTIAL_OFFSET      (0x1004) ///< Partial results of the mesh reduction (column step).
#define EMPTY_WORD          (0xDEADBEEF) ///< Written before each reduction; no result takes it.

#define DESTINATION_HART_ID (3)

#endif
