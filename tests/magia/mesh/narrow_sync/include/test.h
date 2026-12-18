// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Carlotta Chiarini, Fondazione Chips-IT

#ifndef _TEST_NARROW_SYNC_INCLUDE_GUARD_
#define _TEST_NARROW_SYNC_INCLUDE_GUARD_

#include <stdint.h>

// Offset in the page of the narrow collectives (below NARROW_COLL_SIZE)
#define MEM_OFFSET          (0x0)
#define FLOO_SYNC_WORD      (0x12345678)

#define DESTINATION_HART_ID (3)

#endif
