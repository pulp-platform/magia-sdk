// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

#include "tile.h"

int tile_ctrl_spatz_task(void)
{
    mmio32(mmio32(SPATZ_DATA)) = 0x5C5C5C5C;
    return 0;
}
