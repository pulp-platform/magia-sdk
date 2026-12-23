// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef HCI_BENCH_PARAMS_H
#define HCI_BENCH_PARAMS_H

/*
 * The task gets the L1 address of the stress area as its argument: cluster core c loads and
 * stores its own HCI_STRESS_STRIDE-byte slice of it.
 */
#define HCI_STRESS_ITERS  (4096)       ///< Load/store pairs per cluster core.
#define HCI_STRESS_OFF    (0x00060000) ///< L1 offset of the stress area.
#define HCI_STRESS_STRIDE (0x00000400) ///< Bytes per cluster core.

#endif // HCI_BENCH_PARAMS_H
