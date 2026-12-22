// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// globals.h - sizes and initial values of the "declare target" globals of
// kernels_globals.c, shared with the hosts that check them (test_globals.c,
// test_ompc_globals in cpu-benchmarks-collection).

#pragma once

#define G_N      16
#define G_K_INIT 3
// g_in[i] = 10 * i + 1 in the ELF
#define G_IN_INIT                                                              \
    {1, 11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131, 141, 151}
#define G_IN_ELF(i) (10 * (int32_t)(i) + 1)
