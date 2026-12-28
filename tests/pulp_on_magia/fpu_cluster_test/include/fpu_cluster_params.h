// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef FPU_CLUSTER_PARAMS_H
#define FPU_CLUSTER_PARAMS_H

/*
 * The task gets the address of its tile's result area (one word per cluster core) as its
 * argument. Each core writes FPU_RESULT_MAGIC | its number of mismatches there.
 */
#define FPU_RESULT_MAGIC (0xFEED0000u)
#define FPU_RESULT_MASK  (0xFFFF0000u)

#endif // FPU_CLUSTER_PARAMS_H
