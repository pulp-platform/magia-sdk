// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef PARALLEL_GROUPS_PARAMS_H
#define PARALLEL_GROUPS_PARAMS_H

#include <stdint.h>

#define N (64) ///< INT32 elements per vector.

/** @brief Task parameters, written by the CV32 core in its L1. */
typedef struct {
    uint32_t x;     ///< L1 address of X[N].
    uint32_t y;     ///< L1 address of Y[N].
    uint32_t out_a; ///< L1 address of OUT_A[N] = X + Y (group A).
    uint32_t out_b; ///< L1 address of OUT_B[N] = X - Y (group B).
} parallel_groups_params_t;

#endif // PARALLEL_GROUPS_PARAMS_H
