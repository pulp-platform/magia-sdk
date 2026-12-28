// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef VECTOR_ADD_PARAMS_H
#define VECTOR_ADD_PARAMS_H

#include <stdint.h>

#define LEN (2048) ///< FP32 elements per vector.

/** @brief Task parameters, written by the CV32 core in its L1. */
typedef struct {
    uint32_t src_a; ///< L1 address of A[LEN].
    uint32_t src_b; ///< L1 address of B[LEN].
    uint32_t dst;   ///< L1 address of DST[LEN] = A + B.
    uint32_t len;   ///< Number of elements.
} vector_add_params_t;

#endif // VECTOR_ADD_PARAMS_H
