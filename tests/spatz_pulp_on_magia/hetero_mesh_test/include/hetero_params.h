// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef HETERO_PARAMS_H
#define HETERO_PARAMS_H

#include <stdint.h>

/** @brief Spatz task parameters: Z[n] = X[n] + Y[n], FP16, written by the CV32 core in its L1. */
typedef struct {
    uint32_t x_addr; ///< L1 address of X.
    uint32_t y_addr; ///< L1 address of Y.
    uint32_t z_addr; ///< L1 address of Z.
    uint32_t n_size; ///< Number of elements.
} vecsum_params_t;

/*
 * PULP task: its argument is the address of its tile's result area (one word per cluster core).
 * Core c writes CL_GOLDEN(c) = sum of (c + i) for i in 0 .. CL_CHUNK - 1.
 */
#define CL_CHUNK     (8u)
#define CL_GOLDEN(c) ((CL_CHUNK) * (c) + ((CL_CHUNK) * ((CL_CHUNK) - 1u)) / 2u)

#endif // HETERO_PARAMS_H
