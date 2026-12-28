// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef HELLO_REDMULE_PARAMS_H
#define HELLO_REDMULE_PARAMS_H

#include <stdint.h>

#define M_SIZE (1)  ///< Rows of X, Y and Z (one row keeps the simulation short).
#define N_SIZE (64) ///< Columns of X, rows of W.
#define K_SIZE (64) ///< Columns of W, Y and Z.

/** @brief Task parameters, written by the CV32 core in its L1. */
typedef struct {
    uint32_t x;        ///< L1 address of X [M x N] (read only).
    uint32_t w;        ///< L1 address of W [N x K] (read only).
    uint32_t y;        ///< L1 address of core 0's Y [M x K]: bias in, result out.
    uint32_t y_stride; ///< Bytes between the Y of consecutive cluster cores.
} hello_redmule_params_t;

#endif // HELLO_REDMULE_PARAMS_H
