// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef TEST_H
#define TEST_H

#define QOS_HART_ID (0) ///< Tile running the QoS races (every tile checks its registers).

/** @brief Arbiters checked: wide vs narrow, then the wide tree nodes up to RedMulE. */
#define N_ARB (1 + HCI_ARB_TREE_REDMULE + 1)

#define GEMM_DIM    (32)                          ///< RedMulE GEMM is GEMM_DIM^3.
#define MAT_BYTES   (GEMM_DIM * GEMM_DIM * 2)     ///< One FP16 matrix.
#define X_OFF       (0x10000)                     ///< L1 offset of X.
#define W_OFF       (X_OFF + MAT_BYTES)           ///< L1 offset of W.
#define Y_OFF       (W_OFF + MAT_BYTES)           ///< L1 offset of Y.
#define CORE_OFF    (Y_OFF + MAT_BYTES)           ///< L1 offset read by the core bursts.
#define BURST_WORDS (32)                          ///< One load per L1 bank.
#define CORE_BURSTS (6)                           ///< Core alone lasts about as long as RedMulE alone.
#define DMA_BYTES   (0x4000)                      ///< Bytes of the iDMA L2 -> L1 transfer.
#define DMA_OFF     (0x20000)                     ///< L1 offset written by the iDMA transfer.

#endif // TEST_H
