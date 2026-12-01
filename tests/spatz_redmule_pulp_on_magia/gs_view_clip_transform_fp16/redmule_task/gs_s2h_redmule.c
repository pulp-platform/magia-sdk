// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// RedMulE part of gs_view_clip_transform_fp16, run by the CV32.
//
// RedMulE is a HWPE: the CV32 writes the job into its memory-mapped registers
// (REDMULE_MM = 1) and triggers it. The job is a MATMUL, Y = X W, so Y needs no
// clearing (a GEMM, Y = X W + Y, would accumulate onto the previous chunk). The
// register sequence is the one of redmule_mm_mcnfig_op + redmule_mm_marith +
// redmule_mm_commit_trigger (utils/redmule_isa_utils.h), written out here with
// the register macros only.
//
// Shapes: X [m x n], W [n x k], Y [m x k], fp16, row-major, dense. RedMulE writes
// Y in blocks of 8 rows: m must be a multiple of 8 (here m = 8).

#include <stdint.h>

#include "tile.h"
#include "gs_s2h_params.h"

#define RM_W(reg, v) HWPE_WRITE((v), (REDMULE_REG_OFFS + (reg)))

void gs_s2h_redmule_matmul(uint32_t x, uint32_t w, uint32_t y, uint32_t m, uint32_t n, uint32_t k)
{
    RM_W(REDMULE_MCFG0_PTR, (k << 16) | m);
    RM_W(REDMULE_MCFG1_PTR, (0x1u << 25) | (0x1u << 23) | (REDMULE_OP_MATMUL << REDMULE_MCFG1_OP_SHIFT) | n);
    RM_W(REDMULE_MCFG2_PTR, 0);
    RM_W(REDMULE_REG_X_PTR, x);
    RM_W(REDMULE_REG_W_PTR, w);
    RM_W(REDMULE_REG_Z_PTR, y);
    RM_W(REDMULE_ARITH_PTR, (0x1u << 10) | (0x1u << 7));   // fp16 operation / format
    HWPE_WRITE(0, REDMULE_TRIGGER);                         // commit and trigger
}
