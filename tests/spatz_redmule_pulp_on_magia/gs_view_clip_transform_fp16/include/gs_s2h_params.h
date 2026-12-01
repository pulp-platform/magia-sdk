// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// gs_view_clip_transform_fp16 -- shared between the CV32 control core, Spatz and
// the PULP cluster.
//
// Stage 2 of the 3DGS preprocessing chain with fp16 operands, every engine on
// the part it is built for:
//   RedMulE   the transform, one GEMM per tile of GS_S2H_KT Gaussians:
//               Yt[8 x KT] = Wt[8 x 4] * Pt[4 x KT]
//             Pt = rows x, y, z, 1 of the tile (the homogeneous 1 is a constant
//             row in L1), Wt = [V ; P V] (world -> view, world -> clip). This is
//             the transpose of  [x y z 1][M x 4] * [V^T | (PV)^T][4 x 8]:  the
//             same products, but the 8 outputs fill RedMulE's 8 array rows, the
//             Gaussians run along its 16 columns, and inputs / outputs stay SoA.
//   PULP      near flag of each Gaussian, view z > 0.2: an integer compare on the
//             fp16 bit pattern (a positive fp16 orders like its bits as int16).
//   Spatz     the same flag on a slice of the tile (GS_S2H_SPATZ columns), with
//             integer vector ops (no masks).
// The near flags of tile j run while RedMulE computes tile j + 1.
//
// Per tile, in L1 (fp16, SoA, row length KT):
//   IN   x y z 1                               (4 rows; the DMA writes rows 0..2)
//   OUT  vx vy vz vw | cx cy cz cw | near      (8 fp16 rows + 1 uint16 row)
// A chunk of GS_S2H_CB Gaussians is CB / KT consecutive tiles; two chunk buffers
// (double buffering), tiles streamed L2 <-> L1 by the iDMA tile by tile.

#ifndef GS_S2H_PARAMS_H_
#define GS_S2H_PARAMS_H_

#include <stdint.h>

#define GS_S2H_NT      4096    // Gaussians streamed per tile
#define GS_S2H_CB      1024    // chunk (Gaussians per L1 buffer)
#ifndef GS_S2H_KT
#define GS_S2H_KT      256
#endif
#ifndef GS_S2H_SPATZ
#define GS_S2H_SPATZ   32      // near flags of a tile done by Spatz (the rest by PULP)
#endif
#define GS_S2H_NTILE   (GS_S2H_CB / GS_S2H_KT)
#define GS_S2H_NIN     3       // fp16 rows from L2
#define GS_S2H_NY      8       // fp16 rows computed by RedMulE
#define GS_S2H_NOUT    9       // rows to L2: 8 fp16 + near flag
#define GS_S2H_MAC     32      // RedMulE MAC per Gaussian (8 x 4)

#if (GS_S2H_CB % GS_S2H_KT) != 0 || GS_S2H_KT > 1024
#error "GS_S2H_KT must divide GS_S2H_CB and be at most 1024"
#endif
// Spatz: e16, LMUL = 2 -> 32 elements per strip; PULP: 8 cores x 2 flags per word
#if (GS_S2H_SPATZ % 32) != 0 || ((GS_S2H_KT - GS_S2H_SPATZ) % 16) != 0 || GS_S2H_SPATZ > GS_S2H_KT
#error "GS_S2H_SPATZ must be a multiple of 32, KT - SPATZ a multiple of 16"
#endif

// L1 layout (offsets from the tile's L1 base)
#define GS_S2H_L1_OFF_SPATZ_P  (0x000)  // gs_s2h_params_t for Spatz
#define GS_S2H_L1_OFF_PULP_P   (0x080)  // gs_s2h_params_t for PULP
#define GS_S2H_L1_OFF_WT       (0x100)  // Wt [8 x 4] fp16, 64 B
#define GS_S2H_L1_OFF_BUF      (0x400)  // 2 chunk buffers
#define GS_S2H_TILE_IN         (4 * 2 * GS_S2H_KT)               // bytes of one IN tile
#define GS_S2H_TILE_OUT        (GS_S2H_NOUT * 2 * GS_S2H_KT)     // bytes of one OUT tile
#define GS_S2H_L1_BUF_SIZE     (GS_S2H_NTILE * (GS_S2H_TILE_IN + GS_S2H_TILE_OUT))

#define GS_S2H_ONE16           0x3C00u  // fp16 1.0

// Spatz / PULP parameter block (one per engine, in L1, written by the CV32 per tile)
typedef struct {
    uint32_t in;        // L1 address of the first view z (fp16) of this engine
    uint32_t out;       // L1 address of its first near flag (uint16)
    uint32_t count;     // Gaussians for this engine
    uint32_t near16;    // fp16 bits of the near plane (0 < near)
} gs_s2h_params_t;      // 16 B

// RedMulE job, CV32 side (redmule_task/gs_s2h_redmule.c): Y[m x k] = X[m x n] W[n x k],
// fp16, no accumulation; returns at once, completion by eu_redmule_wait()
void gs_s2h_redmule_matmul(uint32_t x, uint32_t w, uint32_t y, uint32_t m, uint32_t n, uint32_t k);

#endif
