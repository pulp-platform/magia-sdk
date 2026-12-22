// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig   <cykoenig@iis.ee.ethz.ch>
// Enrico Zelioli <ezelioli@iis.ee.ethz.ch>
//
// MAGIA: gesummv of ../../gesummv/src/gesummv.h with the iDMA moving data
// L2 <-> L1, as the HERO Snitch version does with its DMA core. The host
// wrapper (device as parameter), the target region and its arguments are the
// same as in gesummv.h (same fake host).
// SPMD: tile t computes rows r = t, t + T, t + 2T, ... (T = number of tiles),
// as in gesummv.h, but each tile:
//   1) copies x, y (whole) and its rows of A and B from L2 to its own L1
//      (iDMA L2 -> L1; the rows are T apart in L2: one 2D transfer per matrix);
//   2) computes out[r] = alpha * A[r] . x + beta * B[r] . y for its rows, in L1;
//   3) copies its out[r] back to L2 (iDMA L1 -> L2, 2D: one float every T).
// Differences from gesummv.h: each tile computes the whole result of its rows,
// so the shared l1_tmp_1/l1_tmp_2 buffers in L2, the barriers after each matvec
// and the serial sum on tile 0 are gone; the only barrier left is the final one
// of omptarget_magia.c. The data of a tile must fit in its L1 (no double
// buffering).

#pragma once

#define DTYPE     float

#define MIN(A, B) (A < B ? A : B)
#define MAX_ELEM  (128 - 32) * 1024 / (sizeof(DTYPE))

#define CORES     8
#define BUF_SIZE  (512)

#pragma omp declare target

// Device helper functions
#ifdef __HERO_DEV

#include "kmp_magia.h"               // omp_get_thread_num/num_threads, omp_magia_idma_wait
#include "idma.h"                    // magia-sdk: idma_memcpy_1d/2d (hal)
#include "addr_map/tile_addr_map.h" // magia-sdk: L1_BASE, L1_TILE_OFFSET, L1_SIZE

#define IDMA_L2_TO_L1 0
#define IDMA_L1_TO_L2 1

// 32-bit dot-product: a . b
static DTYPE fdotp(__device const DTYPE *a, __device const DTYPE *b, unsigned int K)
{
    DTYPE acc = 0.0f;
    for (unsigned int k = 0; k < K; k++)
        acc += a[k] * b[k];
    return acc;
}

// out[r] = alpha * A[r] . x + beta * B[r] . y for the rows r of this tile
static void gesummv_tile(const uint32_t out,
                         const uint32_t A,
                         const uint32_t B,
                         const uint32_t x,
                         const uint32_t y,
                         const DTYPE alpha,
                         const DTYPE beta,
                         const uint32_t n,
                         const uint32_t d)
{
    const uint32_t core_idx = omp_get_thread_num();
    const uint32_t nb_cores = omp_get_num_threads();
    if (core_idx >= d) // more tiles than rows
        return;

    const uint32_t rows      = (d - core_idx + nb_cores - 1) / nb_cores; // rows of this tile
    const uint32_t row_bytes = n * sizeof(DTYPE);
    const uint32_t row_std   = nb_cores * row_bytes; // distance between two rows of the tile in L2

    // L1 of this tile: x | y | A rows | B rows | out rows
    const uint32_t x_l1   = L1_BASE + core_idx * L1_TILE_OFFSET;
    const uint32_t y_l1   = x_l1 + row_bytes;
    const uint32_t A_l1   = y_l1 + row_bytes;
    const uint32_t B_l1   = A_l1 + rows * row_bytes;
    const uint32_t out_l1 = B_l1 + rows * row_bytes;
    if (out_l1 + rows * sizeof(DTYPE) - x_l1 > L1_SIZE)
        return; // does not fit in L1: out is left unwritten, the host reports it

    // 1) L2 -> L1. Jobs of one direction complete in issue order: waiting on
    //    the last one waits for all four.
    idma_memcpy_1d(IDMA_L2_TO_L1, x, x_l1, row_bytes);
    idma_memcpy_1d(IDMA_L2_TO_L1, y, y_l1, row_bytes);
    idma_memcpy_2d(IDMA_L2_TO_L1, A + core_idx * row_bytes, A_l1, row_bytes, row_std, rows);
    uint32_t job =
        idma_memcpy_2d(IDMA_L2_TO_L1, B + core_idx * row_bytes, B_l1, row_bytes, row_std, rows);
    omp_magia_idma_wait(IDMA_L2_TO_L1, job);

    // 2) compute in L1
    __device const DTYPE *xv = (__device const DTYPE *)x_l1;
    __device const DTYPE *yv = (__device const DTYPE *)y_l1;
    __device DTYPE *o        = (__device DTYPE *)out_l1;
    for (uint32_t k = 0; k < rows; k++) {
        __device const DTYPE *a = (__device const DTYPE *)(A_l1 + k * row_bytes);
        __device const DTYPE *b = (__device const DTYPE *)(B_l1 + k * row_bytes);
        o[k] = alpha * fdotp(a, xv, n) + beta * fdotp(b, yv, n);
    }

    // 3) L1 -> L2: out[core_idx + k * nb_cores] = o[k]. The region ends (and
    //    the host reads out) after the final barrier in omptarget_magia.c.
    job = idma_memcpy_2d(IDMA_L1_TO_L2,
                         out + core_idx * sizeof(DTYPE),
                         out_l1,
                         sizeof(DTYPE),
                         nb_cores * sizeof(DTYPE),
                         rows);
    omp_magia_idma_wait(IDMA_L1_TO_L2, job);
}

#endif

#pragma omp end declare target

int gesummv(int dev,
            uint32_t out_,
            uint32_t A_,
            uint32_t B_,
            uint32_t x_,
            uint32_t y_,
            DTYPE alpha_,
            DTYPE beta_,
            int n_,
            int d_)
{

    if (n_ * 9 > MAX_ELEM) {
        printf("Error : Size too large\n\r");
        return -1;
    }

#pragma omp target device(dev) map(to : n_, d_, out_, A_, B_, x_, y_)
    {
        // Avoid argument optimization
        volatile uint32_t out__ = out_;
        volatile uint32_t A__   = A_;
        volatile uint32_t B__   = B_;
        volatile uint32_t x__   = x_;
        volatile uint32_t y__   = y_;
        volatile DTYPE alpha__  = alpha_;
        volatile DTYPE beta__   = beta_;
        volatile uint32_t n__   = n_;
        volatile uint32_t d__   = d_;

        // Device kernel
#ifdef __HERO_DEV

        const uint32_t n   = n_;
        const uint32_t d   = d_;
        const uint32_t out = out_;
        const uint32_t A   = A_;
        const uint32_t B   = B_;
        const uint32_t x   = x_;
        const uint32_t y   = y_;
        const DTYPE alpha  = alpha_;
        const DTYPE beta   = beta_;

        // MAGIA: no device printf ("Wrong parameters"): the HERO sysroot declares
        // printf with a 64-bit host pointer, the SDK printf expects a 32-bit one.
        if (!n || !d || !out || !A || !B || !x || !y || n > BUF_SIZE) {
            goto omp_exit;
        }

        // Replaces matvec(l1_tmp_1, x, A, alpha), matvec(l1_tmp_2, y, B, beta)
        // and the serial sum + copy to out on tile 0 of gesummv.h
        gesummv_tile(out, A, B, x, y, alpha, beta, n, d);
        // final barrier: omptarget_magia.c, after the target region

#endif

    omp_exit:;
    }

    return 0;
}
