// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig   <cykoenig@iis.ee.ethz.ch>
// Enrico Zelioli <ezelioli@iis.ee.ethz.ch>
//
// MAGIA: port of hero-tools/apps/omp/basic/gesummv/gesummv.h (Snitch-only in HERO).
// The host wrapper takes the device (HERO: device(1)), the target region and
// its arguments are unchanged. SPMD as in HERO: every tile runs the target
// region, the tiles take the place of the 8 Snitch compute cores and tile 0
// that of the DMA core (core_idx == 8):
//   - core_idx -> omp_get_thread_num(), pulp_barrier() -> omp_magia_barrier()
//     (kmp_magia.h); tile t computes rows I + t, I += number of tiles;
//   - the serial part (l1_tmp_1 += l1_tmp_2, copy to out) runs on tile 0 only;
//   - A, B, x, y and out are accessed directly in L2 (no DMA, no double buffering);
//   - l1_tmp_1 / l1_tmp_2 stay "declare target" globals, placed by the MAGIA
//     linker in the device data section in L2, shared by the tiles (no
//     .noinit_l1 section);
//   - no Snitch timers or device printf; fdotp is plain C.

#pragma once

#define DTYPE     float

#define MIN(A, B) (A < B ? A : B)
#define MAX_ELEM  (128 - 32) * 1024 / (sizeof(DTYPE))

#define CORES     8
#define BUF_SIZE  (512)

#pragma omp declare target

// Device helper functions
#ifdef __HERO_DEV

#include "kmp_magia.h" // omp_get_thread_num, omp_magia_barrier (SPMD)

// 32-bit dot-product: *c = a . b
static void
fdotp(__device const DTYPE *a, __device const DTYPE *b, __device DTYPE *c, unsigned int K)
{
    DTYPE acc = 0.0f;
    for (unsigned int k = 0; k < K; k++)
        acc += a[k] * b[k];
    *c = acc;
}

// out = alpha * A * x (HERO: core core_idx < 8 computes row I + core_idx)
int matvec(const uint32_t out,
           const uint32_t x,
           const uint32_t A,
           const DTYPE alpha,
           const int n,
           const int d)
{
    const int core_idx = omp_get_thread_num();
    const int nb_cores = omp_get_num_threads();

    for (int I = 0; I < d; I += nb_cores) {
        if (I + core_idx < d) {
            fdotp((__device DTYPE *)x,
                  &((__device DTYPE *)A)[(I + core_idx) * n],
                  &((__device DTYPE *)out)[I + core_idx],
                  n);
            ((__device DTYPE *)out)[I + core_idx] *= alpha;
        }
    }
    omp_magia_barrier(); // HERO: pulp_barrier() after matvec

    return 0;
}

#endif

__device DTYPE l1_tmp_1[BUF_SIZE];
__device DTYPE l1_tmp_2[BUF_SIZE];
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

        matvec((uint32_t)l1_tmp_1, x, A, alpha, n, d);

        matvec((uint32_t)l1_tmp_2, y, B, beta, n, d);

        // HERO: serial part on the DMA core (core_idx == 8) only
        if (omp_get_thread_num() == 0) {
            for (int i = 0; i < d; ++i)
                l1_tmp_1[i] += l1_tmp_2[i];

            // HERO: DMA l1_tmp_1 -> out
            for (int i = 0; i < d; ++i)
                ((__device DTYPE *)out)[i] = l1_tmp_1[i];
        }
        // final barrier: omptarget_magia.c, after the target region

#endif

    omp_exit:;
    }

    return 0;
}
