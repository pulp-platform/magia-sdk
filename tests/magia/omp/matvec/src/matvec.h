// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig <cykoenig@iis.ee.ethz.ch>
//
// MAGIA: port of hero-tools/apps/omp/basic/matvec/matvec.h (generic, non-Snitch
// variant). The host wrapper takes the device (HERO: device(1)), the target
// region is unchanged. SPMD as in HERO: every tile runs the target region and
// "omp parallel for" splits the CORES rows of each block among the tiles (one
// thread per tile, kmp_magia.c). x and the rows of w are read directly from L2
// by the control core of each tile (HERO: L1 buffers filled by double-buffered
// DMA). fdotp_32b is plain C, compiled to zfinx FP instructions by the CV32 llc
// (omp/hero_magia.cmake).

#pragma once

#define DTYPE     float

#define MIN(A, B) (A < B ? A : B)
#define MAX_ELEM  (128 - 32) * 1024 / (sizeof(DTYPE))

#ifdef __HERO_DEV

#define CORES 8

#pragma omp declare target
// 32-bit dot-product: *c = a . b
static void
fdotp_32b(__device const DTYPE *a, __device const DTYPE *b, __device DTYPE *c, unsigned int K)
{
    DTYPE acc = 0.0f;
    for (unsigned int k = 0; k < K; k++)
        acc += a[k] * b[k];
    *c = acc;
}
#pragma omp end declare target

#endif // __HERO_DEV

int matvec(int dev,
           DTYPE *xout_,
           uint32_t xout_p_,
           DTYPE *x_,
           uint32_t x_p_,
           DTYPE *w_,
           uint32_t w_p_,
           int n_,
           int d_)
{

    if (n_ * 9 > MAX_ELEM) {
        printf("Error : Size too large\n\r");
        return -1;
    }

    char toprint[128];
    snprintf(toprint, 128, "enter_omp_matvec-%u", n_);
    hero_add_timestamp(toprint, __func__, 0);

#pragma omp target device(dev) map(to : n_, d_, xout_p_, x_p_, w_p_)
    {
        volatile uint32_t n      = n_;
        volatile uint32_t d      = d_;
        volatile uint32_t xout_p = xout_p_;
        volatile uint32_t x_p    = x_p_;
        volatile uint32_t w_p    = w_p_;

#ifdef __HERO_DEV

        if (!n || !d || !xout_p || !x_p || !w_p) {
            goto omp_exit;
        }

        __device DTYPE *x    = (__device DTYPE *)x_p;
        __device DTYPE *w    = (__device DTYPE *)w_p;
        __device DTYPE *xout = (__device DTYPE *)xout_p;

        for (int I = 0; I < d; I += CORES) {
#pragma omp parallel for
            for (int i = 0; i < CORES; i++) {
                if (I + i >= d)
                    goto end;
                fdotp_32b(x, &w[(I + i) * n], &xout[i + I], n);

            end:;
            }
        }

#endif

    omp_exit:;
    }
    hero_add_timestamp("enter_omp_end", __func__, 1);
    return 0;
}
