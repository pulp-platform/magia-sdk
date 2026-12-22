// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig   <cykoenig@iis.ee.ethz.ch>
// Enrico Zelioli <ezelioli@iis.ee.ethz.ch>
//
// MAGIA: port of hero-tools/apps/omp/basic/axpy/axpy_snitch.c.
// The host wrapper takes the device (HERO: device(1)): an RTEMS host built by
// clang uses both MAGIA devices. SPMD as in HERO: the device kernel runs on the
// control core (CV32E40P) of every tile, each tile updates its own block of y
// (core_idx -> omp_get_thread_num()). x and y are accessed directly in L2: no
// Snitch L1 double buffering or DMA core. The hand-written Snitch asm loop
// (F registers, flw/fsw) is replaced by plain C, compiled to zfinx fmadd.s.

//////////////////////////////
// Host wrapper             //
//////////////////////////////

#include <inttypes.h>

void dev_axpy(uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n);

int axpy(int dev, uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n)
{
#pragma omp target device(dev) map(to : x_phys, y_phys, alpha, n)
    {
        (volatile uint64_t)x_phys;
        (volatile uint64_t)y_phys;
        (volatile float)alpha;
        (volatile uint32_t)n;
#ifdef __HERO_DEV
        dev_axpy(x_phys, y_phys, alpha, n);
#endif
    }
    return 0;
}

//////////////////////////////
// Device Kernel            //
//////////////////////////////

#ifdef __HERO_DEV

#include "hero_64_magia.h"
#include "kmp_magia.h" // omp_get_thread_num, omp_get_num_threads (SPMD)

#pragma omp declare target

void dev_axpy(uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n)
{

    if (!x_phys || !y_phys || !n)
        return;

    // Device-side (32-bit) pointers to the buffers in L2
    __device float *x = (__device float *)(uint32_t)x_phys;
    __device float *y = (__device float *)(uint32_t)y_phys;

    // Old version (LLVM 15 llc emitted soft-float calls from C, so the FPU was
    // reached through zfinx inline asm):
    // for (uint32_t i = 0; i < n; i++) {
    //     float yi = y[i];
    //     asm volatile("fmadd.s %[y], %[alpha], %[x], %[y]"
    //                  : [y] "+r"(yi)
    //                  : [alpha] "r"(alpha), [x] "r"(x[i]));
    //     y[i] = yi;
    // }

    // SPMD as in HERO: every tile runs dev_axpy, tile core_idx updates its
    // own contiguous block of y (HERO: l1_buf_y[..][core_idx]).
    const uint32_t core_idx = omp_get_thread_num();
    const uint32_t nb_cores = omp_get_num_threads();
    const uint32_t chunk    = n / nb_cores;
    const uint32_t extra    = n % nb_cores; // the first `extra` tiles take one more
    const uint32_t start    = core_idx * chunk + (core_idx < extra ? core_idx : extra);
    const uint32_t end      = start + chunk + (core_idx < extra ? 1 : 0);

    // y = alpha * x + y. With the CV32 llc (omp/hero_magia.cmake) this compiles
    // to one zfinx fmadd.s per element, with post-increment cv.lw/cv.sw.
    for (uint32_t i = start; i < end; i++) {
        y[i] = alpha * x[i] + y[i];
    }
    // final barrier: omptarget_magia.c, after the target region (HERO: pulp_barrier())
}

#pragma omp end declare target

#endif
