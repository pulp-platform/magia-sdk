// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// MAGIA: axpy with the iDMA moving data L2 <-> L1, as the HERO Snitch kernel
// (hero-tools/apps/omp/basic/axpy/axpy_snitch.c) does with its DMA core.
// Same host wrapper (device as parameter) and split of y as omp/axpy,
// but each tile:
//   1) copies its block of x and y from L2 to its own L1 (iDMA, L2 -> L1);
//   2) computes y = alpha * x + y in L1;
//   3) copies its block of y back to L2 (iDMA, L1 -> L2).
// Single buffer: the whole block of each tile fits in L1 (no double buffering).
// The kernel starts the transfers with the SDK iDMA driver (hal idma.h, integer
// arguments only) and waits with omp_magia_idma_wait() from the runtime:
// mg_idma.h cannot be compiled by the HERO clang (see kmp_magia.c).

//////////////////////////////
// Host wrapper             //
//////////////////////////////

#include <inttypes.h>

void dev_axpy_dma(uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n);

int axpy_dma(int dev, uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n)
{
#pragma omp target device(dev) map(to : x_phys, y_phys, alpha, n)
    {
        (volatile uint64_t)x_phys;
        (volatile uint64_t)y_phys;
        (volatile float)alpha;
        (volatile uint32_t)n;
#ifdef __HERO_DEV
        dev_axpy_dma(x_phys, y_phys, alpha, n);
#endif
    }
    return 0;
}

//////////////////////////////
// Device Kernel            //
//////////////////////////////

#ifdef __HERO_DEV

#include "hero_64_magia.h"
#include "kmp_magia.h"               // omp_get_thread_num/num_threads, omp_magia_idma_wait
#include "idma.h"                    // magia-sdk: idma_memcpy_1d (hal)
#include "addr_map/tile_addr_map.h" // magia-sdk: L1_BASE, L1_TILE_OFFSET

#define IDMA_L2_TO_L1 0
#define IDMA_L1_TO_L2 1

#pragma omp declare target

void dev_axpy_dma(uint64_t x_phys, uint64_t y_phys, float alpha, uint32_t n)
{
    if (!x_phys || !y_phys || !n)
        return;

    // Same block of y as tests/magia/omp/axpy
    const uint32_t core_idx = omp_get_thread_num();
    const uint32_t nb_cores = omp_get_num_threads();
    const uint32_t chunk    = n / nb_cores;
    const uint32_t extra    = n % nb_cores; // the first `extra` tiles take one more
    const uint32_t start    = core_idx * chunk + (core_idx < extra ? core_idx : extra);
    const uint32_t len      = chunk + (core_idx < extra ? 1 : 0);
    if (!len)
        return;

    const uint32_t bytes = len * sizeof(float);
    const uint32_t x_l2  = (uint32_t)x_phys + start * sizeof(float);
    const uint32_t y_l2  = (uint32_t)y_phys + start * sizeof(float);

    // L1 buffers of this tile (global address of its L1, as the mesh idma_* tests)
    const uint32_t l1  = L1_BASE + core_idx * L1_TILE_OFFSET;
    const uint32_t x_l1 = l1;
    const uint32_t y_l1 = l1 + ((bytes + 7u) & ~7u);

    // 1) L2 -> L1. Jobs of one direction complete in issue order: waiting on
    //    the last one (y) waits for both.
    idma_memcpy_1d(IDMA_L2_TO_L1, x_l2, x_l1, bytes);
    uint32_t job = idma_memcpy_1d(IDMA_L2_TO_L1, y_l2, y_l1, bytes);
    omp_magia_idma_wait(IDMA_L2_TO_L1, job);

    // 2) y = alpha * x + y, in L1
    __device float *x = (__device float *)x_l1;
    __device float *y = (__device float *)y_l1;
    for (uint32_t i = 0; i < len; i++) {
        y[i] = alpha * x[i] + y[i];
    }

    // 3) L1 -> L2, then wait: the region ends (and the host reads y) only
    //    after the final barrier in omptarget_magia.c
    job = idma_memcpy_1d(IDMA_L1_TO_L2, y_l2, y_l1, bytes);
    omp_magia_idma_wait(IDMA_L1_TO_L2, job);
}

#pragma omp end declare target

#endif
