// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// MAGIA: OpenMP offload of a kernel that calls math.h functions (sinf, cosf).
// Checks that the picolibc math library built for rv32imc_zfinx runs on the
// CV32E40P FPU (zfinx instructions) instead of soft-float helpers.
// The host wrapper follows the axpy test (device as parameter); test_mathf.c
// is the fake host.

//////////////////////////////
// Host wrapper             //
//////////////////////////////

#include <inttypes.h>

void dev_mathf(uint64_t x_phys, uint64_t s_phys, uint64_t c_phys, uint32_t n);

int mathf(int dev, uint64_t x_phys, uint64_t s_phys, uint64_t c_phys,
          uint32_t n)
{
#pragma omp target device(dev) map(to : x_phys, s_phys, c_phys, n)
    {
        (volatile uint64_t)x_phys;
        (volatile uint64_t)s_phys;
        (volatile uint64_t)c_phys;
        (volatile uint32_t)n;
#ifdef __HERO_DEV
        dev_mathf(x_phys, s_phys, c_phys, n);
#endif
    }
    return 0;
}

//////////////////////////////
// Device Kernel            //
//////////////////////////////

#ifdef __HERO_DEV

#include <math.h> // device sysroot: declarations only, code from picolibc
#include "hero_64_magia.h"

#pragma omp declare target

// s[i] = sinf(x[i]), c[i] = cosf(x[i]). No work split: every tile computes the
// whole arrays and writes the same values, so the result does not depend on the
// number of tiles.
void dev_mathf(uint64_t x_phys, uint64_t s_phys, uint64_t c_phys, uint32_t n)
{

    if (!x_phys || !s_phys || !c_phys || !n)
        return;

    __device float *x = (__device float *)(uint32_t)x_phys;
    __device float *s = (__device float *)(uint32_t)s_phys;
    __device float *c = (__device float *)(uint32_t)c_phys;

    for (uint32_t i = 0; i < n; i++) {
        s[i] = sinf(x[i]);
        c[i] = cosf(x[i]);
    }
}

#pragma omp end declare target

#endif
