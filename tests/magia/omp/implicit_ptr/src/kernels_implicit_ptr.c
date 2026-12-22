// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// kernels_implicit_ptr.c - target regions that use host pointers directly,
// written as plain OpenMP: no device addresses passed as integers, no
// use_device_ptr, no __HERO_DEV device functions.
//
// A pointer used in a target region without a map clause is treated as a
// zero-length array section (OpenMP 5.x): if it points into data already
// mapped on the device (by an enclosing target data or a target enter data
// of the caller), the device code gets the device address of that data;
// otherwise it gets the pointer unchanged. Clang passes such a pointer as a
// TO | PTR_AND_OBJ | TARGET_PARAM | IMPLICIT entry, which the host
// libomptarget translates (cpu-benchmarks-collection libopenmptargetmagia,
// pointerArg()). The fake host (test_implicit_ptr.c) writes the translated
// values into the argument slots itself. Note: firstprivate(p) is different,
// p keeps its host value on the device (clang passes it as a LITERAL).
//
// Every tile runs the target region (SPMD); "omp parallel for" splits the
// loops across the tiles (kmp_magia.c). ip_probe writes the same value from
// every tile.
//
// Only for omp_tc=llvm23: there unqualified pointers are 32-bit device
// pointers, as the host libomptarget passes them.

#include <inttypes.h>
#include "implicit_ptr.h"

int ip_scale(int dev, int32_t *a, int32_t k, uint32_t n)
{
#pragma omp target device(dev)
#pragma omp parallel for
    for (uint32_t i = 0; i < n; i++)
        a[i] = a[i] * k + (int32_t)i;
    return 0;
}

int ip_copy(int dev, const int32_t *src, int32_t *dst, uint32_t n)
{
#pragma omp target device(dev)
#pragma omp parallel for
    for (uint32_t i = 0; i < n; i++)
        dst[i] = src[i] + 1;
    return 0;
}

int ip_explicit(int dev, int32_t *a, uint32_t n)
{
#pragma omp target device(dev) map(tofrom : a[0:n])
#pragma omp parallel for
    for (uint32_t i = 0; i < n; i++)
        a[i] = -a[i];
    return 0;
}

int ip_probe(int dev, const int32_t *p, uint32_t *out)
{
#pragma omp target device(dev)
    *out = (uint32_t)(uintptr_t)p;
    return 0;
}
