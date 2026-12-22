// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// kernels_globals.c - OpenMP offload with "declare target" globals: the
// device code reads g_in and g_k and writes g_out, which are not kernel
// arguments but globals of the MAGIA ELF (in L2, initialized by the ELF).
//
// The globals are declared outside __HERO_DEV, so that the host side sees
// them too: the compiler emits one offload entry per global (size != 0),
// next to the kernel entry. A host compiled by clang (test_ompc_globals in
// cpu-benchmarks-collection) maps each host global to its device copy and
// moves the data with "target update" and "map(always, ...)"; the fake host
// (test_globals.c) finds the device copies by name in the offload table.
//
// Every tile runs the target region and writes the same values (no work
// split), so the result does not depend on the number of tiles.

#include <inttypes.h>
#include "globals.h"

#pragma omp declare target
__device int32_t g_in[G_N] = G_IN_INIT;
__device int32_t g_out[G_N];
__device int32_t g_k = G_K_INIT;
#pragma omp end declare target

//////////////////////////////
// Host wrapper             //
//////////////////////////////

void dev_globals(int32_t add);

// g_out[i] = g_in[i] * g_k + add on device dev
int globals(int dev, int32_t add)
{
#pragma omp target device(dev) map(to : add)
    {
        (volatile int32_t)add;
#ifdef __HERO_DEV
        dev_globals(add);
#endif
    }
    return 0;
}

//////////////////////////////
// Device Kernel            //
//////////////////////////////

#ifdef __HERO_DEV

#include "hero_64_magia.h" // hero_load_* of the HERO chain (omp_tc=hero15)

#pragma omp declare target

void dev_globals(int32_t add)
{
    for (uint32_t i = 0; i < G_N; i++)
        g_out[i] = g_in[i] * g_k + add;
}

#pragma omp end declare target

#endif
