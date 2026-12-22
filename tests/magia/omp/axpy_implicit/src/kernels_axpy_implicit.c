// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// kernels_axpy_implicit.c - axpy (y = alpha * x + y) written as plain OpenMP.
//
// Same computation as tests/magia/omp/axpy (port of the HERO axpy_snitch.c),
// without its workarounds:
//
//   axpy (HERO style)                       | here
//   x, y passed as uint64_t device addresses| x, y are the host pointers
//     (host: use_device_ptr + casts)        |   (host: just target data)
//   map(to: x_phys, y_phys, alpha, n)       | no map clause: x and y point
//   (volatile T) x; keeps the arguments     |   into the data of the
//   device function under __HERO_DEV        |   enclosing target data
//   manual split of y by omp_get_thread_num | omp parallel for
//
// The host libomptarget (cpu-benchmarks-collection libopenmptargetmagia)
// turns x and y into the device addresses of the data they point to. The
// fake host (test_axpy_implicit.c) writes those addresses into the argument
// slots itself. omp_tc=llvm23 only (32-bit unqualified device pointers).

#include <inttypes.h>

// y = alpha * x + y on device dev; x and y must be mapped by the caller
int axpy(int dev, const float *x, float *y, float alpha, uint32_t n)
{
#pragma omp target device(dev)
#pragma omp parallel for
    for (uint32_t i = 0; i < n; i++)
        y[i] = alpha * x[i] + y[i];
    return 0;
}
