// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig   <cykoenig@iis.ee.ethz.ch>
// Enrico Zelioli <ezelioli@iis.ee.ethz.ch>
//
// MAGIA: target regions of hero-tools/apps/omp/basic/gesummv/main.c (kernel_1 and,
// through gesummv_dma.h, gesummv with the iDMA). main() is replaced by the fake
// host in test_gesummv_dma.c. Same file as ../../gesummv/src/kernels_gesummv.c
// apart from the included header.

// The device pass also parses the host function gesummv(), although it only
// emits the target region: the host calls must be declared in both passes.
////// HERO_1 includes /////
#ifdef __HERO_DEV
#include <stdint.h>
#include <stdio.h> // device sysroot, declarations only
#include "hero_64_magia.h"
////// HOST includes /////
#else
// Host side, also compiled by clang for RTEMS (test_ompc_gesummv_dma in
// cpu-benchmarks-collection): minimal declarations instead of the Linux
// headers of main.c.
typedef unsigned int uint32_t;
int printf(const char *, ...);
#endif
///// ALL includes /////
#include "gesummv_dma.h"
///// END includes /////

void kernel_1(int dev)
{
#pragma omp target device(dev)
    asm volatile("nop");
}
