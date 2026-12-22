// Copyright 2024 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cyril Koenig <cykoenig@iis.ee.ethz.ch>
//
// MAGIA: target regions of hero-tools/apps/omp/basic/matvec/main.c (kernel_1 and,
// through matvec.h, matvec). main() is replaced by the fake host in
// test_matvec.c.

////// HERO_1 includes /////
// The device pass also parses the host function matvec(), although it only
// emits the target region: the host calls must be declared in both passes.
#ifdef __HERO_DEV
#include <stdint.h>
#include <stdio.h> // device sysroot, declarations only
#include "hero_64_magia.h"
////// HOST includes /////
#else
// Host side, also compiled by clang for RTEMS (test_ompc_matvec in
// cpu-benchmarks-collection): minimal declarations instead of the Linux
// headers of main.c.
typedef unsigned int uint32_t;
int printf(const char *, ...);
int snprintf(char *, __SIZE_TYPE__, const char *, ...);
#endif
///// ALL includes /////
void hero_add_timestamp(const char *, const char *, int); // libhero
#include "matvec.h"
///// END includes /////

void kernel_1(int dev)
{
#pragma omp target device(dev)
    asm volatile("nop");
}
