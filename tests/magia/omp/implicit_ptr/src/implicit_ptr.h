// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// implicit_ptr.h - sizes and host functions of kernels_implicit_ptr.c, shared
// by the fake host (test_implicit_ptr.c) and by the RTEMS sample
// test_ompc_implicit_ptr of cpu-benchmarks-collection.

#pragma once

#include <stdint.h>

#define IP_N   64 // elements of each array
#define IP_OFF 4  // offset of the pointers into the middle of an array

// a[i] = a[i] * k + i, i < n. a used without a map clause: it must point
// into data already mapped on dev.
int ip_scale(int dev, int32_t *a, int32_t k, uint32_t n);

// dst[i] = src[i] + 1, i < n. Same as ip_scale, with two pointers.
int ip_copy(int dev, const int32_t *src, int32_t *dst, uint32_t n);

// a[i] = -a[i], i < n, with map(tofrom: a[0:n]) on the target itself.
int ip_explicit(int dev, int32_t *a, uint32_t n);

// *out = the value of p seen by the device code (its 32 bits). out must be
// mapped on dev; p may point anywhere.
int ip_probe(int dev, const int32_t *p, uint32_t *out);
