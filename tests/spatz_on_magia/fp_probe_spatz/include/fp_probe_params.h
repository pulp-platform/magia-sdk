// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef FP_PROBE_PARAMS_H_
#define FP_PROBE_PARAMS_H_

#include <stdint.h>

/* Every buffer is in the tile's L1. FP16 values travel as uint16_t bit patterns and FP32 values
 * as uint32_t, so that the CV32 side never does FP arithmetic on them. The sizes and the layout
 * of out32 are in test_data/data.h. */
typedef struct {
    uintptr_t cmp_a;     /* uint16_t[N_CMP]: left operands of the FP16 compares   */
    uintptr_t cmp_b;     /* uint16_t[N_CMP]: right operands                       */
    uintptr_t ld_in;     /* uint16_t[N_LD]: flh sources, at 4- and 2-aligned addresses */
    uintptr_t ld_out;    /* uint16_t[N_LD]: fsh destinations                      */
    uintptr_t cvt_in;    /* uint32_t[N_CVT]: FP32 values narrowed to FP16         */
    uintptr_t vcvt_out;  /* uint16_t[N_CVT]: vfncvt.f.f.w results                 */
    uintptr_t fma_in;    /* uint32_t[3 * N_FMA]: FP32 (a, b, c) triples           */
    uintptr_t rsq_in;    /* uint32_t[N_RSQ]: inputs of the reciprocal / sqrt helpers */
    uintptr_t out32;     /* uint32_t[N_OUT32]: scalar results, layout OFF_* in data.h */
} fp_probe_params_t;

#endif /* FP_PROBE_PARAMS_H_ */
