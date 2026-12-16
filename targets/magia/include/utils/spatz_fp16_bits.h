// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/**
 * Scalar FP16 tests done on the bit pattern, in the integer pipeline.
 *
 * On MAGIA's RTL the scalar half-precision compares (feq.h, flt.h) gave wrong answers: gemm saw
 * alpha = 1.5 and beta = 0.5 as zero and wrote an all-zero result, and maxpool2d's scalar
 * fallback kept a smaller element than the window's maximum. Both pass on GVSoC. Spatz tasks
 * therefore read FP16 scalars they only test (never compute with) as raw 16-bit integers and
 * test those, so that no scalar FP16 compare is emitted.
 *
 * NaN inputs are not special-cased: spatz_f16_key orders them past the infinities. The kernels
 * using it never see NaN.
 */

#ifndef SPATZ_FP16_BITS_H
#define SPATZ_FP16_BITS_H

#include <stdint.h>

/* A 16-bit integer view that may alias _Float16, so the load is a plain lhu */
typedef uint16_t spatz_f16_bits_t __attribute__((may_alias));

/* Bit pattern of the FP16 value at p, loaded with an integer load */
static inline uint16_t spatz_f16_bits(const _Float16 *p)
{
    return *(const spatz_f16_bits_t *)p;
}

/* True for +0 and -0 */
static inline int spatz_f16_bits_is_zero(uint16_t b)
{
    return (b & 0x7FFFu) == 0u;
}

/* Integer key that orders FP16 bit patterns as their values: a < b iff key(a) < key(b), and
 * +0 / -0 get the same key */
static inline int32_t spatz_f16_key(uint16_t b)
{
    return (b & 0x8000u) ? -(int32_t)(b & 0x7FFFu) : (int32_t)b;
}

#endif /* SPATZ_FP16_BITS_H */
