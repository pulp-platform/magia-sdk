// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/* Automatically generated header file, do not edit by hand. */
/* Regenerate with: python3 generator.py */
#ifndef DATA_H_
#define DATA_H_

#include <stdint.h>

#define N_CMP          16
#define N_LD           5
#define N_CVT          16
#define N_FMA          12
#define N_RSQ          8
#define N_OUT32        103
#define RSQ_EPS_BITS   0x3a83126fu
#define OFF_CSR        0
#define OFF_CMP        2
#define OFF_CMPZ       18
#define OFF_LD         34
#define OFF_CVT        39
#define OFF_FMA        55
#define OFF_RSQ        79

/* clang-format off */
static const uint16_t CMP_A[] = {
    0x3e00u, 0x3800u, 0x0000u, 0x8000u, 0x0000u, 0x4200u, 0x4100u, 0xbc00u,
    0xc000u, 0xbc00u, 0x3c00u, 0x7bffu, 0x0400u, 0x0001u, 0x068eu, 0xc200u,
};

static const uint16_t CMP_B[] = {
    0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x4100u, 0x4200u, 0xc000u,
    0xbc00u, 0x3c00u, 0x3c00u, 0x7c00u, 0x0000u, 0x0000u, 0x0735u, 0xc200u,
};

static const uint16_t LD_IN[] = {
    0x3e00u, 0xc080u, 0x7bffu, 0x8000u, 0x0001u,
};

static const uint32_t CVT_IN[] = {
    0x3f801000u, 0x3f803000u, 0x3f801008u, 0x3f800ff8u, 0xbf801000u, 0xbf801008u, 0x3dcccccdu, 0xbdcccccdu,
    0x3eaaaaabu, 0xbf2aaaabu, 0x477fef00u, 0x477ff000u, 0x33000000u, 0x33c00000u, 0x4640e6b6u, 0xbbe56042u,
};

static const uint16_t VCVT_EXP[] = {
    0x3c00u, 0x3c02u, 0x3c01u, 0x3c00u, 0xbc00u, 0xbc01u, 0x2e66u, 0xae66u,
    0x3555u, 0xb955u, 0x7bffu, 0x7c00u, 0x0000u, 0x0002u, 0x7207u, 0x9f2bu,
};

static const uint32_t FMA_IN[] = {
    0x3f800800u, 0x3f800800u, 0xbf800000u, 0x3f800800u, 0x3f7ff000u, 0xbf800000u, 0x40400000u, 0x3eaaaaabu,
    0xbf800000u, 0x3dcccccdu, 0x41200000u, 0xbf800000u, 0x501502f9u, 0x2edbe6ffu, 0xbf800000u, 0xbfc00000u,
    0x40200000u, 0x40700000u, 0x3f8c3fafu, 0xbfebbd08u, 0xc06b0585u, 0xc07789b1u, 0x402064f5u, 0x405354b3u,
    0x3f5a63dcu, 0x3feb0125u, 0x3eb2b01eu, 0x405ec1d0u, 0x4021b78fu, 0xc07e990fu, 0x4036fdb1u, 0xc06ecddfu,
    0x3feb2accu, 0xc0261077u, 0x4039f296u, 0x3ea9d33eu,
};

static const uint32_t RSQ_IN[] = {
    0x3f666666u, 0x3fa66666u, 0x40400000u, 0x3a83126fu, 0x461c4000u, 0x36eae18bu, 0x437a0000u, 0x477fe000u,
};

static const uint32_t OUT32_EXP[] = {
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000005u, 0x00000005u, 0x00000005u, 0x00000000u,
    0x00000006u, 0x00000000u, 0x00000006u, 0x00000006u, 0x00000005u, 0x00000006u, 0x00000000u, 0x00000000u,
    0x00000006u, 0x00000005u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00003e00u, 0x0000c080u, 0x00007bffu, 0x00008000u, 0x00000001u, 0x00003c00u,
    0x00003c02u, 0x00003c01u, 0x00003c00u, 0x0000bc00u, 0x0000bc01u, 0x00002e66u, 0x0000ae66u, 0x00003555u,
    0x0000b955u, 0x00007bffu, 0x00007c00u, 0x00000000u, 0x00000002u, 0x00007207u, 0x00009f2bu, 0x3a000400u,
    0xb3800000u, 0x33000000u, 0x32800000u, 0x32656038u, 0x00000000u, 0xc0b615c5u, 0xc0cc8501u, 0x3ff526acu,
    0x409a22b2u, 0xc10d4daau, 0xc0e6a152u, 0xc0000800u, 0xc0000000u, 0xc0000000u, 0xc0000000u, 0xc0000000u,
    0x40f00000u, 0xbfd3bf00u, 0x414fecdau, 0xbf9bce9du, 0xc14c5de1u, 0x4148185du, 0x40fbdbbau, 0x3f8e38e4u,
    0x3f44ec4fu, 0x3eaaaaabu, 0x4479ffffu, 0x38d1b717u, 0x480b8249u, 0x3b83126fu, 0x37801002u, 0x3f72dce8u,
    0x3f91f145u, 0x3fddb3d7u, 0x3d0186e3u, 0x42c80000u, 0x3b2d6457u, 0x417cfb72u, 0x437fefffu, 0x3f86d955u,
    0x3f6070c7u, 0x3f13c6edu, 0x41b2e2acu, 0x3c23d709u, 0x41fc19f5u, 0x3d8186d1u, 0x3b800801u,
};

static const char *const OUT32_NAME[] = {
    "frm at task entry",
    "fflags at task entry",
    "feq|flt<<1|fle<<2 .h 3e00 vs 0000",
    "feq|flt<<1|fle<<2 .h 3800 vs 0000",
    "feq|flt<<1|fle<<2 .h 0000 vs 0000",
    "feq|flt<<1|fle<<2 .h 8000 vs 0000",
    "feq|flt<<1|fle<<2 .h 0000 vs 8000",
    "feq|flt<<1|fle<<2 .h 4200 vs 4100",
    "feq|flt<<1|fle<<2 .h 4100 vs 4200",
    "feq|flt<<1|fle<<2 .h bc00 vs c000",
    "feq|flt<<1|fle<<2 .h c000 vs bc00",
    "feq|flt<<1|fle<<2 .h bc00 vs 3c00",
    "feq|flt<<1|fle<<2 .h 3c00 vs 3c00",
    "feq|flt<<1|fle<<2 .h 7bff vs 7c00",
    "feq|flt<<1|fle<<2 .h 0400 vs 0000",
    "feq|flt<<1|fle<<2 .h 0001 vs 0000",
    "feq|flt<<1|fle<<2 .h 068e vs 0735",
    "feq|flt<<1|fle<<2 .h c200 vs c200",
    "feq.h 3e00 vs fmv.h.x zero",
    "feq.h 3800 vs fmv.h.x zero",
    "feq.h 0000 vs fmv.h.x zero",
    "feq.h 8000 vs fmv.h.x zero",
    "feq.h 0000 vs fmv.h.x zero",
    "feq.h 4200 vs fmv.h.x zero",
    "feq.h 4100 vs fmv.h.x zero",
    "feq.h bc00 vs fmv.h.x zero",
    "feq.h c000 vs fmv.h.x zero",
    "feq.h bc00 vs fmv.h.x zero",
    "feq.h 3c00 vs fmv.h.x zero",
    "feq.h 7bff vs fmv.h.x zero",
    "feq.h 0400 vs fmv.h.x zero",
    "feq.h 0001 vs fmv.h.x zero",
    "feq.h 068e vs fmv.h.x zero",
    "feq.h c200 vs fmv.h.x zero",
    "flh+fmv.x.h 3e00 (low 16 bits)",
    "flh+fmv.x.h c080 (low 16 bits)",
    "flh+fmv.x.h 7bff (low 16 bits)",
    "flh+fmv.x.h 8000 (low 16 bits)",
    "flh+fmv.x.h 0001 (low 16 bits)",
    "fcvt.h.s 3f801000",
    "fcvt.h.s 3f803000",
    "fcvt.h.s 3f801008",
    "fcvt.h.s 3f800ff8",
    "fcvt.h.s bf801000",
    "fcvt.h.s bf801008",
    "fcvt.h.s 3dcccccd",
    "fcvt.h.s bdcccccd",
    "fcvt.h.s 3eaaaaab",
    "fcvt.h.s bf2aaaab",
    "fcvt.h.s 477fef00",
    "fcvt.h.s 477ff000",
    "fcvt.h.s 33000000",
    "fcvt.h.s 33c00000",
    "fcvt.h.s 4640e6b6",
    "fcvt.h.s bbe56042",
    "fmadd.s 3f800800 3f800800 bf800000",
    "fmadd.s 3f800800 3f7ff000 bf800000",
    "fmadd.s 40400000 3eaaaaab bf800000",
    "fmadd.s 3dcccccd 41200000 bf800000",
    "fmadd.s 501502f9 2edbe6ff bf800000",
    "fmadd.s bfc00000 40200000 40700000",
    "fmadd.s 3f8c3faf bfebbd08 c06b0585",
    "fmadd.s c07789b1 402064f5 405354b3",
    "fmadd.s 3f5a63dc 3feb0125 3eb2b01e",
    "fmadd.s 405ec1d0 4021b78f c07e990f",
    "fmadd.s 4036fdb1 c06ecddf 3feb2acc",
    "fmadd.s c0261077 4039f296 3ea9d33e",
    "fnmsub.s 3f800800 3f800800 bf800000",
    "fnmsub.s 3f800800 3f7ff000 bf800000",
    "fnmsub.s 40400000 3eaaaaab bf800000",
    "fnmsub.s 3dcccccd 41200000 bf800000",
    "fnmsub.s 501502f9 2edbe6ff bf800000",
    "fnmsub.s bfc00000 40200000 40700000",
    "fnmsub.s 3f8c3faf bfebbd08 c06b0585",
    "fnmsub.s c07789b1 402064f5 405354b3",
    "fnmsub.s 3f5a63dc 3feb0125 3eb2b01e",
    "fnmsub.s 405ec1d0 4021b78f c07e990f",
    "fnmsub.s 4036fdb1 c06ecddf 3feb2acc",
    "fnmsub.s c0261077 4039f296 3ea9d33e",
    "spatz_recip_f32 3f666666",
    "spatz_recip_f32 3fa66666",
    "spatz_recip_f32 40400000",
    "spatz_recip_f32 3a83126f",
    "spatz_recip_f32 461c4000",
    "spatz_recip_f32 36eae18b",
    "spatz_recip_f32 437a0000",
    "spatz_recip_f32 477fe000",
    "spatz_sqrt_f32 3f666666",
    "spatz_sqrt_f32 3fa66666",
    "spatz_sqrt_f32 40400000",
    "spatz_sqrt_f32 3a83126f",
    "spatz_sqrt_f32 461c4000",
    "spatz_sqrt_f32 36eae18b",
    "spatz_sqrt_f32 437a0000",
    "spatz_sqrt_f32 477fe000",
    "1/sqrt(x+eps) 3f666666",
    "1/sqrt(x+eps) 3fa66666",
    "1/sqrt(x+eps) 40400000",
    "1/sqrt(x+eps) 3a83126f",
    "1/sqrt(x+eps) 461c4000",
    "1/sqrt(x+eps) 36eae18b",
    "1/sqrt(x+eps) 437a0000",
    "1/sqrt(x+eps) 477fe000",
};
/* clang-format on */

#endif /* DATA_H_ */
