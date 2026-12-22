// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// kernels_host_ptr.c - mixed data model of the CV32 LLVM 23 (omp_tc=llvm23):
// a 64-bit host offloads to the 32-bit MAGIA tiles, and the device code
// reaches host memory through 64-bit `__host` pointers.
//
// What each part exercises (patches of ~/cv32-llvm-src):
//   0001  data layout with p1:64:64:64:32 (address space 1 = 64-bit host pointers)
//   0002  RISCVHostPointerLegalizer: host loads/stores of 8/16/32/64 bits and of
//         pointers, float and double values -> rv32_host_load/store_uintN calls;
//         memcpy/memmove/memset on host memory -> loops; getelementptr on
//         a host pointer (low word only); host <-> native casts (zext / trunc).
//         The rv32_host_* functions are in the omptarget runtime
//         (omp/src/rv32_host_api.c)
//   0003  64-bit host -> riscv32 device accepted; firstprivate double and
//         uint64_t (wider than the 32-bit minimum pointer width) are passed by
//         reference, firstprivate float by value
//   0004  `T __host *` is 64 bits wide and 64-bit aligned: struct hp_desc has
//         the LP64 layout of the host (host_ptr.h)
//   0005  kernel argument slots of 8 bytes (4 arguments)
//   0006  __OPENMP_MIXED_DATA_MODEL__, __OPENMP_HOST_ADDRESS_SPACE__, __host, __device
//
// The descriptor is in L2 and MAGIA ignores the upper 32 address bits
// (rv32_host_api.c: no address extension yet), so the run checks the compiler side,
// not an access to real host DRAM. The fake host puts HP_HOST_HI in the upper
// half of the host addresses, and the rv32_host_* functions of the test
// (host_access_tagged.c) check that every access gets it intact.

#include <stdint.h>
#include "host_ptr.h"

void dev_host_ptr(uint64_t desc, double d, uint64_t k, float f);

// One target region, on the device given by the caller (HERO: device(1)). The
// kernel arguments follow the order in which the region uses the variables:
// desc (mapped: address), d and k (firstprivate, 64 bits: address of a copy), f
// (firstprivate, 32 bits: the value itself).
int host_ptr(int dev, uint64_t desc, double d, uint64_t k, float f)
{
#pragma omp target device(dev) map(to : desc) firstprivate(d, k, f)
    {
        (volatile uint64_t)desc;
        (volatile double)d;
        (volatile uint64_t)k;
        (volatile float)f;
#ifdef __HERO_DEV
        dev_host_ptr(desc, d, k, f);
#endif
    }
    return 0;
}

//////////////////////////////
// Device Kernel            //
//////////////////////////////

#ifdef __HERO_DEV

// --- patch 0006: predefined macros ------------------------------------------
#ifndef __OPENMP_MIXED_DATA_MODEL__
#error "test_omp_host_ptr needs the mixed data model (omp_tc=llvm23, CV32 LLVM 23 with patch 0006)"
#endif
#if __OPENMP_HOST_ADDRESS_SPACE__ != 1
#error "__OPENMP_HOST_ADDRESS_SPACE__ must be 1"
#endif
#if !defined(__host) || !defined(__device)
#error "__host / __device not predefined"
#endif

// --- patch 0004: host pointers are 64-bit, native ones 32-bit ---------------
_Static_assert(sizeof(void __host *) == 8, "__host pointers must be 64 bits");
_Static_assert(_Alignof(void __host *) == 8, "__host pointers must be 64-bit aligned");
_Static_assert(sizeof(void *) == 4, "native pointers must stay 32 bits");
_Static_assert(sizeof(void __device *) == 4, "__device pointers are native");

#include "kmp_magia.h" // omp_get_thread_num, omp_get_num_threads (SPMD)

#pragma omp declare target

// Block copies through memcpy / memmove / memset with a host operand. Out of
// line: inlined, SROA would split a copy into a local variable into plain loads.
__attribute__((noinline)) static void blk_from_host(struct hp_blk *l,
                                                    const struct hp_blk __host *h)
{
    __builtin_memcpy(l, h, sizeof *l); // llvm.memcpy.p0.p1
}
__attribute__((noinline)) static void blk_to_host(struct hp_blk __host *h,
                                                  const struct hp_blk *l)
{
    __builtin_memcpy(h, l, sizeof *l); // llvm.memcpy.p1.p0
}
__attribute__((noinline)) static void blk_host_move(struct hp_blk __host *to,
                                                    const struct hp_blk __host *from)
{
    __builtin_memmove(to, from, sizeof *to); // llvm.memmove.p1.p1
}
__attribute__((noinline)) static void blk_host_clear(struct hp_blk __host *h)
{
    __builtin_memset(h, 0, sizeof *h); // llvm.memset.p1
}

static uint32_t float_bits(float x)
{
    union {
        float f;
        uint32_t u;
    } v = {.f = x};
    return v.u;
}

void dev_host_ptr(uint64_t desc, double d, uint64_t k, float f)
{
    if (!desc)
        return;

    // Upper half of the host addresses, checked by the rv32_host_* functions of
    // the test (host_access_tagged.c): HP_HOST_HI from the fake host, 0 from RTEMS
    hp_set_host_hi((uint32_t)(desc >> 32));

    struct hp_desc __host *dsc = (struct hp_desc __host *)desc;

    // All tiles: dst[i] = src[i] * f + tag on their own block. Pointer members
    // loaded from host memory, getelementptr on host pointers.
    const uint32_t n        = dsc->n;
    float __host *const src = dsc->src;
    float __host *const dst = dsc->dst;
    const float tag         = (float)dsc->tag;

    const uint32_t core_idx = omp_get_thread_num();
    const uint32_t nb_cores = omp_get_num_threads();
    const uint32_t chunk    = n / nb_cores;
    const uint32_t extra    = n % nb_cores;
    const uint32_t start    = core_idx * chunk + (core_idx < extra ? core_idx : extra);
    const uint32_t end      = start + chunk + (core_idx < extra ? 1 : 0);
    for (uint32_t i = start; i < end; i++)
        dst[i] = src[i] * f + tag;

    if (core_idx != 0)
        return;

    // Tile 0: scalar checks, results in the descriptor
    uint32_t status = 0;

    if (dsc->magic == HP_MAGIC) // 64-bit load
        status |= HP_ST_MAGIC;
    if (dsc->tag == HP_TAG) // 8-bit load
        status |= HP_ST_TAG;
    if ((uint64_t)src == dsc->src_copy) // pointer member: all 64 bits
        status |= HP_ST_SRC_PTR;

    // 64-byte blocks: memcpy / memmove / memset with a host operand
    struct hp_blk __host *const blk = dsc->blk;
    struct hp_blk local;
    blk_from_host(&local, &blk[0]); // host -> device
    int blk_ok = 1;
    for (uint32_t i = 0; i < HP_BLK_WORDS; i++) {
        if (local.w[i] != hp_blk_value(i))
            blk_ok = 0;
        local.w[i] += 1;
    }
    if (blk_ok)
        status |= HP_ST_MEMCPY;
    blk_to_host(&blk[1], &local);    // device -> host: blk[1] = blk[0] + 1 (checked by the host)
    blk_host_move(&blk[2], &blk[1]); // host -> host: blk[2] = blk[1]
    blk_host_clear(&blk[0]);         // blk[0] = 0

    // Native pointer cast to __host (zext): the store reaches the native
    // variable. MAGIA uses the low word of the address, so this works for any
    // native address.
    volatile uint32_t native              = 0;
    volatile uint32_t __host *const as_hp = (volatile uint32_t __host *)&native;
    *as_hp                                = HP_NATIVE_VAL;
    if (native == HP_NATIVE_VAL)
        status |= HP_ST_NATIVE;

    // __host pointer cast to native (trunc): valid here, src is in L2
    const float *const src_nat = (const float *)src;
    if (src_nat[1] == hp_src_value(1))
        status |= HP_ST_TONAT;

    // Pointer arithmetic on a host pointer with a non-zero upper half: the
    // legalizer changes only the low word
    dsc->out_tagged = (uint64_t)(dsc->tagged + HP_TAGGED_IDX);

    // firstprivate values; out_d stored as a double (64-bit FP store)
    *(double __host *)&dsc->out_d = d;
    dsc->out_k                    = ~k;
    dsc->out_f_bits               = float_bits(f);

    // 16- and 8-bit loads and stores
    const uint16_t __host *const magic_h = (const uint16_t __host *)&dsc->magic;
    const uint8_t __host *const magic_b  = (const uint8_t __host *)&dsc->magic;
    dsc->out_h[0]                        = (uint16_t)(n + 0x1000u);
    dsc->out_h[1]                        = magic_h[1];
    for (uint32_t i = 0; i < 4; i++)
        dsc->out_b[i] = magic_b[i];

    dsc->out_status = status; // last: the host reads it after the DONE
    // final barrier: omptarget_magia.c, after the target region
}

#pragma omp end declare target

#endif
