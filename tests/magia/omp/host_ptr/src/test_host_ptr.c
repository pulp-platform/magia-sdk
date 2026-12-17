// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// test_host_ptr.c - fake host for test_omp_host_ptr (64-bit __host pointers,
//                   CV32 LLVM 23 mixed data model, see kernels_host_ptr.c).
//
// The host builds in L2 a descriptor with the LP64 layout of struct hp_desc
// (host_ptr.h: pointer members as uint64_t), runs the single target region
// once and checks what the device wrote through its __host pointers.
// RTEMS counterpart (real 64-bit host): cpu-benchmarks-collection
// target/cheshire/ports/rtems/test_omp_host_ptr.

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf
#include "host_ptr.h"

typedef void (*kernel_t)(uint64_t); // wrapper signature (OmpKernelWrapper)

// ---------------------------------------------------------------------------
// Kernel lookup (see test_offload.c): "..._host_ptr_l<line>"
// ---------------------------------------------------------------------------
// Offload table: layout and section depend on the toolchain (omp_tc)
#include "omp_offload_entries.h"

static int contains(const char *s, const char *sub)
{
    for (; *s; s++) {
        const char *a = s, *b = sub;
        while (*a && *b && *a == *b) {
            a++;
            b++;
        }
        if (!*b)
            return 1;
    }
    return 0;
}

static kernel_t find_kernel(const char *func)
{
    printf("[host] omp_offloading_entries table:\n");
    kernel_t k = 0;
    for (struct tgt_offload_entry *e = OMP_ENTRIES_BEGIN; e < OMP_ENTRIES_END; e++) {
        printf("[host]   0x%08x %s\n", (uint32_t)(uintptr_t)e->addr, e->name);
        if (contains(e->name, func))
            k = (kernel_t)e->addr;
    }
    if (!k)
        printf("[host] kernel not found: %s\n", func);
    return k;
}

// ---------------------------------------------------------------------------
// Host side (libomptarget + HERO plugin), as in test_offload.c
// ---------------------------------------------------------------------------
static volatile struct ring_buf *const h2a = (volatile struct ring_buf *)OFL_H2A_RING;
static volatile struct ring_buf *const a2h = (volatile struct ring_buf *)OFL_A2H_RING;

// Bump allocator, never frees (HERO: hero_dev_l3_malloc / GOMP_OFFLOAD_alloc)
static uintptr_t heap_next;
static uintptr_t data_alloc(uint32_t size)
{
    uintptr_t p = heap_next;
    heap_next += (size + 7u) & ~7u;
    return p;
}

static void data_submit(uintptr_t dev, const void *host, uint32_t size)
{
    for (uint32_t i = 0; i < size; i++)
        ((volatile uint8_t *)dev)[i] = ((const uint8_t *)host)[i];
}

static void host_mbox_write(uint32_t w)
{
    while (rb_host_put(h2a, &w)) {
    }
}

static int host_mbox_read(uint32_t *w)
{
    return rb_host_get(a2h, w); // 0 = read, -1 = empty
}

static void run_region(kernel_t kernel, uint32_t nargs, const uintptr_t *dev_ptrs)
{
    uint64_t *argbuf = (uint64_t *)data_alloc(8 * (nargs ? nargs : 1));
    for (uint32_t i = 0; i < nargs; i++)
        argbuf[i] = (uint64_t)dev_ptrs[i];

    host_mbox_write(MBOX_DEVICE_START);
    host_mbox_write((uint32_t)(uintptr_t)kernel); // wrapper address
    host_mbox_write((uint32_t)(uintptr_t)argbuf); // argument buffer address
    host_mbox_write(0);                           // miss handler count (unused)
}

// ---------------------------------------------------------------------------
// "Host program"
// ---------------------------------------------------------------------------
static const double D_VAL   = -1234.5625;            // exact in binary
static const uint64_t K_VAL = 0x8000000180000003ull; // both halves non-zero
static const float F_VAL    = 2.0f;

static uintptr_t desc_dev, src_dev, dst_dev, blk_dev;
static kernel_t k_host_ptr;

static uintptr_t map_to(const void *host, uint32_t size)
{
    uintptr_t dev = data_alloc(size);
    data_submit(dev, host, size);
    return dev;
}

// Host address as the device sees it: L2 address, HP_HOST_HI in the upper half
static uint64_t hp_host_addr(uintptr_t dev)
{
    return ((uint64_t)HP_HOST_HI << 32) | (uint32_t)dev;
}

static uint32_t float_bits(float f)
{
    union {
        float f;
        uint32_t u;
    } v = {.f = f};
    return v.u;
}

// #pragma omp target device(1) map(to : desc) firstprivate(d, k, f)
// Kernel arguments, in the order the region uses the variables:
//   desc : map(to)                    -> address of an L2 copy
//   d, k : firstprivate, 64-bit       -> address of an L2 copy (by reference:
//          wider than the 32-bit minimum pointer width, patch 0003)
//   f    : firstprivate, 32-bit float -> the value itself (float bits)
static void offload_host_ptr(uint64_t desc, double d, uint64_t k, float f)
{
    uintptr_t args[4];
    args[0] = map_to(&desc, sizeof desc);
    args[1] = map_to(&d, sizeof d);
    args[2] = map_to(&k, sizeof k);
    args[3] = float_bits(f);
    run_region(k_host_ptr, 4, args);
}

void fake_host_before(void)
{
    // Invalidate the "ready" cell first: shared memory may survive between runs.
    *(volatile uint32_t *)OFL_READY_FLAG = 0;
    *(volatile uint32_t *)OFL_H2A_ADDR   = 0;
    *(volatile uint32_t *)OFL_A2H_ADDR   = 0;
    asm volatile("fence w,w" ::: "memory");

    heap_next = OFL_HEAP_BASE;

    rb_init(h2a, OFL_RING_SLOTS, sizeof(uint32_t));
    rb_init(a2h, OFL_RING_SLOTS, sizeof(uint32_t));
    h2a->prod.data_v = h2a->prod.data_p = OFL_H2A_DATA; // virtual = physical with UMA
    a2h->prod.data_v = a2h->prod.data_p = OFL_A2H_DATA;

    k_host_ptr = find_kernel("_host_ptr_l");

    if (k_host_ptr) {
        static float src[HP_N];
        static struct hp_blk blk[HP_BLKS];
        struct hp_desc desc = {0};

        for (uint32_t i = 0; i < HP_N; i++)
            src[i] = hp_src_value(i);
        for (uint32_t b = 0; b < HP_BLKS; b++)
            for (uint32_t i = 0; i < HP_BLK_WORDS; i++)
                blk[b].w[i] = b == 0 ? hp_blk_value(i) : 0xDEADBEEFu;

        src_dev = map_to(src, sizeof src);
        dst_dev = data_alloc(HP_N * sizeof(float));
        for (uint32_t i = 0; i < HP_N; i++)
            ((volatile float *)dst_dev)[i] = -1.0f;
        blk_dev = map_to(blk, sizeof blk);

        // Pointer members: target addresses with HP_HOST_HI in the upper half,
        // which every device access must keep (host_access_tagged.c)
        desc.n          = HP_N;
        desc.src        = hp_host_addr(src_dev);
        desc.tag        = HP_TAG;
        desc.dst        = hp_host_addr(dst_dev);
        desc.tagged     = HP_TAGGED;
        desc.magic      = HP_MAGIC;
        desc.blk        = hp_host_addr(blk_dev);
        desc.src_copy   = hp_host_addr(src_dev);
        desc.out_status = 0;
        desc_dev        = map_to(&desc, sizeof desc);

        hp_host_hi_checked  = 0;
        hp_host_hi_errors   = 0;
        hp_host_hi_err_addr = 0;
        hp_host_hi_err_op   = "";
        offload_host_ptr(hp_host_addr(desc_dev), D_VAL, K_VAL, F_VAL);
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

static int check(const char *what, uint64_t got, uint64_t exp)
{
    if (got == exp)
        return 0;
    printf("[host] FAIL %s: 0x%08x%08x != 0x%08x%08x\n", what, (uint32_t)(got >> 32),
           (uint32_t)got, (uint32_t)(exp >> 32), (uint32_t)exp);
    return 1;
}

static int verify(void)
{
    const volatile struct hp_desc *desc = (const volatile struct hp_desc *)desc_dev;
    const volatile float *dst           = (const volatile float *)dst_dev;
    const volatile struct hp_blk *blk   = (const volatile struct hp_blk *)blk_dev;
    union {
        double d;
        uint64_t u;
    } dv = {.d = D_VAL};
    int errors = 0;

    // status first: one bit per device-side check
    errors += check("out_status", desc->out_status, HP_ST_ALL);
    errors += check("hp_host_hi_checked (tagged host addresses)", hp_host_hi_checked, 1);
    if (hp_host_hi_errors) {
        const uint64_t a = hp_host_hi_err_addr;
        printf("[host] FAIL host address upper half: %d accesses, first %s at 0x%08x%08x "
               "(expected hi=0x%x in L2, 0 below)\n",
               hp_host_hi_errors, hp_host_hi_err_op, (uint32_t)(a >> 32), (uint32_t)a, HP_HOST_HI);
        errors++;
    }
    errors += check("out_d (firstprivate double)", desc->out_d, dv.u);
    errors += check("out_k (firstprivate uint64_t)", desc->out_k, ~K_VAL);
    errors += check("out_f_bits (firstprivate float)", desc->out_f_bits, float_bits(F_VAL));
    errors += check("out_tagged (gep on a host pointer)", desc->out_tagged,
                    HP_TAGGED + HP_TAGGED_IDX * sizeof(uint32_t));
    errors += check("out_h[0]", desc->out_h[0], (uint16_t)(HP_N + 0x1000u));
    errors += check("out_h[1]", desc->out_h[1], (uint16_t)(HP_MAGIC >> 16));
    for (uint32_t i = 0; i < 4; i++)
        errors += check("out_b[i]", desc->out_b[i], (uint8_t)(HP_MAGIC >> (8 * i)));

    for (uint32_t i = 0; i < HP_N; i++) {
        float ref = hp_src_value(i) * F_VAL + (float)HP_TAG;
        if (dst[i] != ref) {
            printf("[host] FAIL dst[%d]: %d != %d\n", i, (int)dst[i], (int)ref);
            errors++;
            break;
        }
    }
    for (uint32_t i = 0; i < HP_BLK_WORDS; i++) {
        if (check("blk[0] (memset)", blk[0].w[i], 0) ||
            check("blk[1] (memcpy to host)", blk[1].w[i], hp_blk_value(i) + 1) ||
            check("blk[2] (memmove host to host)", blk[2].w[i], hp_blk_value(i) + 1)) {
            errors++;
            break;
        }
    }
    if (!errors)
        printf("[host] host_ptr: status 0x%x, %d elements, scalars and blocks OK, "
               "host addresses with hi=0x%x\n",
               desc->out_status, HP_N, HP_HOST_HI);
    return errors;
}

int fake_host_after(void)
{
    int errors = 0;
    uint32_t w, cycles;

    if (!k_host_ptr) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernel\n");
        return 1;
    }

    if (host_mbox_read(&w) || w != MBOX_DEVICE_DONE) {
        printf("[host] FAIL: missing DONE for host_ptr\n");
        return 1;
    }
    host_mbox_read(&cycles);
    for (uint32_t i = 2; i < MBOX_DONE_WORDS; i++)
        host_mbox_read(&w);
    printf("[host] host_ptr DONE, kernel cycles = %d\n", cycles);

    errors += verify();

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
