// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// test_axpy_implicit.c - fake host for axpy written as plain OpenMP
//                        (kernels_axpy_implicit.c) on MAGIA v4. Same flow
//                        and data as test_axpy.c (axpy_main.c of HERO).
//
// The target region uses x and y without a map clause: a real host
// (test_ompc_axpy_implicit in cpu-benchmarks-collection) maps them with
// target data and its libomptarget passes the device addresses they point
// to. Here each argument slot gets that value directly; n and alpha are
// captured by copy (LITERAL), so their slots hold the values. Slot order,
// from the IR of the host compilation: n, y, alpha, x, NULL (the last entry
// clang adds to every region).
//
// HERO host flow                          | here
//   hero_dev_l3_malloc + memcpy (x, y)    | data_alloc in L2 + copy
//   axpy() "cold" offload                 | region 1, on its own copy of y
//   re-copy input (axpy is in place)      | region 2 uses a second copy of y
//   axpy() "hot" offload                  | region 2
//   verify y against the host result      | verify both copies of y
//
// The fake host queues both offloads before the device loop starts (see test_offload.c), so each
// offload needs its own y buffer.

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf

typedef void (*kernel_t)(uint64_t); // kernel entry, argument = slot array

// ---------------------------------------------------------------------------
// HERO apps/omp/common/utils.h: same generator and seed as axpy_main.c
// ---------------------------------------------------------------------------
static int global_seed = 2048;
static inline int fast_rand(void)
{
    global_seed = (214013 * global_seed + 2531011);
    return (global_seed >> 16) & 0x7FFF;
}

// ---------------------------------------------------------------------------
// Kernel lookup (see test_offload.c). The kernel is found by the name of the
// host function that contains the #pragma omp target: "..._axpy_l<line>".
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
    for (struct tgt_offload_entry *e = OMP_ENTRIES_BEGIN;
         e < OMP_ENTRIES_END;
         e++) {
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

static void host_mbox_write(uint32_t w)
{
    while (rb_host_put(h2a, &w)) {
    }
}

static int host_mbox_read(uint32_t *w)
{
    return rb_host_get(a2h, w); // 0 = read, -1 = empty
}

// The slots hold values: no copy of the arguments, unlike test_axpy.c
static void run_region(kernel_t kernel, uint32_t nargs, const uint64_t *slots)
{
    uint64_t *argbuf = (uint64_t *)data_alloc(8 * nargs);
    for (uint32_t i = 0; i < nargs; i++)
        argbuf[i] = slots[i];

    host_mbox_write(MBOX_DEVICE_START);
    host_mbox_write((uint32_t)(uintptr_t)kernel); // kernel address
    host_mbox_write((uint32_t)(uintptr_t)argbuf); // slot array address
    host_mbox_write(0);                           // miss handler count (unused)
}

// ---------------------------------------------------------------------------
// "Host program": axpy_main.c
// ---------------------------------------------------------------------------
#define N         (64 * 8) // axpy_main.c default
#define ALPHA     1.0f
#define N_REGIONS 2u

static float x_host[N], y_host[N]; // inputs, kept for verification
static uintptr_t x_dev, y_dev_cold, y_dev_hot;
static kernel_t k_axpy;

// x and y: device addresses of the data; n, alpha: values (bits of alpha)
static void offload_axpy(uintptr_t x, uintptr_t y, float alpha, uint32_t n)
{
    union {
        float f;
        uint32_t u;
    } a = {alpha};
    const uint64_t slots[5] = {n, y, a.u, x, 0};
    run_region(k_axpy, 5, slots);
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

    k_axpy = find_kernel("_axpy_l");

    if (k_axpy) {
        // Prepare data (axpy_main.c)
        for (int i = 0; i < N; ++i) {
            x_host[i] = (float)(fast_rand() % 30 / 4);
            y_host[i] = (float)(fast_rand() % 30 / 4);
        }

        // Allocate and copy data in L2 (hero_dev_l3_malloc + memcpy)
        x_dev      = data_alloc(N * sizeof(float));
        y_dev_cold = data_alloc(N * sizeof(float));
        y_dev_hot  = data_alloc(N * sizeof(float));
        for (int i = 0; i < N; ++i) {
            ((volatile float *)x_dev)[i]      = x_host[i];
            ((volatile float *)y_dev_cold)[i] = y_host[i];
            ((volatile float *)y_dev_hot)[i]  = y_host[i];
        }

        offload_axpy(x_dev, y_dev_cold, ALPHA, N); // Offload 1 (pre-heat instruction caches)
        offload_axpy(x_dev, y_dev_hot, ALPHA, N);  // Offload 2
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

static int verify(const char *name, uintptr_t y_dev)
{
    const volatile float *y = (const volatile float *)y_dev;
    for (int i = 0; i < N; i++) {
        float ref = ALPHA * x_host[i] + y_host[i]; // execution on host
        if (y[i] != ref) {
            printf("[host] FAIL %s: nope %d (%d != %d)\n", name, i, (int)ref, (int)y[i]);
            return 1;
        }
    }
    printf("[host] %s: %d elements OK\n", name, N);
    return 0;
}

int fake_host_after(void)
{
    int errors = 0;
    uint32_t w, cycles;
    static const char *const names[N_REGIONS] = {"cold", "hot"};

    if (!k_axpy) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernel\n");
        return 1;
    }

    for (uint32_t r = 0; r < N_REGIONS; r++) {
        if (host_mbox_read(&w) || w != MBOX_DEVICE_DONE) {
            printf("[host] FAIL: missing DONE for axpy %s\n", names[r]);
            return 1;
        }
        host_mbox_read(&cycles);
        for (uint32_t i = 2; i < MBOX_DONE_WORDS; i++)
            host_mbox_read(&w);
        printf("[host] axpy %s (n = %d) DONE, kernel cycles = %d\n", names[r], N, cycles);
    }

    errors += verify("cold", y_dev_cold);
    errors += verify("hot", y_dev_hot);

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
