// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// test_implicit_ptr.c - fake host for the target regions of
//                       kernels_implicit_ptr.c on MAGIA v4. Same host flow
//                       as test_globals.c.
//
// A real host (test_ompc_implicit_ptr in cpu-benchmarks-collection) maps the
// arrays with target data / target enter data and its libomptarget
// translates the pointers used in the regions. Here the arrays are placed
// in L2 directly and each argument slot gets what libomptarget would write:
//   - a scalar captured by copy (n, k): its value (LITERAL);
//   - a pointer used without a map clause: the device address it points to;
//   - a pointer with map(p[0:n]) on the target: the device address of p[0];
//   - the last entry clang adds to every region (LITERAL, NULL): 0.
// The slot order is the order of the entries clang emits, checked on the
// IR of the host compilation: see the offload_* functions.

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf
#include "implicit_ptr.h"

typedef void (*kernel_t)(uint64_t); // kernel entry, argument = slot array

// ---------------------------------------------------------------------------
// Kernel lookup (see test_offload.c): by the name of the host function that
// contains the #pragma omp target, "..._<function>_l<line>"
// ---------------------------------------------------------------------------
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

static kernel_t k_scale, k_copy, k_explicit, k_probe;

static int find_kernels(void)
{
    printf("[host] omp_offloading_entries table:\n");
    for (struct tgt_offload_entry *e = OMP_ENTRIES_BEGIN;
         e < OMP_ENTRIES_END;
         e++) {
        printf("[host]   0x%08x %s\n", (uint32_t)(uintptr_t)e->addr, e->name);
        if (contains(e->name, "_ip_scale_l"))
            k_scale = (kernel_t)e->addr;
        else if (contains(e->name, "_ip_copy_l"))
            k_copy = (kernel_t)e->addr;
        else if (contains(e->name, "_ip_explicit_l"))
            k_explicit = (kernel_t)e->addr;
        else if (contains(e->name, "_ip_probe_l"))
            k_probe = (kernel_t)e->addr;
    }
    if (!k_scale || !k_copy || !k_explicit || !k_probe) {
        printf("[host] kernel not found (scale %d, copy %d, explicit %d, probe %d)\n",
               k_scale != 0, k_copy != 0, k_explicit != 0, k_probe != 0);
        return 0;
    }
    return 1;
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

// The slots hold values: no copy of the arguments, unlike test_globals.c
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
// "Host program"
// ---------------------------------------------------------------------------
#define K 3
#define N_REGIONS 4u

static volatile int32_t *a_scale, *src, *dst, *a_expl;
static volatile uint32_t *probe_out;

// ip_scale: n, a, k, NULL
static void offload_scale(uintptr_t a, int32_t k, uint32_t n)
{
    const uint64_t slots[4] = {n, a, (uint32_t)k, 0};
    run_region(k_scale, 4, slots);
}

// ip_copy: n, dst, src, NULL
static void offload_copy(uintptr_t s, uintptr_t d, uint32_t n)
{
    const uint64_t slots[4] = {n, d, s, 0};
    run_region(k_copy, 4, slots);
}

// ip_explicit: n, a (map(tofrom: a[0:n])), NULL; the ATTACH entry has no slot
static void offload_explicit(uintptr_t a, uint32_t n)
{
    const uint64_t slots[3] = {n, a, 0};
    run_region(k_explicit, 3, slots);
}

// ip_probe: out, p, NULL
static void offload_probe(uintptr_t p, uintptr_t out)
{
    const uint64_t slots[3] = {out, p, 0};
    run_region(k_probe, 3, slots);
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

    if (find_kernels()) {
        a_scale   = (volatile int32_t *)data_alloc(IP_N * sizeof(int32_t));
        src       = (volatile int32_t *)data_alloc(IP_N * sizeof(int32_t));
        dst       = (volatile int32_t *)data_alloc(IP_N * sizeof(int32_t));
        a_expl    = (volatile int32_t *)data_alloc(IP_N * sizeof(int32_t));
        probe_out = (volatile uint32_t *)data_alloc(sizeof(uint32_t));
        for (int i = 0; i < IP_N; i++) {
            a_scale[i] = i;
            src[i]     = 10 * i;
            dst[i]     = -1;
            a_expl[i]  = i + 1;
        }
        *probe_out = 0;

        offload_scale((uintptr_t)a_scale, K, IP_N);
        // pointers into the middle of the arrays
        offload_copy((uintptr_t)(src + IP_OFF), (uintptr_t)(dst + IP_OFF),
                     IP_N - 2 * IP_OFF);
        offload_explicit((uintptr_t)a_expl, IP_N);
        // one past the end of a_scale
        offload_probe((uintptr_t)(a_scale + IP_N), (uintptr_t)probe_out);
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

int fake_host_after(void)
{
    static const char *const names[N_REGIONS] = {"ip_scale", "ip_copy",
                                                 "ip_explicit", "ip_probe"};
    int errors = 0;
    uint32_t w, cycles;

    if (!k_scale || !k_copy || !k_explicit || !k_probe) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernel\n");
        return 1;
    }

    for (uint32_t r = 0; r < N_REGIONS; r++) {
        if (host_mbox_read(&w) || w != MBOX_DEVICE_DONE) {
            printf("[host] FAIL: missing DONE for %s\n", names[r]);
            return 1;
        }
        host_mbox_read(&cycles);
        for (uint32_t i = 2; i < MBOX_DONE_WORDS; i++)
            host_mbox_read(&w);
        printf("[host] %s DONE, kernel cycles = %d\n", names[r], cycles);
    }

    for (int i = 0; i < IP_N; i++) {
        int32_t exp_scale = i * K + i;
        int32_t exp_dst   = (i >= IP_OFF && i < IP_N - IP_OFF) ? 10 * i + 1 : -1;
        if (a_scale[i] != exp_scale) {
            printf("[host] FAIL ip_scale: a[%d] = %d, expected %d\n", i,
                   (int)a_scale[i], (int)exp_scale);
            errors++;
        }
        if (dst[i] != exp_dst) {
            printf("[host] FAIL ip_copy: dst[%d] = %d, expected %d\n", i,
                   (int)dst[i], (int)exp_dst);
            errors++;
        }
        if (a_expl[i] != -(i + 1)) {
            printf("[host] FAIL ip_explicit: a[%d] = %d, expected %d\n", i,
                   (int)a_expl[i], -(i + 1));
            errors++;
        }
    }
    if (*probe_out != (uint32_t)(uintptr_t)(a_scale + IP_N)) {
        printf("[host] FAIL ip_probe: 0x%08x, expected 0x%08x\n", *probe_out,
               (uint32_t)(uintptr_t)(a_scale + IP_N));
        errors++;
    }
    if (!errors)
        printf("[host] ip_scale, ip_copy, ip_explicit, ip_probe: results OK\n");

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
