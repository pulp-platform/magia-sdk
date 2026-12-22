// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// test_globals.c - fake host for the OpenMP offload with "declare target"
//                  globals on MAGIA v4. Same host flow as test_mathf.c.
//
// The device copies of g_in, g_out and g_k are found by name in the offload
// table (entries with size != 0). The host checks the values set by the ELF,
// changes g_k, offloads globals(add) once and checks g_out. A host compiled
// by clang does the same with "target update" / "map(always, ...)" through
// libomptarget (test_ompc_globals in cpu-benchmarks-collection).

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf
#include "globals.h"

typedef void (*kernel_t)(uint64_t); // wrapper signature (OmpKernelWrapper)

// ---------------------------------------------------------------------------
// Kernel and globals lookup (see test_offload.c). The kernel is found by the
// name of the host function that contains the #pragma omp target:
// "..._globals_l<line>"; a global by its exact name.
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

static int equals(const char *a, const char *b)
{
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

static kernel_t k_globals;
static volatile int32_t *g_in_dev, *g_out_dev, *g_k_dev;

// Kernel by name, globals by name and size: 0 if something is missing
static int find_entries(void)
{
    printf("[host] omp_offloading_entries table:\n");
    for (struct tgt_offload_entry *e = OMP_ENTRIES_BEGIN;
         e < OMP_ENTRIES_END;
         e++) {
        printf("[host]   0x%08x %4d %s\n", (uint32_t)(uintptr_t)e->addr,
               (int)e->size, e->name);
        if (e->size == 0 && contains(e->name, "_globals_l"))
            k_globals = (kernel_t)e->addr;
        else if (equals(e->name, "g_in") && e->size == G_N * sizeof(int32_t))
            g_in_dev = (volatile int32_t *)e->addr;
        else if (equals(e->name, "g_out") && e->size == G_N * sizeof(int32_t))
            g_out_dev = (volatile int32_t *)e->addr;
        else if (equals(e->name, "g_k") && e->size == sizeof(int32_t))
            g_k_dev = (volatile int32_t *)e->addr;
    }
    if (!k_globals || !g_in_dev || !g_out_dev || !g_k_dev) {
        printf("[host] kernel or global not found (kernel %d, g_in %d, g_out %d, "
               "g_k %d)\n", k_globals != 0, g_in_dev != 0, g_out_dev != 0,
               g_k_dev != 0);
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

// TODO(RTEMS host): make it blocking with a timeout, the device runs in parallel.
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
#define G_K_HOST 5   // g_k written by the host before the offload
#define ADD      100

static int elf_errors; // values set by the ELF, checked before the offload

// map(to: add): the mapped scalar is copied to L2 and argbuf holds its address
static void offload_globals(int32_t add)
{
    uintptr_t args[1];
    args[0] = data_alloc(sizeof add);
    data_submit(args[0], &add, sizeof add);
    run_region(k_globals, 1, args);
}

// The device copies before the offload: initialized by the ELF
static int check_elf_values(void)
{
    int err = 0;

    for (int i = 0; i < G_N; i++) {
        if (g_in_dev[i] != G_IN_ELF(i)) {
            printf("[host] FAIL ELF: g_in[%d] = %d, expected %d\n", i,
                   (int)g_in_dev[i], (int)G_IN_ELF(i));
            err = 1;
        }
    }
    if (*g_k_dev != G_K_INIT) {
        printf("[host] FAIL ELF: g_k = %d, expected %d\n", (int)*g_k_dev,
               G_K_INIT);
        err = 1;
    }
    if (!err)
        printf("[host] ELF values of g_in and g_k OK\n");
    return err;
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

    if (find_entries()) {
        elf_errors = check_elf_values();
        *g_k_dev = G_K_HOST; // host write, read by the device code
        for (int i = 0; i < G_N; i++)
            g_out_dev[i] = -1;
        offload_globals(ADD);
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
    int errors = elf_errors;
    uint32_t w, cycles;

    if (!k_globals || !g_in_dev || !g_out_dev || !g_k_dev) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernel or global\n");
        return 1;
    }

    if (host_mbox_read(&w) || w != MBOX_DEVICE_DONE) {
        printf("[host] FAIL: missing DONE for globals\n");
        return 1;
    }
    host_mbox_read(&cycles);
    for (uint32_t i = 2; i < MBOX_DONE_WORDS; i++)
        host_mbox_read(&w);
    printf("[host] globals (n = %d) DONE, kernel cycles = %d\n", G_N, cycles);

    for (int i = 0; i < G_N; i++) {
        int32_t exp = G_IN_ELF(i) * G_K_HOST + ADD;
        if (g_out_dev[i] != exp) {
            printf("[host] FAIL: g_out[%d] = %d, expected %d\n", i,
                   (int)g_out_dev[i], (int)exp);
            errors++;
        }
    }
    if (!errors)
        printf("[host] g_out: %d values OK\n", G_N);

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
