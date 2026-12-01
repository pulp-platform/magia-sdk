// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// test_matvec.c - fake host for the OpenMP matvec offload on MAGIA v4.
//                 Follows hero-tools/apps/omp/basic/matvec/main.c.
//
// HERO host flow                              | here
//   kernel_1()  (target nop, runtime init)    | region 1
//   hero_dev_l3_malloc C, D, E + init         | data_alloc in L2 + copy
//   matvec(E, D, C, width, height)  x2        | regions 2 and 3, each with its own E
//   verify E against the host result          | verify both copies of E
//
// The fake host queues all offloads before the device loop starts (see
// test_offload.c), so each matvec writes its own output buffer.
//
// TODO(RTEMS host): on the real host main.c is the host program and
// libomptarget performs these steps.

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf

typedef void (*kernel_t)(uint64_t); // wrapper signature (OmpKernelWrapper)
#define DTYPE float

// ---------------------------------------------------------------------------
// Kernel lookup by host function name (see test_axpy.c)
// ---------------------------------------------------------------------------
struct tgt_offload_entry { // device-side %struct.__tgt_offload_entry (32 bit, 20 bytes)
    void *addr;
    char *name;
    uint32_t size;
    int32_t flags;
    int32_t reserved;
};
extern struct tgt_offload_entry __start_omp_offloading_entries[];
extern struct tgt_offload_entry __stop_omp_offloading_entries[];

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
    for (struct tgt_offload_entry *e = __start_omp_offloading_entries;
         e < __stop_omp_offloading_entries;
         e++)
        if (contains(e->name, func))
            return (kernel_t)e->addr;
    printf("[host] kernel not found: %s\n", func);
    return 0;
}

static void print_kernels(void)
{
    printf("[host] omp_offloading_entries table:\n");
    for (struct tgt_offload_entry *e = __start_omp_offloading_entries;
         e < __stop_omp_offloading_entries;
         e++)
        printf("[host]   0x%08x %s\n", (uint32_t)(uintptr_t)e->addr, e->name);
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
// "Host program": main.c
// ---------------------------------------------------------------------------
#define HEIGHT    16 // main.c default
#define WIDTH     HEIGHT
#define N_REGIONS 3u
#define E_UNSET   (-1.0f) // E is pre-filled to detect missing writes

static DTYPE C_test[HEIGHT * WIDTH], D_test[WIDTH], E_test[HEIGHT];
static uintptr_t C_phys, D_phys, E_phys[2];
static kernel_t k_init, k_matvec;

// map(to: n_, d_, xout_p_, x_p_, w_p_): each mapped scalar is copied to L2
// and argbuf holds its address, in the order of the map clause.
static void offload_matvec(uint32_t xout_p, uint32_t x_p, uint32_t w_p, int n, int d)
{
    uintptr_t args[5];
    args[0] = data_alloc(sizeof n);
    data_submit(args[0], &n, sizeof n);
    args[1] = data_alloc(sizeof d);
    data_submit(args[1], &d, sizeof d);
    args[2] = data_alloc(sizeof xout_p);
    data_submit(args[2], &xout_p, sizeof xout_p);
    args[3] = data_alloc(sizeof x_p);
    data_submit(args[3], &x_p, sizeof x_p);
    args[4] = data_alloc(sizeof w_p);
    data_submit(args[4], &w_p, sizeof w_p);
    run_region(k_matvec, 5, args);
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

    print_kernels();
    k_init   = find_kernel("_kernel_1_l");
    k_matvec = find_kernel("_matvec_l");

    if (k_init && k_matvec) {
        // Init Hero OpenMP runtime: kernel_1()
        run_region(k_init, 0, 0);

        // Device matrices (hero_dev_l3_malloc)
        C_phys    = data_alloc(WIDTH * HEIGHT * sizeof(DTYPE));
        D_phys    = data_alloc(WIDTH * sizeof(DTYPE));
        E_phys[0] = data_alloc(HEIGHT * sizeof(DTYPE));
        E_phys[1] = data_alloc(HEIGHT * sizeof(DTYPE));

        // Prepare data (main.c)
        for (int i = 0; i < HEIGHT; i++)
            for (int j = 0; j < WIDTH; j++)
                C_test[i * WIDTH + j] = (DTYPE)((i * WIDTH + j));
        for (int j = 0; j < WIDTH; j++)
            D_test[j] = (j == 0) ? (DTYPE)(1) : (DTYPE)(0);

        data_submit(C_phys, C_test, sizeof C_test);
        data_submit(D_phys, D_test, sizeof D_test);
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < HEIGHT; i++)
                ((volatile DTYPE *)E_phys[k])[i] = E_UNSET;

        // Offload: matvec(E, E_phys, D, D_phys, C, C_phys, width, height) x2
        offload_matvec(E_phys[0], D_phys, C_phys, WIDTH, HEIGHT);
        offload_matvec(E_phys[1], D_phys, C_phys, WIDTH, HEIGHT);
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

static int verify(int k)
{
    const volatile DTYPE *E = (const volatile DTYPE *)E_phys[k];
    int errors              = 0;
    for (int i = 0; i < HEIGHT; i++) {
        if (E_test[i] != E[i]) {
            printf(
                "[host] FAIL matvec %d: nope %d (%d != %d)\n", k + 1, i, (int)E_test[i], (int)E[i]);
            errors++;
        }
    }
    if (!errors)
        printf("[host] matvec %d: %d rows OK\n", k + 1, HEIGHT);
    return errors;
}

int fake_host_after(void)
{
    int errors = 0;
    uint32_t w, cycles;
    static const char *const names[N_REGIONS] = {"kernel_1", "matvec 1", "matvec 2"};

    if (!k_init || !k_matvec) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernels\n");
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

    // Execution on host
    for (int i = 0; i < HEIGHT; i++) {
        DTYPE val = 0.0f;
        for (int j = 0; j < WIDTH; j++)
            val += C_test[i * WIDTH + j] * D_test[j];
        E_test[i] = val;
    }

    errors += verify(0);
    errors += verify(1);

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
