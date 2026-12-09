// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// test_gesummv_dma.c - fake host for the OpenMP gesummv offload with the iDMA
//                      (gesummv_dma.h) on MAGIA v4. Unchanged copy of
//                      ../../gesummv/src/test_gesummv.c: the host function and
//                      the arguments of the target region are the same.
//                      Follows hero-tools/apps/omp/basic/gesummv/main.c.
//
// HERO host flow                              | here
//   kernel_1()  (target nop, runtime init)    | region 1
//   prepare A, B, x, y + hero_dev_l3_malloc   | same data, data_alloc in L2 + copy
//   gesummv(out, A, B, x, y, alpha, beta) x2  | regions 2 ("cold") and 3 ("hot"),
//                                             | each with its own out buffer
//   verify out against the host result        | verify both copies of out
//
// The fake host queues all offloads before the device loop starts (see
// test_offload.c), so each gesummv writes its own output buffer.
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
#define OUT_UNSET (-1.0f) // out is pre-filled to detect missing writes

static const DTYPE alpha = 1.0f, beta = 1.0f; // main.c defaults
static DTYPE A_test[HEIGHT * WIDTH], B_test[HEIGHT * WIDTH];
static DTYPE x_test[WIDTH], y_test[WIDTH], out_test[HEIGHT];
static uintptr_t A_phys, B_phys, x_phys, y_phys, out_phys[2];
static kernel_t k_init, k_gesummv;

static uint32_t float_bits(DTYPE f)
{
    union {
        DTYPE f;
        uint32_t u;
    } v = {.f = f};
    return v.u;
}

// Arguments of the generated kernel, in the order the target region uses the
// variables (NOT the order of the map clause):
//   out_, A_, B_, x_, y_ : map(to) -> argbuf holds the address of an L2 copy
//   alpha_, beta_        : not in the map clause, so implicitly firstprivate
//                          -> argbuf holds the value itself (float bits)
//   n_, d_               : map(to) -> address of an L2 copy
static uintptr_t map_to(const void *host, uint32_t size)
{
    uintptr_t dev = data_alloc(size);
    data_submit(dev, host, size);
    return dev;
}

static void offload_gesummv(uint32_t out,
                            uint32_t A,
                            uint32_t B,
                            uint32_t x,
                            uint32_t y,
                            DTYPE alpha_,
                            DTYPE beta_,
                            int n,
                            int d)
{
    uintptr_t args[9];
    args[0] = map_to(&out, sizeof out);
    args[1] = map_to(&A, sizeof A);
    args[2] = map_to(&B, sizeof B);
    args[3] = map_to(&x, sizeof x);
    args[4] = map_to(&y, sizeof y);
    args[5] = float_bits(alpha_);
    args[6] = float_bits(beta_);
    args[7] = map_to(&n, sizeof n);
    args[8] = map_to(&d, sizeof d);
    run_region(k_gesummv, 9, args);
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
    k_init    = find_kernel("_kernel_1_l");
    k_gesummv = find_kernel("_gesummv_l");

    if (k_init && k_gesummv) {
        // Init Hero OpenMP runtime: kernel_1()
        run_region(k_init, 0, 0);

        // Prepare data (main.c)
        for (int i = 0; i < HEIGHT; i++) {
            for (int j = 0; j < WIDTH; j++) {
                A_test[i * WIDTH + j] = (DTYPE)(i * WIDTH + j);
                B_test[i * WIDTH + j] = (DTYPE)(i * WIDTH + j);
            }
        }
        for (int j = 0; j < WIDTH; j++) {
            x_test[j] = (j == 0) ? (DTYPE)(1) : (DTYPE)(0);
            y_test[j] = (j == 0) ? (DTYPE)(1) : (DTYPE)(0);
        }

        // Allocate and copy data in L2 (hero_dev_l3_malloc + memcpy)
        A_phys = map_to(A_test, sizeof A_test);
        B_phys = map_to(B_test, sizeof B_test);
        x_phys = map_to(x_test, sizeof x_test);
        y_phys = map_to(y_test, sizeof y_test);
        for (int k = 0; k < 2; k++) {
            out_phys[k] = data_alloc(HEIGHT * sizeof(DTYPE));
            for (int i = 0; i < HEIGHT; i++)
                ((volatile DTYPE *)out_phys[k])[i] = OUT_UNSET;
        }

        // Offload 1 (pre-heat instruction caches) and Offload 2
        offload_gesummv(out_phys[0], A_phys, B_phys, x_phys, y_phys, alpha, beta, WIDTH, HEIGHT);
        offload_gesummv(out_phys[1], A_phys, B_phys, x_phys, y_phys, alpha, beta, WIDTH, HEIGHT);
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

static int verify(int k, const char *name)
{
    const volatile DTYPE *out = (const volatile DTYPE *)out_phys[k];
    int errors                = 0;
    for (int i = 0; i < HEIGHT; i++) {
        if (out_test[i] != out[i]) {
            printf("[host] FAIL gesummv %s: nope %d (%d != %d)\n",
                   name,
                   i,
                   (int)out_test[i],
                   (int)out[i]);
            errors++;
        }
    }
    if (!errors)
        printf("[host] gesummv %s: %d rows OK\n", name, HEIGHT);
    return errors;
}

int fake_host_after(void)
{
    int errors = 0;
    uint32_t w, cycles;
    static const char *const names[N_REGIONS] = {"kernel_1", "gesummv cold", "gesummv hot"};

    if (!k_init || !k_gesummv) {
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

    // Execution on host (main.c)
    for (int i = 0; i < HEIGHT; i++) {
        DTYPE val = 0.0f;
        for (int j = 0; j < WIDTH; j++)
            val += alpha * A_test[i * WIDTH + j] * x_test[j] +
                   beta * B_test[i * WIDTH + j] * y_test[j];
        out_test[i] = val;
    }

    errors += verify(0, "cold");
    errors += verify(1, "hot");

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
