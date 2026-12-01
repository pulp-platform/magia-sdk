// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// test_mathf.c - fake host for the OpenMP offload of a math.h kernel (sinf,
//                cosf) on MAGIA v4. Same host flow as test_axpy.c.
//
// The kernel computes s = sinf(x), c = cosf(x) with the picolibc math library
// linked into the test (PICOLIBC_MATH_LIBC in CMakeLists.txt). The host checks
// known values and sin^2 + cos^2 = 1, without calling libm itself.
//
// TODO(RTEMS host): on the real host mathf() in kernels_mathf.c is the host
// program and libomptarget performs these steps.

#include <stdint.h>
#include "common/ringbuf.h"
#include "offload_layout.h"
#include "tile.h" // magia-sdk: printf

typedef void (*kernel_t)(uint64_t); // wrapper signature (OmpKernelWrapper)

// ---------------------------------------------------------------------------
// Kernel lookup (see test_offload.c). The kernel is found by the name of the
// host function that contains the #pragma omp target: "..._mathf_l<line>".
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
    printf("[host] omp_offloading_entries table:\n");
    kernel_t k = 0;
    for (struct tgt_offload_entry *e = __start_omp_offloading_entries;
         e < __stop_omp_offloading_entries;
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
#define N         64
#define STEP      0.19634954f // pi/16: x = (i - 32) * pi/16, in [-2pi, 2pi)
#define N_REGIONS 2u

static float x_host[N];
static uintptr_t x_dev, s_dev[N_REGIONS], c_dev[N_REGIONS];
static kernel_t k_mathf;

// map(to: x_phys, s_phys, c_phys, n): each mapped scalar is copied to L2 and
// argbuf holds its address, in the order of the map clause.
static void offload_mathf(uint64_t x_phys, uint64_t s_phys, uint64_t c_phys, uint32_t n)
{
    uintptr_t args[4];
    args[0] = data_alloc(sizeof x_phys);
    data_submit(args[0], &x_phys, sizeof x_phys);
    args[1] = data_alloc(sizeof s_phys);
    data_submit(args[1], &s_phys, sizeof s_phys);
    args[2] = data_alloc(sizeof c_phys);
    data_submit(args[2], &c_phys, sizeof c_phys);
    args[3] = data_alloc(sizeof n);
    data_submit(args[3], &n, sizeof n);
    run_region(k_mathf, 4, args);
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

    k_mathf = find_kernel("_mathf_l");

    if (k_mathf) {
        for (int i = 0; i < N; ++i)
            x_host[i] = (float)(i - 32) * STEP;

        x_dev = data_alloc(N * sizeof(float));
        data_submit(x_dev, x_host, N * sizeof(float));
        for (uint32_t r = 0; r < N_REGIONS; r++) { // own outputs per offload
            s_dev[r] = data_alloc(N * sizeof(float));
            c_dev[r] = data_alloc(N * sizeof(float));
        }

        offload_mathf(x_dev, s_dev[0], c_dev[0], N); // cold (pre-heat instruction caches)
        offload_mathf(x_dev, s_dev[1], c_dev[1], N); // hot
    }

    host_mbox_write(MBOX_DEVICE_STOP);

    // "Ready" cell: addresses first, flag LAST
    *(volatile uint32_t *)OFL_H2A_ADDR = OFL_H2A_RING;
    *(volatile uint32_t *)OFL_A2H_ADDR = OFL_A2H_RING;
    asm volatile("fence w,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = OFL_READY_MAGIC;
}

static float absf(float v)
{
    return v < 0.0f ? -v : v;
}

// Prints a float as a signed fixed-point number with 6 decimals (the SDK
// printf has no %f).
static void print_f(const char *tag, float v)
{
    int neg = v < 0.0f;
    float a = neg ? -v : v;
    int ip  = (int)a;
    int fp  = (int)((a - (float)ip) * 1000000.0f + 0.5f);
    if (fp >= 1000000) {
        ip++;
        fp -= 1000000;
    }
    printf("%s%s%d.%06d", tag, neg ? "-" : "", ip, fp);
}

// Known values on the pi/16 grid: index of x and expected sin, cos.
struct ref {
    int i;
    float s, c;
};
static const struct ref refs[] = {
    {32, 0.0f, 1.0f},               // x = 0
    {36, 0.70710678f, 0.70710678f}, // x = pi/4
    {40, 1.0f, 0.0f},               // x = pi/2
    {24, -1.0f, 0.0f},              // x = -pi/2
    {48, 0.0f, -1.0f},              // x = pi
    {56, -1.0f, 0.0f},              // x = 3pi/2
};
#define TOL 2e-6f // float rounding of x and of the result

static int verify(const char *name, uintptr_t sd, uintptr_t cd)
{
    const volatile float *s = (const volatile float *)sd;
    const volatile float *c = (const volatile float *)cd;
    int err                 = 0;

    for (int i = 0; i < N; i++) {
        float one = s[i] * s[i] + c[i] * c[i];
        if (absf(one - 1.0f) > TOL || absf(s[i]) > 1.0f + TOL || absf(c[i]) > 1.0f + TOL) {
            printf("[host] FAIL %s: i=%d", name, i);
            print_f(" sin=", s[i]);
            print_f(" cos=", c[i]);
            printf("\n");
            err = 1;
        }
    }
    for (unsigned k = 0; k < sizeof refs / sizeof refs[0]; k++) {
        int i = refs[k].i;
        if (absf(s[i] - refs[k].s) > TOL || absf(c[i] - refs[k].c) > TOL) {
            printf("[host] FAIL %s: ref i=%d", name, i);
            print_f(" sin=", s[i]);
            print_f(" cos=", c[i]);
            printf("\n");
            err = 1;
        }
    }
    if (!err) {
        printf("[host] %s: %d values OK", name, N);
        print_f(" (sin(pi/4)=", s[36]);
        print_f(", cos(pi/4)=", c[36]);
        printf(")\n");
    }
    return err;
}

int fake_host_after(void)
{
    int errors = 0;
    uint32_t w, cycles;
    static const char *const names[N_REGIONS] = {"cold", "hot"};

    if (!k_mathf) {
        *(volatile uint32_t *)OFL_READY_FLAG = 0;
        printf("[host] TEST FAIL: missing kernel\n");
        return 1;
    }

    for (uint32_t r = 0; r < N_REGIONS; r++) {
        if (host_mbox_read(&w) || w != MBOX_DEVICE_DONE) {
            printf("[host] FAIL: missing DONE for mathf %s\n", names[r]);
            return 1;
        }
        host_mbox_read(&cycles);
        for (uint32_t i = 2; i < MBOX_DONE_WORDS; i++)
            host_mbox_read(&w);
        printf("[host] mathf %s (n = %d) DONE, kernel cycles = %d\n", names[r], N, cycles);
    }

    for (uint32_t r = 0; r < N_REGIONS; r++)
        errors += verify(names[r], s_dev[r], c_dev[r]);

    *(volatile uint32_t *)OFL_READY_FLAG = 0; // clean up for the next run

    printf(errors ? "[host] TEST FAIL\n" : "[host] TEST PASS\n");
    return errors;
}
