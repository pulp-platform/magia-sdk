// Copyright 2021 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// kmp_magia.c - device-side LLVM OpenMP (__kmpc_*) entry points for MAGIA.
//
// Port of the Snitch runtime used by HERO (snitch_cluster sw/snRuntime/src/omp/kmp.c).
// The OpenMP team is made of the control cores of ALL the tiles of the mesh:
// one thread per tile, thread id = hartid, team size = NUM_HARTS.
//   - tile 0 runs the target region (initial thread). __kmpc_fork_call
//     publishes the microtask and its arguments in L2 (kmp_fork), releases the
//     other tiles with a barrier, runs its own share as thread 0 and joins the
//     team with a second barrier (implicit barrier at the end of "parallel");
//   - tiles 1..N-1 wait in kmp_worker_loop() and run the microtask with their
//     thread id;
//   - barriers use FractalSync over the whole mesh (fsync_sync_global +
//     eu_fsync_wait). Every tile must call them the same number of times.
// With a single tile the team has one thread and the barriers are no-ops.
//
// The microtask arguments point to variables of the target region, so tile 0
// runs the target region on a stack in L2 (see omptarget_magia.c): the tile
// stack (0x10000-0x1FFFF) is a per-tile alias, not visible from other tiles.
//
// Differences from kmp.c:
//   - team of tiles synchronized with FractalSync (no Snitch event unit);
//   - the missing `break`s in the 8..11 argument cases are fixed;
//   - nested parallel regions are not supported.

#include <stdarg.h>
#include <stdint.h>
#include "tile.h"              // magia-sdk: get_hartid, NUM_HARTS, printf
#include "fsync.h"
#include "eventunit.h"
#include "kmp_magia.h"

typedef int32_t  kmp_int32;
typedef uint32_t kmp_uint32;
typedef uint32_t _kmp_ptr32;
typedef struct ident ident_t;  // source location, unused
typedef void (*kmpc_micro)(kmp_int32 *global_tid, kmp_int32 *bound_tid, ...);
// values defined by ABI of LLVM
enum sched_type {
    kmp_sch_static_chunked = 33,
    kmp_sch_static         = 34,
};

#define KMPC_MAX_ARGS 12                 // max number of shared variables
#define OMP_NUM_THREADS NUM_HARTS        // one thread per tile

// Fork descriptor, written by tile 0 and read by the other tiles (.bss in L2,
// same address on every tile)
static volatile struct {  //static volatile : it is in .bbs (L2)
    kmpc_micro fn;
    kmp_int32  argc;
    _kmp_ptr32 args[KMPC_MAX_ARGS];
    uint32_t   exit;                     // set by kmp_workers_exit()
} kmp_fork;

int omp_get_thread_num(void)  { return get_hartid(); }
int omp_get_num_threads(void) { return OMP_NUM_THREADS; }

// Global printf for the kernels compiled by the HERO clang: the SDK printf
// (utils/printf.h) is static, so the kernel object cannot link against it.
// Characters go one by one to PRINT_ADDR: tiles printing at the same time
// interleave their output, serialize the calls (e.g. with omp barriers).
/* Not instrumented by UBSan: it is a copy of the SDK printf (prf.h). */
MAGIA_NO_UBSAN int omp_magia_printf(const char *fmt, ...)
{
    va_list ap;
    int r;

    va_start(ap, fmt);
    r = prf(pputc, fmt, ap);
    va_end(ap);
    return r;
}

void omp_magia_barrier(void)
{
#if NUM_HARTS > 1
    asm volatile("fence rw,rw" ::: "memory");   // publish the writes before the barrier
    fsync_sync_global();
    eu_fsync_wait(WFE);
#endif
}
//lo switch con un caso per ogni numero di argomenti, 
// da 0 a 12, serve perché in C non si può chiamare una 
// funzione con un numero di argomenti deciso a runtime. Ogni caso è la chiamata scritta a mano.

static void __microtask_wrapper(kmpc_micro fn, kmp_int32 argc, const _kmp_ptr32 *p_argv)
{
    kmp_int32 gtid = omp_get_thread_num();
    kmp_int32 id   = gtid;

    switch (argc) {
        default:
            printf("[omp] __kmpc_fork_call: too many arguments (%d)\n", argc);
            break;
        case 0:
            fn(&gtid, &id);
            break;
        case 1:
            fn(&gtid, &id, p_argv[0]);
            break;
        case 2:
            fn(&gtid, &id, p_argv[0], p_argv[1]);
            break;
        case 3:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2]);
            break;
        case 4:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3]);
            break;
        case 5:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4]);
            break;
        case 6:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5]);
            break;
        case 7:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6]);
            break;
        case 8:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6], p_argv[7]);
            break;
        case 9:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6], p_argv[7], p_argv[8]);
            break;
        case 10:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6], p_argv[7], p_argv[8], p_argv[9]);
            break;
        case 11:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6], p_argv[7], p_argv[8], p_argv[9], p_argv[10]);
            break;
        case 12:
            fn(&gtid, &id, p_argv[0], p_argv[1], p_argv[2], p_argv[3], p_argv[4],
               p_argv[5], p_argv[6], p_argv[7], p_argv[8], p_argv[9], p_argv[10],
               p_argv[11]);
            break;
    }
}
// -><- 
// #pragma omp parallel: run the outlined region (microtask) on the team.
// The varargs are pointers to the shared variables (32-bit on the device).
void __kmpc_fork_call(ident_t *loc, kmp_int32 argc, kmpc_micro microtask, ...)
{
    (void)loc;
    _kmp_ptr32 args[KMPC_MAX_ARGS];
    va_list vl;

    if (argc > KMPC_MAX_ARGS) {
        printf("[omp] __kmpc_fork_call: too many arguments (%d)\n", argc);
        return;
    }
    // va : come from <stdarg.h> , è un tipo che serve per gestire argomenti variabili in una funzione.
    // va_start(vl, microtask) : inizializza la lista di argomenti variabili vl, indicando che l'ultimo argomento fisso è microtask.
    // va_arg(vl, _kmp_ptr32) : recupera il prossimo argomento variabile dalla lista vl, interpretandolo come un tipo _kmp_ptr32.
    // 
    va_start(vl, microtask);
    for (kmp_int32 i = 0; i < argc; ++i)
        args[i] = va_arg(vl, _kmp_ptr32);
    va_end(vl);

    if (get_hartid() != 0) {
        // Nested parallel region inside a worker: not supported
        printf("[omp] tile %d: nested parallel regions are not supported\n", get_hartid());
        return;
    }

    // Publish the region for the other tiles
    kmp_fork.fn   = microtask;
    kmp_fork.argc = argc;
    for (kmp_int32 i = 0; i < argc; ++i)
        kmp_fork.args[i] = args[i];

    omp_magia_barrier();                         // fork: release the worker tiles
    __microtask_wrapper(microtask, argc, args);  // thread 0
    omp_magia_barrier();                         // join: implicit barrier of "parallel"
}

int kmp_worker_loop(void)
{
    _kmp_ptr32 args[KMPC_MAX_ARGS];

    while (1) {
        omp_magia_barrier();                     // wait for a fork (or the exit)
        if (kmp_fork.exit)
            return 0;

        kmpc_micro fn   = kmp_fork.fn;
        kmp_int32  argc = kmp_fork.argc;
        for (kmp_int32 i = 0; i < argc; ++i)
            args[i] = kmp_fork.args[i];

        __microtask_wrapper(fn, argc, args);
        omp_magia_barrier();                     // join
    }
}

void kmp_workers_exit(void)
{
    kmp_fork.exit = 1;
    omp_magia_barrier();                         // the workers see exit and return
}

// #pragma omp barrier inside a parallel region
void __kmpc_barrier(ident_t *loc, kmp_int32 tid)
{
    (void)loc;
    (void)tid;
    omp_magia_barrier();
}

// #pragma omp for, static schedule: bounds of the iterations of this thread.
// Same formulas as kmp.c, with nbThreads = number of tiles.
void __kmpc_for_static_init_4(ident_t *loc, kmp_int32 gtid, kmp_int32 sched,
                              kmp_int32 *plastiter, kmp_int32 *plower,
                              kmp_int32 *pupper, kmp_int32 *pstride,
                              kmp_int32 incr, kmp_int32 chunk)
{
    (void)loc;
    (void)gtid;
    const unsigned nbThreads = OMP_NUM_THREADS;
    const unsigned threadNum = omp_get_thread_num();
    kmp_uint32 loopSize      = (*pupper - *plower) / incr + 1;
    kmp_int32 globalUpper    = *pupper;

    if (sched == kmp_sch_static_chunked) {
        int span = incr * chunk;
        *pstride = span * nbThreads;
        *plower  = *plower + span * threadNum;
        *pupper  = *plower + span - incr;
        int beginLastChunk = globalUpper - (globalUpper % span);
        *plastiter = ((beginLastChunk - *plower) % *pstride) == 0;
    } else if (sched == kmp_sch_static) {
        chunk = loopSize / nbThreads;
        int leftOver = loopSize - chunk * nbThreads;

        if ((int)threadNum < leftOver) {
            chunk++;
            *plower = *plower + threadNum * chunk * incr;
        } else
            *plower = *plower + threadNum * chunk * incr + leftOver;
        *pupper = *plower + chunk * incr - incr;

        if (plastiter != 0)
            *plastiter = (*pupper == globalUpper && *plower <= globalUpper);
        *pstride = loopSize;
    }
}

void __kmpc_for_static_init_4u(ident_t *loc, kmp_int32 gtid, kmp_int32 sched,
                               kmp_int32 *plastiter, kmp_uint32 *plower,
                               kmp_uint32 *pupper, kmp_int32 *pstride,
                               kmp_int32 incr, kmp_int32 chunk)
{
    kmp_int32 ilower = *plower;
    kmp_int32 iupper = *pupper;
    __kmpc_for_static_init_4(loc, gtid, sched, plastiter, &ilower, &iupper,
                             pstride, incr, chunk);
    *plower = ilower;
    *pupper = iupper;
}

void __kmpc_for_static_fini(ident_t *loc, kmp_int32 globaltid)
{
    (void)loc;
    (void)globaltid;
}
