// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// omptarget_magia.c - device-side OpenMP runtime for MAGIA v4.
//
// Minimal port of hero-tools/sw/libhero/src/device/omptarget.c (main +
// gomp_offload_manager); sw_mailbox.c/.h are taken from HERO, unchanged
// apart from formatting.
//
// Execution model: SPMD, as in HERO.
//   - tile 0 serves the mailbox and publishes fn/args in L2 (HERO: core 0);
//   - EVERY tile runs offloadFn(offloadArgs) on its own local stack
//     (0xF0000-0xFBFFF, private to the tile), between two mesh-wide barriers
//     (HERO: pulp_barrier()). No stack has to be shared between tiles;
//   - "omp parallel" (kmp_magia.c) does not fork: each tile runs the microtask
//     with its own thread id (= hartid).
// The serial part of a target region is run by every tile: writes to shared
// memory (mapped data, "declare target" globals) must be guarded with
// omp_get_thread_num() == 0, as the HERO Snitch apps do with core_idx.
//
// Differences from HERO:
//   - core ID and cycles come from the magia-sdk (get_hartid, perf_init,
//     perf_get_cycles) instead of snitch_runtime.h;
//   - the mailbox addresses are read from the "ready" cell in L2
//     (offload_layout.h) instead of LETTER_0/1;
//   - shared variables are plain globals (placed in L2) instead of .noinit_l1;
//   - barriers use FractalSync over the whole mesh;
//   - offloadArgs is loaded in full (HERO wrote only the low 32 bits);
//   - an unknown command stops every tile (HERO breaks on core 0 only and
//     leaves the other cores waiting in the barrier);
//   - main() returns on every tile after STOP: crt0 writes the exit code
//     (ret ^ 0x800) to TEST_END_ADDR + 2 * hartid, GVSoC exits when all tiles did.

#include <stdint.h>
#include "tile.h" // magia-sdk: get_hartid, perf_init, perf_get_cycles, printf
#include "fsync.h"
#include "eventunit.h"
#include "idma.h"
#include "common/ringbuf.h"
#include "sw_mailbox.h"
#include "offload_layout.h"
#include "kmp_magia.h" // omp_magia_barrier()

// Dispatch descriptor, written by tile 0 and read by every tile (.noinit_l1 in HERO)
static void (*volatile offloadFn)(uint64_t);
static volatile uint64_t offloadArgs;
static volatile uint32_t quit;

// Tile 0: wait for START, publish fn/args. Every tile: run the kernel.
// Tile 0: reply DONE (HERO omptarget.c:48).
static int gomp_offload_manager(uint32_t id)
{
    uint32_t cmd = 0, data = 0, word = 0;
    uint32_t cycles = 0;

    while (1) {
        if (id == 0) {
            while (1) {
                mailbox_read(&cmd, 1);
                if (cmd != MBOX_DEVICE_LOGLVL)
                    break;
                mailbox_read(&data, 1);
            }
            if (cmd == MBOX_DEVICE_START) {
                mailbox_read(&word, 1);
                offloadFn = (void (*)(uint64_t))(uintptr_t)word;
                mailbox_read(&word, 1);
                offloadArgs = (uint64_t)word;
                mailbox_read(&data, 1); // miss handler count, unused
            } else {
                if (cmd != MBOX_DEVICE_STOP)
                    printf("[magia] unknown command 0x%08x\n", cmd);
                quit = 1;
            }
            cycles = perf_get_cycles();
        }

        omp_magia_barrier(); // fn/args (or quit) visible to every tile
        if (quit)
            break;

        offloadFn(offloadArgs); // every tile, local stack

        omp_magia_barrier(); // every tile finished the region

        if (id == 0) {
            cycles = perf_get_cycles() - cycles;
            mailbox_write(MBOX_DEVICE_DONE);
            mailbox_write(cycles); // kernel cycles (both barriers included)
            mailbox_write(0);      // DMA wait cycles (not measured)
            mailbox_write(0);      // perf: tot
            mailbox_write(0);      // perf: dma
            mailbox_write(0);      // perf: issue
            mailbox_write(0);      // perf: compute
        }
    }
    return 0;
}

// The host (RTEMS on Cheshire, libopenmptargetmagia) loads this ELF, sets up the
// mailboxes and the "ready" cell (offload_layout.h), then enables the fetch.
// OFFLOAD_SELF_TEST (cmake -DOMP_SELF_TEST=ON): tile 0 also acts as the host
// (fake host in the tests), to run on GVSoC alone.
#ifdef OFFLOAD_SELF_TEST
void fake_host_before(void);
int fake_host_after(void);
#endif

int main(void) // every tile runs main
{
    uint32_t id = get_hartid();

    // Tiles outside the mesh this ELF was built for (e.g. tiles=1 on a 4x4
    // GVSoC) leave at once: the barriers only cover NUM_HARTS tiles (with 1 tile
    // they are no-ops), so these tiles would run offloadFn unsynchronized,
    // possibly while it is still NULL, and never reach the exit (GVSoC hangs).
    if (id >= NUM_HARTS)
        return 0;

    // FractalSync + event unit for the mesh-wide barriers (every tile)
    fsync_init();
    eu_init(); // fsync event is enabled/disabled per-wait by eu_fsync_wait()
    // iDMA of the tile, for kernels that move data L2 <-> L1 (e.g. axpy_dma).
    // Its completion events are enabled per-wait as well (mg_idma_wait()).
    idma_init();

    if (id == 0) {
        perf_init();
        printf("[magia] entered omptarget main (%d tiles)\n", NUM_HARTS);

#ifdef OFFLOAD_SELF_TEST
        fake_host_before(); // writes the mailboxes and the "ready" flag
#endif

        // Device side of the "ready" cell protocol (offload_layout.h)
        while (*(volatile uint32_t *)OFL_READY_FLAG != OFL_READY_MAGIC) {
        }
        asm volatile("fence r,r" ::: "memory");
        g_h2a_mbox = (volatile struct ring_buf *)(uintptr_t)*(volatile uint32_t *)OFL_H2A_ADDR;
        g_a2h_mbox = (volatile struct ring_buf *)(uintptr_t)*(volatile uint32_t *)OFL_A2H_ADDR;

        // Consume the flag after reading the addresses, so the next run does not see it valid
        asm volatile("fence r,w" ::: "memory");
        *(volatile uint32_t *)OFL_READY_FLAG = 0;

        printf("[magia] mailboxes found, entering gomp_offload_manager\n");
    }

    gomp_offload_manager(id); // the other tiles wait in its first barrier

    if (id != 0)
        return 0;

    printf("[magia] STOP received, exiting\n");
#ifdef OFFLOAD_SELF_TEST
    return fake_host_after(); // 0 = PASS
#else
    return 0;
#endif
}
