// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

#include <stdint.h>
#include "test.h"

#include "tile.h"
#include "fsync.h"
#include "eventunit.h"

#define WAIT_MODE WFE

/**
 * Compares four barriers on the same groups (global, row and column):
 * - fsync: FractalSync, fsync_sync_*() then, with STALLING == 0, eu_fsync_wait(WFE);
 * - amo: the software AMO barriers of barrier_utils.h;
 * - noc: noc_barrier() below, floo_narrow_sync_*() to a leader, then floo_narrow_mcast_*() back;
 * - noc-fence: floo_narrow_barrier_*(), one synchronization store, then a fence.
 *
 * All are measured in the same binary, with the same code around them, with the cycle counter of
 * each tile (CSR mcycle, minus the cost of reading it), after WARMUP untimed barriers:
 * - back-to-back: average cycles per barrier over N_ITERS consecutive barriers, all tiles taking
 *   part (throughput, including the skew between tiles);
 * - late arrival: one tile per group arrives LATE_DELAY NOPs after the others, which are already
 *   waiting; the late tile measures from its entry to its exit, i.e. the barrier's own latency on
 *   the critical path. Every tile is the late one once per barrier type.
 *
 * FractalSync does not order memory. The other barriers busy-wait and start with a fence (amo and
 * noc-fence also end with one). The FractalSync figures are only meaningful if mcycle keeps
 * counting while a core sleeps in WFE: check that it does on the platform used.
 *
 * With fsync=0 (no FractalSync in the RTL) FractalSync is not measured. Tile 0 prints, for each
 * barrier, the minimum, average and maximum over the tiles.
 */

enum { IMPL_FSYNC, IMPL_AMO, IMPL_NOC, IMPL_NOC_FENCE, N_IMPL };
enum { BAR_GLOBAL, BAR_ROW, BAR_COLUMN, N_BAR };

/* Per-tile results, in L2: each tile writes only its own entries. */
static uint32_t res_b2b[N_IMPL][N_BAR][NUM_HARTS];
static uint32_t res_late[N_IMPL][N_BAR][NUM_HARTS];

static const char *impl_name[N_IMPL] = {"fsync", "amo", "noc", "noc-fence"};
static const char *bar_name[N_BAR]   = {"global", "row", "column"};

/**
 * NoC barrier: FlooNoC narrow collectives, gather then release.
 *
 * Every tile of the group stores the barrier's epoch with floo_narrow_sync_*() (LSBAND) to the
 * gather word of the group leader (tile 0, the first tile of the row, the first tile of the
 * column); the routers deliver it only when every tile of the group has stored. The leader polls
 * its gather word until it holds the epoch, then multicasts the epoch with floo_narrow_mcast_*()
 * to the release word of every tile of the group, which the others poll.
 *
 * The epoch (1, 2, 3, ... per barrier type, counted by each tile) tells consecutive barriers
 * apart; LSBAND keeps it intact because every tile stores the same value. Each barrier type has
 * its own words. Starts with a fence, as the AMO barriers, so stores before the barrier are
 * complete when the other tiles leave it.
 */
static inline __attribute__((always_inline)) void noc_barrier(int type, uint32_t hartid,
                                                             uint32_t *epoch)
{
    uint32_t e      = ++epoch[type];
    uint32_t leader = (type == BAR_GLOBAL) ? 0
                    : (type == BAR_ROW)    ? GET_ID(GET_Y_ID(hartid), 0)
                                           : GET_ID(0, GET_X_ID(hartid));
    uint32_t gather  = get_l1_base(leader) + NOC_GATHER_OFFSET + 4 * type;
    uint32_t release = get_l1_base(hartid) + NOC_RELEASE_OFFSET + 4 * type;

    asm volatile("fence rw,rw" ::: "memory");
    if (type == BAR_GLOBAL)
        floo_narrow_sync_mesh(e, gather);
    else if (type == BAR_COLUMN)
        floo_narrow_sync_column(e, gather);
    else
        floo_narrow_sync_row(e, gather);

    if (hartid == leader) {
        while (mmio32(gather) != e)
            ;
        if (type == BAR_GLOBAL)
            floo_narrow_mcast_mesh(e, release);
        else if (type == BAR_COLUMN)
            floo_narrow_mcast_column(e, release);
        else
            floo_narrow_mcast_row(e, release);
    } else {
        while (mmio32(release) != e)
            ;
    }
    asm volatile("" ::: "memory");
}

static inline __attribute__((always_inline)) void barrier(int impl, int type, uint32_t hartid,
                                                         uint32_t *epoch)
{
    if (impl == IMPL_NOC) {
        noc_barrier(type, hartid, epoch);
        return;
    }
    if (impl == IMPL_NOC_FENCE) {
        /* floo_narrow_barrier_*(): one synchronization store to the group leader, then a fence. */
        uint32_t leader = (type == BAR_GLOBAL) ? 0
                        : (type == BAR_ROW)    ? GET_ID(GET_Y_ID(hartid), 0)
                                               : GET_ID(0, GET_X_ID(hartid));
        uint32_t addr   = get_l1_base(leader) + NOC_BARRIER_OFFSET + 4 * type;
        if (type == BAR_GLOBAL)
            floo_narrow_barrier_mesh(addr);
        else if (type == BAR_COLUMN)
            floo_narrow_barrier_column(addr);
        else
            floo_narrow_barrier_row(addr);
        return;
    }
#if FSYNC
    if (impl == IMPL_FSYNC) {
        if (type == BAR_GLOBAL)
            fsync_sync_global();
        else if (type == BAR_COLUMN)
            fsync_sync_col();
        else
            fsync_sync_row();
#if STALLING == 0
        eu_fsync_wait(WAIT_MODE);
#endif
        return;
    }
#endif
    if (type == BAR_GLOBAL)
        amo_barrier_global();
    else if (type == BAR_COLUMN)
        amo_barrier_column();
    else
        amo_barrier_row();
}

static inline void delay(uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        asm volatile("nop");
}

static inline __attribute__((always_inline)) void bench(int impl, int type, uint32_t hartid,
                                                         uint32_t ovh, uint32_t *epoch)
{
    uint32_t t0, t;

    for (int i = 0; i < WARMUP; i++)
        barrier(impl, type, hartid, epoch);

    /* Back-to-back. */
    t0 = perf_get_cycles();
    for (int i = 0; i < N_ITERS; i++)
        barrier(impl, type, hartid, epoch);
    t = perf_get_cycles() - t0;
    res_b2b[impl][type][hartid] = (t - ovh) / N_ITERS;

    /* Late arrival: in round r, the late tile is tile r (global), the tile at x == r of each row
     * (row) or at y == r of each column (column). */
    uint32_t rounds = (type == BAR_GLOBAL) ? NUM_HARTS
                    : (type == BAR_ROW)    ? MESH_X_TILES
                                           : MESH_Y_TILES;
    uint32_t me     = (type == BAR_GLOBAL) ? hartid
                    : (type == BAR_ROW)    ? GET_X_ID(hartid)
                                           : GET_Y_ID(hartid);
    for (uint32_t r = 0; r < rounds; r++) {
        if (me == r) {
            delay(LATE_DELAY);
            t0 = perf_get_cycles();
            barrier(impl, type, hartid, epoch);
            t = perf_get_cycles() - t0;
            res_late[impl][type][hartid] = t - ovh;
        } else {
            barrier(impl, type, hartid, epoch);
        }
    }
}

static void print_stats(const char *what, uint32_t *v)
{
    uint32_t min = 0xFFFFFFFF, max = 0, sum = 0;
    for (uint32_t i = 0; i < NUM_HARTS; i++) {
        if (v[i] < min)
            min = v[i];
        if (v[i] > max)
            max = v[i];
        sum += v[i];
    }
    printf("  %s: min %d avg %d max %d\n", what, min, sum / NUM_HARTS, max);
}

int main(void)
{
    uint32_t hartid = get_hartid();

#if FSYNC
    fsync_init();
#endif
#if AMO_BARRIER != 1
    amo_barrier_init();
#endif
#if STALLING == 0
    eu_init();
#endif
    perf_init();

    /* Cost of reading the cycle counter, subtracted from every measurement. */
    uint32_t ovh = 0xFFFFFFFF;
    for (int i = 0; i < 4; i++) {
        uint32_t a = perf_get_cycles();
        uint32_t b = perf_get_cycles();
        if (b - a < ovh)
            ovh = b - a;
    }

    /* On a 2x2 mesh the AMO global and column barriers share id 1 (barrier_utils.h), so an AMO
     * column barrier is never directly before or after an AMO global one: a row barrier always
     * sits in between. */
    /* NoC barrier words: per-tile epochs on the stack, gather and release words cleared before
     * any tile uses them (the AMO barrier fences). */
    uint32_t epoch[N_BAR] = {0};
    for (int type = 0; type < N_BAR; type++) {
        mmio32(get_l1_base(hartid) + NOC_GATHER_OFFSET + 4 * type)  = 0;
        mmio32(get_l1_base(hartid) + NOC_RELEASE_OFFSET + 4 * type) = 0;
    }
    amo_barrier_global();

#if FSYNC
    bench(IMPL_FSYNC, BAR_GLOBAL, hartid, ovh, epoch);
    bench(IMPL_FSYNC, BAR_ROW, hartid, ovh, epoch);
    bench(IMPL_FSYNC, BAR_COLUMN, hartid, ovh, epoch);
#endif
    bench(IMPL_AMO, BAR_GLOBAL, hartid, ovh, epoch);
    bench(IMPL_AMO, BAR_ROW, hartid, ovh, epoch);
    bench(IMPL_AMO, BAR_COLUMN, hartid, ovh, epoch);
    bench(IMPL_NOC, BAR_GLOBAL, hartid, ovh, epoch);
    bench(IMPL_NOC, BAR_ROW, hartid, ovh, epoch);
    bench(IMPL_NOC, BAR_COLUMN, hartid, ovh, epoch);
    bench(IMPL_NOC_FENCE, BAR_GLOBAL, hartid, ovh, epoch);
    bench(IMPL_NOC_FENCE, BAR_ROW, hartid, ovh, epoch);
    bench(IMPL_NOC_FENCE, BAR_COLUMN, hartid, ovh, epoch);

    /* Results written before these barriers are visible to tile 0 after them (they fence). */
    amo_barrier_row();
    amo_barrier_global();

    if (hartid == 0) {
        printf("Barrier cycles over %d tiles (back-to-back: %d iterations; late arrival: entry to "
               "exit of the last tile)\n",
               NUM_HARTS, N_ITERS);
        for (int impl = 0; impl < N_IMPL; impl++) {
#if !FSYNC
            if (impl == IMPL_FSYNC) {
                printf("fsync: not measured (fsync=0)\n");
                continue;
            }
#endif
            for (int type = 0; type < N_BAR; type++) {
                printf("%s %s\n", impl_name[impl], bar_name[type]);
                print_stats("back-to-back", res_b2b[impl][type]);
                print_stats("late arrival", res_late[impl][type]);
            }
        }
    }

    return 0;
}
