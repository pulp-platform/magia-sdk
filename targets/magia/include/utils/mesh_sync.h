// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Mesh barriers that pick the available mechanism at build time.
 *
 * Each mesh_sync_*() function is a barrier on a group of tiles. The build options choose how it
 * is done, so the same program runs with and without FractalSync in the RTL model:
 *
 * | Build                                   | global, row, col            | left, right, up, down |
 * |-----------------------------------------|-----------------------------|-----------------------|
 * | `fsync=1` (macro FSYNC, default)        | FractalSync (fsync.h)       | FractalSync           |
 * | `fsync=0`                               | FlooNoC barrier             | AMO barrier           |
 * |                                         | (floo_narrow_barrier_*())   | (barrier_utils.h)     |
 * | `fsync=0`, core without atomics         | FlooNoC barrier             | error, see below      |
 *
 * - FractalSync: the barrier, then eu_fsync_wait(mode) (not with `STALLING == 1`, where the
 *   barrier itself stalls).
 * - FlooNoC barriers (collective_utils.h): every tile of the group stores to a word of the
 *   group's middle tile (the central tile for the mesh), reserved for this purpose at
 *   L1_NOC_BARRIER_OFFSET in every L1, and waits for the write response. They need no
 *   initialization and work with every control core.
 * - AMO barriers (barrier_utils.h): need a control core with atomics (CV32E40PX or CV32E40X), and
 *   their counters initialized (mesh_sync_init() does it when crt0 does not, `amo_barrier=0`).
 * - With `fsync=0` and a core without atomics, the neighbour barriers have no implementation:
 *   they print an error and end the program with exit code 1.
 * - On GVSoC use `fsync=1`: it models neither the FlooNoC collectives nor atomics, so the
 *   `fsync=0` barriers do not work there.
 *
 * `mode` (WFE or POLLING) is only used by FractalSync; the other barriers busy-wait. All of them
 * order memory: what a tile wrote before the barrier is visible to the others after it (except
 * data written by iDMA or RedMulE: wait for their completion first).
 *
 * Call mesh_sync_init() once on every tile before the first barrier. On a single-tile mesh the
 * barriers only fence.
 *
 * The neighbour barriers have the same constraints as their FractalSync counterparts: the two
 * tiles must both call the matching function (left with right, up with down).
 */

#ifndef MESH_SYNC_H
#define MESH_SYNC_H

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#if FSYNC
#include "fsync.h"
#endif

#if defined(CV32E40X) || defined(CV32E40PX)
#define MESH_SYNC_AMO 1 ///< The control core has atomics: AMO barriers are available.
#else
#define MESH_SYNC_AMO 0
#endif

/** @brief End the program with exit code @p code (crt0.S). */
extern void magia_exit(int code) __attribute__((noreturn));

/**
 * @brief Initialize the barriers. Call once on every tile, before the first barrier.
 *
 * With `fsync=1` it calls fsync_init(). With `fsync=0` and `amo_barrier=0` on a core with
 * atomics it calls amo_barrier_init(), which also waits for every tile; otherwise it does nothing.
 */
static inline void mesh_sync_init(void)
{
#if FSYNC
    fsync_init();
#elif MESH_SYNC_AMO && (AMO_BARRIER == 0)
    amo_barrier_init();
#endif
}

/** @brief Print that barrier @p name is not available in this build, and exit with code 1. */
static inline void __attribute__((noreturn)) mesh_sync_unsupported(const char *name)
{
    printf("ERROR: %s() needs FractalSync (fsync=1) or a control core with atomics (CV32E40PX or "
           "CV32E40X)\n",
           name);
    magia_exit(1);
}

/**
 * @brief Wait for the FractalSync barrier just issued: eu_fsync_wait(@p mode), except with
 * `STALLING == 1`, where the barrier instruction itself stalls until the barrier completes.
 */
static inline void mesh_sync_fsync_wait(eu_wait_mode_t mode)
{
#if FSYNC && (STALLING == 0)
    eu_fsync_wait(mode);
#else
    (void)mode;
#endif
}

/** @brief Address of FlooNoC barrier word @p offset (NOC_BARRIER_*) in the L1 of tile @p dst. */
static inline uint32_t mesh_sync_noc_addr(uint32_t dst, uint32_t offset)
{
    return get_l1_base(dst) + L1_NOC_BARRIER_OFFSET + offset;
}

/**
 * @brief Barrier on every tile of the mesh.
 * @param[in] mode Wait mode of the FractalSync wait (WFE or POLLING).
 */
static inline void mesh_sync_global(eu_wait_mode_t mode)
{
#if FSYNC
    fsync_sync_global();
    mesh_sync_fsync_wait(mode);
#elif NUM_HARTS > 1
    (void)mode;
    floo_narrow_barrier_mesh(
        mesh_sync_noc_addr(GET_ID(MESH_Y_TILES / 2, MESH_X_TILES / 2), NOC_BARRIER_MESH));
#else
    (void)mode;
    asm volatile("fence rw, rw" ::: "memory");
#endif
}

/**
 * @brief Barrier on the tiles of the calling tile's row.
 * @param[in] mode Wait mode of the FractalSync wait (WFE or POLLING).
 */
static inline void mesh_sync_row(eu_wait_mode_t mode)
{
#if FSYNC
    fsync_sync_row();
    mesh_sync_fsync_wait(mode);
#elif MESH_X_TILES > 1
    (void)mode;
    floo_narrow_barrier_row(
        mesh_sync_noc_addr(GET_ID(GET_Y_ID(get_hartid()), MESH_X_TILES / 2), NOC_BARRIER_ROW));
#else
    (void)mode;
    asm volatile("fence rw, rw" ::: "memory");
#endif
}

/**
 * @brief Barrier on the tiles of the calling tile's column.
 * @param[in] mode Wait mode of the FractalSync wait (WFE or POLLING).
 */
static inline void mesh_sync_col(eu_wait_mode_t mode)
{
#if FSYNC
    fsync_sync_col();
    mesh_sync_fsync_wait(mode);
#elif MESH_Y_TILES > 1
    (void)mode;
    floo_narrow_barrier_column(
        mesh_sync_noc_addr(GET_ID(MESH_Y_TILES / 2, GET_X_ID(get_hartid())), NOC_BARRIER_COL));
#else
    (void)mode;
    asm volatile("fence rw, rw" ::: "memory");
#endif
}

/** @cond */
#if FSYNC
#define MESH_SYNC_NBR(dir)                                                                         \
    static inline void mesh_sync_##dir(eu_wait_mode_t mode)                                        \
    {                                                                                              \
        fsync_sync_##dir();                                                                        \
        mesh_sync_fsync_wait(mode);                                                                \
    }
#elif MESH_SYNC_AMO
#define MESH_SYNC_NBR(dir)                                                                         \
    static inline void mesh_sync_##dir(eu_wait_mode_t mode)                                        \
    {                                                                                              \
        (void)mode;                                                                                \
        amo_barrier_##dir();                                                                       \
    }
#else
#define MESH_SYNC_NBR(dir)                                                                         \
    static inline void mesh_sync_##dir(eu_wait_mode_t mode)                                        \
    {                                                                                              \
        (void)mode;                                                                                \
        mesh_sync_unsupported("mesh_sync_" #dir);                                                  \
    }
#endif
/** @endcond */

/** @fn void mesh_sync_left(eu_wait_mode_t mode)
 *  @brief Barrier with the left neighbour (which calls mesh_sync_right()). */
MESH_SYNC_NBR(left)
/** @fn void mesh_sync_right(eu_wait_mode_t mode)
 *  @brief Barrier with the right neighbour (which calls mesh_sync_left()). */
MESH_SYNC_NBR(right)
/** @fn void mesh_sync_up(eu_wait_mode_t mode)
 *  @brief Barrier with the upper neighbour (which calls mesh_sync_down()). */
MESH_SYNC_NBR(up)
/** @fn void mesh_sync_down(eu_wait_mode_t mode)
 *  @brief Barrier with the lower neighbour (which calls mesh_sync_up()). */
MESH_SYNC_NBR(down)

#undef MESH_SYNC_NBR

#endif // MESH_SYNC_H
