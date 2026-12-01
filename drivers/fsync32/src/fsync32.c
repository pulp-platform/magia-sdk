// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>
//
// This file provides the strong (driver-specific) implementations for the
// Fractal Sync functions using 32-bits levels.
// These functions override the weak HAL symbols.
// This is a WIP and might be redundant, as the moment of writing there is only one FSync
// configuration tested on MAGIA.

/**
 * @file
 * @brief fsync32 driver: implementation of the HAL FractalSync API (fsync.h).
 *
 * Defines the `fsync32_*` functions and, at the end of the file, exports each HAL name of fsync.h
 * as a GCC alias of the matching driver function (`__attribute__((alias("fsync32_...")))`, also
 * marked `used` and with default visibility). The weak stubs in hal/src/fsync.c are commented
 * out, so these aliases are the only definitions of the HAL symbols; `fsync_lib` is linked into
 * `hal` on the `magia` target.
 *
 * All barriers go through `fsync(id, aggregate)` from utils/fsync_isa_utils.h (custom
 * instruction with `FSYNC_MM=0`, memory-mapped registers otherwise; busy-waits for completion
 * with `STALLING=1`). Even barrier ids use the horizontal tree, odd ids the vertical tree; bit `j`
 * of the aggregate selects tree level `j`.
 */

#include <stdint.h>
#include "fsync32.h"
#include "regs/tile_ctrl.h"
#include "addr_map/tile_addr_map.h"
#include "utils/fsync_isa_utils.h"
// #include "utils/tinyprintf.h"
#include "utils/printf.h"
#include "utils/magia_utils.h"

/**
 * @brief Driver implementation of fsync_init().
 *
 * Enables the IRQ_FSYNC_DONE interrupt line in the core's `mie` CSR.
 *
 * @return Always 0.
 */
int fsync32_init()
{
    irq_en(1 << IRQ_FSYNC_DONE);
    return 0;
}

/**
 * @brief Synchronize the tile with the others of the selected synchronization tree level.
 *
 * Level 0 will synchronize with the neighbor tile.
 * Increasing the level will synchronize with more neighborhoods following the fsync tree.
 * At maximum level (log_2(N_tiles)) the entire mesh is synchronized.
 * Issues fsync(dir, mask) where `mask` has the `level + 1` lowest bits set.
 * Uncomment the asm volatile line only if you enabled interrupt mode when building the MAGIA
 * architecture.
 *
 * @param[in] level  Tree level over which synchronize (must be < MAX_SYNC_LVL).
 * @param[in] dir    Direction of the tree, 0 = Horizontal 1 = Vertical.
 * @return 0 on success or when MESH_2_POWER == 0, 1 if `level` >= MAX_SYNC_LVL (error printed).
 */
int fsync32_sync_level(uint32_t level, uint8_t dir)
{
    if (MESH_2_POWER == 0)
        return 0;
    if (level >= MAX_SYNC_LVL) {
        printf("Error: synchronization level is too high! Maximum level is: %d\n",
               MAX_SYNC_LVL - 1);
        return 1;
    }
    // printf("Calling sync level %d, using %d", level, (uint32_t) (0xFFFFFFFF >> (31 - level)));
    // fsync((uint8_t) (1 << (level)));
    fsync(dir, (uint32_t)(0xFFFFFFFF >> (31 - level)));
    // asm volatile("wfi" ::: "memory");
    return 0;
}

/**
 * @brief Get the group ID of the tile ID in the selected synchronization level on the fsync tree.
 *
 * When calling sync_level(level, dir), all the tiles with the same group ID of that level will
 * synchronize, as long as the tree direction is the same. The X and Y coordinates are shifted
 * right alternately (X first for the horizontal tree, Y first for the vertical one) as the level
 * grows, and combined as `x_group + y_group * groups_per_row`.
 *
 * @param[in] level  Synch level to get the group ID from.
 * @param[in] id     Tile ID we want to know the synch group of.
 * @param[in] dir    Synchronization tree direction 0 = Horizontal 1 = Vertical.
 * @return The group ID, or -1 if `dir` is not 0 or 1 (error printed).
 */
int fsync32_getgroup_level(uint32_t level, uint32_t id, uint8_t dir)
{
    if (dir == 0)
        return ((GET_X_ID(id) >> ((level + 2) / 2)) +
                ((GET_Y_ID(id) >> ((level + 1) / 2)) * (MESH_X_TILES >> ((level + 2) / 2))));
    else if (dir == 1)
        return ((GET_X_ID(id) >> ((level + 1) / 2)) +
                ((GET_Y_ID(id) >> ((level + 2) / 2)) * (MESH_X_TILES >> ((level + 1) / 2))));
    else {
        printf("Direction value incorrect. Correct values: 0 for horizontal tree, 1 for vertical "
               "tree.\n");
        return -1;
    }
}

/**
 * @brief Synchronize the tile with the others of the same mesh row.
 *
 * ID is the tile row id multiplied by 2 (even=horizontal fsync).
 * Rows past the middle point can use the same ID as the ones before it.
 * Aggregate is 1 in even levels, 0 in odd levels.
 * Since each architecture rows/columns are a power of 2 (up to 32), I'm shifting 2 bits for each
 * power difference. It just works - Todd howard
 * No-op on a single-row mesh.
 *
 * @return Always 0.
 */
int fsync32_sync_row()
{
    if (MESH_Y_TILES == 1)
        return 0;
    else {
        uint32_t y_id = GET_Y_ID(get_hartid()) % (MESH_Y_TILES / 2);
        fsync(y_id * 2, (0b101010101 >> ((5 - MESH_2_POWER) * 2)));
        return 0;
    }
}

/**
 * @brief Synchronize the tile with the others of the same mesh column.
 *
 * Same scheme as fsync32_sync_row() on the vertical tree: ID is the tile column id (modulo half
 * the columns) times 2 plus 1. No-op on a single-column mesh.
 *
 * @return Always 0.
 */
int fsync32_sync_col()
{
    if (MESH_X_TILES == 1)
        return 0;
    else {
        uint32_t x_id = GET_X_ID(get_hartid()) % (MESH_X_TILES / 2);
        fsync(((x_id * 2) + 1), (0b101010101 >> ((5 - MESH_2_POWER) * 2)));
        return 0;
    }
}

/**
 * @brief Synchronize the tile with the others of the (main) diagonal.
 *
 * Uses barrier id 0 with the odd tree levels set in the aggregate.
 *
 * @return 0 on success or when MESH_2_POWER == 0, 1 if the tile is not on the diagonal
 *         (error printed).
 */
int fsync32_sync_diag()
{
    if (MESH_2_POWER == 0)
        return 0;
    if (GET_X_ID(get_hartid()) != GET_Y_ID(get_hartid())) {
        printf("Error: non-diagonal tile attempted to synchronize with the diagonal.\n");
        return 1;
    }
    fsync(0, (0b1010101010 >> ((5 - MESH_2_POWER) * 2)));
    return 0;
}

/**
 * @brief Synchronize an arbitrary subset of tiles listed by a vector.
 *
 * This algorithm follows the same logic you should be utilizing for writing the fsync function on
 * your own, but it does it automatically. With `n_tiles <= 2` and a direct neighbour in the list,
 * a level-0 neighbour barrier (id 0/2 horizontal, 1/3 vertical) is used and `dir`/`bid` are
 * ignored. Otherwise, for each listed tile, the lowest level at which it shares a group with the
 * caller is OR-ed into the aggregate and the barrier id is `bid * 2 + dir`.
 *
 * @param[in] ids      Vector list of the ids of the tiles we want to synchronize.
 * @param[in] n_tiles  Number of tiles to be synchronized.
 * @param[in] dir      Fractalsync tree direction (0=horizontal, 1=vertical).
 * @param[in] bid      Barrier ID for synchronization.
 * @return 0 if a barrier was issued or MESH_2_POWER == 0, 1 if the aggregate is empty.
 */
int fsync32_sync(uint32_t *ids, uint8_t n_tiles, uint8_t dir, uint8_t bid)
{
    if (MESH_2_POWER == 0)
        return 0;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    if (n_tiles <= 2) {
        for (uint8_t i = 0; i < n_tiles; i++) {
            if (hartid == ids[i])
                continue;
            uint32_t x_diff = GET_X_ID(hartid) - GET_X_ID(ids[i]);
            uint32_t y_diff = GET_Y_ID(hartid) - GET_Y_ID(ids[i]);
            x_diff          = x_diff * x_diff;
            y_diff          = y_diff * y_diff;
            if (x_diff == 0 && y_diff == 1) {
                if (fsync32_getgroup_level(0, hartid, 1) == fsync32_getgroup_level(0, ids[i], 1))
                    fsync(1, 0b1);
                else
                    fsync(3, 0b1);
                return 0;
            } else if (x_diff == 1 && y_diff == 0) {
                if (fsync32_getgroup_level(0, hartid, 0) == fsync32_getgroup_level(0, ids[i], 0))
                    fsync(0, 0b1);
                else
                    fsync(2, 0b1);
                return 0;
            }
        }
    }
    for (uint8_t i = 0; i < n_tiles; i++) {
        if (hartid == ids[i])
            continue;
        for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
            if (fsync32_getgroup_level(j, hartid, dir) == fsync32_getgroup_level(j, ids[i], dir)) {
                aggregate = aggregate | ((uint32_t)(1 << j));
                break;
            }
        }
    }
    if (aggregate) {
        fsync((uint32_t)((bid * 2) + dir), aggregate);
        return 0;
    }
    return 1;
}

/**
 * @brief Synchronize with the tile on the left.
 *
 * Issues a level-0 barrier on the horizontal tree: id 0 if both tiles share the level-0 group,
 * id 2 otherwise.
 *
 * @return 0 on success or when MESH_2_POWER == 0, 1 if the tile is in the first column.
 */
int fsync32_sync_left()
{
    if (MESH_2_POWER == 0)
        return 0;
    uint32_t hartid = get_hartid();
    if (GET_X_ID(hartid) == 0)
        return 1;
    if (fsync32_getgroup_level(0, hartid, 0) == fsync32_getgroup_level(0, (hartid - 1), 0))
        fsync(0, 0b1);
    else
        fsync(2, 0b1);
    return 0;
}

/**
 * @brief Synchronize with the tile on the right.
 *
 * Issues a level-0 barrier on the horizontal tree: id 0 if both tiles share the level-0 group,
 * id 2 otherwise.
 *
 * @return 0 on success or when MESH_2_POWER == 0, 1 if the tile is in the last column.
 */
int fsync32_sync_right()
{
    if (MESH_2_POWER == 0)
        return 0;
    uint32_t hartid = get_hartid();
    if (GET_X_ID(hartid) == MESH_X_TILES - 1)
        return 1;
    if (fsync32_getgroup_level(0, hartid, 0) == fsync32_getgroup_level(0, (hartid + 1), 0))
        fsync(0, 0b1);
    else
        fsync(2, 0b1);
    return 0;
}

/**
 * @brief Synchronize with the tile above.
 *
 * Issues a level-0 barrier on the vertical tree: id 1 if both tiles share the level-0 group,
 * id 3 otherwise.
 *
 * @return 0 on success or when MESH_2_POWER == 0, 1 if the tile is in the first row.
 */
int fsync32_sync_up()
{
    if (MESH_2_POWER == 0)
        return 0;
    uint32_t hartid = get_hartid();
    if (GET_Y_ID(hartid) == 0)
        return 1;
    if (fsync32_getgroup_level(0, hartid, 1) ==
        fsync32_getgroup_level(0, (hartid - MESH_X_TILES), 1))
        fsync(1, 0b1);
    else
        fsync(3, 0b1);
    return 0;
}

/**
 * @brief Synchronize with the tile below.
 *
 * Issues a level-0 barrier on the vertical tree: id 1 if both tiles share the level-0 group,
 * id 3 otherwise.
 *
 * @return 0 on success or when MESH_2_POWER == 0, 1 if the tile is in the last row.
 */
int fsync32_sync_down()
{
    if (MESH_2_POWER == 0)
        return 0;
    uint32_t hartid = get_hartid();
    if (GET_Y_ID(hartid) == MESH_Y_TILES - 1)
        return 1;
    if (fsync32_getgroup_level(0, hartid, 1) ==
        fsync32_getgroup_level(0, (hartid + MESH_X_TILES), 1))
        fsync(1, 0b1);
    else
        fsync(3, 0b1);
    return 0;
}

/**
 * @brief Synchronize the entire mesh.
 *
 * Sets all MAX_SYNC_LVL levels in the aggregate; the barrier id choice is explained below.
 *
 * @return Always 0 (nothing is issued when MAX_SYNC_LVL == 0).
 */
int fsync32_sync_global()
{
    if (MAX_SYNC_LVL == 0)
        return 0;
    // Which barrier id to use:
    //
    // - General case: id = MESH_Y_TILES.
    //   Even ids go up the horizontal tree (h-tree), odd ids up the vertical one (v-tree).
    //   Row barriers use ids (y % (MESH_Y_TILES / 2)) * 2, which are at most MESH_Y_TILES - 2.
    //   MESH_Y_TILES is even and larger than all of them, so a global barrier and a row
    //   barrier waiting on the same fractal node never use the same id.
    //
    // - 2x2 mesh: id = 1.
    //   The general rule does not work here: it would give id = MESH_Y_TILES = 2, but on a
    //   2x2 mesh the root only accepts ids 0 and 1 (it has one local register per tree).
    //   A larger id is a register-file error, which wakes the caller immediately, so the
    //   barrier would not wait at all. Row barriers use id 0 (h-tree), so the global barrier
    //   uses id 1 and goes up the v-tree instead.
    else if (MESH_Y_TILES == 2)
        fsync(1, (uint32_t)(0xFFFFFFFF >> (32 - MAX_SYNC_LVL)));
    else
        fsync(MESH_Y_TILES, (uint32_t)(0xFFFFFFFF >> (32 - MAX_SYNC_LVL)));
    return 0;
}

/** @brief Level-0 horizontal-neighbour barrier (id _FS_HNBR_ID, aggregate _FS_HNBR_AGGR). */
void fsync32_hnbr()
{
    if (MESH_2_POWER == 0)
        return;
    fsync(_FS_HNBR_ID, _FS_HNBR_AGGR);
}

/** @brief Level-0 vertical-neighbour barrier (id _FS_VNBR_ID, aggregate _FS_VNBR_AGGR). */
void fsync32_vnbr()
{
    if (MESH_2_POWER == 0)
        return;
    fsync(_FS_VNBR_ID, _FS_VNBR_AGGR);
}

/**
 * @brief Horizontal-ring barrier.
 *
 * Tiles in the first/last column issue the row barrier (id row_id_lookup(y), aggregate
 * _FS_RC_LVL); the others issue id _FS_HRING_ID with _FS_HRING_AGGR. No-op when
 * MESH_2_POWER == 0.
 */
void fsync32_hring()
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t hartid   = get_hartid();
    uint32_t hartid_x = GET_X_ID(hartid);
    uint32_t hartid_y = GET_Y_ID(hartid);
    if ((hartid_x == 0) || (hartid_x == MESH_X_TILES - 1)) {
        uint32_t id = row_id_lookup(hartid_y);
        fsync(id, _FS_RC_LVL);
    } else {
        fsync(_FS_HRING_ID, _FS_HRING_AGGR);
    }
}

/**
 * @brief Vertical-ring barrier.
 *
 * Tiles in the first/last row issue the column barrier (id col_id_lookup(x), aggregate
 * _FS_RC_LVL); the others issue id _FS_VRING_ID with _FS_VRING_AGGR. No-op when
 * MESH_2_POWER == 0.
 */
void fsync32_vring()
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t hartid   = get_hartid();
    uint32_t hartid_x = GET_X_ID(hartid);
    uint32_t hartid_y = GET_Y_ID(hartid);
    if ((hartid_y == 0) || (hartid_y == MESH_Y_TILES - 1)) {
        uint32_t id = col_id_lookup(hartid_x);
        fsync(id, _FS_RC_LVL);
    } else {
        fsync(_FS_VRING_ID, _FS_VRING_AGGR);
    }
}

// HAL bindings: the public HAL names (documented in the HAL header) are defined here as
// aliases of / wrappers around the driver functions above. They are hidden from Doxygen so
// that these re-declarations do not appear as separate, undocumented members.
/// @cond HAL_ALIASES
extern int fsync_init() __attribute__((alias("fsync32_init"), used, visibility("default")));
extern int fsync_sync_level(uint32_t level, uint8_t dir)
    __attribute__((alias("fsync32_sync_level"), used, visibility("default")));
extern int fsync_getgroup_level(uint32_t level, uint32_t id, uint8_t dir)
    __attribute__((alias("fsync32_getgroup_level"), used, visibility("default")));
extern int fsync_sync_row() __attribute__((alias("fsync32_sync_row"), used, visibility("default")));
extern int fsync_sync_col() __attribute__((alias("fsync32_sync_col"), used, visibility("default")));
extern int fsync_sync_diag()
    __attribute__((alias("fsync32_sync_diag"), used, visibility("default")));
extern int fsync_sync(uint32_t *ids, uint8_t n_tiles, uint8_t dir, uint8_t bid)
    __attribute__((alias("fsync32_sync"), used, visibility("default")));
extern int fsync_sync_left()
    __attribute__((alias("fsync32_sync_left"), used, visibility("default")));
extern int fsync_sync_right()
    __attribute__((alias("fsync32_sync_right"), used, visibility("default")));
extern int fsync_sync_up() __attribute__((alias("fsync32_sync_up"), used, visibility("default")));
extern int fsync_sync_down()
    __attribute__((alias("fsync32_sync_down"), used, visibility("default")));
extern int fsync_sync_global()
    __attribute__((alias("fsync32_sync_global"), used, visibility("default")));
extern void fsync_hnbr() __attribute__((alias("fsync32_hnbr"), used, visibility("default")));
extern void fsync_vnbr() __attribute__((alias("fsync32_vnbr"), used, visibility("default")));
extern void fsync_hring() __attribute__((alias("fsync32_hring"), used, visibility("default")));
extern void fsync_vring() __attribute__((alias("fsync32_vring"), used, visibility("default")));
/// @endcond
