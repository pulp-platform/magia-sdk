// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public HAL API of the FractalSync (fsync) tile-synchronization barriers.
 *
 * This header only declares the HAL symbols. The weak stubs in hal/src/fsync.c are all
 * commented out, so the HAL itself defines nothing: on the `magia` target the `hal` library links
 * `fsync_lib` (drivers/fsync32), whose fsync32.c defines the `fsync32_*` functions and exports
 * each HAL name as a GCC alias of them (`__attribute__((alias("fsync32_...")))`).
 *
 * Every barrier is issued through the low-level `fsync(id, aggregate)` helper: `id` selects the
 * barrier (even ids travel up the horizontal FractalSync tree, odd ids up the vertical one) and
 * bit `j` of `aggregate` selects tree level `j`. The calls only issue the barrier request; unless
 * the SDK is built with `STALLING=1` (which busy-waits on the FractalSync status register), the
 * caller must then wait for completion, e.g. with eu_fsync_wait(). `FSYNC_MM` selects whether the
 * request is issued through a custom RISC-V instruction (0) or memory-mapped registers.
 * On a single-tile build (`MESH_2_POWER == 0`) most functions return immediately without
 * issuing anything.
 */

#ifndef HAL_FSYNC_H
#define HAL_FSYNC_H
/**
 * @brief Open and initialize the fsync interface.
 *
 * Enables the FractalSync-done interrupt line in the core's `mie` CSR.
 *
 * @return Always 0.
 */
extern int fsync_init();

/**
 * @brief Synchronize the current tile with the ones of the same synchronization level.
 *
 * Synchronizes the tile with the others of the selected synchronization tree level. Level 0
 * synchronizes with the neighbor tile; increasing the level synchronizes with more neighborhoods
 * following the fsync tree. At maximum level (log_2(N_tiles)) the entire mesh is synchronized.
 * The barrier id is `dir` and the aggregate has the `level + 1` lowest bits set.
 *
 * @param[in] level  Tree level over which to synchronize (must be < MAX_SYNC_LVL).
 * @param[in] dir    Direction of the tree: 0 = horizontal, 1 = vertical.
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if `level` is too high (an error is
 *         printed).
 */
extern int fsync_sync_level(uint32_t level, uint8_t dir);

/**
 * @brief Get a tile's group ID for the selected synchronization level.
 *
 * When calling fsync_sync_level(level, dir), all the tiles with the same group ID of that level
 * synchronize, as long as the tree direction is the same.
 *
 * @param[in] level  Synchronization level to get the group ID from.
 * @param[in] id     Tile ID (hart id) to compute the group of.
 * @param[in] dir    Synchronization tree direction: 0 = horizontal, 1 = vertical.
 * @return The group ID, or -1 if `dir` is neither 0 nor 1 (an error is printed).
 */
extern int fsync_getgroup_level(uint32_t level, uint32_t id, uint8_t dir);

/**
 * @brief Synchronize the current tile with the ones of the same column.
 *
 * Does nothing on a single-column mesh.
 *
 * @return Always 0.
 */
extern int fsync_sync_col();

/**
 * @brief Synchronize the current tile with the ones of the same row.
 *
 * Does nothing on a single-row mesh.
 *
 * @return Always 0.
 */
extern int fsync_sync_row();

/**
 * @brief Synchronize the tiles of the mesh (main) diagonal.
 *
 * Must only be called by tiles whose X and Y coordinates are equal.
 *
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if the calling tile is not on the diagonal
 *         (an error is printed).
 */
extern int fsync_sync_diag();

/**
 * @brief Synchronize an arbitrary subset of tiles selected by the ids vector.
 *
 * Each listed tile must call this function with the same list. If `n_tiles <= 2` and the other
 * listed tile is a direct horizontal or vertical neighbour, a level-0 neighbour barrier is used
 * and `dir` / `bid` are ignored. Otherwise, for every listed tile other than the caller, the
 * lowest tree level at which both tiles share a group (along `dir`) is added to the aggregate,
 * and the barrier is issued with id `bid * 2 + dir`.
 *
 * @param[in] ids      Vector of the hart ids of the tiles to synchronize (may include the
 *                     caller).
 * @param[in] n_tiles  Number of entries in `ids`.
 * @param[in] dir      FractalSync tree direction: 0 = horizontal, 1 = vertical.
 * @param[in] bid      Barrier ID for the synchronization.
 * @return 0 if a barrier was issued (or when MESH_2_POWER == 0), 1 if no aggregate could be
 *         computed (e.g. `ids` lists only the caller).
 */
extern int fsync_sync(uint32_t *ids, uint8_t n_tiles, uint8_t dir, uint8_t bid);

/**
 * @brief Synchronize with the tile on the left.
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if the tile is in the first column.
 */
extern int fsync_sync_left();

/**
 * @brief Synchronize with the tile on the right.
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if the tile is in the last column.
 */
extern int fsync_sync_right();

/**
 * @brief Synchronize with the tile above.
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if the tile is in the first row.
 */
extern int fsync_sync_up();

/**
 * @brief Synchronize with the tile below.
 * @return 0 on success (or when MESH_2_POWER == 0), 1 if the tile is in the last row.
 */
extern int fsync_sync_down();

/**
 * @brief Synchronize the entire mesh.
 *
 * Uses all MAX_SYNC_LVL tree levels with barrier id MESH_Y_TILES (id 1 on a 2x2 mesh), chosen so
 * that it never collides with the ids used by fsync_sync_row().
 *
 * @return Always 0 (nothing is issued when MAX_SYNC_LVL == 0).
 */
extern int fsync_sync_global();

/** @brief Issue a level-0 barrier on the horizontal tree (horizontal neighbour pair). */
extern void fsync_hnbr();
/** @brief Issue a level-0 barrier on the vertical tree (vertical neighbour pair). */
extern void fsync_vnbr();
/**
 * @brief Issue the horizontal-ring barrier of the calling tile.
 *
 * Tiles in the first or last column use the row barrier id of their row with the row/column
 * level aggregate; the other tiles issue a level-0 barrier with id 2. No-op when
 * MESH_2_POWER == 0.
 */
extern void fsync_hring();
/**
 * @brief Issue the vertical-ring barrier of the calling tile.
 *
 * Tiles in the first or last row use the column barrier id of their column with the row/column
 * level aggregate; the other tiles issue a level-0 barrier with id 3. No-op when
 * MESH_2_POWER == 0.
 */
extern void fsync_vring();

#endif