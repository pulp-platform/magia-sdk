/*
 * Copyright (C) 2023-2025 ETH Zurich and University of Bologna
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Authors: Alberto Dequino <alberto.dequino@unibo.it>
 *
 * MAGIA Software barrier, done as closely to a fractal tree as possible.
 */

/**
 * @file
 * @brief Software barriers built with atomic operations (AMO), following the FractalSync tree.
 *
 * The barriers have the same groups and aggregates as the hardware FractalSync (fsync.h), but are
 * made with `amoadd.w` on counters in the tiles' L1, so they need a control core with atomics
 * (CV32E40X or CV32E40PX).
 *
 * At each level of the tree, the two tiles that meet (one per half of the group) increment a
 * forward counter in the L1 of the group's leader tile:
 * - the first one (old value even) stops climbing: it increments the wakeup counter and, if the
 *   other tile has not already done its wakeup increment (old value even again), spins until it
 *   does;
 * - the second one (old value odd) climbs to the next level.
 * The tile reaching the top of the aggregate goes back down, incrementing the wakeup counter of
 * every level where it was the second tile, which releases the tile waiting there; each released
 * tile does the same on the levels below its own.
 *
 * There is one forward and one wakeup counter per (barrier id, level) in every tile
 * (L1_FORWARD_BARRIER, L1_WAKEUP_BARRIER, at the top of each tile's L1; see tile_addr_map.h). The
 * counters are never reset: every barrier adds exactly two increments to each counter it uses, so
 * their parity tells the first tile from the second one, and barriers can follow each other with
 * no other synchronization in between.
 *
 * Each barrier starts and ends with a `fence rw, rw`: writes made before the barrier are visible to
 * the other tiles after it.
 *
 * The counters are not initialized by the loader. With CV32E40X and CV32E40PX and the build
 * option `amo_barrier=1` (default, macro AMO_BARRIER), crt0 calls amo_barrier_init() on every tile
 * before main(), so the barriers can be used from the start of main() and tests must not call it.
 * With `amo_barrier=0`, a program that uses the barriers must call amo_barrier_init() once on every
 * tile, before its first barrier.
 *
 * A counter is identified by (leader tile, barrier id, level) only: the horizontal and the vertical
 * tree share the same counters. Every barrier instance must bring exactly two tiles to each counter
 * it uses, so two barriers that can reach the same counter must not run at the same time on
 * different tiles. The ids are chosen so that this cannot happen between instances of the same
 * function; horizontal barriers use even ids and vertical ones odd ids where possible:
 *
 * | Function                                  | Tree       | Id                                |
 * |-------------------------------------------|------------|-----------------------------------|
 * | amo_barrier_global()                      | horizontal | MESH_Y_TILES (1 on a 2x2 mesh)    |
 * | amo_barrier_row(), amo_barrier_left(),    | horizontal | 2 * (y % (MESH_Y_TILES / 2))      |
 * | amo_barrier_right()                       |            |                                   |
 * | amo_barrier_column(), amo_barrier_up(),   | vertical   | 2 * (x % (MESH_X_TILES / 2)) + 1  |
 * | amo_barrier_down()                        |            |                                   |
 * | amo_barrier_level(level)                  | horizontal | level                             |
 * | amo_barrier_diag()                        | horizontal | 0                                 |
 * | amo_barrier_sync_h(ids, n, bid)           | horizontal | 2 * bid                           |
 * | amo_barrier_sync_v(ids, n, bid)           | vertical   | 2 * bid + 1                       |
 *
 * Different functions can share an id (for example amo_barrier_level(0), amo_barrier_diag() and the
 * row barrier of row 0 all use id 0): do not run them at the same time on disjoint groups of tiles
 * whose barriers meet in the same tree node. Barriers on overlapping groups of tiles are safe in
 * any order.
 *
 * @note Barrier ids must be < AMO_BARRIER_IDS. amo_barrier_global() uses id MESH_Y_TILES, which
 * exceeds the default AMO_BARRIER_IDS (32) on a 32x32 mesh. On a 2x2 mesh amo_barrier_global() and
 * amo_barrier_column() both use id 1: do not let them overlap there.
 *
 * @note All the barriers busy-wait on a counter in another tile's L1: there is no event-unit (WFE)
 * or interrupt mode, and no eu_fsync_wait() counterpart. A tile that reaches a barrier stays in it
 * until it is released.
 */

#ifndef BARRIER_UTILS_H
#define BARRIER_UTILS_H

#include <stdbool.h>
#include "amo_utils.h"

/**
 * @brief Initialize the software-barrier counters. Called by crt0 on every tile, before main(),
 * with CV32E40X/CV32E40PX and `amo_barrier=1` (default); with `amo_barrier=0`, call it once on
 * every tile before the first barrier. Defined in targets/magia/src/amo_barrier.c.
 *
 * Each tile zeroes its own counters (AMO_BARRIER_SIZE bytes of its L1, see tile_addr_map.h) and
 * sets its flag in amo_barrier_ready; tile 0 waits for all the flags, then sets amo_barrier_start,
 * which the other tiles wait for. Only plain loads and stores are used on L2 (no atomics, no
 * FractalSync), and both steps are fenced, so no tile touches a counter before every counter has
 * been zeroed.
 *
 * As a side effect, every tile returns from it only after all the tiles have called it (when
 * called from crt0: every tile enters main() only after all the tiles have reached it).
 *
 * @warning Do not call it again: the flags stay set, so a second call zeroes the tile's counters
 * without waiting for the other tiles, which breaks any barrier they are in.
 */
void amo_barrier_init(void);

/** @brief Address of the forward counter of barrier @p id, level @p i, in the L1 of tile @p lid. */
#define FWD(lid, id, i)                                                                            \
    (L1_FORWARD_BARRIER + (lid) * L1_TILE_OFFSET + ((id) * MAX_SYNC_LVL + (i)) * 4)
/** @brief Address of the wakeup counter of barrier @p id, level @p i, in the L1 of tile @p lid. */
#define WKP(lid, id, i)                                                                            \
    (L1_WAKEUP_BARRIER + (lid) * L1_TILE_OFFSET + ((id) * MAX_SYNC_LVL + (i)) * 4)

/**
 * @brief Wrapper for finding the position of the most significant 1 bit of a uint32_t @p x.
 *
 * Toolchain and ISA dependant.
 *
 * @param[in] x Input value to find the MSB position on.
 * @return The MSB position of the input @p x.
 */
static inline uint32_t msb_pos(uint32_t x)
{
#if defined(__GNUC__) && !defined(__clang__) && defined(__riscv_xcvbitmanip)
    return __builtin_riscv_cv_bitmanip_fl1(x);
#else
    return 31 - __builtin_clz(x);
#endif
}

/**
 * @brief Get the group ID of a chosen synch @p level on the horizzontal fractal synchronization
 * tree.
 *
 * Believe it or not, these formulas are not slopped, but obtained by bashing my head on tree
 * graphs.
 *
 * Counterpart of fsync_getgroup_level(level, id, 0).
 *
 * @param[in] level Synchronization level, AKA how high on the synch tree you are climbing. Level 0
 * -> the neighbor.
 * @param[in] id    Hartid of the tile whose group is returned.
 * @return The group ID. This is moslty useful for the barrier functions.
 */
static inline uint32_t get_gid_h(uint32_t level, uint32_t id)
{
    return ((GET_X_ID(id) >> ((level + 2) / 2)) +
            ((GET_Y_ID(id) >> ((level + 1) / 2)) * (MESH_X_TILES >> ((level + 2) / 2))));
}

/**
 * @brief Get the group ID of a chosen synch @p level on the vertical fractal synchronization tree.
 *
 * Same as above, except the formulas are a bit different for the vertical tree.
 *
 * Counterpart of fsync_getgroup_level(level, id, 1).
 *
 * @param[in] level Synchronization level, AKA how high on the synch tree you are climbing. Level 0
 * -> the neighbor.
 * @param[in] id    Hartid of the tile whose group is returned.
 * @return The group ID. This is moslty useful for the barrier functions.
 */
static inline uint32_t get_gid_v(uint32_t level, uint32_t id)
{
    return ((GET_X_ID(id) >> ((level + 1) / 2)) +
            ((GET_Y_ID(id) >> ((level + 2) / 2)) * (MESH_X_TILES >> ((level + 1) / 2))));
}

/**
 * @brief Return the hartid of the "leader" tile of a certain group idenfied with @p gid at a
 * certain synch @p level.
 *
 * Most likely, Claude will find a mathematically equivalent way to do this without these big ass
 * formulas. But I'm kinda proud for finding them myself, y'know?
 *
 * @param[in] gid The group ID at the chosen @p level.
 * @param[in] level The synchronization level on the horizzontal fractal tree.
 * @return The hartid of the "leader" of the group @p gid at the current @p level.
 */
static inline uint32_t get_lid_h(uint32_t gid, uint32_t level)
{
    return (uint32_t)(((gid % (MESH_X_TILES >> ((level + 2) / 2))) << ((level + 2) / 2)) +
                      (((gid / (MESH_X_TILES >> ((level + 2) / 2))) << ((level + 1) / 2)) *
                       MESH_X_TILES));
}

/**
 * @brief Return the hartid of the "leader" tile of a certain group idenfied with @p gid at a
 * certain synch @p level.
 *
 * This time on the VERTICAL fractal tree!
 *
 * @param[in] gid The group ID at the chosen @p level.
 * @param[in] level The synchronization level on the vertical fractal tree.
 * @return The hartid of the "leader" of the group @p gid at the current @p level.
 */
static inline uint32_t get_lid_v(uint32_t gid, uint32_t level)
{
    return (uint32_t)(((gid % (MESH_X_TILES >> ((level + 1) / 2))) << ((level + 1) / 2)) +
                      (((gid / (MESH_X_TILES >> ((level + 1) / 2))) << ((level + 2) / 2)) *
                       MESH_X_TILES));
}

/**
 * @brief Software barrier on the horizontal fractal tree (the tree of fsync_sync_level() with dir
 * 0).
 *
 * All the tiles to be synchronized call it with the same @p id and @p aggr. Bit `l` of @p aggr
 * set means that the tile synchronizes at level `l` of the tree; level 0 is the horizontal
 * neighbor. Returns without synchronizing if @p aggr is 0 or has a bit set at a level
 * >= MAX_SYNC_LVL.
 *
 * @param[in] id    Barrier id (< AMO_BARRIER_IDS). Barriers that can run at the same time on
 *                  overlapping groups need different ids.
 * @param[in] aggr  Aggregate: the levels of the tree to synchronize at.
 */
static inline void amo_barrier_h(uint32_t id, uint32_t aggr)
{
    asm volatile("fence rw, rw" ::: "memory");
    // Return immediately if invalid aggregate (zero or more aggregate levels than possible).
    if (aggr == 0 || msb_pos(aggr) >= MAX_SYNC_LVL)
        return;

    uint32_t n_levels = msb_pos(aggr) + 1; // Number of levels of the barrier tree
    bool bit;                              // Checks if current level has any tile to synch with
    uint32_t lid;                          // Leader ID of each group for each level explored
    uint32_t wakeup = 0;                   // Reversal of aggregate
    int i;

    // Fractal-tree forward exploration loop
    for (i = 0; i < (int)n_levels; i++) {
        // Shift current level
        bit = aggr & 1u;
        aggr >>= 1;

        // If bit == 1, then we need to fetch&increment (F&I) the forward counter, sited in the L1
        // of the current synch level group leader.
        if (bit) {
            lid = get_lid_h(get_gid_h(i, get_hartid()), i);
            // If amo_increment returns even, we F&I on the backward/wakeup counter
            if (!(amo_increment(FWD(lid, id, i)) % 2)) {
                // If F&I returns odd, it means that the other branch has already done the backward
                // step
                uint32_t old = amo_increment(WKP(lid, id, i));
                if (old % 2) {
                    break;
                } else {
                    while (mmio32(WKP(lid, id, i)) == old + 1)
                        ; // Spinlock. This is bad.
                    break;
                }
            }
        }

        // If we keep climbing, we need to remember that we have to wake up stuff.
        wakeup = (wakeup << 1) | bit;
    }

    // Fractal-tree backward/wakeup loop
    for (i = (i - 1); i > -1; i--) {
        // Shift current level
        bit = wakeup & 1u;
        wakeup >>= 1;

        if (bit) {
            lid = get_lid_h(get_gid_h(i, get_hartid()), i);
            amo_increment(WKP(lid, id, i));
        }
    }
    asm volatile("fence rw, rw" ::: "memory");
}

/**
 * @brief Software barrier over all the tiles of the mesh (counterpart of fsync_sync_global()).
 *
 * Uses every level of the horizontal tree, with barrier id MESH_Y_TILES (1 on a 2x2 mesh).
 */
static inline void amo_barrier_global(void)
{
    if (MAX_SYNC_LVL == 0)
        return;
    else if (MESH_Y_TILES == 2)
        amo_barrier_h(1, (uint32_t)(0xFFFFFFFF >> (32 - MAX_SYNC_LVL)));
    else
        amo_barrier_h(MESH_Y_TILES, (uint32_t)(0xFFFFFFFF >> (32 - MAX_SYNC_LVL)));
    return;
}

/**
 * @brief Software barrier over the tiles of the calling tile's row (counterpart of
 * fsync_sync_row()).
 *
 * Uses the even (horizontal) levels of the horizontal tree, with an even barrier id
 * `2 * (y % (MESH_Y_TILES / 2))`, so the two rows meeting in the same group use different counters.
 */
static inline void amo_barrier_row(void)
{
    if (MESH_Y_TILES == 1)
        return;
    else {
        uint32_t y_id = GET_Y_ID(get_hartid()) % (MESH_Y_TILES / 2);
        amo_barrier_h(y_id * 2, (0b101010101 >> ((5 - MESH_2_POWER) * 2)));
        return;
    }
}

/**
 * @brief Software barrier on the vertical fractal tree (the tree of fsync_sync_level() with dir 1).
 *
 * Same as amo_barrier_h(), with level 0 being the vertical neighbor.
 *
 * @param[in] id    Barrier id (< AMO_BARRIER_IDS).
 * @param[in] aggr  Aggregate: the levels of the tree to synchronize at.
 */
static inline void amo_barrier_v(uint32_t id, uint32_t aggr)
{
    asm volatile("fence rw, rw" ::: "memory");
    // Return immediately if invalid aggregate (zero or more aggregate levels than possible).
    if (aggr == 0 || msb_pos(aggr) >= MAX_SYNC_LVL)
        return;

    uint32_t n_levels = msb_pos(aggr) + 1; // Number of levels of the barrier tree
    bool bit;                              // Checks if current level has any tile to synch with
    uint32_t lid;                          // Leader ID of each group for each level explored
    uint32_t wakeup = 0;                   // Reversal of aggregate
    int i;

    // Fractal-tree forward exploration loop
    for (i = 0; i < (int)n_levels; i++) {
        // Shift current level
        bit = aggr & 1u;
        aggr >>= 1;

        // If bit == 1, then we need to fetch&increment (F&I) the forward counter, sited in the L1
        // of the current synch level group leader.
        if (bit) {
            lid = get_lid_v(get_gid_v(i, get_hartid()), i);
            // If amo_increment returns even, we F&I on the backward/wakeup counter
            if (!(amo_increment(FWD(lid, id, i)) % 2)) {
                // If F&I returns odd, it means that the other branch has already done the backward
                // step
                uint32_t old = amo_increment(WKP(lid, id, i));
                if (old % 2) {
                    break;
                } else {
                    while (mmio32(WKP(lid, id, i)) == old + 1)
                        ; // Spinlock. This is bad.
                    break;
                }
            }
        }

        // If we keep climbing, we need to remember that we have to wake up stuff.
        wakeup = (wakeup << 1) | bit;
    }

    // Fractal-tree backward/wakeup loop
    for (i = (i - 1); i > -1; i--) {
        // Shift current level
        bit = wakeup & 1u;
        wakeup >>= 1;

        if (bit) {
            lid = get_lid_v(get_gid_v(i, get_hartid()), i);
            amo_increment(WKP(lid, id, i));
        }
    }
    asm volatile("fence rw, rw" ::: "memory");
}

/**
 * @brief Software barrier over the tiles of the calling tile's column (counterpart of
 * fsync_sync_col()).
 *
 * Uses the even (vertical) levels of the vertical tree, with an odd barrier id
 * `2 * (x % (MESH_X_TILES / 2)) + 1`, distinct from the row ids.
 */
static inline void amo_barrier_column(void)
{
    if (MESH_X_TILES == 1)
        return;
    else {
        uint32_t x_id = GET_X_ID(get_hartid()) % (MESH_X_TILES / 2);
        amo_barrier_v(((x_id * 2) + 1), (0b101010101 >> ((5 - MESH_2_POWER) * 2)));
        return;
    }
}

/**
 * @brief Software barrier over the group of the calling tile at @p level of the horizontal tree
 * (counterpart of fsync_sync_level(level, 0)).
 *
 * Synchronizes at every level from 0 to @p level, with barrier id @p level. No-op on a 1x1 mesh.
 * There is no vertical variant: for fsync_sync_level(level, 1), call
 * amo_barrier_v(id, 0xFFFFFFFF >> (31 - level)) with an odd id.
 *
 * @param[in] level Synchronization level (< MAX_SYNC_LVL). A higher level prints an error and
 *                  returns without synchronizing.
 */
static inline void amo_barrier_level(uint32_t level)
{
    if (MESH_2_POWER == 0)
        return;
    if (level >= MAX_SYNC_LVL) {
        printf("Error: synchronization level is too high! Maximum level is: %d\n",
               MAX_SYNC_LVL - 1);
        return;
    }
    amo_barrier_h(level, (uint32_t)(0xFFFFFFFF >> (31 - level)));
    return;
}

/**
 * @brief Software barrier over the tiles of the main diagonal (x == y) (counterpart of
 * fsync_sync_diag()).
 *
 * Uses the odd (vertical) levels of the horizontal tree, with barrier id 0. Only diagonal tiles may
 * call it: any other tile prints an error and returns without synchronizing. No-op on a 1x1 mesh.
 */
static inline void amo_barrier_diag()
{
    if (MESH_2_POWER == 0)
        return;
    if (GET_X_ID(get_hartid()) != GET_Y_ID(get_hartid())) {
        printf("Error: non-diagonal tile attempted to synchronize with the diagonal.\n");
        return;
    }
    amo_barrier_h(0, (0b1010101010 >> ((5 - MESH_2_POWER) * 2)));
    return;
}

/**
 * @brief Software barrier over an arbitrary set of tiles, on the horizontal tree (counterpart of
 * fsync_sync(ids, n_tiles, 0, bid)).
 *
 * Every tile in @p ids calls it with the same list and @p bid. The aggregate is computed
 * automatically: for each other tile in the list, the calling tile adds the lowest level at which
 * the two tiles share a group. Unlike fsync_sync(), there is no special case for direct neighbours:
 * two neighbours in different level-0 groups meet higher up the tree. Returns without synchronizing
 * if the calling tile is alone in the list. No-op on a 1x1 mesh.
 *
 * @param[in] ids     Hartids of the tiles to synchronize, including the calling tile.
 * @param[in] n_tiles Number of entries in @p ids.
 * @param[in] bid     Barrier index; the barrier id is `2 * bid`, so @p bid < AMO_BARRIER_IDS / 2.
 */
static inline void amo_barrier_sync_h(uint32_t *ids, uint8_t n_tiles, uint8_t bid)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    for (uint8_t i = 0; i < n_tiles; i++) {
        if (hartid == ids[i])
            continue;
        for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
            if (get_gid_h(j, hartid) == get_gid_h(j, ids[i])) {
                aggregate = aggregate | ((uint32_t)(1 << j));
                break;
            }
        }
    }
    if (aggregate) {
        amo_barrier_h((uint32_t)((bid * 2)), aggregate);
    }
    return;
}

/**
 * @brief Software barrier over an arbitrary set of tiles, on the vertical tree (counterpart of
 * fsync_sync(ids, n_tiles, 1, bid)).
 *
 * Same as amo_barrier_sync_h(), with barrier id `2 * bid + 1`: the two trees share the counters, so
 * the odd id keeps it apart from amo_barrier_sync_h() with the same @p bid.
 *
 * @param[in] ids     Hartids of the tiles to synchronize, including the calling tile.
 * @param[in] n_tiles Number of entries in @p ids.
 * @param[in] bid     Barrier index (< AMO_BARRIER_IDS / 2).
 */
static inline void amo_barrier_sync_v(uint32_t *ids, uint8_t n_tiles, uint8_t bid)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    for (uint8_t i = 0; i < n_tiles; i++) {
        if (hartid == ids[i])
            continue;
        for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
            if (get_gid_v(j, hartid) == get_gid_v(j, ids[i])) {
                aggregate = aggregate | ((uint32_t)(1 << j));
                break;
            }
        }
    }
    if (aggregate)
        amo_barrier_v((uint32_t)((bid * 2 + 1)), aggregate);
    return;
}

/**
 * @brief Software barrier with the left neighbour (counterpart of fsync_sync_left()).
 *
 * The left neighbour must call amo_barrier_right() at the same point. Tiles in the first column
 * return immediately.
 *
 * FractalSync has dedicated neighbour links for this; here the two tiles meet in the lowest group
 * of the horizontal tree that holds both: level 0 if they share a level-0 group, a higher level
 * otherwise (e.g. tiles 1 and 2 meet at level 2). The barrier id is the row id
 * `2 * (y % (MESH_Y_TILES / 2))`, so that pairs of different rows meeting in the same group use
 * different counters.
 */
static inline void amo_barrier_left(void)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    if (GET_X_ID(hartid) == 0)
        return;
    for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
        if (get_gid_h(j, hartid) == get_gid_h(j, (hartid - 1))) {
            aggregate = aggregate | ((uint32_t)(1 << j));
            break;
        }
    }
    if (aggregate) {
        uint32_t y_id = GET_Y_ID(get_hartid()) % (MESH_Y_TILES / 2);
        amo_barrier_h(y_id * 2, aggregate);
    }

    return;
}

/**
 * @brief Software barrier with the right neighbour (counterpart of fsync_sync_right()).
 *
 * The right neighbour must call amo_barrier_left() at the same point. Tiles in the last column
 * return immediately. See amo_barrier_left() for how the pair meets and the barrier id.
 */
static inline void amo_barrier_right(void)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    if (GET_X_ID(hartid) == MESH_X_TILES - 1)
        return;
    for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
        if (get_gid_h(j, hartid) == get_gid_h(j, (hartid + 1))) {
            aggregate = aggregate | ((uint32_t)(1 << j));
            break;
        }
    }
    if (aggregate) {
        uint32_t y_id = GET_Y_ID(get_hartid()) % (MESH_Y_TILES / 2);
        amo_barrier_h(y_id * 2, aggregate);
    }
    return;
}

/**
 * @brief Software barrier with the neighbour above (counterpart of fsync_sync_up()).
 *
 * The neighbour above must call amo_barrier_down() at the same point. Tiles in the first row return
 * immediately.
 *
 * The two tiles meet in the lowest group of the vertical tree that holds both. The barrier id is
 * the column id `2 * (x % (MESH_X_TILES / 2)) + 1`: different for pairs of different columns
 * meeting in the same group, and odd, so it never shares a counter with
 * amo_barrier_left()/_right().
 */
static inline void amo_barrier_up(void)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    if (GET_Y_ID(hartid) == 0)
        return;
    for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
        if (get_gid_v(j, hartid) == get_gid_v(j, (hartid - MESH_X_TILES))) {
            aggregate = aggregate | ((uint32_t)(1 << j));
            break;
        }
    }
    if (aggregate) {
        uint32_t x_id = GET_X_ID(get_hartid()) % (MESH_X_TILES / 2);
        amo_barrier_v((x_id * 2) + 1, aggregate);
    }
    return;
}

/**
 * @brief Software barrier with the neighbour below (counterpart of fsync_sync_down()).
 *
 * The neighbour below must call amo_barrier_up() at the same point. Tiles in the last row return
 * immediately. See amo_barrier_up() for how the pair meets and the barrier id.
 */
static inline void amo_barrier_down(void)
{
    if (MESH_2_POWER == 0)
        return;
    uint32_t aggregate = 0x00000000;
    uint32_t hartid    = get_hartid();
    if (GET_Y_ID(hartid) == MESH_Y_TILES - 1)
        return;
    for (uint8_t j = 0; j < MAX_SYNC_LVL; j++) {
        if (get_gid_v(j, hartid) == get_gid_v(j, (hartid + MESH_X_TILES))) {
            aggregate = aggregate | ((uint32_t)(1 << j));
            break;
        }
    }
    if (aggregate) {
        uint32_t x_id = GET_X_ID(get_hartid()) % (MESH_X_TILES / 2);
        amo_barrier_v((x_id * 2) + 1, aggregate);
    }
    return;
}

#endif // BARRIER_UTILS_H