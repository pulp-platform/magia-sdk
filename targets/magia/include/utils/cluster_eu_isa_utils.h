/*
 * Copyright (C) 2023-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT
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
 * Cluster Event Unit Utilities for MAGIA.
 */

/**
 * @file
 * @brief Cluster Event Unit utilities for MAGIA.
 *
 * Low-level helpers for the PULP cluster Event Unit attached to a MAGIA tile: software events,
 * core/tile identification from `mhartid`, hardware mutex 0, hardware barriers and the dispatch
 * FIFO used to fork work onto a team of cluster cores. Sleeping accesses go through evt_read32()
 * (see eu_isa_utils.h for its build-dependent behaviour). All addresses are relative to
 * ::CLUSTER_EU_DIRECT_BASE.
 */

#ifndef CLUSTER_EVENT_UNIT_UTILS_H
#define CLUSTER_EVENT_UNIT_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"
#include "eu_isa_utils.h"

/**
 * @brief Trigger cluster software event @p id on a set of cores.
 *
 * Writes @p core_mask to the software-event trigger register of event @p id.
 *
 * @param[in] id         Software event ID.
 * @param[in] core_mask  Bitmask of the target cluster cores.
 */
static inline void cl_eu_sw_event_trigger(unsigned int id, uint32_t core_mask)
{
    mmio32(CLUSTER_EU_SW_EVT_TRIG(id)) = core_mask;
}

/**
 * @brief Wait on the calling core for cluster software event @p id.
 *
 * Enables the event's bit (CLUSTER_EU_SW_EVT_BIT(@p id)) in the core event mask
 * (EU_CORE_MASK_OR, offset 0x08), then reads EU_EVENT_WAIT_CLR (offset 0x3C) through
 * evt_read32() to sleep until an event arrives and clear the buffer.
 *
 * @param[in] id  Software event ID.
 */
static inline void cl_eu_sw_event_wait(unsigned int id)
{
    uint32_t bit                          = 1u << CLUSTER_EU_SW_EVT_BIT(id);
    mmio32(CLUSTER_EU_DIRECT_BASE + 0x08) = bit;     /* EU_CORE_MASK_OR */
    (void)evt_read32(CLUSTER_EU_DIRECT_BASE + 0x3C); /* EU_EVENT_WAIT_CLR */
}

/**
 * @brief Get the ID of the calling core within the Cluster domain.
 *
 * Computed from `mhartid`: `hartid % PULP_CORE_COUNT` when `MESH_2_POWER` is 0, otherwise
 * `(hartid - PULP_HARTID_BASE) % PULP_CORE_COUNT`.
 *
 * @return Index of the calling core in its cluster.
 */
static inline uint32_t cl_core_id(void)
{
    uint32_t hartid;
    asm volatile("csrr %0, mhartid" : "=r"(hartid));
    if (!MESH_2_POWER)
        return (hartid % PULP_CORE_COUNT);
    else
        return (hartid - PULP_HARTID_BASE) % PULP_CORE_COUNT;
}

/**
 * @brief Get the ID of the Control Core (tile) connected to the current Cluster.
 *
 * Returns 0 when `MESH_2_POWER` is 0, otherwise
 * `(mhartid - PULP_HARTID_BASE) / PULP_CORE_COUNT`.
 *
 * @return ID of the tile owning the calling cluster core.
 */
static inline uint32_t cl_tile_id(void)
{
    if (!MESH_2_POWER)
        return 0;
    uint32_t hartid;
    asm volatile("csrr %0, mhartid" : "=r"(hartid));
    return (hartid - PULP_HARTID_BASE) / PULP_CORE_COUNT;
}

/**
 * @brief First item of core @p core_id when @p total items are split over @p n_cores cores.
 *
 * Every core gets `total / n_cores` items, in core order; the last core also takes the remainder
 * (see cl_chunk_size()).
 *
 * @param[in] total    Number of items to split.
 * @param[in] n_cores  Number of cores sharing them (> 0).
 * @param[in] core_id  Index of the core, 0 .. n_cores - 1 (e.g. cl_core_id()).
 * @return `(total / n_cores) * core_id`.
 */
static inline uint32_t cl_chunk_offset(uint32_t total, uint32_t n_cores, uint32_t core_id)
{
    return (total / n_cores) * core_id;
}

/**
 * @brief Number of items of core @p core_id when @p total items are split over @p n_cores cores.
 *
 * `total / n_cores` for every core but the last, which gets the rest:
 * `total - (total / n_cores) * (n_cores - 1)`. With `total < n_cores` the last core gets all the
 * items and the others none.
 *
 * @param[in] total    Number of items to split.
 * @param[in] n_cores  Number of cores sharing them (> 0).
 * @param[in] core_id  Index of the core, 0 .. n_cores - 1 (e.g. cl_core_id()).
 * @return Items assigned to @p core_id, starting at cl_chunk_offset().
 */
static inline uint32_t cl_chunk_size(uint32_t total, uint32_t n_cores, uint32_t core_id)
{
    uint32_t base = total / n_cores;
    return (core_id == n_cores - 1) ? (total - base * core_id) : base;
}

/**
 * @brief Enter a critical section by reading cluster hardware mutex 0 through evt_read32().
 */
static inline void cl_eu_team_critical_enter(void)
{
    (void)evt_read32(CLUSTER_EU_MUTEX0_ADDR);
}

/**
 * @brief Leave a critical section by writing 0 to cluster hardware mutex 0.
 *
 * Followed by a compiler barrier, since the unlock store has no memory clobber.
 */
static inline void cl_eu_team_critical_exit(void)
{
    mmio32(CLUSTER_EU_MUTEX0_ADDR) = 0;
    __asm__ __volatile__(
        "" ::
            : "memory"); /* compiler barrier: the unlock store has no memory clobber */
}

/**
 * @brief Wait on cluster hardware barrier @p barrier_id.
 *
 * Reads the barrier's wait-and-clear register through evt_read32().
 *
 * @param[in] barrier_id  Hardware barrier index.
 */
static inline void cl_eu_team_barrier_id(unsigned int barrier_id)
{
    uint32_t addr =
        CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_BARRIER_OFFSET + barrier_id * CLUSTER_EU_BARRIER_SIZE;
    (void)evt_read32(addr + CLUSTER_EU_BARR_WAIT_CLEAR);
}

/** @brief Wait on cluster hardware barrier 0 (the team barrier used by cl_eu_team_fork()). */
static inline void cl_eu_team_barrier(void)
{
    (void)evt_read32(CLUSTER_EU_BARRIER0_ADDR + CLUSTER_EU_BARR_WAIT_CLEAR);
}

/**
 * @brief Fork @p entry(@p arg) on a team of cluster cores and join on barrier 0.
 *
 * If @p nb_cores is non-zero, the team configuration and the trigger/target masks of barrier 0
 * are set to the first @p nb_cores cores (all 32 bits if @p nb_cores >= 32); otherwise the
 * previous configuration is kept. Then @p entry and @p arg are pushed to the dispatch FIFO, the
 * calling core (itself a member of the team) runs @p entry(@p arg), and finally waits on
 * barrier 0 with cl_eu_team_barrier().
 *
 * @param[in] nb_cores  Number of cores in the team (0 = keep the current team configuration).
 * @param[in] entry     Function executed by every core of the team.
 * @param[in] arg       Argument passed to @p entry.
 */
static inline void cl_eu_team_fork(int nb_cores, void (*entry)(void *), void *arg)
{
    uint32_t core_mask = (nb_cores >= 32) ? 0xFFFFFFFFu : ((1u << nb_cores) - 1u);

    if (nb_cores) {
        mmio32(CLUSTER_EU_DISPATCH_TEAM_CFG)                            = core_mask;
        mmio32(CLUSTER_EU_BARRIER0_ADDR + CLUSTER_EU_BARR_TRIGGER_MASK) = core_mask;
        mmio32(CLUSTER_EU_BARRIER0_ADDR + CLUSTER_EU_BARR_TARGET_MASK)  = core_mask;
    }

    mmio32(CLUSTER_EU_DISPATCH_FIFO) = (uint32_t)entry;
    mmio32(CLUSTER_EU_DISPATCH_FIFO) = (uint32_t)arg;

    /* The calling core is itself a member of the team. */
    entry(arg);

    cl_eu_team_barrier();
}

/**
 * @brief Dispatch @p entry(@p arg) to the cores in @p core_mask without running or joining it.
 *
 * Writes @p core_mask to the team configuration register and pushes @p entry and @p arg to the
 * dispatch FIFO. The calling core does not execute @p entry and no barrier is waited on.
 *
 * @param[in] core_mask  Bitmask of the target cluster cores.
 * @param[in] entry      Function to dispatch.
 * @param[in] arg        Argument passed to @p entry.
 */
static inline void cl_eu_team_push_other(uint32_t core_mask, void (*entry)(void *), void *arg)
{
    mmio32(CLUSTER_EU_DISPATCH_TEAM_CFG) = core_mask;
    mmio32(CLUSTER_EU_DISPATCH_FIFO)     = ((uint32_t)entry);
    mmio32(CLUSTER_EU_DISPATCH_FIFO)     = (uint32_t)arg;
}

/**
 * @brief Configure cluster hardware barrier @p barrier_id for a set of cores.
 *
 * Writes @p core_mask to both the trigger mask and the target mask of the barrier.
 *
 * @param[in] barrier_id  Hardware barrier index.
 * @param[in] core_mask   Bitmask of the participating cluster cores.
 */
static inline void cl_eu_team_barrier_setup(unsigned int barrier_id, uint32_t core_mask)
{
    uint32_t addr =
        CLUSTER_EU_DIRECT_BASE + CLUSTER_EU_BARRIER_OFFSET + barrier_id * CLUSTER_EU_BARRIER_SIZE;
    mmio32(addr + CLUSTER_EU_BARR_TRIGGER_MASK) = core_mask;
    mmio32(addr + CLUSTER_EU_BARR_TARGET_MASK)  = core_mask;
}

#endif /* CLUSTER_EVENT_UNIT_UTILS_H */
