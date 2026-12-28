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
 * MAGIA Atomic Memory Operations Utils
 */

/**
 * @file
 * @brief Atomic memory operation (RISC-V "A" extension) helpers for MAGIA tiles.
 *
 * Low-level inline-assembly helpers built on `amoadd.w`, `amoswap.w` and `lr.w`/`sc.w`:
 * atomic add/increment, an MCS-style queue lock (amo_lock() / amo_unlock()) and a naive
 * test-and-set spin lock (amo_lock_naive() / amo_unlock_naive()). Addresses are passed as plain
 * 32-bit integers; they must be global addresses (e.g. `get_l1_base(tile) + offset`) when several
 * tiles share the word. Needs a control core with the A extension (CV32E40X or CV32E40PX).
 */

#ifndef AMO_UTILS_H
#define AMO_UTILS_H

#include "magia_utils.h"

/**
 * @brief Queue node used by the MCS-style lock amo_lock() / amo_unlock().
 *
 * One node per core taking part in the lock, in memory every participant can reach. amo_lock()
 * initializes `next`, and sets `locked` before the node can be reached by other cores.
 */
typedef struct node {
    volatile struct node *next; ///< Next waiter in the queue (NULL while none has enqueued
                                ///< behind this node). Points to volatile: the next waiter
                                ///< spins on its `locked`, written through this pointer.
    int locked;                 ///< 1 while this node waits for the lock, set to 0 on hand-over.
} lock_node;

/**
 * @brief Atomically add a value to the word stored at @p addr.
 *
 * Issues `amoadd.w` and returns its rd, i.e. the value stored at @p addr before the add. Despite
 * its name, @p immediate is passed in a register: any run-time value works.
 *
 * @param[in] addr       Address of the 32-bit word to update.
 * @param[in] immediate  Value to add (wraps around on overflow).
 * @return The old value at @p addr (before adding @p immediate).
 */
static inline uint32_t amo_add_immediate(uint32_t addr, uint32_t immediate)
{
    int old;
    asm volatile("amoadd.w %0, %2, (%1)" : "=r"(old) : "r"(addr), "r"(immediate) : "memory");
    return old;
}

/**
 * @brief Atomically increase the value stored in @p addr by 1.
 *
 * Issues `amoadd.w` with an increment of 1.
 *
 * @param[in] addr  Address of the 32-bit word to increment.
 * @return The old value at @p addr (before the increment).
 */
static inline uint32_t amo_increment(uint32_t addr)
{
    return amo_add_immediate(addr, 1);
}

/**
 * @brief Acquire an MCS-style queue lock (atomic lock).
 *
 * The lock is a queue of ::lock_node entries plus a tail word holding the address of the last
 * node that enqueued (0 when the lock is free). Waiters are served in arrival order and each one
 * spins on its own node only.
 *
 * First, @p mynode's `next` is set to NULL and the tail is swapped (`amoswap.w`) with @p mynode,
 * returning the previous tail (A). If (A) is 0, the queue was empty: @p mynode now owns the lock
 * and the function returns. Otherwise the lock is in use, and:
 *  1. @p mynode sets its own `locked` field to 1;
 *  2. @p mynode sets itself as the `next` node of (A);
 *  3. @p mynode spins until (A) sets its `locked` field back to 0 in amo_unlock().
 *
 * @param[in] tail    Global address of the tail word. It must be 0 before the first amo_lock().
 * @param[in] mynode  Global address of the caller's ::lock_node. A node can be in the queue only
 *                    once: do not reuse it before the matching amo_unlock().
 */
static inline void amo_lock(volatile uint32_t tail, volatile uint32_t mynode)
{
    ((volatile lock_node *)(mynode))->next = NULL;
    uint32_t prev_node;
    asm volatile("amoswap.w %0, %2, (%1)" : "=r"(prev_node) : "r"(tail), "r"(mynode) : "memory");
    if (prev_node != 0) {
        ((volatile lock_node *)(mynode))->locked  = 1;
        ((volatile lock_node *)(prev_node))->next = ((volatile lock_node *)(mynode));
        while (((volatile lock_node *)(mynode))->locked == 1) {
        };
    }
    return;
}

/**
 * @brief Release an MCS-style queue lock acquired with amo_lock() (atomic unlock).
 *
 * Must be called by the owner of the lock, with the node it passed to amo_lock().
 *
 * If another node has already linked itself as @p mynode's `next`, the lock is handed over by
 * setting that node's `locked` to 0. Otherwise @p mynode may be the last node in the queue: an
 * `lr.w`/`sc.w` loop clears the tail only if it still holds @p mynode (a failed `sc.w` is retried),
 * which frees the lock, and the function returns. If the tail holds another node, that node has
 * already swapped itself in but has not linked itself yet: @p mynode waits until its `next` is set,
 * then hands the lock over to it.
 *
 * @param[in] tail    Same tail address passed to amo_lock().
 * @param[in] mynode  Same ::lock_node address passed to amo_lock().
 */
static inline void amo_unlock(volatile uint32_t tail, volatile uint32_t mynode)
{
    if (((volatile lock_node *)(mynode))->next == NULL) {
        uint32_t freed;
        asm volatile("1: lr.w   t0, (%1)\n"
                     "   li     %0, 0\n"
                     "   bne    t0, %2, 2f\n" // someone else is the tail, branch into 2 below
                                              // without clearing the tail
                     "   sc.w   t0, zero, (%1)\n"
                     "   bnez   t0, 1b\n" // SC failed: go back to 1 and check if it failed because
                                          // someone actually enqueued
                     "   li     %0, 1\n"  // tail is cleared, can safely unlock
                     "2:\n"
                     : "=&r"(freed)
                     : "r"(tail), "r"(mynode)
                     : "t0", "memory");
        if (freed)
            return;
    }
    while (((volatile lock_node *)(mynode))->next == NULL)
        ;
    ((volatile lock_node *)(mynode))->next->locked = 0;
    return;
}

/**
 * @brief Acquire a naive test-and-set spin lock.
 *
 * Repeatedly atomically swaps (`amoswap.w`) the value 1 into the lock word until the previous
 * value read back is 0. No fairness: every waiter keeps hitting the same word, unlike amo_lock().
 *
 * @param[in] tail  Global address of the 32-bit lock word (0 = free, non-zero = taken). It must
 *                  be 0 before the first amo_lock_naive().
 */
static inline void amo_lock_naive(volatile uint32_t tail)
{
    volatile uint32_t retval = 1;
    while (retval) {
        asm volatile("addi t0, %0, 0" ::"r"(tail) : "t0");
        asm volatile("addi t1, %0, 0" ::"r"(retval) : "t1");
        asm volatile("addi t2, %0, 0" ::"r"(retval) : "t2");
        asm volatile("amoswap.w t2, t1, (t0)" ::: "t2", "t1", "t0");
        asm volatile("mv %0, t2" : "=r"(retval)::"t2");
    }
}

/**
 * @brief Release a naive spin lock acquired with amo_lock_naive().
 *
 * Atomically swaps (`amoswap.w`) the value 0 into the lock word. Must be called by the core that
 * holds the lock.
 *
 * @param[in] tail  Same lock word address passed to amo_lock_naive().
 */
static inline void amo_unlock_naive(volatile uint32_t tail)
{
    volatile uint32_t retval = 0;
    asm volatile("addi t0, %0, 0" ::"r"(tail) : "t0");
    asm volatile("addi t1, %0, 0" ::"r"(retval) : "t1");
    asm volatile("addi t2, %0, 0" ::"r"(retval) : "t2");
    asm volatile("amoswap.w t2, t1, (t0)" ::: "t2", "t1", "t0");
}

#endif /* AMO_UTILS_H */