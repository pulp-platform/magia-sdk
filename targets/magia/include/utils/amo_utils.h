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
 * 32-bit integers.
 */

#ifndef AMO_UTILS_H
#define AMO_UTILS_H

#include "magia_tile_utils.h"

/** @brief Queue node used by the MCS-style lock amo_lock() / amo_unlock(). */
typedef struct node {
    struct node *next; ///< Next waiter in the lock queue (NULL if none has registered yet).
    int locked;        ///< 1 while this node is waiting for the lock, set to 0 on hand-over.
} lock_node;

/**
 * @brief Atomically increase the value stored in @p addr by an immediate value.
 *
 * Issues `amoadd.w` and returns its rd, i.e. the value stored in @p addr before the add.
 *
 * @param[in] addr       Address of the 32-bit word to update.
 * @param[in] immediate  Value to add.
 * @return The old value at @p addr (before adding @p immediate).
 */
static inline int amo_add_immediate(uint32_t addr, uint32_t immediate)
{
    int old;
    asm volatile("amoadd.w %0, %2, (%1)" : "=r"(old) : "r"(addr), "r"(immediate) : "memory");
    return old;
}

/**
 * @brief Atomically increase the value stored in @p addr by 1.
 *
 * Issues `amoadd.w` with an increment of 1; the previous memory value is discarded.
 *
 * @param[in] addr  Address of the 32-bit word to increment.
 */
static inline void amo_increment(volatile uint32_t addr)
{
    asm volatile("addi t0, %0, 0" ::"r"(addr));
    asm volatile("li t1, 1" ::: "t1");
    asm volatile("amoadd.w t2, t1, (t0)" ::: "t2", "t1", "t0");
}

/**
 * @brief Acquire an MCS-style queue lock (atomic lock).
 *
 * The lock is implemented as a linked list of ::lock_node entries plus a tail pointer.
 *
 * First, @p mynode's `next` is set to NULL and @p mynode atomically swaps (`amoswap.w`) the
 * tail's data (A) with its own pointer. If the data received (A) is NULL, the lock's list was
 * empty, therefore @p mynode now owns the lock and the function returns. Otherwise the lock is in
 * use, and:
 *  1. @p mynode sets its own `locked` field to 1;
 *  2. @p mynode sets itself as the `next` node of (A);
 *  3. @p mynode spins until its `locked` field is set back to 0 by (A) in amo_unlock().
 *
 * Once `locked` is 0, @p mynode owns the lock and the function returns.
 *
 * @param[in] tail    L1 address of the tail pointer, i.e. of the word holding the last
 *                    ::lock_node that called this function on the lock.
 * @param[in] mynode  L1 address of the ::lock_node that wants to claim the lock.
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
 * Paired with amo_lock() to free the lock owned by @p mynode.
 *
 * First, @p mynode checks whether its `next` field has been set by another ::lock_node.
 * If it has, @p mynode sets the `locked` field of the `next` node to 0 to hand the lock over.
 * Otherwise it tries to atomically set the tail to NULL (`lr.w` / `sc.w`) to completely free the
 * list. If this fails, @p mynode verifies if the error was caused by a new node, waits until the
 * new node sets its `next` pointer. It then releases that node (sets its `locked` to 0) and
 * returns.
 *
 * @param[in] tail    Same tail pointer address passed to amo_lock().
 * @param[in] mynode  Same ::lock_node address passed to amo_lock().
 */
static inline void amo_unlock(volatile uint32_t tail, volatile uint32_t mynode)
{
    volatile uint32_t curr_tail;
    volatile uint32_t retval = 0;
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
 * value read back is 0.
 *
 * @param[in] tail  Address of the 32-bit lock word (0 = free, non-zero = taken).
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
 * Atomically swaps (`amoswap.w`) the value 0 into the lock word.
 *
 * @param[in] tail  Address of the 32-bit lock word.
 */
static inline void amo_unlock_naive(volatile uint32_t tail)
{
    volatile uint32_t retval = 0;
    asm volatile("addi t0, %0, 0" ::"r"(tail) : "t0");
    asm volatile("addi t1, %0, 0" ::"r"(retval) : "t1");
    asm volatile("addi t2, %0, 0" ::"r"(retval) : "t2");
    asm volatile("amoswap.w t2, t1, (t0)" ::: "t2", "t1", "t0");
}

#endif // AMO_UTILS_H