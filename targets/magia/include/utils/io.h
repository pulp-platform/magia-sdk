/*
 * Copyright (C) 2023-2025 ETH Zurich and University of Bologna
 * Copyright (c) 1997-2010, 2012-2015 Wind River Systems, Inc.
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
 * Authors:
 * Alberto Dequino <alberto.dequino@unibo.it>
 *
 * IO
 */

/**
 * @file
 * @brief Freestanding character output and minimal libc prototypes.
 *
 * Provides pputc() (writes a character to the simulator print port at PRINT_ADDR) and the
 * prototypes of the minimal libc routines implemented in src/io.c (memset(), strchr(),
 * memchr(), memcpy(), memmove()). The formatter-only helpers live in prf.h.
 */
#ifndef IO_H
#define IO_H

#include <stdint.h>
#include <stddef.h>
#include "addr_map/tile_addr_map.h"

/**
 * @brief Output one character by writing it to the memory-mapped print port (PRINT_ADDR).
 *
 * @param[in] c Character to print.
 */
static inline void pputc(char c)
{
    *(volatile uint8_t *)(PRINT_ADDR) = (uint8_t)c;
}

/**
 * @brief Fill @p n bytes of memory with a byte value.
 *
 * @param[out] m Destination buffer.
 * @param[in]  c Fill value (converted to char).
 * @param[in]  n Number of bytes to fill.
 * @return @p m.
 */
void *memset(void *m, int c, size_t n);

/**
 * @brief Locate the first occurrence of a character in a string.
 *
 * Searching for '\0' returns a pointer to the terminator.
 *
 * @param[in] s String to search.
 * @param[in] c Character to find (converted to char).
 * @return Pointer to the first occurrence of @p c in @p s, or NULL if not found.
 */
char *strchr(const char *s, int c);

/**
 * @brief Locate the first occurrence of a byte in a memory block (standard memchr()).
 *
 * @param[in] s Memory block to search.
 * @param[in] c Byte to find (converted to unsigned char).
 * @param[in] n Number of bytes to search.
 * @return Pointer to the first matching byte, or NULL if not found within @p n bytes.
 */
void *memchr(const void *s, int c, size_t n);

/**
 * @brief Copy @p len0 bytes between non-overlapping buffers.
 *
 * Uses 32-bit word copies when both pointers are 4-byte aligned and @p len0 is a multiple
 * of 4, byte copies otherwise.
 *
 * @param[out] dst0 Destination buffer.
 * @param[in]  src0 Source buffer.
 * @param[in]  len0 Number of bytes to copy.
 * @return @p dst0.
 */
void *memcpy(void *dst0, const void *src0, size_t len0);

/**
 * @brief Copy @p n bytes between possibly overlapping buffers.
 *
 * @param[out] d Destination buffer.
 * @param[in]  s Source buffer.
 * @param[in]  n Number of bytes to copy.
 * @return @p d.
 */
void *memmove(void *d, const void *s, size_t n);

#endif // IO_H
