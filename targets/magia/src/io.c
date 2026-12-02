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
 * @brief Minimal freestanding libc routines (memset, strchr, memchr, memcpy, memmove, __errno).
 *
 * Strong definitions of the routines declared in utils/io.h, used by the printf engine and
 * by bare-metal code that is linked without a C library.
 */

#include <stdint.h>
#include <stddef.h>
#include "addr_map/tile_addr_map.h"

/**
 * @brief Fill memory with a byte value (byte-by-byte loop).
 *
 * @param[out] m Destination buffer.
 * @param[in]  c Fill value (converted to char).
 * @param[in]  n Number of bytes to fill.
 * @return @p m.
 */
void *memset(void *m, int c, size_t n)
{
    char *s = (char *)m;
    while (n--)
        *s++ = (char)c;

    return m;
}

/** @brief Locate the first occurrence of a character in a string. 
 *
 * @param[in] s String to search.
 * @param[in] c Character to find.
 * @return Pointer to the first matching character, or NULL if not found.
 */
char *strchr(const char *s, int c)
{
    char tmp = (char)c;

    while ((*s != tmp) && (*s != '\0'))
        s++;

    return (*s == tmp) ? (char *)s : NULL;
}

/**
 * @brief Locate the first occurrence of a byte in a memory block (standard memchr()).
 *
 * Also needed because compilers may emit memchr() calls on their own, e.g. clang rewrites
 * strchr() on a constant string into memchr().
 *
 * @param[in] s Memory block to search.
 * @param[in] c Byte to find (converted to unsigned char).
 * @param[in] n Number of bytes to search.
 * @return Pointer to the first matching byte, or NULL if not found within @p n bytes.
 */
void *memchr(const void *s, int c, size_t n)
{
    const unsigned char *p = (const unsigned char *)s;
    unsigned char uc       = (unsigned char)c;

    while (n--) {
        if (*p == uc)
            return (void *)p;
        p++;
    }

    return NULL;
}

/**
 * @brief Copy non-overlapping memory, word-wise when fully aligned.
 *
 * @param[out] dst0 Destination buffer.
 * @param[in]  src0 Source buffer.
 * @param[in]  len0 Number of bytes to copy.
 * @return @p dst0.
 */
void *memcpy(void *dst0, const void *src0, size_t len0)
{
    void *save = dst0;

    char src_aligned     = (((size_t)src0) & 3) == 0;
    char dst_aligned     = (((size_t)dst0) & 3) == 0;
    char copy_full_words = (len0 & 3) == 0;

    if (src_aligned && dst_aligned && copy_full_words) {
        // all accesses are aligned => can copy full words
        uint32_t *dst = (uint32_t *)dst0;
        uint32_t *src = (uint32_t *)src0;

        while (len0) {
            *dst++ = *src++;
            len0 -= 4;
        }
    } else {
        // copy bytewise
        char *dst = (char *)dst0;
        char *src = (char *)src0;

        while (len0) {
            *dst++ = *src++;
            len0--;
        }
    }

    return save;
}

/**
 * @brief Copy possibly overlapping memory (backwards when needed).
 *
 * @param[out] d Destination buffer.
 * @param[in]  s Source buffer.
 * @param[in]  n Number of bytes to copy.
 * @return @p d.
 */
void *memmove(void *d, const void *s, size_t n)
{
    char *dest      = d;
    const char *src = s;

    if ((size_t)(dest - src) < n) {
        /*
         * The <src> buffer overlaps with the start of the <dest> buffer.
         * Copy backwards to prevent the premature corruption of <src>.
         */

        while (n > 0) {
            n--;
            dest[n] = src[n];
        }
    } else {
        /* It is safe to perform a forward-copy */
        while (n > 0) {
            *dest = *src;
            dest++;
            src++;
            n--;
        }
    }

    return d;
}

/**
 * @brief Return the address of the errno variable.
 *
 * Single static storage (not per-hart), provided so that newlib-style code referencing
 * `errno` links without a full C library.
 *
 * @return Pointer to the static errno storage.
 */
int *__errno(void)
{
    static int e;
    return &e;
}