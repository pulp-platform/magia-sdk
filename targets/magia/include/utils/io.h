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
 * @brief Freestanding character output and string/number helpers used by the printf engine.
 *
 * Provides pputc() (writes a character to the simulator print port at PRINT_ADDR), the
 * prototypes of the minimal libc routines implemented in src/io.c (memset(), strchr(),
 * memcpy(), memmove()) and small static helpers (character classification, decimal parsing
 * and 64-bit fixed-point arithmetic) consumed by prf.h. The helpers are derived from the
 * Wind River / Zephyr minimal libc printf.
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
static void pputc(char c)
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
 * @brief Check whether a character is a decimal digit ('0'..'9').
 *
 * @param[in] a Character to test.
 * @return Non-zero if @p a is a digit, 0 otherwise.
 */
static inline int isdigit(int a)
{
    return (((unsigned)(a) - '0') < 10);
}

/**
 * @brief Parse a decimal number from a format string and advance the cursor (non-standard).
 *
 * Unlike the standard atoi(), parsing starts at the character *before* @p *sptr (the caller
 * has already consumed the first digit). On return @p *sptr points to the first non-digit
 * character. No sign or overflow handling is done.
 *
 * @param[in,out] sptr Pointer to the string cursor; advanced past the parsed digits.
 * @return Parsed value.
 */
static int atoi(const char **sptr)
{
    register const char *p;
    register int i;

    i = 0;
    p = *sptr;
    p--;
    while (isdigit(((int)*p)))
        i = 10 * i + *p++ - '0';
    *sptr = p;
    return i;
}

/**
 * @brief Check whether a character is an upper-case ASCII letter ('A'..'Z').
 *
 * @param[in] a Character to test.
 * @return Non-zero if @p a is upper case, 0 otherwise.
 */
static inline int isupper(int a)
{
    return ((unsigned)(a) - 'A') < 26;
}

/**
 * @brief Shift a 64-bit value right by one bit, rounding (adds back the shifted-out LSB).
 *
 * @param[in,out] v Value to shift.
 */
static void rlrshift(uint64_t *v)
{
    *v = (*v & 1) + (*v >> 1);
}

/**
 * @brief Divide a 64-bit value by five in place, with rounding.
 *
 * Tiny integer divide-by-five routine.  The full 64 bit division
 * implementations in libgcc are very large on some architectures, and
 * currently nothing in Zephyr pulls it into the link.  So it makes
 * sense to define this much smaller special case here to avoid
 * including it just for printf.
 *
 * It works by iteratively dividing the most significant 32 bits of
 * the 64 bit value by 5.  This will leave a remainder of 0-4
 * (i.e. three significant bits), ensuring that the top 29 bits of the
 * remainder are zero for the next iteration.  Thus in the second
 * iteration only 35 significant bits remain, and in the third only
 * six.  This was tested exhaustively through the first ~10B values in
 * the input space, and for ~2e12 (4 hours runtime) random inputs
 * taken from the full 64 bit space.
 *
 * @param[in,out] v Value to divide; replaced by round(*v / 5).
 */
static void ldiv5(uint64_t *v)
{
    uint32_t i, hi;
    uint64_t rem = *v, quot = 0, q;
    static const char shifts[] = {32, 3, 0};

    /* Usage in this file wants rounded behavior, not truncation.  So add
     * two to get the threshold right.
     */
    rem += 2;

    for (i = 0; i < 3; i++) {
        hi = rem >> shifts[i];
        q  = (uint64_t)(hi / 5) << shifts[i];
        rem -= q * 5;
        quot += q;
    }

    *v = quot;
}

/**
 * @brief Extract the next decimal digit from a 4.60 fixed-point fraction.
 *
 * Multiplies the fraction by 10, returns the integer part (top 4 bits) as an ASCII digit and
 * keeps the remaining fraction. Once @p digit_count reaches 0, only '0' is returned.
 *
 * @param[in,out] fr          Fixed-point fraction (top 4 bits integer part).
 * @param[in,out] digit_count Remaining significant digits; decremented per extracted digit.
 * @return ASCII digit character.
 */
static char get_digit(uint64_t *fr, int *digit_count)
{
    int rval;

    if (*digit_count > 0) {
        *digit_count -= 1;
        *fr  = *fr * 10;
        rval = ((*fr >> 60) & 0xF) + '0';
        *fr &= 0x0FFFFFFFFFFFFFFFull;
    } else
        rval = '0';
    return (char)(rval);
}

/**
 * @brief Convert a NUL-terminated string to upper case in place (ASCII 'a'..'z' only).
 *
 * @param[in,out] buf String to convert.
 */
static void uc(char *buf)
{
    for (/**/; *buf; buf++) {
        if (*buf >= 'a' && *buf <= 'z') {
            *buf += 'A' - 'a';
        }
    }
}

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
