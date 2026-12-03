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
 * MAGIA Attention ISA Utils
 */

/**
 * @file
 * @brief Scalar FP16 helpers for attention (softmax) kernels: row max/sum/diff/div, vector ops,
 *        fast exponential.
 *
 * All buffers are passed as 32-bit addresses of contiguous _Float16 arrays; matrices are
 * row-major with a row stride of (columns * 2) bytes. Accesses are volatile. The functions are
 * non-static, non-inline definitions, so this header can only be included in one translation
 * unit per program; it is not included by tile.h.
 */

#ifndef ATTENTION_UTILS_H
#define ATTENTION_UTILS_H

#include "magia_tile_utils.h"

/**
 * @brief Element-wise comparison of the max vectors.
 *
 * Saves in the curr buffer the bigger values: curr[i] = max(curr[i], prev[i]).
 *
 * @param[in,out] curr Address of the current max vector (updated in place).
 * @param[in]     prev Address of the previous max vector.
 * @param[in]     dim  Number of elements.
 * @return Declared as int, but no value is returned.
 */
int max_compare(uint32_t curr, uint32_t prev, uint32_t dim)
{
    for (uint32_t i = 0; i < dim; i++) {
        if ((*(volatile _Float16 *)(prev + (i * 2))) > (*(volatile _Float16 *)(curr + (i * 2))))
            (*(volatile _Float16 *)(curr + (i * 2))) = (*(volatile _Float16 *)(prev + (i * 2)));
    }
}

/**
 * @brief Finds the max value for each row and saves it in the result in the maxes buffer.
 *
 * The running max of each row starts at 0, so a row whose elements are all negative yields 0.
 *
 * @param[in]  s     Address of the dim_h x dim_w input matrix.
 * @param[out] maxes Address of the output vector (dim_h elements).
 * @param[in]  dim_h Number of rows.
 * @param[in]  dim_w Number of columns.
 * @return Declared as int, but no value is returned.
 */
int rowmax(uint32_t s, uint32_t maxes, uint32_t dim_h, uint32_t dim_w)
{
    for (uint32_t i = 0; i < dim_h; i++) {
        uint32_t row    = s + i * dim_w * 2;
        _Float16 rowmax = 0;
        for (uint32_t j = 0; j < dim_w; j++) {
            if ((*(volatile _Float16 *)(row + j * 2)) > rowmax)
                rowmax = *(volatile _Float16 *)(row + j * 2);
        }
        (*(volatile _Float16 *)(maxes + i * 2)) = rowmax;
    }
}

/**
 * @brief For each row i of the input h x w matrix "s", substract the i-th element of the "m"
 *        vector (in place).
 *
 * @param[in,out] s Address of the h x w matrix.
 * @param[in]     m Address of the vector of h values to subtract.
 * @param[in]     h Number of rows.
 * @param[in]     w Number of columns.
 * @return Declared as int, but no value is returned.
 */
int rowdiff(uint32_t s, uint32_t m, uint32_t h, uint32_t w)
{
    for (uint32_t i = 0; i < h; i++) {
        uint32_t row  = s + i * w * 2;
        _Float16 diff = *(volatile _Float16 *)(m + i * 2);
        for (uint32_t j = 0; j < w; j++) {
            (*(volatile _Float16 *)(row + j * 2)) = (*(volatile _Float16 *)(row + j * 2)) - diff;
        }
    }
}

/**
 * @brief For each row i of the input h x w matrix "s", sum the values and store it in the i-th
 *        element of the "l" vector.
 *
 * Note: the accumulator is a uint16_t, so each partial sum is converted to an unsigned 16-bit
 * integer (fractional parts are lost) before being stored back as _Float16.
 *
 * @param[in]  s Address of the h x w matrix.
 * @param[out] l Address of the output vector (h elements).
 * @param[in]  h Number of rows.
 * @param[in]  w Number of columns.
 * @return Declared as int, but no value is returned.
 */
int rowsum(uint32_t s, uint32_t l, uint32_t h, uint32_t w)
{
    for (uint32_t i = 0; i < h; i++) {
        uint32_t row = s + i * 2 * w;
        uint16_t sum = 0;
        for (uint32_t j = 0; j < w; j++) {
            sum = sum + *(volatile _Float16 *)(row + j * 2);
        }
        (*(volatile _Float16 *)(l + i * 2)) = sum;
    }
}

/**
 * @brief For each row i of the input h x w matrix "s", divide the values by the i-th element of
 *        the "m" vector (in place).
 *
 * @param[in,out] s Address of the h x w matrix.
 * @param[in]     m Address of the vector of h divisors.
 * @param[in]     h Number of rows.
 * @param[in]     w Number of columns.
 * @return Declared as int, but no value is returned.
 */
int rowdiv(uint32_t s, uint32_t m, uint32_t h, uint32_t w)
{
    for (uint32_t i = 0; i < h; i++) {
        uint32_t row = s + i * w * 2;
        _Float16 div = *(volatile _Float16 *)(m + i * 2);
        for (uint32_t j = 0; j < w; j++) {
            (*(volatile _Float16 *)(row + j * 2)) = (*(volatile _Float16 *)(row + j * 2)) / div;
        }
    }
}

/**
 * @brief Element wise sum of v2 into v1 (v1[i] += v2[i]).
 *
 * @param[in,out] v1  Address of the first operand, overwritten with the result.
 * @param[in]     v2  Address of the second operand.
 * @param[in]     dim Number of elements.
 * @return Declared as int, but no value is returned.
 */
int vect_sum(uint32_t v1, uint32_t v2, uint32_t dim)
{
    for (uint32_t i = 0; i < dim; i++) {
        (*(volatile _Float16 *)(v1 + i * 2)) =
            *(volatile _Float16 *)(v1 + i * 2) + *(volatile _Float16 *)(v2 + i * 2);
    }
}

/**
 * @brief Element wise diff of v2 into v1 (v1[i] -= v2[i]).
 *
 * @param[in,out] v1  Address of the first operand, overwritten with the result.
 * @param[in]     v2  Address of the second operand.
 * @param[in]     dim Number of elements.
 * @return Declared as int, but no value is returned.
 */
int vect_diff(uint32_t v1, uint32_t v2, uint32_t dim)
{
    for (uint32_t i = 0; i < dim; i++) {
        (*(volatile _Float16 *)(v1 + i * 2)) =
            *(volatile _Float16 *)(v1 + i * 2) - *(volatile _Float16 *)(v2 + i * 2);
    }
}

/**
 * @brief Element wise product of v2 into v1 (v1[i] *= v2[i]).
 *
 * @param[in,out] v1  Address of the first operand, overwritten with the result.
 * @param[in]     v2  Address of the second operand.
 * @param[in]     dim Number of elements.
 * @return Declared as int, but no value is returned.
 */
int vect_prod(uint32_t v1, uint32_t v2, uint32_t dim)
{
    for (uint32_t i = 0; i < dim; i++) {
        (*(volatile _Float16 *)(v1 + i * 2)) =
            (*(volatile _Float16 *)(v1 + i * 2)) * (*(volatile _Float16 *)(v2 + i * 2));
    }
}

/** @name Constants of the fastexp_gist() bit-trick exponential
 *  @{ */
#define GIST_A 12102203.17133801f ///< Scale: 2^23 / ln(2).
#define GIST_B 1064986823.010288f ///< Offset: FP32 exponent bias (127 << 23) minus a correction.
#define GIST_C 8388608            ///< Lower clamp: 2^23 (1 << 23).
#define GIST_D 2139095040         ///< Upper clamp: 0x7F800000 (FP32 +Inf bit pattern).
/** @} */

/**
 * @brief Fast exponential approximation based on the FP32 bit-pattern trick ("gist").
 *
 * Computes x = GIST_A * x + GIST_B, clamps it to 0 below GIST_C and to GIST_D above it, converts
 * it to uint32_t and returns the low-addressed 16 bits of that integer reinterpreted as
 * _Float16. Note that the intermediate values are stored in the _Float16 variable @p x, whose
 * range (max 65504) is far below the FP32-pattern magnitudes the constants are designed for.
 *
 * @param[in] x Input value.
 * @return Approximation of exp(x) as computed above.
 */
_Float16 fastexp_gist(_Float16 x)
{
    x = GIST_A * x + GIST_B;

    if (x < GIST_C || x > GIST_D)
        x = (x < GIST_C) ? 0.0f : GIST_D;

    uint32_t n = (uint32_t)(x);
    return *(_Float16 *)&n;
}

/**
 * @brief Apply fastexp_gist() in place to every element of a rows x columns FP16 matrix.
 *
 * @param[in,out] matrix  Address of the matrix.
 * @param[in]     rows    Number of rows.
 * @param[in]     columns Number of columns.
 * @return Declared as int, but no value is returned.
 */
int exponential(uint32_t matrix, uint32_t rows, uint32_t columns)
{
    for (uint32_t i = 0; i < rows; i++) {
        for (uint32_t j = 0; j < columns; j++) {
            (*(volatile _Float16 *)(matrix + i * columns * 2 + j * 2)) = (_Float16)fastexp_gist(
                (_Float16)(*(volatile _Float16 *)(matrix + i * columns * 2 + j * 2)));
        }
    }
}

#endif // ATTENTION_UTILS_H