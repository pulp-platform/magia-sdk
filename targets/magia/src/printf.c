// Copyright 2023-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Single out-of-line printf() of the SDK, built on the prf() formatting engine.
 *
 * prf.h (all `static`) is included only here, so every program carries exactly one copy of the
 * formatter instead of one per translation unit that includes printf.h. Linked through the
 * runtime library for CV32 programs and through MAGIA_IO_SRC for the standalone Spatz / PULP
 * task images.
 *
 * Code calling printf() must be compiled with -fno-builtin-printf (or -fno-builtin), otherwise
 * the compiler may rewrite e.g. printf("text\n") into puts("text"), which the SDK does not
 * provide.
 */

#include <stdarg.h>
#include "utils/printf.h"
#include "utils/prf.h"

int printf(const char *format, ...)
{
    va_list vargs;
    int r;

    va_start(vargs, format);
    r = prf(pputc, format, vargs);
    va_end(vargs);

    return r;
}
