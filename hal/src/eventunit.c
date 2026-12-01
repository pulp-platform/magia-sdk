// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief HAL translation unit of the Event Unit API (no definitions).
 *
 * Only includes eventunit.h. There are no weak default implementations here: the HAL symbols
 * declared in eventunit.h are provided by the eventunit32 driver
 * (drivers/eventunit32/src/eventunit32.c), mostly as GCC aliases of the `eu32_*` functions, and
 * `eu_lib` is linked into `hal` on the `magia` target.
 */

#include <stdint.h>
#include "eventunit.h"