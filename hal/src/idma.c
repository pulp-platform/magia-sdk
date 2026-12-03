// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief HAL translation unit of the iDMA API (no definitions).
 *
 * Only includes idma.h. There are no weak default implementations here: the HAL symbols declared
 * in idma.h are provided by the idma32 driver (drivers/idma32/src/idma32.c) as GCC aliases of the
 * `idma32_*` functions, and `idma_lib` is linked into `hal` on the `magia` target.
 */

#include <stdint.h>
#include "idma.h"
