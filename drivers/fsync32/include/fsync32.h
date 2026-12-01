// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Authors: Viviane Potocnik <vivianep@iis.ee.ethz.ch>
//          Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public header of the fsync32 FractalSync driver.
 *
 * Only includes the HAL header fsync.h. The driver functions (`fsync32_*`) are defined in
 * drivers/fsync32/src/fsync32.c, which also exports the HAL names declared in fsync.h as GCC
 * aliases of them.
 */

#pragma once

#include "fsync.h"