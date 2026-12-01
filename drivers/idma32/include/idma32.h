// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Authors: Viviane Potocnik <vivianep@iis.ee.ethz.ch>
//          Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public header of the idma32 iDMA driver.
 *
 * Only includes the HAL header idma.h. The driver functions (`idma32_*`) are defined in
 * drivers/idma32/src/idma32.c, which also exports the HAL names declared in idma.h as GCC
 * aliases of them.
 */

#pragma once

#include "idma.h"