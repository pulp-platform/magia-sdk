// Copyright 2025 University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Umbrella header for MAGIA tile software: includes all tile-level definitions and helpers.
 *
 * Pulls in, in order:
 * - `stdint.h`, `stddef.h`;
 * - regs/tile_ctrl.h (exit codes, IRQ ids, Event Unit bit map, iDMA / RedMulE / FractalSync /
 *   collective / cluster EU register definitions);
 * - addr_map/tile_addr_map.h (tile memory map, mesh/hart-id helpers, Event Unit register map);
 * - utils/printf.h, utils/magia_tile_utils.h (MMIO accessors, CSR helpers), utils/magia_utils.h
 *   (hart id, sync-id lookups, L1 base);
 * - the low-level ISA helpers utils/idma_isa_utils.h, utils/redmule_isa_utils.h,
 *   utils/fsync_isa_utils.h, utils/eu_isa_utils.h;
 * - utils/performance_utils.h, utils/magia_spatz_utils.h, utils/magia_pulp_utils.h,
 *   utils/alloc.h, utils/typedefs.h, utils/collective_utils.h;
 * - utils/cluster_eu_isa_utils.h, only when PULP_CORE_COUNT != 0 (PULP cluster present);
 * - utils/amo_utils.h and utils/barrier_utils.h (software AMO barriers), only with CV32E40X or
 *   CV32E40PX (cores with atomics);
 * - utils/mesh_sync.h. Not included in the Spatz and PULP task images.
 *
 * utils/attention_utils.h is intentionally not included (its include is commented out).
 */

#ifndef _TILE_INCLUDE_GUARD_
#define _TILE_INCLUDE_GUARD_

#include <stdint.h>
#include <stddef.h>
#include "regs/tile_ctrl.h"
#include "addr_map/tile_addr_map.h"
#include "utils/printf.h"
#include "utils/magia_tile_utils.h"
#include "utils/magia_utils.h"
#include "utils/idma_isa_utils.h"
#include "utils/redmule_isa_utils.h"
#include "utils/fsync_isa_utils.h"
// #include "utils/attention_utils.h"
#include "utils/performance_utils.h"
#include "utils/eu_isa_utils.h"
#include "utils/magia_spatz_utils.h"
#include "utils/magia_pulp_utils.h"
#include "utils/alloc.h"
#include "utils/typedefs.h"
#include "utils/collective_utils.h"
#if PULP_CORE_COUNT != 0
#include "utils/cluster_eu_isa_utils.h"
#endif

#if defined(CV32E40X) || defined(CV32E40PX)
#include "utils/amo_utils.h"
#include "utils/barrier_utils.h"
#endif

// Control core only
#if !defined(SPATZ_TARGET) && !defined(PULP_TARGET)
#include "utils/mesh_sync.h"
#endif

#endif //_TILE_INCLUDE_GUARD_
