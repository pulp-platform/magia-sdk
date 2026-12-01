// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief HAL weak stubs of the FractalSync API (currently all commented out).
 *
 * The weak default implementations below are commented out (they still use an older signature
 * with a `fsync_controller_t *ctrl` argument), so this file defines no symbols. The HAL symbols
 * declared in fsync.h are provided by the fsync32 driver (drivers/fsync32/src/fsync32.c) as GCC
 * aliases of the `fsync32_*` functions, and `fsync_lib` is linked into `hal` on the `magia`
 * target.
 */

#include <stdint.h>
#include "fsync.h"

/*-----------------------------------------------------------------*/
/* Fsync weak stubs (can be overridden by platform implementations) */
/*-----------------------------------------------------------------*/

/*
__attribute__((weak)) int fsync_init(fsync_controller_t *ctrl){
    (void) ctrl;
    return 1;
}
*/

/*
__attribute__((weak)) int fsync_sync_level(fsync_controller_t *ctrl, uint32_t level, uint8_t dir){
    (void) ctrl;
    (void) level;
    (void) dir;
    return 1;
}*/

/*
__attribute__((weak)) int fsync_getgroup_level(fsync_controller_t *ctrl, uint32_t level, uint32_t
id, uint8_t dir){ (void) ctrl; (void) level; (void) id; (void) dir; return 1;
}*/

/*
__attribute__((weak)) int fsync_sync_row(fsync_controller_t *ctrl){
    (void) ctrl;
    (void) level;
    return 1;
}*/

/*
__attribute__((weak)) int fsync_sync_col(fsync_controller_t *ctrl){
    (void) ctrl;
    return 1;
}*/

/*
__attribute__((weak)) int fsync_sync_diag(fsync_controller_t *ctrl){
    (void) ctrl;
    return 1;
}*/

/*
__attribute__((weak)) int fsync_sync(fsync_controller_t *ctrl, uint32_t *ids, uint8_t n_tiles,
uint8_t dir, uint8_t bid){ (void) ctrl; (void) ids; (void) n_tiles; (void) dir; (void) bid; return
1;
}*/