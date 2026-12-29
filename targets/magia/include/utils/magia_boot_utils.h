// Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Luca Balboni, Fondazione Chips-IT

/**
 * @file
 * @brief Global registers of a tile, reachable from every tile: tile control, debug module and
 * print addresses.
 *
 * After reset they change nothing: the testbench still boots the control cores. A 0 to 1 change of
 * a TILE_FETCH_EN bit starts the control core, Spatz or the PULP cluster of the tile from its
 * TILE_CRT0 address, and the end of a Spatz or PULP task sets its bit in TILE_EOC. Reached with
 * 32-bit loads and stores of the cores, not with the iDMA nor with atomics.
 */

#ifndef MAGIA_BOOT_UTILS_H
#define MAGIA_BOOT_UTILS_H

#include <stdint.h>
#include "magia_tile_utils.h"
#include "addr_map/tile_addr_map.h"

/** @name Global registers of a tile
 *  @{ */
#define TILE_GLOBAL_REG(tile, off) (MESH_BASE + (tile) * L1_TILE_OFFSET + (off))
#define TILE_CLK_GATE(tile)        TILE_GLOBAL_REG(tile, TILE_CLK_GATE_OFFSET) ///< Clock gate.
#define TILE_CRT0_CC(tile)         TILE_GLOBAL_REG(tile, TILE_CRT0_CC_OFFSET)  ///< Boot, CC.
#define TILE_CRT0_SC(tile)         TILE_GLOBAL_REG(tile, TILE_CRT0_SC_OFFSET)  ///< Boot, SC.
#define TILE_CRT0_PC(tile)         TILE_GLOBAL_REG(tile, TILE_CRT0_PC_OFFSET)  ///< Boot, PC.
#define TILE_FETCH_EN(tile)        TILE_GLOBAL_REG(tile, TILE_FETCH_EN_OFFSET) ///< Start.
#define TILE_EOC(tile)             TILE_GLOBAL_REG(tile, TILE_EOC_OFFSET) ///< End of computation.
#define TILE_DEBUG_MODULE(tile)    TILE_GLOBAL_REG(tile, DEBUG_MODULE_OFFSET) ///< Debug module.
#define TILE_DEBUG_ROM(tile)       (TILE_DEBUG_MODULE(tile) + 0x800) ///< Code of a halted core.
/** @brief Print address n: 0 control core, 1 Spatz, 2 + c core c of the PULP cluster. */
#define TILE_PRINT_ADDR(tile, n)   TILE_GLOBAL_REG(tile, PRINT_ADDR_CC_OFFSET + 4 * (n))
#define TILE_NUM_PRINT_ADDR        (10) ///< Number of print address registers.
/** @} */

/** @name Bits of the tile control registers
 *  @{ */
#define TILE_CLK_GATE_STOP  (1u << 0) ///< TILE_CLK_GATE: request to stop the isle.
#define TILE_CLK_GATE_GATED (1u << 1) ///< TILE_CLK_GATE: the isle is stopped (read only).
#define TILE_CC             (1u << 0) ///< TILE_FETCH_EN and TILE_EOC: control core.
#define TILE_SC             (1u << 1) ///< TILE_FETCH_EN and TILE_EOC: Spatz.
#define TILE_PC             (1u << 2) ///< TILE_FETCH_EN and TILE_EOC: PULP cluster.
/** @} */

/**
 * @brief Start one type of core of a tile.
 *
 * It clears the end of computation of all the cores already started. Only one core at a time may
 * start cores of the same tile.
 *
 * @param[in] tile Tile to start.
 * @param[in] core TILE_CC, TILE_SC or TILE_PC.
 * @param[in] addr Boot address, of the crt0 of that core.
 */
static inline void tile_boot(uint32_t tile, uint32_t core, uint32_t addr)
{
    uint32_t reg = (core == TILE_CC)   ? TILE_CRT0_CC(tile)
                   : (core == TILE_SC) ? TILE_CRT0_SC(tile)
                                       : TILE_CRT0_PC(tile);
    mmio32(reg)                 = addr;
    mmio32(TILE_FETCH_EN(tile)) = mmio32(TILE_FETCH_EN(tile)) | core;
}

/**
 * @brief Stop the clock of another tile, its router and global registers excluded.
 *
 * Returns once its open transactions are over and it is stopped. Any access to its L1 is an error
 * until tile_resume(). The tile must not be waiting in a FractalSync barrier.
 *
 * @param[in] tile Tile to stop.
 */
static inline void tile_stop(uint32_t tile)
{
    mmio32(TILE_CLK_GATE(tile)) = TILE_CLK_GATE_STOP;
    while (!(mmio32(TILE_CLK_GATE(tile)) & TILE_CLK_GATE_GATED))
        ;
}

/**
 * @brief Start again the clock of a tile stopped by tile_stop().
 *
 * @param[in] tile Tile to resume.
 */
static inline void tile_resume(uint32_t tile)
{
    mmio32(TILE_CLK_GATE(tile)) = 0;
}

/**
 * @brief Signal the end of computation of the control core, which has no hardware event for it.
 *
 * @param[in] tile Tile of the caller.
 */
static inline void tile_signal_eoc(uint32_t tile)
{
    mmio32(TILE_EOC(tile)) = TILE_CC;
}

/**
 * @brief Wait for the end of computation of a tile.
 *
 * @param[in] tile Tile to wait for.
 * @param[in] mask OR of TILE_CC, TILE_SC and TILE_PC: all of them must have finished.
 */
static inline void tile_wait_eoc(uint32_t tile, uint32_t mask)
{
    while ((mmio32(TILE_EOC(tile)) & mask) != mask)
        ;
}

/**
 * @brief Set the print address of a core. The hardware only stores it, printf() does not use it.
 *
 * @param[in] tile Tile of the core.
 * @param[in] n    0 control core, 1 Spatz, 2 + c core c of the PULP cluster.
 * @param[in] addr Address of the print port.
 */
static inline void tile_set_print_addr(uint32_t tile, uint32_t n, uint32_t addr)
{
    mmio32(TILE_PRINT_ADDR(tile, n)) = addr;
}

/**
 * @brief Print address of a core.
 *
 * @param[in] tile Tile of the core.
 * @param[in] n    0 control core, 1 Spatz, 2 + c core c of the PULP cluster.
 * @return Address of the print port.
 */
static inline uint32_t tile_get_print_addr(uint32_t tile, uint32_t n)
{
    return mmio32(TILE_PRINT_ADDR(tile, n));
}

#endif /* MAGIA_BOOT_UTILS_H */
