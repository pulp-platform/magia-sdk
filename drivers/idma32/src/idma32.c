// Copyright 2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>
//
// This file provides the strong (driver-specific) implementations for the
// IDMA functions using a 32-bit representation (a struct with 'low' and 'high').
// These functions override the weak HAL symbols.
// This is a WIP and might be redundant, as the moment of writing there is only one IDMA
// configuration tested on MAGIA.

/**
 * @file
 * @brief idma32 driver: implementation of the HAL iDMA API (idma.h).
 *
 * Defines the `idma32_*` functions and, at the end of the file, exports each HAL name of idma.h
 * as a GCC alias of the matching driver function (`__attribute__((alias("idma32_...")))`, also
 * marked `used` and with default visibility). The weak stubs in the HAL are commented out, so
 * these aliases are the only definitions of the HAL symbols; `idma_lib` is linked into `hal` on
 * the `magia` target.
 *
 * `IDMA_MM` selects the programming interface: 0 uses the custom iDMA RISC-V instructions
 * (`idma_conf_in/out()`, `idma_set_*_in/out()`, `idma_start_in/out()`) and returns 0, otherwise the
 * memory-mapped registers (`idma_mm_*()`) are used and the job id read from NEXT_ID is returned.
 * In both cases the transfer is configured as 3-D with unused dimensions set to 1 repetition.
 * With `STALLING=1` the start helpers busy-wait until the channel is idle.
 */

#include <stdint.h>
#include "idma32.h"
#include "regs/tile_ctrl.h"
#include "utils/idma_isa_utils.h"
#include "utils/magia_utils.h"
// #include "utils/tinyprintf.h"
#include "utils/printf.h"

/**
 * @brief Driver implementation of idma_init().
 *
 * Enables the IRQ_A2O_DONE and IRQ_O2A_DONE interrupt lines in the core's `mie` CSR.
 *
 * @return Always 0.
 */
int idma32_init()
{
    uint32_t index = (1 << IRQ_A2O_DONE) | (1 << IRQ_O2A_DONE);
    irq_en(index);
    return 0;
}

/* static inline __attribute__((always_inline)) void idma32_wait(){
    asm volatile("wfi" ::: "memory");
} */

/**
 * @brief Start 1-dimensional memory copy (driver implementation of idma_memcpy_1d()).
 *
 * @param[in] dir       Copy Direction. 0 = AXI to OBI (L2 to L1), !0 = OBI to AXI (L1 to L2).
 * @param[in] axi_addr  AXI/L2 memory address of first element.
 * @param[in] obi_addr  OBI/L1 memory address of first element.
 * @param[in] len       Byte length of memory block to transfer.
 * @return The hardware job id with IDMA_MM != 0, otherwise 0.
 */
int idma32_memcpy_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len)
{
#if IDMA_MM == 0
    if (dir) { // OBI to AXI (L1 to L2)
        idma_conf_out();
        idma_set_addr_len_out(axi_addr, obi_addr, len);
        idma_set_std2_rep2_out(0, 0, 1);
        idma_set_std3_rep3_out(0, 0, 1);
        idma_start_out();
        // printf("IDMA_memcpy_1d: Detected IRQ...\n");
    } else { // AXI to OBI (L2 to L1)
        idma_conf_in();
        idma_set_addr_len_in(obi_addr, axi_addr, len);
        idma_set_std2_rep2_in(0, 0, 1);
        idma_set_std3_rep3_in(0, 0, 1);
        idma_start_in();
        // printf("IDMA_memcpy_1d: Detected IRQ...\n");
    }
    return 0;
#else
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir) {
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, len);
    } else {
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, len);
    }
    idma_mm_set_std2_rep2(dir, 0, 0, 1);
    idma_mm_set_std3_rep3(dir, 0, 0, 1);
    return (int)idma_mm_start(dir);
#endif
}

/**
 * @brief Start 2-dimensional memory copy (driver implementation of idma_memcpy_2d()).
 *
 * The stride `std` is applied to the AXI-side address, while the OBI-side address advances by
 * `len` after each block (contiguous in L1).
 *
 * @param[in] dir       Copy Direction. 0 = AXI to OBI (L2 to L1), !0 = OBI to AXI (L1 to L2).
 * @param[in] axi_addr  AXI/L2 memory address of first element.
 * @param[in] obi_addr  OBI/L1 memory address of first element.
 * @param[in] len       Byte length of memory block to transfer for each repetition.
 * @param[in] std       Offset to add to the AXI memory address to calculate the start of the next
 *                      memory block.
 * @param[in] reps      Number of repetitions.
 * @return The hardware job id with IDMA_MM != 0, otherwise 0.
 */
int idma32_memcpy_2d(
    uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t std, uint32_t reps)
{
// printf("IDMA Transfer! Direction: %d\n", dir);
#if IDMA_MM == 0
    if (dir) { // OBI to AXI (L1 to L2)
        idma_conf_out();
        idma_set_addr_len_out(axi_addr, obi_addr, len);
        idma_set_std2_rep2_out(std, len, reps);
        idma_set_std3_rep3_out(0, 0, 1);
        idma_start_out();
        // printf("IDMA_memcpy_2d: Detected IRQ...\n");
    } else { // AXI to OBI (L2 to L1)
        idma_conf_in();
        idma_set_addr_len_in(obi_addr, axi_addr, len);
        idma_set_std2_rep2_in(len, std, reps);
        idma_set_std3_rep3_in(0, 0, 1);
        idma_start_in();
        // printf("IDMA_memcpy_2d: Detected IRQ...\n");
    }
#else
    // printf("IDMA Transfer! Direction: %d\n", dir);
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir) {
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, len);
        idma_mm_set_std2_rep2(dir, std, len, reps);
    } else {
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, len);
        idma_mm_set_std2_rep2(dir, len, std, reps);
    }
    idma_mm_set_std3_rep3(dir, 0, 0, 1);
    return (int)idma_mm_start(dir);
#endif
    return 0;
}

/**
 * @brief Start 2-dimensional memory copy with independent strides on the AXI and the OBI side.
 *
 * Driver implementation of idma_memcpy_2d_strided().
 *
 * @param[in] dir       Copy Direction. 0 = AXI to OBI (L2 to L1), !0 = OBI to AXI (L1 to L2).
 * @param[in] axi_addr  AXI/L2 memory address of first element.
 * @param[in] obi_addr  OBI/L1 memory address of first element.
 * @param[in] len       Byte length of memory block to transfer for each repetition.
 * @param[in] axi_std   Offset added to the AXI address after each block (may be 0).
 * @param[in] obi_std   Offset added to the OBI address after each block (may be 0).
 * @param[in] reps      Number of repetitions.
 * @return The hardware job id with IDMA_MM != 0, otherwise 0.
 */
int idma32_memcpy_2d_strided(uint8_t dir,
                             uint32_t axi_addr,
                             uint32_t obi_addr,
                             uint32_t len,
                             uint32_t axi_std,
                             uint32_t obi_std,
                             uint32_t reps)
{
#if IDMA_MM == 0
    if (dir) { // OBI to AXI (L1 to L2)
        idma_conf_out();
        idma_set_addr_len_out(axi_addr, obi_addr, len);
        idma_set_std2_rep2_out(axi_std, obi_std, reps);
        idma_set_std3_rep3_out(0, 0, 1);
        idma_start_out();
    } else { // AXI to OBI (L2 to L1)
        idma_conf_in();
        idma_set_addr_len_in(obi_addr, axi_addr, len);
        idma_set_std2_rep2_in(obi_std, axi_std, reps);
        idma_set_std3_rep3_in(0, 0, 1);
        idma_start_in();
    }
#else
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir) {
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, len);
        idma_mm_set_std2_rep2(dir, axi_std, obi_std, reps);
    } else {
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, len);
        idma_mm_set_std2_rep2(dir, obi_std, axi_std, reps);
    }
    idma_mm_set_std3_rep3(dir, 0, 0, 1);
    return (int)idma_mm_start(dir);
#endif
    return 0;
}

/**
 * @brief Start a 3-dimensional memory copy with independent strides on both sides.
 *
 * Driver implementation of idma_memcpy_3d(). The public dimension-3 strides are measured between
 * page starts; the iDMA advances from the last row of a page, so they are translated here.
 *
 * @return The hardware job id with IDMA_MM != 0, otherwise 0.
 */
int idma32_memcpy_3d(uint8_t dir,
                     uint32_t axi_addr,
                     uint32_t obi_addr,
                     uint32_t row_bytes,
                     uint32_t axi_stride_2,
                     uint32_t obi_stride_2,
                     uint32_t reps_2,
                     uint32_t axi_stride_3,
                     uint32_t obi_stride_3,
                     uint32_t reps_3)
{
    const uint32_t axi_hw_stride_3 =
        reps_2 == 0u ? axi_stride_3 : axi_stride_3 - (reps_2 - 1u) * axi_stride_2;
    const uint32_t obi_hw_stride_3 =
        reps_2 == 0u ? obi_stride_3 : obi_stride_3 - (reps_2 - 1u) * obi_stride_2;
#if IDMA_MM == 0
    if (dir) { // OBI to AXI (L1 to L2)
        idma_conf_out();
        idma_set_addr_len_out(axi_addr, obi_addr, row_bytes);
        idma_set_std2_rep2_out(axi_stride_2, obi_stride_2, reps_2);
        idma_set_std3_rep3_out(axi_hw_stride_3, obi_hw_stride_3, reps_3);
        idma_start_out();
    } else { // AXI to OBI (L2 to L1)
        idma_conf_in();
        idma_set_addr_len_in(obi_addr, axi_addr, row_bytes);
        idma_set_std2_rep2_in(obi_stride_2, axi_stride_2, reps_2);
        idma_set_std3_rep3_in(obi_hw_stride_3, axi_hw_stride_3, reps_3);
        idma_start_in();
    }
#else
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir) {
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, row_bytes);
        idma_mm_set_std2_rep2(dir, axi_stride_2, obi_stride_2, reps_2);
        idma_mm_set_std3_rep3(dir, axi_hw_stride_3, obi_hw_stride_3, reps_3);
    } else {
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, row_bytes);
        idma_mm_set_std2_rep2(dir, obi_stride_2, axi_stride_2, reps_2);
        idma_mm_set_std3_rep3(dir, obi_hw_stride_3, axi_hw_stride_3, reps_3);
    }
    return (int)idma_mm_start(dir);
#endif
    return 0;
}

#if IDMA_MM != 0
/*
 * Last job id idma32_submit_1d()/idma32_submit_3d() launched on each channel (0: L2->L1,
 * 1: L1->L2). Per tile: .tile_bss is aliased per tile and zeroed by crt0 on every hart.
 */
static uint32_t idma32_last_submitted[2] __attribute__((section(".tile_bss")));

/*
 * Whether IDMA_SUBMIT_MAX_OUTSTANDING submitted jobs are still in flight on `dir`, in which case
 * reading NEXT_ID would stall the core until the job FIFO drains. A blocking idma_memcpy_*() launch
 * in between only makes this undercount (wrap-around arithmetic, ids grow monotonically).
 */
static inline int idma32_submit_queue_full(uint8_t dir)
{
    const uint32_t done = mmio32(IDMA_DONE_ID_ADDR(dir, 0));
    return (int32_t)(idma32_last_submitted[dir ? 1 : 0] - done) >= IDMA_SUBMIT_MAX_OUTSTANDING;
}

/* Launch the configured job without polling, and remember its id. */
static inline idma_ticket_t idma32_submit_launch(uint8_t dir)
{
    const idma_ticket_t ticket = mmio32(IDMA_NEXT_ID_ADDR(dir, 0));
    if (ticket != 0u)
        idma32_last_submitted[dir ? 1 : 0] = ticket;
    return ticket;
}

#endif

/**
 * @brief Submit a 1-dimensional copy without waiting (driver implementation of idma_submit_1d()).
 *
 * Reading NEXT_ID dispatches the descriptor. idma_mm_start() is not used because it polls for an
 * idle channel when STALLING=1, and this call must stay asynchronous in every configuration. For
 * the same reason it refuses (returns 0) rather than launch into a full job FIFO, which would hold
 * the core on the NEXT_ID read.
 */
idma_ticket_t idma32_submit_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len)
{
#if IDMA_MM == 0
    (void)dir;
    (void)axi_addr;
    (void)obi_addr;
    (void)len;
    return 0u;
#else
    if (idma32_submit_queue_full(dir))
        return 0u;
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir)
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, len);
    else
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, len);
    idma_mm_set_std2_rep2(dir, 0, 0, 1);
    idma_mm_set_std3_rep3(dir, 0, 0, 1);
    return idma32_submit_launch(dir);
#endif
}

/**
 * @brief Submit a 3-dimensional copy without waiting (driver implementation of idma_submit_3d()).
 */
idma_ticket_t idma32_submit_3d(uint8_t dir,
                               uint32_t axi_addr,
                               uint32_t obi_addr,
                               uint32_t row_bytes,
                               uint32_t axi_stride_2,
                               uint32_t obi_stride_2,
                               uint32_t reps_2,
                               uint32_t axi_stride_3,
                               uint32_t obi_stride_3,
                               uint32_t reps_3)
{
#if IDMA_MM == 0
    (void)dir;
    (void)axi_addr;
    (void)obi_addr;
    (void)row_bytes;
    (void)axi_stride_2;
    (void)obi_stride_2;
    (void)reps_2;
    (void)axi_stride_3;
    (void)obi_stride_3;
    (void)reps_3;
    return 0u;
#else
    if (idma32_submit_queue_full(dir))
        return 0u;
    const uint32_t axi_hw_stride_3 =
        reps_2 == 0u ? axi_stride_3 : axi_stride_3 - (reps_2 - 1u) * axi_stride_2;
    const uint32_t obi_hw_stride_3 =
        reps_2 == 0u ? obi_stride_3 : obi_stride_3 - (reps_2 - 1u) * obi_stride_2;

    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    if (dir) {
        idma_mm_set_addr_len(dir, axi_addr, obi_addr, row_bytes);
        idma_mm_set_std2_rep2(dir, axi_stride_2, obi_stride_2, reps_2);
        idma_mm_set_std3_rep3(dir, axi_hw_stride_3, obi_hw_stride_3, reps_3);
    } else {
        idma_mm_set_addr_len(dir, obi_addr, axi_addr, row_bytes);
        idma_mm_set_std2_rep2(dir, obi_stride_2, axi_stride_2, reps_2);
        idma_mm_set_std3_rep3(dir, obi_hw_stride_3, axi_hw_stride_3, reps_3);
    }
    return idma32_submit_launch(dir);
#endif
}

/**
 * @brief Whether job `ticket` on channel `dir` has completed (driver implementation of
 *        idma_ticket_is_done()).
 */
uint32_t idma32_ticket_is_done(uint8_t dir, idma_ticket_t ticket)
{
#if IDMA_MM == 0
    (void)dir;
    (void)ticket;
    return 0u;
#else
    if (ticket == 0u)
        return 0u;
    const uint32_t done = mmio32(IDMA_DONE_ID_ADDR(dir, 0));
    return (int32_t)(done - ticket) >= 0;
#endif
}

/**
 * @brief Start 1-dimensional collective transaction (driver implementation of
 *        idma_collective_1d()).
 *
 * Uses the L1->L2 channel through the memory-mapped registers, writing `mask`
 * to MULTICAST_MASK and `coll_op` to COLLECTIVE_SEL before launching.
 * These registers are left set after the call.
 *
 * @param[in] axi_addr  AXI destination address of first element.
 * @param[in] obi_addr  OBI/L1 source address of first element.
 * @param[in] len       Byte length of memory block to transfer.
 * @param[in] mask      Multicast mask selecting the destination tiles.
 * @param[in] coll_op   Collective operation (0 = unicast, 1 = multicast).
 * @return The hardware job id of the transfer, or -1 in case of error.
 */
int idma32_collective_1d(
    uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t mask, uint32_t coll_op)
{
#if IDMA_MM == 0
    printf("ERROR: Collective operations are memory mapped only.\n");
    return -1;
#else
    const uint32_t dir = 1; // OBI to AXI (L1 to L2)
    idma_mm_conf(dir, 0, 0, 0, 0, 0, 0, 3);
    idma_mm_set_addr_len(dir, axi_addr, obi_addr, len);
    idma_mm_set_std2_rep2(dir, 0, 0, 1);
    idma_mm_set_std3_rep3(dir, 0, 0, 1);
    idma_mm_set_multicast_mask(dir, mask);
    idma_mm_set_collective_sel(dir, coll_op);
    return (int)idma_mm_start(dir);
#endif
}

/**
 * @brief Read the DONE_ID register of the channel of `dir`.
 *
 * Driver implementation of idma_done_id(): returns the id of the last job the channel has
 * completed (memory-mapped read, independent of IDMA_MM).
 *
 * @param[in] dir  Channel: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI (L1 to L2).
 * @return The id of the last completed job on that channel.
 */
uint32_t idma32_done_id(uint8_t dir)
{
    return mmio32(IDMA_DONE_ID_ADDR(dir, 0));
}

// HAL bindings: the public HAL names (documented in the HAL header) are defined here as
// aliases of / wrappers around the driver functions above. They are hidden from Doxygen so
// that these re-declarations do not appear as separate, undocumented members.
/// @cond HAL_ALIASES
extern int idma_init() __attribute__((alias("idma32_init"), used, visibility("default")));
extern int idma_memcpy_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len)
    __attribute__((alias("idma32_memcpy_1d"), used, visibility("default")));
extern int idma_memcpy_2d(
    uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t std, uint32_t reps)
    __attribute__((alias("idma32_memcpy_2d"), used, visibility("default")));
extern int idma_memcpy_2d_strided(uint8_t dir,
                                  uint32_t axi_addr,
                                  uint32_t obi_addr,
                                  uint32_t len,
                                  uint32_t axi_std,
                                  uint32_t obi_std,
                                  uint32_t reps)
    __attribute__((alias("idma32_memcpy_2d_strided"), used, visibility("default")));
extern int idma_memcpy_3d(uint8_t dir,
                          uint32_t axi_addr,
                          uint32_t obi_addr,
                          uint32_t row_bytes,
                          uint32_t axi_stride_2,
                          uint32_t obi_stride_2,
                          uint32_t reps_2,
                          uint32_t axi_stride_3,
                          uint32_t obi_stride_3,
                          uint32_t reps_3)
    __attribute__((alias("idma32_memcpy_3d"), used, visibility("default")));
extern idma_ticket_t idma_submit_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len)
    __attribute__((alias("idma32_submit_1d"), used, visibility("default")));
extern idma_ticket_t idma_submit_3d(uint8_t dir,
                                    uint32_t axi_addr,
                                    uint32_t obi_addr,
                                    uint32_t row_bytes,
                                    uint32_t axi_stride_2,
                                    uint32_t obi_stride_2,
                                    uint32_t reps_2,
                                    uint32_t axi_stride_3,
                                    uint32_t obi_stride_3,
                                    uint32_t reps_3)
    __attribute__((alias("idma32_submit_3d"), used, visibility("default")));
extern uint32_t idma_ticket_is_done(uint8_t dir, idma_ticket_t ticket)
    __attribute__((alias("idma32_ticket_is_done"), used, visibility("default")));
extern int idma_collective_1d(
    uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t mask, uint32_t coll_op)
    __attribute__((alias("idma32_collective_1d"), used, visibility("default")));
extern uint32_t idma_done_id(uint8_t dir)
    __attribute__((alias("idma32_done_id"), used, visibility("default")));
/// @endcond
