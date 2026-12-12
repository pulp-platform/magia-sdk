// Copyright 2024-2025 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Viviane Potocnik <vivianep@iis.ee.ethz.ch>
// Alberto Dequino <alberto.dequino@unibo.it>

/**
 * @file
 * @brief Public HAL API of the tile iDMA engine (L2 <-> L1 transfers).
 *
 * This header only declares the HAL symbols. hal/src/idma.c contains no definitions: on the
 * `magia` target the `hal` library links `idma_lib` (drivers/idma32), whose idma32.c defines the
 * `idma32_*` functions and exports each HAL name as a GCC alias of them
 * (`__attribute__((alias("idma32_...")))`), so e.g. idma_memcpy_1d() is the same symbol as
 * idma32_memcpy_1d().
 *
 * The engine has two channels selected by `dir`: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI
 * (L1 to L2). The AXI side is the L2/remote address, the OBI side the local L1 address.
 *
 * The memcpy/collective calls below launch one job on the channel of `dir` by reading its
 * NEXT_ID register, and return the job id issued by the hardware (0 when built with IDMA_MM=0,
 * which has no job ids). Each channel queues the launched jobs in hardware
 * (iDMA_JobFifoDepth = 16); with the queue full, the NEXT_ID read - and so the call - stalls
 * until a slot frees.
 *
 * Build-time switches that change behaviour:
 * - `IDMA_MM`: 0 programs the engine through custom RISC-V instructions, otherwise through its
 *   memory-mapped registers (the only mode with job ids).
 * - `STALLING`: when 1, the launch helpers busy-wait on the channel's STATUS register until it
 *   is no longer busy, so the calls return after the transfer has completed. Otherwise they
 *   return immediately and completion must be awaited, e.g. with eu_idma_wait_a2o() /
 *   eu_idma_wait_o2a() or by comparing idma_done_id() with the returned job id.
 * - `PROFILE_CMI` / `PROFILE_CMO`: record start (and, with STALLING, end) timestamps of
 *   L2->L1 / L1->L2 transfers.
 */

#ifndef HAL_IDMA_H
#define HAL_IDMA_H

/**
 * @brief Open and initialize the IDMA interface.
 *
 * Enables the iDMA A2O-done and O2A-done interrupt lines in the core's `mie` CSR.
 *
 * @return Always 0.
 */
extern int idma_init();

/*
 * Waits for the IDMA IRQ_DONE.
 */
/* extern void idma_wait(); */

/**
 * @brief Start a 1-dimensional memory copy.
 *
 * @param[in] dir       Copy direction: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI
 *                      (L1 to L2).
 * @param[in] axi_addr  AXI (L2) memory address of the first element.
 * @param[in] obi_addr  OBI (L1) memory address of the first element.
 * @param[in] len       Byte length of the memory block to transfer.
 * @return The hardware job id of the transfer (0 with IDMA_MM=0).
 */
extern int idma_memcpy_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len);

/**
 * @brief Start a 2-dimensional memory copy.
 *
 * Copies `reps` blocks of `len` bytes each. After each block, the AXI-side address is advanced
 * by `std` bytes (stride), while the OBI-side address is advanced by `len`; i.e. the source is
 * strided for L2->L1 and the destination is strided for L1->L2.
 * The caller must wait for completion (e.g. via eu_idma_wait_a2o() / eu_idma_wait_o2a()).
 *
 * @param[in] dir       Copy direction: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI
 *                      (L1 to L2).
 * @param[in] axi_addr  AXI (L2) memory address of the first element.
 * @param[in] obi_addr  OBI (L1) memory address of the first element.
 * @param[in] len       Byte length of each row to transfer.
 * @param[in] std       Stride in bytes between row starts on the strided (AXI) side: the source
 *                      for L2->L1, the destination for L1->L2.
 * @param[in] reps      Number of rows (repetitions).
 * @return The hardware job id of the transfer (0 with IDMA_MM=0).
 */
extern int idma_memcpy_2d(
    uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t std, uint32_t reps);

/**
 * @brief Start a 2-dimensional memory copy with independent strides on both sides.
 *
 * Copies `reps` blocks of `len` bytes each; after each block the AXI address
 * advances by `axi_std` and the OBI address by `obi_std` bytes. A zero stride
 * re-reads (or re-writes) the same block, e.g. obi_std = 0 with dir = 1 pushes
 * one L1 block to `reps` equally spaced AXI destinations.
 *
 * @param[in] dir       Copy direction: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI
 *                      (L1 to L2).
 * @param[in] axi_addr  AXI (L2) memory address of the first element.
 * @param[in] obi_addr  OBI (L1) memory address of the first element.
 * @param[in] len       Byte length of each block.
 * @param[in] axi_std   Offset added to the AXI address after each block (may be 0).
 * @param[in] obi_std   Offset added to the OBI address after each block (may be 0).
 * @param[in] reps      Number of blocks (repetitions).
 * @return The hardware job id of the transfer (0 with IDMA_MM=0).
 */
extern int idma_memcpy_2d_strided(uint8_t dir,
                                  uint32_t axi_addr,
                                  uint32_t obi_addr,
                                  uint32_t len,
                                  uint32_t axi_std,
                                  uint32_t obi_std,
                                  uint32_t reps);

/**
 * @brief Start a 3-dimensional memory copy with independent strides on both sides.
 *
 * Copies `reps_3` pages of `reps_2` rows of `row_bytes` bytes each. Within a page the AXI and
 * OBI addresses advance by `axi_stride_2` / `obi_stride_2` after each row; between pages they
 * advance by `axi_stride_3` / `obi_stride_3`, measured from page start to page start (the
 * driver converts this to the hardware's last-row-relative stride).
 *
 * @param[in] dir           Copy direction: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI
 *                          (L1 to L2).
 * @param[in] axi_addr      AXI (L2) memory address of the first element.
 * @param[in] obi_addr      OBI (L1) memory address of the first element.
 * @param[in] row_bytes     Byte length of each row.
 * @param[in] axi_stride_2  AXI offset between consecutive rows of a page.
 * @param[in] obi_stride_2  OBI offset between consecutive rows of a page.
 * @param[in] reps_2        Rows per page.
 * @param[in] axi_stride_3  AXI offset between consecutive page starts.
 * @param[in] obi_stride_3  OBI offset between consecutive page starts.
 * @param[in] reps_3        Number of pages.
 * @return The hardware job id of the transfer (0 with IDMA_MM=0).
 */
extern int idma_memcpy_3d(uint8_t dir,
                          uint32_t axi_addr,
                          uint32_t obi_addr,
                          uint32_t row_bytes,
                          uint32_t axi_stride_2,
                          uint32_t obi_stride_2,
                          uint32_t reps_2,
                          uint32_t axi_stride_3,
                          uint32_t obi_stride_3,
                          uint32_t reps_3);

/**
 * @brief Hardware job id of a submitted transfer (the NEXT_ID value read at dispatch).
 *
 * Ids increase monotonically per channel; 0 means "not submitted": the job queue was full
 * (see IDMA_SUBMIT_MAX_OUTSTANDING), or an IDMA_MM=0 build, which has no job ids.
 */
typedef uint32_t idma_ticket_t;

/**
 * @brief Transfers idma_submit_1d()/idma_submit_3d() let a channel have outstanding before they
 *        refuse a new one (returning 0) instead of launching it.
 *
 * The iDMA register front-end holds the core on the NEXT_ID read while its job FIFO
 * (iDMA_JobFifoDepth, 16 in magia_tile_pkg.sv) is full, so the submit functions keep count of the
 * jobs they launched and stop short of that, so callers can do other work and retry. Transfers
 * launched by the blocking idma_memcpy_*() calls are not counted.
 */
#ifndef IDMA_SUBMIT_MAX_OUTSTANDING
#define IDMA_SUBMIT_MAX_OUTSTANDING 16
#endif

/**
 * @brief Submit a 1-dimensional copy without waiting, and return its job id.
 *
 * Unlike idma_memcpy_1d(), never polls for an idle channel (not even with STALLING=1), so it can
 * queue behind transfers still in flight. Use idma_ticket_is_done() to wait for this transfer
 * specifically. Parameters as for idma_memcpy_1d().
 *
 * @return The job id; 0 if IDMA_SUBMIT_MAX_OUTSTANDING submitted transfers are still in flight on
 *         `dir` (nothing is launched: retry later) or with IDMA_MM=0.
 */
extern idma_ticket_t idma_submit_1d(uint8_t dir, uint32_t axi_addr, uint32_t obi_addr, uint32_t len);

/**
 * @brief Submit a 3-dimensional copy without waiting, and return its job id.
 *
 * Asynchronous counterpart of idma_memcpy_3d(), with the same parameters.
 *
 * @return The job id, or 0 as for idma_submit_1d().
 */
extern idma_ticket_t idma_submit_3d(uint8_t dir,
                                    uint32_t axi_addr,
                                    uint32_t obi_addr,
                                    uint32_t row_bytes,
                                    uint32_t axi_stride_2,
                                    uint32_t obi_stride_2,
                                    uint32_t reps_2,
                                    uint32_t axi_stride_3,
                                    uint32_t obi_stride_3,
                                    uint32_t reps_3);

/**
 * @brief Whether the transfer with job id `ticket` on channel `dir` has completed.
 *
 * Compares against DONE_ID with wrap-around arithmetic.
 *
 * @return Non-zero once completed; always 0 for ticket 0 (and with IDMA_MM=0).
 */
extern uint32_t idma_ticket_is_done(uint8_t dir, idma_ticket_t ticket);

/**
 * @brief Start a 1-dimensional collective (e.g. multicast) transfer from L1.
 *
 * Always uses the OBI to AXI (L1 to L2) channel and always programs it through the
 * memory-mapped registers, regardless of IDMA_MM. Besides the plain 1-D setup, it writes `mask`
 * to the channel's MULTICAST_MASK register and `coll_op` to its COLLECTIVE_SEL register before
 * launching the job. These two registers are not reset afterwards.
 *
 * @param[in] axi_addr  AXI destination address of the first element.
 * @param[in] obi_addr  OBI (L1) source address of the first element.
 * @param[in] len       Byte length of the memory block to transfer.
 * @param[in] mask      Multicast mask selecting the destination tiles.
 * @param[in] coll_op   Collective operation (0 = unicast, 1 = multicast).
 * @return The hardware job id of the transfer.
 */
extern int idma_collective_1d(
    uint32_t axi_addr, uint32_t obi_addr, uint32_t len, uint32_t mask, uint32_t coll_op);

/**
 * @brief Read the DONE_ID register of the channel of `dir`.
 *
 * DONE_ID holds the id of the last job the channel has completed. Jobs on one channel complete
 * in issue order, so job `id` is done once DONE_ID has reached it. The register is read through
 * the memory-mapped interface regardless of IDMA_MM.
 *
 * @param[in] dir  Channel: 0 = AXI to OBI (L2 to L1), non-zero = OBI to AXI (L1 to L2).
 * @return The id of the last completed job on that channel.
 */
extern uint32_t idma_done_id(uint8_t dir);

#endif // HAL_IDMA_H
