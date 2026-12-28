// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/hetero_mesh_test.

/**
 * Every engine of the tile, spread over the mesh: tiles 0-3 run all three jobs below, tiles 4-7
 * only RedMulE, tiles 8-11 only Spatz, the others only the PULP cluster.
 * - RedMulE: Z[1 x 64] = X[1 x 64] * W[64 x 64] + Y on iDMA-loaded data, checked against the
 *   golden Z;
 * - Spatz: Z[16] = X + Y in FP16 (1 + 2 = 3);
 * - PULP cluster: every core sums its own slice into the tile's result area in L2.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "mg_event.h"
#include "mg_idma.h"
#include "mg_redmule.h"
#include "hetero_params.h"
#include "redmule_golden_1x64x64.h"
#include "test_hetero_mesh_spatz_task_bin.h"
#include "test_hetero_mesh_pulp_task_bin.h"

#define WAIT_MODE  (WFE)

#define SP_VLEN    (16)
#define SP_X       (0x00000000)
#define SP_Y       (0x00001000)
#define SP_Z       (0x00002000)
#define SP_PARAMS  (0x00003000)

#define RM_X       (0x00012048)
#define RM_W       (0x00016048)
#define RM_Y       (0x0001A048) ///< Z overwrites Y.
#define RM_DIFF_TH (0x0011)

#define FP16_ONE   (0x3C00u)
#define FP16_TWO   (0x4000u)
#define FP16_THREE (0x4200u)

/* PULP result area in L2 (globals live in L2): one word per cluster core, one row per tile */
static uint32_t cl_result[NUM_HARTS][PULP_CORE_COUNT];

static void idma_load(uint32_t l2_src, uint32_t l1_dst, uint32_t size)
{
    mg_event_t evt;
    mg_idma_memcpy_1d(WAIT_MODE, 0, l2_src, l1_dst, size, &evt, NULL);
    mg_idma_wait(0, WAIT_MODE, &evt);
}

/* 1x64x64 FP16 GEMM on iDMA-loaded data */
static unsigned int run_redmule(uint32_t l1)
{
    mg_event_t evt;
    unsigned int errors = 0;

    idma_load((uint32_t)x_inp, l1 + RM_X, GOLDEN_M_SIZE * GOLDEN_N_SIZE * 2);
    idma_load((uint32_t)w_inp, l1 + RM_W, GOLDEN_N_SIZE * GOLDEN_K_SIZE * 2);
    idma_load((uint32_t)y_inp, l1 + RM_Y, GOLDEN_M_SIZE * GOLDEN_K_SIZE * 2);

    mg_redmule_gemm(WAIT_MODE,
                    l1 + RM_X,
                    l1 + RM_W,
                    l1 + RM_Y,
                    GOLDEN_M_SIZE,
                    GOLDEN_N_SIZE,
                    GOLDEN_K_SIZE,
                    &evt,
                    NULL);
    mg_redmule_wait(WAIT_MODE, &evt);

    /* The completion event fires when the last write is issued, not when it reaches L1 */
    while (HWPE_READ(REDMULE_STATUS) != 0)
        ;
    asm volatile("fence" ::: "memory");

    for (int i = 0; i < GOLDEN_M_SIZE * GOLDEN_K_SIZE; i++) {
        uint16_t got  = mmio16(l1 + RM_Y + 2 * i);
        uint16_t exp  = z_oup[i];
        uint16_t diff = (got > exp) ? (got - exp) : (exp - got);
        if (diff > RM_DIFF_TH)
            errors++;
    }
    return errors;
}

/* Z = X + Y, 16 FP16 elements */
static unsigned int run_spatz(uint32_t l1)
{
    volatile uint16_t *x = (volatile uint16_t *)(l1 + SP_X);
    volatile uint16_t *y = (volatile uint16_t *)(l1 + SP_Y);
    volatile uint16_t *z = (volatile uint16_t *)(l1 + SP_Z);
    unsigned int errors  = 0;

    for (int i = 0; i < SP_VLEN; i++) {
        x[i] = FP16_ONE;
        y[i] = FP16_TWO;
        z[i] = 0;
    }

    volatile vecsum_params_t *params = (volatile vecsum_params_t *)(l1 + SP_PARAMS);
    params->x_addr                   = l1 + SP_X;
    params->y_addr                   = l1 + SP_Y;
    params->z_addr                   = l1 + SP_Z;
    params->n_size                   = SP_VLEN;

    spatz_init(SPATZ_BINARY_START);
    spatz_run_task_with_params(VECSUM16_TASK, l1 + SP_PARAMS);
    eu_spatz_wait(WAIT_MODE);

    if (spatz_get_exit_code() != 0)
        errors++;
    for (int i = 0; i < SP_VLEN; i++) {
        if (z[i] != FP16_THREE) {
            errors++;
            break;
        }
    }

    spatz_clk_dis();
    return errors;
}

/* Every PULP core sums its own slice into L2 */
static unsigned int run_cluster(uint32_t hartid)
{
    uint32_t results    = (uint32_t)cl_result[hartid];
    unsigned int errors = 0;

    for (uint32_t c = 0; c < PULP_CORE_COUNT; c++)
        mmio32(results + 4 * c) = 0;

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);
    pulp_run_task_with_params(HETERO_CLUSTER_TASK, results);
    eu_pulp_wait(WAIT_MODE);

    if (pulp_task_crashed())
        errors++;
    for (uint32_t c = 0; c < PULP_CORE_COUNT; c++) {
        if (mmio32(results + 4 * c) != CL_GOLDEN(c))
            errors++;
    }
    return errors;
}

int main(void)
{
    uint32_t hartid     = get_hartid();
    uint32_t l1         = get_l1_base(hartid);
    unsigned int errors = 0;

    eu_init();
    idma_init();
    redmule_init();

    switch (hartid / 4) {
    case 0:
        errors += run_redmule(l1);
        errors += run_spatz(l1);
        errors += run_cluster(hartid);
        break;
    case 1:
        errors += run_redmule(l1);
        break;
    case 2:
        errors += run_spatz(l1);
        break;
    default:
        errors += run_cluster(hartid);
        break;
    }

    printf("[Tile %d] %s (%d)\n", hartid, errors ? "FAIL" : "OK", errors);
    return (int)errors;
}
