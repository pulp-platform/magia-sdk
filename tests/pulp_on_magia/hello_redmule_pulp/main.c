// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from MAGIA sw/tests/cluster_tests/hello_redmule_pulp.

/**
 * RedMulE shared by the CV32 core and all the PULP cores of every tile.
 *
 * The CV32 core loads X, W and Y into its L1 with the iDMA and runs one GEMM
 * (Z[1 x 64] = X[1 x 64] * W[64 x 64] + Y) as a sanity check. Then every PULP core runs the same
 * GEMM into its own Y slot, all of them competing for RedMulE's job queue. The CV32 core checks
 * every result against the golden Z.
 */

#include <stdint.h>
#include "tile.h"
#include "eventunit.h"
#include "mg_event.h"
#include "mg_idma.h"
#include "mg_redmule.h"
#include "hello_redmule_params.h"
#include "redmule_golden_1x64x64.h"
#include "test_hello_redmule_pulp_task_bin.h"

#if (M_SIZE != GOLDEN_M_SIZE) || (N_SIZE != GOLDEN_N_SIZE) || (K_SIZE != GOLDEN_K_SIZE)
#error "hello_redmule_params.h sizes do not match the golden data"
#endif

#define X_OFF      (0x00012048) ///< X [M x N], read only.
#define W_OFF      (0x00016048) ///< W [N x K], read only.
#define Y_OFF      (0x0001A048) ///< Y of cluster core c at Y_OFF + c * Y_STRIDE.
#define Y_STRIDE   (0x00001000) ///< 4 KB per cluster core: no two cores share a word.
#define PARAMS_OFF (0x00010000) ///< hello_redmule_params_t

#define WAIT_MODE  (WFE)
#define DIFF_TH    (0x0011) ///< Tolerated FP16 difference, in units of the last place.

/* iDMA L2 -> L1 copy, waited on its job id */
static void idma_load(uint32_t l2_src, uint32_t l1_dst, uint32_t size_bytes)
{
    mg_event_t evt;
    mg_idma_memcpy_1d(WAIT_MODE, 0, l2_src, l1_dst, size_bytes, &evt, NULL);
    mg_idma_wait(0, WAIT_MODE, &evt);
}

static unsigned int check_y(uint32_t hartid, uint32_t y, int core)
{
    unsigned int errors = 0;
    for (int i = 0; i < M_SIZE * K_SIZE; i++) {
        uint16_t computed = mmio16(y + 2 * i);
        uint16_t expected = z_oup[i];
        uint16_t diff     = (computed > expected) ? (computed - expected) : (expected - computed);
        if (diff > DIFF_TH) {
            errors++;
            printf("**ERROR** tile %d core %d: Y[%d]=0x%x Z=0x%x\n",
                   hartid,
                   core,
                   i,
                   computed,
                   expected);
        }
    }
    return errors;
}

/* One GEMM issued by the CV32 core; also primes RedMulE before the cluster cores use it */
static unsigned int redmule_run_and_verify(uint32_t hartid, uint32_t l1)
{
    mg_event_t evt;

    idma_load((uint32_t)x_inp, l1 + X_OFF, M_SIZE * N_SIZE * 2);
    idma_load((uint32_t)w_inp, l1 + W_OFF, N_SIZE * K_SIZE * 2);
    idma_load((uint32_t)y_inp, l1 + Y_OFF, M_SIZE * K_SIZE * 2);

    mg_redmule_gemm(
        WAIT_MODE, l1 + X_OFF, l1 + W_OFF, l1 + Y_OFF, M_SIZE, N_SIZE, K_SIZE, &evt, NULL);
    mg_redmule_wait(WAIT_MODE, &evt);

    /* The completion event fires when the last write is issued, not when it reaches L1 */
    while (HWPE_READ(REDMULE_STATUS) != 0)
        ;
    asm volatile("fence" ::: "memory");

    return check_y(hartid, l1 + Y_OFF, -1);
}

int main(void)
{
    uint32_t hartid = get_hartid();
    uint32_t l1     = get_l1_base(hartid);

    eu_init();
    idma_init();
    redmule_init();

    unsigned int err_main = redmule_run_and_verify(hartid, l1);
    printf("[Tile %d] CV32 RedMulE sanity check: %d errors\n", hartid, err_main);

    /* Load the bias into every cluster core's Y slot (slot 0 was overwritten above) */
    for (int c = 0; c < PULP_CORE_COUNT; c++)
        idma_load((uint32_t)y_inp, l1 + Y_OFF + c * Y_STRIDE, M_SIZE * K_SIZE * 2);

    volatile hello_redmule_params_t *params = (volatile hello_redmule_params_t *)(l1 + PARAMS_OFF);
    params->x                               = l1 + X_OFF;
    params->w                               = l1 + W_OFF;
    params->y                               = l1 + Y_OFF;
    params->y_stride                        = Y_STRIDE;

    eu_init(); // No stale event may count as the cluster's DONE
    pulp_init(PULP_BINARY_START);
    pulp_run_task_with_params(HELLO_REDMULE_PULP_TASK, l1 + PARAMS_OFF);
    eu_pulp_wait(WAIT_MODE);

    if (pulp_task_crashed()) {
        printf("[Tile %d] FAIL: cluster task trapped (mcause=0x%x)\n", hartid, pulp_get_mcause());
        return 1;
    }

    unsigned int err_pulp = 0;
    for (int c = 0; c < PULP_CORE_COUNT; c++)
        err_pulp += check_y(hartid, l1 + Y_OFF + c * Y_STRIDE, c);
    printf("[Tile %d] PULP cluster pass finished with %d errors\n", hartid, err_pulp);

    return (int)(err_main + err_pulp);
}
