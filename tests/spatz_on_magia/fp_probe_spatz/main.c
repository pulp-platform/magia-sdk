// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/* Spatz FP probe: checks single FP instructions on every tile's Spatz bit for bit against IEEE
 * 754 round-to-nearest-even (test_data/generator.py), and that every task starts with frm = RNE
 * and clear flags, also after a task that changed them. It is the cheap first stop when the
 * kernel tests disagree between GVSoC and RTL: one mismatch line names the instruction and its
 * operands. */

#include <stdbool.h>
#include <stdint.h>

#include "tile.h"
#include "eventunit.h"

#include "fp_probe_params.h"
#include "fp_probe_spatz_task_bin.h"
#include "kernel_test_utils.h"
#include "data.h"

#define HID get_hartid()

/* Mismatches printed per tile and run before the report is cut short */
#define MAX_REPORT 12
#define SENTINEL32 0xDEADBEEFu
#define SENTINEL16 0xBEEFu

extern uint32_t _spatz_binary_start;

static int run_task(uint32_t task, fp_probe_params_t *p)
{
    spatz_run_task_with_params(task, (uint32_t)p);
    if (eu_spatz_wait(WFE) == 0)
        return -1;
    return (int)spatz_get_exit_code();
}

static int report(const char *run, int *reported, const char *what, uint32_t got, uint32_t exp)
{
    if (*reported < MAX_REPORT)
        printf("[CV32 (%d)] %s: %s - got 0x%08x, expected 0x%08x\n", HID, run, what, got, exp);
    (*reported)++;
    return 1;
}

/* One probe run; returns the number of mismatching results */
static int probe(const char *run, fp_probe_params_t *p)
{
    volatile uint32_t *out32   = (volatile uint32_t *)p->out32;
    volatile uint16_t *ld_out  = (volatile uint16_t *)p->ld_out;
    volatile uint16_t *vcvt    = (volatile uint16_t *)p->vcvt_out;
    int errors = 0, reported = 0;

    for (int i = 0; i < N_OUT32; i++)
        out32[i] = SENTINEL32;
    for (int i = 0; i < N_LD; i++)
        ld_out[i] = SENTINEL16;
    for (int i = 0; i < N_CVT; i++)
        vcvt[i] = SENTINEL16;

    const int rc = run_task(FP_PROBE_SPATZ_TASK, p);
    if (rc != 0) {
        printf("[CV32 (%d)] %s: task exit code 0x%x%s\n", HID, run, rc,
               (rc & 0x100) ? " (Spatz exception)" : "");
        return 1;
    }

    for (int i = 0; i < N_OUT32; i++)
        if (out32[i] != OUT32_EXP[i])
            errors += report(run, &reported, OUT32_NAME[i], out32[i], OUT32_EXP[i]);
    for (int i = 0; i < N_LD; i++)
        if (ld_out[i] != LD_IN[i])
            errors += report(run, &reported, "flh+fsh round trip", ld_out[i], LD_IN[i]);
    for (int i = 0; i < N_CVT; i++)
        if (vcvt[i] != VCVT_EXP[i])
            errors += report(run, &reported, "vfncvt.f.f.w", vcvt[i], VCVT_EXP[i]);

    if (reported > MAX_REPORT)
        printf("[CV32 (%d)] %s: ... %d more mismatches\n", HID, run, reported - MAX_REPORT);
    printf("[CV32 (%d)] %s: %d/%d results wrong - %s\n", HID, run, errors,
           N_OUT32 + N_LD + N_CVT, errors ? "FAILED" : "SUCCESS");
    return errors;
}

static void *copy_in(const void *src, uint32_t bytes)
{
    uint8_t *dst = l1_alloc(bytes);
    for (uint32_t i = 0; i < bytes; i++)
        dst[i] = ((const uint8_t *)src)[i];
    return dst;
}

int main(void)
{
    int errors = 0;

    if (HID == 0)
        printf("\n########## FP_PROBE_SPATZ on %d Tiles ##########\n\n", NUM_HARTS);

    l1_alloc_init();
    fp_probe_params_t *p = l1_alloc(sizeof(fp_probe_params_t));
    p->cmp_a    = (uintptr_t)copy_in(CMP_A, sizeof(CMP_A));
    p->cmp_b    = (uintptr_t)copy_in(CMP_B, sizeof(CMP_B));
    p->ld_in    = (uintptr_t)copy_in(LD_IN, sizeof(LD_IN));
    p->ld_out   = (uintptr_t)l1_alloc(N_LD * sizeof(uint16_t));
    p->cvt_in   = (uintptr_t)copy_in(CVT_IN, sizeof(CVT_IN));
    p->vcvt_out = (uintptr_t)l1_alloc(N_CVT * sizeof(uint16_t));
    p->fma_in   = (uintptr_t)copy_in(FMA_IN, sizeof(FMA_IN));
    p->rsq_in   = (uintptr_t)copy_in(RSQ_IN, sizeof(RSQ_IN));
    p->out32    = (uintptr_t)l1_alloc(N_OUT32 * sizeof(uint32_t));

    kt_spatz_init((uint32_t)&_spatz_binary_start);

    errors += probe("first task", p);

    /* A task that leaves frm = RDN and the inexact flag set, as floor does; the next probe must
       still find RNE and clear flags */
    const int rc = run_task(FP_PROBE_DIRTY_SPATZ_TASK, p);
    if (rc != 0) {
        printf("[CV32 (%d)] dirty task: exit code 0x%x\n", HID, rc);
        errors++;
    }
    errors += probe("after a task that set RDN", p);

    spatz_clk_dis();
    printf("[CV32 (%d)] Test %s\n", HID, errors ? "FAILED" : "SUCCESS");
    if (HID == 0)
        printf("\n##########################################################################\n\n");
    return errors ? -1 : 0;
}
