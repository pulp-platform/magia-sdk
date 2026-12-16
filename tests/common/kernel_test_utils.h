// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/*
 * Shared harness for the kernels/<op>/fp16/spatz tests.
 *
 * Every one of those kernels splits one dimension over the tiles and writes
 * only its own share of the output, at global indices. Rather than duplicating
 * each kernel's shard arithmetic in its test, every tile gets a private output
 * buffer pre-filled with FP16 NaN: whatever is no longer NaN afterwards is
 * exactly what this tile wrote, and only that is compared against the golden
 * model. Each tile also reports how many elements it wrote, so that summing
 * those counts over the tiles shows whether the tiles together covered the
 * whole tensor - a kernel that silently drops a remainder shard shows up there.
 */

#ifndef KERNEL_TEST_UTILS_H_
#define KERNEL_TEST_UTILS_H_

#include <stdbool.h>
#include <stdint.h>

#include "tile.h"

#include "eventunit.h"

/* FP16 quiet NaN. None of these kernels can produce NaN from the generated
 * inputs, so it doubles as "this element was never written". */
#define KT_UNWRITTEN  (0x7E00u)

/* Mismatching elements printed per tile before the report is truncated */
#define KT_MAX_REPORT (8)

/* Single-case builds. add_cv32_case_variants() (cmake/spatz_helpers.cmake) also builds
 * <test>_case<i> with KT_ONLY_CASE=i, which runs only case i, so that the RTL CI can give every
 * case its own job and time budget. A test guards each case with KT_CASE_ENABLED(i), counting
 * from 0 in the order the full test runs them. The condition is a compile-time constant, so a
 * single-case build drops the other cases' data too. */
#ifdef KT_ONLY_CASE
#define KT_CASE_ENABLED(i) ((i) == (KT_ONLY_CASE))
#else
#define KT_CASE_ENABLED(i) (1)
#endif

static inline uint16_t kt_bits(float16 x)
{
    uint16_t bits;

    __builtin_memcpy(&bits, &x, sizeof(bits));

    return bits;
}

static inline float16 kt_from_bits(uint16_t bits)
{
    float16 x;

    __builtin_memcpy(&x, &bits, sizeof(bits));

    return x;
}

/* NaN or (+/-)Inf: exponent all ones */
static inline bool kt_is_invalid(uint16_t x)
{
    return (x & 0x7C00) == 0x7C00;
}

/* FP16 bits reordered into a monotonic integer, so that the distance between
 * two of them is the number of representable values in between (1 ULP each) */
static inline int32_t kt_ordered(uint16_t x)
{
    int32_t i = (int32_t)x;

    return (i & 0x8000) ? (0x8000 - (i & 0x7FFF)) : (i + 0x8000);
}

static inline void kt_mark_unwritten(float16 *buf, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
        buf[i] = kt_from_bits(KT_UNWRITTEN);
}

/*
 * Compares the elements this tile wrote against the golden model.
 *
 * ulp_toll is 0 for kernels that must be bit-exact (element-wise ops, max,
 * data movement, and reductions whose golden model accumulates in the same
 * order) and a small budget for the ones going through an approximated
 * exp/rsqrt or a different accumulation order.
 *
 * Returns true if every written element is within tolerance. Writing nothing
 * is not a failure per se - with more tiles than shards some tiles get no
 * work - but it is reported so the coverage sum can be checked.
 */
static inline bool
kt_check(const float16 *result, const float16 *golden, uint32_t len, int32_t ulp_toll)
{
    uint32_t written;
    uint32_t errors;
    int32_t ulp_max;
    int32_t ulp_avg;
    int32_t ulp_sum;

    written = 0;
    errors  = 0;
    ulp_max = 0;
    ulp_sum = 0;

    for (uint32_t i = 0; i < len; i++) {
        uint16_t res = kt_bits(result[i]);
        uint16_t exp;
        int32_t ulp;

        if (res == KT_UNWRITTEN)
            continue;

        written++;
        exp = kt_bits(golden[i]);

        /* A NaN/Inf on either side is a failure, not a distance */
        if (kt_is_invalid(exp) || kt_is_invalid(res)) {
            errors++;
            if (errors <= KT_MAX_REPORT)
                printf("[CV32 (%d)] Invalid FP16 at index %d\t-\texpected: %x\t-\tcomputed: %x\n",
                       get_hartid(),
                       i,
                       exp,
                       res);
            continue;
        }

        ulp = kt_ordered(exp) - kt_ordered(res);
        if (ulp < 0)
            ulp = -ulp;

        ulp_sum += ulp;
        if (ulp > ulp_max)
            ulp_max = ulp;

        if (ulp > ulp_toll) {
            errors++;
            if (errors <= KT_MAX_REPORT)
                printf("[CV32 (%d)] Mismatch at index %d\t-\texpected: %x\t-\tcomputed: %x\t-\t"
                       "ulp: %d\n",
                       get_hartid(),
                       i,
                       exp,
                       res,
                       ulp);
        }
    }

    if (errors > KT_MAX_REPORT)
        printf("[CV32 (%d)] ... %d more bad elements\n", get_hartid(), errors - KT_MAX_REPORT);

    ulp_avg = written ? (ulp_sum / (int32_t)written) : 0;

    /* Parsed by the run script to check the tiles covered the whole output */
    printf("[CV32 (%d)] wrote %d/%d - errors %d - ulp max %d avg %d - toll %d\n",
           get_hartid(),
           written,
           len,
           errors,
           ulp_max,
           ulp_avg,
           ulp_toll);

    return errors == 0;
}

/* Brings up the event unit and Spatz. The kernels expect this to have been
 * done by the application: they only run the task and wait for it. */
static uint32_t kt_spatz_base = 1; /* .data, not .bss (see kt_spatz_state) */

static inline void kt_spatz_init(uint32_t spatz_binary_start)
{
    kt_spatz_base = spatz_binary_start;

    eu_init();

    spatz_init(spatz_binary_start);
}

/*
 * Per-case harness: kt_case_begin() / kt_case_end() around each kernel call.
 *
 * The kernels print a Spatz exception but return nothing, so a trapped task
 * would leave the output unwritten and kt_check() would pass ("wrote 0").
 * kt_case_end() therefore reads the exit code itself. On an exception
 * spatz_crt0.S writes 0x100 | mcause to SPATZ_RETURN, the faulting PC to
 * SPATZ_DATA, and halts Spatz for good: any later offload on this tile would
 * wait forever, so the remaining cases are skipped instead of hanging the run.
 */
/* Set to KT_HALTED by kt_case_end(). The non-zero initializer keeps it in .data, since crt0
 * clears .bss from hart 0 only, while the other tiles already run. */
#define KT_HALTED (0x48A17EDu)
static uint32_t kt_spatz_state[NUM_HARTS] = {1};

static inline const char *kt_mcause_name(uint32_t mcause)
{
    switch (mcause) {
        case 0: return "instruction address misaligned";
        case 1: return "instruction access fault";
        case 2: return "illegal instruction";
        case 4: return "load address misaligned";
        case 5: return "load access fault";
        case 6: return "store address misaligned";
        case 7: return "store access fault";
        default: return "other";
    }
}

/* Prints the start marker (so a log shows which case a hang or crash is in).
 * Returns false, after saying so, if an earlier case left Spatz halted. */
static inline bool kt_case_begin(const char *name)
{
    uint32_t hid = get_hartid();

    if (kt_spatz_state[hid] == KT_HALTED) {
        printf("[CV32 (%d)] case %s: SKIPPED (Spatz halted by an earlier exception)\n", hid, name);
        return false;
    }
    printf("[CV32 (%d)] case %s: start\n", hid, name);

    return true;
}

/* Checks the Spatz exit code and the output, prints the case verdict. */
static inline bool kt_case_end(const char *name,
                               const float16 *result,
                               const float16 *golden,
                               uint32_t len,
                               int32_t ulp_toll)
{
    uint32_t hid  = get_hartid();
    uint32_t code = spatz_get_exit_code();
    bool ok       = true;

    if (code & 0x100) {
        uint32_t mepc = mmio32(SPATZ_DATA);

        /* The task's .dump (build/bin/<target>/<test>/spatz_task/) is linked at 0 */
        printf("[CV32 (%d)] case %s: Spatz EXCEPTION mcause %d (%s) at mepc 0x%x "
               "(0x%x in the spatz_task .dump)\n",
               hid,
               name,
               code & 0xFF,
               kt_mcause_name(code & 0xFF),
               mepc,
               mepc - kt_spatz_base);
        kt_spatz_state[hid] = KT_HALTED;
        ok                  = false;
    } else if (code != 0) {
        printf("[CV32 (%d)] case %s: Spatz exit code 0x%x\n", hid, name, code);
        ok = false;
    }

    ok &= kt_check(result, golden, len, ulp_toll);
    printf("[CV32 (%d)] %s %s\n", hid, name, ok ? "SUCCESS" : "FAILED");

    return ok;
}

#endif /* KERNEL_TEST_UTILS_H_ */
