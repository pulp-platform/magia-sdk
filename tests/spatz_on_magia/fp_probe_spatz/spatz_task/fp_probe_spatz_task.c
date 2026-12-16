// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

/* Spatz FP probe: runs single FP instructions and leaves their raw results in L1 for the CV32 to
 * check (see test_data/generator.py for what each section is for). Every probed instruction is
 * written out in inline asm, so that the compiler can neither pick another one nor fold it. */

#include "tile.h"
#include "data.h"
#include "fp_probe_params.h"
#include "utils/spatz_recip.h"

static inline _Float16 ld16(const uint16_t *p)
{
    _Float16 h;
    asm volatile("flh %0, 0(%1)" : "=f"(h) : "r"(p) : "memory");
    return h;
}

static inline float ld32(const uint32_t *p)
{
    float f;
    asm volatile("flw %0, 0(%1)" : "=f"(f) : "r"(p) : "memory");
    return f;
}

/* LOW16: fmv.x.h has to sign-extend bit 15 into the upper bits, but the magia_v4 GVSoC model
 * returns them as the register holds them (all ones after flh's NaN-boxing), so the LD and CVT
 * sections compare the low 16 bits only: those are what they test. */

static inline uint32_t bits32(float f)
{
    uint32_t u;
    asm volatile("fmv.x.w %0, %1" : "=r"(u) : "f"(f));
    return u;
}

/* The rounding mode and the exception flags exactly as the task found them */
static inline void probe_csr(volatile uint32_t *out)
{
    uint32_t frm, fflags;

    asm volatile("frrm %0" : "=r"(frm));
    asm volatile("frflags %0" : "=r"(fflags));
    out[0] = frm;
    out[1] = fflags;
}

static void probe_cmp(const fp_probe_params_t *p, volatile uint32_t *out)
{
    const uint16_t *a = (const uint16_t *)p->cmp_a;
    const uint16_t *b = (const uint16_t *)p->cmp_b;
    _Float16 zero;

    for (int i = 0; i < N_CMP; i++) {
        const _Float16 x = ld16(&a[i]);
        const _Float16 y = ld16(&b[i]);
        uint32_t eq, lt, le;

        asm volatile("feq.h %0, %1, %2" : "=r"(eq) : "f"(x), "f"(y));
        asm volatile("flt.h %0, %1, %2" : "=r"(lt) : "f"(x), "f"(y));
        asm volatile("fle.h %0, %1, %2" : "=r"(le) : "f"(x), "f"(y));
        out[OFF_CMP + i] = eq | (lt << 1) | (le << 2);
    }

    /* gemm's `alpha != 0.0f`: the zero comes from fmv.h.x, the value from flh */
    asm volatile("fmv.h.x %0, zero" : "=f"(zero));
    for (int i = 0; i < N_CMP; i++) {
        const _Float16 x = ld16(&a[i]);
        uint32_t eq;

        asm volatile("feq.h %0, %1, %2" : "=r"(eq) : "f"(x), "f"(zero));
        out[OFF_CMPZ + i] = eq;
    }
}

static void probe_ld(const fp_probe_params_t *p, volatile uint32_t *out)
{
    const uint16_t *src = (const uint16_t *)p->ld_in;
    uint16_t *dst       = (uint16_t *)p->ld_out;

    for (int i = 0; i < N_LD; i++) {
        const _Float16 h = ld16(&src[i]);
        uint32_t u;

        asm volatile("fsh %0, 0(%1)" ::"f"(h), "r"(&dst[i]) : "memory");
        asm volatile("fmv.x.h %0, %1" : "=r"(u) : "f"(h));
        out[OFF_LD + i] = u & 0xFFFFu; /* LOW16 */
    }
}

static void probe_cvt(const fp_probe_params_t *p, volatile uint32_t *out)
{
    const uint32_t *src = (const uint32_t *)p->cvt_in;
    size_t vl;

    /* Scalar: fcvt.h.s without a rounding-mode operand rounds with frm */
    for (int i = 0; i < N_CVT; i++) {
        const float f = ld32(&src[i]);
        _Float16 h;
        uint32_t u;

        asm volatile("fcvt.h.s %0, %1" : "=f"(h) : "f"(f));
        asm volatile("fmv.x.h %0, %1" : "=r"(u) : "f"(h));
        out[OFF_CVT + i] = u & 0xFFFFu;
    }

    /* Vector: the same values through vfncvt.f.f.w (reducesum's final rounding). N_CVT fits one
       e16/m1 register (16 elements at VLEN 256); the FP32 source takes the group v2-v3. */
    asm volatile("vsetvli %0, %1, e16, m1, ta, ma" : "=r"(vl) : "r"(N_CVT));
    asm volatile("vle32.v v2, (%0)" ::"r"(src) : "memory");
    asm volatile("vfncvt.f.f.w v1, v2");
    asm volatile("vse16.v v1, (%0)" SPATZ_VST_FENCE ::"r"(p->vcvt_out) : "memory");
}

static void probe_fma(const fp_probe_params_t *p, volatile uint32_t *out)
{
    const uint32_t *in = (const uint32_t *)p->fma_in;

    for (int i = 0; i < N_FMA; i++) {
        const float a = ld32(&in[3 * i]);
        const float b = ld32(&in[3 * i + 1]);
        const float c = ld32(&in[3 * i + 2]);
        float r;

        asm volatile("fmadd.s %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c));
        out[OFF_FMA + i] = bits32(r);
        asm volatile("fnmsub.s %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c));
        out[OFF_FMA + N_FMA + i] = bits32(r);
    }
}

static void probe_rsq(const fp_probe_params_t *p, volatile uint32_t *out)
{
    const uint32_t *in = (const uint32_t *)p->rsq_in;
    const uint32_t eps_bits = RSQ_EPS_BITS;
    float eps;

    asm volatile("fmv.w.x %0, %1" : "=f"(eps) : "r"(eps_bits));
    for (int i = 0; i < N_RSQ; i++) {
        const float x = ld32(&in[i]);
        float s;

        out[OFF_RSQ + i]         = bits32(spatz_recip_f32(x));
        out[OFF_RSQ + N_RSQ + i] = bits32(spatz_sqrt_f32(x));
        asm volatile("fadd.s %0, %1, %2" : "=f"(s) : "f"(x), "f"(eps));
        out[OFF_RSQ + 2 * N_RSQ + i] = bits32(spatz_recip_f32(spatz_sqrt_f32(s)));
    }
}

int fp_probe_spatz_task(void)
{
    const fp_probe_params_t *p = (const fp_probe_params_t *)mmio32(SPATZ_DATA);
    volatile uint32_t *out     = (volatile uint32_t *)p->out32;

    probe_csr(&out[OFF_CSR]); /* first, before any FP instruction can set a flag */
    probe_cmp(p, out);
    probe_ld(p, out);
    probe_cvt(p, out);
    probe_fma(p, out);
    probe_rsq(p, out);
    return 0;
}

/* Leaves frm and fflags the way floor_fp16_spatz_task leaves them (RDN, and inexact set by an
 * inexact operation), so that a probe run after it shows whether the dispatcher resets fcsr */
int fp_probe_dirty_spatz_task(void)
{
    const uint32_t third_bits = 0x3EAAAAABu; /* 1/3 */
    float x, y;

    asm volatile("fsrmi 2");                  /* RDN */
    asm volatile("fmv.w.x %0, %1" : "=f"(x) : "r"(third_bits));
    asm volatile("fmul.s %0, %1, %1" : "=f"(y) : "f"(x)); /* inexact */
    (void)y;
    return 0;
}
