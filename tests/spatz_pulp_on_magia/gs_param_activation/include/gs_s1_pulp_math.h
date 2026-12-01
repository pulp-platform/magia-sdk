// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// gs_stage1_activation_stream -- PULP cluster math of stage 1.
//
// exp(x), every lane:
//   k = round(x / ln2)                    fmul + fcvt.w.s rmm
//   r = x - k*ln2_hi - k*ln2_lo           2 x fnmsub
//   p = degree-5 minimax Horner on r      5 x fmadd (c0 = 1, max err ~2.5 ulp)
//   e = p * 2^k                           ((k + 127) << 23) used as a float
//
// Input contract:
//   * every raw scale and raw opacity is finite with |x| < 87, so that
//     k is in [-126, 126] and 2^k is a normal number -- trained models
//     have raw log-scales and opacity logits of order 10;
//   * N (Gaussians given to the PULP cluster) is a multiple of 32, so every
//     loop runs on whole blocks -- with the default N = 2048 - 512 = 1536.
//
// Constants (fp32):
//   0x3FB8AA3B 1/ln2   0x3F318000 ln2_hi   0xB95E8083 ln2_lo
//   c5 0x3C07D419  c4 0x3D2B9D2A  c3 0x3E2AAD35  c2 0x3EFFFEE3  c1 0x3F7FFFFB  c0 0x3F800000
//
// Structure of one core's share of a chunk (gs_s1_act_core):
//   loop A  exp over the 3 raw-scale rows, 4 elements per core per iteration
//   loop B  quaternion normalisation (fsqrt.s, fdiv.s), 2 Gaussians per iteration
//   loop C  sigmoid = num / (1 + exp(-|v|)), num = v < 0 ? e : 1, 2 Gaussians
// (consecutive words -> diff L1 banks).

#ifndef GS_S1_PULP_MATH_H_
#define GS_S1_PULP_MATH_H_

#include <stdint.h>

// ==========================================================================
// exp building blocks (constants passed in registers)
// ==========================================================================

typedef struct {        // exp constants, register resident
    float inv_ln2, ln2_hi, ln2_lo, c5, c4, c3, c2, c1, one;      // one == c0
} gs_s1_exp_c;

// one asm block, no inputs, not volatile: try to save a few cycles
#define GS_S1_EXP_CONSTS(C)                                                   \
    __asm__("li %0, 0x3FB8AA3B\n\t" "li %1, 0x3F318000\n\t"                   \
            "li %2, 0xB95E8083\n\t" "li %3, 0x3C07D419\n\t"                   \
            "li %4, 0x3D2B9D2A\n\t" "li %5, 0x3E2AAD35\n\t"                   \
            "li %6, 0x3EFFFEE3\n\t" "li %7, 0x3F7FFFFB\n\t"                   \
            "li %8, 0x3F800000"                                               \
            : "=r"((C).inv_ln2), "=r"((C).ln2_hi), "=r"((C).ln2_lo),          \
              "=r"((C).c5), "=r"((C).c4), "=r"((C).c3), "=r"((C).c2),         \
              "=r"((C).c1), "=r"((C).one))

// range reduction, 2 lanes: k = round(x/ln2), r = x - k*ln2 (hi/lo)
#define GS_S1_RR2(KA, KB, RA, RB, XA, XB, C) do {                                 \
    float _fa, _fb;                                                               \
    __asm__("fmul.s   %[ra], %[xa], %[il]\n\t"                                    \
            "fmul.s   %[rb], %[xb], %[il]\n\t"                                    \
            "fcvt.w.s %[ka], %[ra], rmm\n\t"                                      \
            "fcvt.w.s %[kb], %[rb], rmm\n\t"                                      \
            "fcvt.s.w %[fa], %[ka]\n\t"                                           \
            "fcvt.s.w %[fb], %[kb]\n\t"                                           \
            "fnmsub.s %[ra], %[fa], %[hi], %[xa]\n\t"                             \
            "fnmsub.s %[rb], %[fb], %[hi], %[xb]\n\t"                             \
            "fnmsub.s %[ra], %[fa], %[lo], %[ra]\n\t"                             \
            "fnmsub.s %[rb], %[fb], %[lo], %[rb]"                                 \
            : [ka] "=&r"(KA), [kb] "=&r"(KB), [ra] "=&r"(RA), [rb] "=&r"(RB),     \
              [fa] "=&r"(_fa), [fb] "=&r"(_fb)                                    \
            : [xa] "r"(XA), [xb] "r"(XB),                                         \
              [il] "r"((C).inv_ln2), [hi] "r"((C).ln2_hi), [lo] "r"((C).ln2_lo)); \
} while (0)

// degree-5 Horner, 4 independent chains interleaved
#define GS_S1_POLY4(P0, P1, P2, P3, R0, R1, R2, R3, C)                         \
    __asm__("fmadd.s %[p0], %[c5], %[r0], %[c4]\n\t"                           \
            "fmadd.s %[p1], %[c5], %[r1], %[c4]\n\t"                           \
            "fmadd.s %[p2], %[c5], %[r2], %[c4]\n\t"                           \
            "fmadd.s %[p3], %[c5], %[r3], %[c4]\n\t"                           \
            "fmadd.s %[p0], %[p0], %[r0], %[c3]\n\t"                           \
            "fmadd.s %[p1], %[p1], %[r1], %[c3]\n\t"                           \
            "fmadd.s %[p2], %[p2], %[r2], %[c3]\n\t"                           \
            "fmadd.s %[p3], %[p3], %[r3], %[c3]\n\t"                           \
            "fmadd.s %[p0], %[p0], %[r0], %[c2]\n\t"                           \
            "fmadd.s %[p1], %[p1], %[r1], %[c2]\n\t"                           \
            "fmadd.s %[p2], %[p2], %[r2], %[c2]\n\t"                           \
            "fmadd.s %[p3], %[p3], %[r3], %[c2]\n\t"                           \
            "fmadd.s %[p0], %[p0], %[r0], %[c1]\n\t"                           \
            "fmadd.s %[p1], %[p1], %[r1], %[c1]\n\t"                           \
            "fmadd.s %[p2], %[p2], %[r2], %[c1]\n\t"                           \
            "fmadd.s %[p3], %[p3], %[r3], %[c1]\n\t"                           \
            "fmadd.s %[p0], %[p0], %[r0], %[c0]\n\t"                           \
            "fmadd.s %[p1], %[p1], %[r1], %[c0]\n\t"                           \
            "fmadd.s %[p2], %[p2], %[r2], %[c0]\n\t"                           \
            "fmadd.s %[p3], %[p3], %[r3], %[c0]"                               \
            : [p0] "=&r"(P0), [p1] "=&r"(P1), [p2] "=&r"(P2), [p3] "=&r"(P3)   \
            : [r0] "r"(R0), [r1] "r"(R1), [r2] "r"(R2), [r3] "r"(R3),          \
              [c5] "r"((C).c5), [c4] "r"((C).c4), [c3] "r"((C).c3),            \
              [c2] "r"((C).c2), [c1] "r"((C).c1), [c0] "r"((C).one))

// degree-5 Horner, 2 chains interleaved
#define GS_S1_POLY2(PA, PB, RA, RB, C)                                         \
    __asm__("fmadd.s %[pa], %[c5], %[ra], %[c4]\n\t"                           \
            "fmadd.s %[pb], %[c5], %[rb], %[c4]\n\t"                           \
            "fmadd.s %[pa], %[pa], %[ra], %[c3]\n\t"                           \
            "fmadd.s %[pb], %[pb], %[rb], %[c3]\n\t"                           \
            "fmadd.s %[pa], %[pa], %[ra], %[c2]\n\t"                           \
            "fmadd.s %[pb], %[pb], %[rb], %[c2]\n\t"                           \
            "fmadd.s %[pa], %[pa], %[ra], %[c1]\n\t"                           \
            "fmadd.s %[pb], %[pb], %[rb], %[c1]\n\t"                           \
            "fmadd.s %[pa], %[pa], %[ra], %[c0]\n\t"                           \
            "fmadd.s %[pb], %[pb], %[rb], %[c0]"                               \
            : [pa] "=&r"(PA), [pb] "=&r"(PB)                                   \
            : [ra] "r"(RA), [rb] "r"(RB),                                      \
              [c5] "r"((C).c5), [c4] "r"((C).c4), [c3] "r"((C).c3),            \
              [c2] "r"((C).c2), [c1] "r"((C).c1), [c0] "r"((C).one))

// scale by 2^k (k in [-126, 126] by the input contract): o = p * ((k+127)<<23)
// k is consumed (overwritten)
#define GS_S1_SCALE2(OA, OB, PA, PB, KA, KB)                                   \
    __asm__("addi   %[ka], %[ka], 127\n\t"                                     \
            "addi   %[kb], %[kb], 127\n\t"                                     \
            "slli   %[ka], %[ka], 23\n\t"                                      \
            "slli   %[kb], %[kb], 23\n\t"                                      \
            "fmul.s %[oa], %[pa], %[ka]\n\t"                                   \
            "fmul.s %[ob], %[pb], %[kb]"                                       \
            : [oa] "=&r"(OA), [ob] "=&r"(OB), [ka] "+r"(KA), [kb] "+r"(KB)     \
            : [pa] "r"(PA), [pb] "r"(PB))




// ==========================================================================
// Loop A: dst[j] = exp(src[j]) for j in [0, M), core `cid` of 8, M % 32 == 0.
// Blocks of 32 elements, core c takes c, c+8, c+16, c+24 of each.
// ==========================================================================

static __attribute__((noinline)) void gs_s1_exp_array(const float *src, float *dst, uint32_t M, uint32_t cid)
{
    gs_s1_exp_c C;
    GS_S1_EXP_CONSTS(C);
    const float *s = src + cid, *s_end = src + M;
    float *d = dst + cid;
    for (; s < s_end; s += 32, d += 32) {
        const float x0 = s[0], x1 = s[8], x2 = s[16], x3 = s[24];
        int32_t k0, k1, k2, k3;
        float r0, r1, r2, r3, p0, p1, p2, p3, o0, o1, o2, o3;
        GS_S1_RR2(k0, k1, r0, r1, x0, x1, C);
        GS_S1_RR2(k2, k3, r2, r3, x2, x3, C);
        GS_S1_POLY4(p0, p1, p2, p3, r0, r1, r2, r3, C);
        GS_S1_SCALE2(o0, o1, p0, p1, k0, k1);
        GS_S1_SCALE2(o2, o3, p2, p3, k2, k3);
        d[0] = o0;  d[8] = o1;  d[16] = o2;  d[24] = o3;
    }
}

// ==========================================================================
// Loop B: quaternion normalisation, Gaussians ia, ib
//   q / max(|q|, 1e-12), hardware fsqrt.s and fdiv.s
// ========================================================================== */

static inline void gs_s1_quat2(uint32_t ia, uint32_t ib, uint32_t S,
                               const float *rq, float *q, float floor_, float one)
{
    const float wA = rq[0*S + ia], xA = rq[1*S + ia], yA = rq[2*S + ia], zA = rq[3*S + ia];
    const float wB = rq[0*S + ib], xB = rq[1*S + ib], yB = rq[2*S + ib], zB = rq[3*S + ib];
    float nA, nB, iA, iB;
    __asm__("fmul.s   %[nA], %[wA], %[wA]\n\t"
            "fmul.s   %[nB], %[wB], %[wB]\n\t"
            "fmadd.s  %[nA], %[xA], %[xA], %[nA]\n\t"
            "fmadd.s  %[nB], %[xB], %[xB], %[nB]\n\t"
            "fmadd.s  %[nA], %[yA], %[yA], %[nA]\n\t"
            "fmadd.s  %[nB], %[yB], %[yB], %[nB]\n\t"
            "fmadd.s  %[nA], %[zA], %[zA], %[nA]\n\t"
            "fmadd.s  %[nB], %[zB], %[zB], %[nB]\n\t"
            "fsqrt.s  %[nA], %[nA]\n\t"
            "fsqrt.s  %[nB], %[nB]\n\t"
            "fmax.s   %[nA], %[nA], %[fl]\n\t"
            "fmax.s   %[nB], %[nB], %[fl]\n\t"
            "fdiv.s   %[iA], %[one], %[nA]\n\t"
            "fdiv.s   %[iB], %[one], %[nB]"
            : [nA] "=&r"(nA), [nB] "=&r"(nB), [iA] "=&r"(iA), [iB] "=&r"(iB)
            : [wA] "r"(wA), [xA] "r"(xA), [yA] "r"(yA), [zA] "r"(zA),
              [wB] "r"(wB), [xB] "r"(xB), [yB] "r"(yB), [zB] "r"(zB),
              [fl] "r"(floor_), [one] "r"(one));
    float a0, a1, b0, b1;
    __asm__("fmul.s %0, %4, %6\n\t"
            "fmul.s %1, %5, %7\n\t"
            "fmul.s %2, %8, %6\n\t"
            "fmul.s %3, %9, %7"
            : "=&r"(a0), "=&r"(b0), "=&r"(a1), "=&r"(b1)
            : "r"(wA), "r"(wB), "r"(iA), "r"(iB), "r"(xA), "r"(xB));
    q[0*S + ia] = a0;
    q[0*S + ib] = b0;
    q[1*S + ia] = a1;
    q[1*S + ib] = b1;
    __asm__("fmul.s %0, %4, %6\n\t"
            "fmul.s %1, %5, %7\n\t"
            "fmul.s %2, %8, %6\n\t"
            "fmul.s %3, %9, %7"
            : "=&r"(a0), "=&r"(b0), "=&r"(a1), "=&r"(b1)
            : "r"(yA), "r"(yB), "r"(iA), "r"(iB), "r"(zA), "r"(zB));
    q[2*S + ia] = a0;
    q[2*S + ib] = b0;
    q[3*S + ia] = a1;
    q[3*S + ib] = b1;
}

static __attribute__((noinline)) void gs_s1_quat_loop(uint32_t N, uint32_t S, const float *rq, float *q, uint32_t cid)
{
    float floor_, one;
    __asm__("li %0, 0x2B8CBCCC\n\t"        // 1e-12
            "li %1, 0x3F800000"            // 1.0
            : "=r"(floor_), "=r"(one));
    for (uint32_t i = cid; i < N; i += 16)
        gs_s1_quat2(i, i + 8, S, rq, q, floor_, one);
}

// ==========================================================================
// Loop C: opacity = sigmoid(v), Gaussians ia, ib
//   e = exp(-|v|)  (never overflows),  o = num / (1 + e),  num = v < 0 ? e : 1
// ==========================================================================

static inline void gs_s1_sig2(uint32_t ia, uint32_t ib, const float *ro, float *op,
                              const gs_s1_exp_c *Cp)
{
    const gs_s1_exp_c C = *Cp;
    const float vA = ro[ia], vB = ro[ib];
    float nA, nB, eA, eB;
    __asm__("fsgnjx.s %0, %2, %2\n\t"                  // -|v|
            "fsgnjx.s %1, %3, %3\n\t"
            "fsgnjn.s %0, %0, %0\n\t"
            "fsgnjn.s %1, %1, %1"
            : "=&r"(nA), "=&r"(nB) : "r"(vA), "r"(vB));
    int32_t kA, kB;
    float rA, rB, pA, pB;
    GS_S1_RR2(kA, kB, rA, rB, nA, nB, C);
    GS_S1_POLY2(pA, pB, rA, rB, C);
    GS_S1_SCALE2(eA, eB, pA, pB, kA, kB);
    float oA, oB, dA, dB;
    uint32_t mA, mB, uA, uB;
    __asm__("fadd.s   %[dA], %[one], %[eA]\n\t"        // d = 1 + e
            "fadd.s   %[dB], %[one], %[eB]\n\t"
            "flt.s    %[mA], %[vA], zero\n\t"
            "flt.s    %[mB], %[vB], zero\n\t"
            "neg      %[mA], %[mA]\n\t"
            "neg      %[mB], %[mB]\n\t"
            "xor      %[uA], %[eA], %[one]\n\t"
            "xor      %[uB], %[eB], %[one]\n\t"
            "and      %[uA], %[uA], %[mA]\n\t"
            "and      %[uB], %[uB], %[mB]\n\t"
            "xor      %[uA], %[uA], %[one]\n\t"        // num = v<0 ? e : 1
            "xor      %[uB], %[uB], %[one]\n\t"
            "fdiv.s   %[oA], %[uA], %[dA]\n\t"
            "fdiv.s   %[oB], %[uB], %[dB]"
            : [oA] "=&r"(oA), [oB] "=&r"(oB), [dA] "=&r"(dA), [dB] "=&r"(dB),
              [mA] "=&r"(mA), [mB] "=&r"(mB), [uA] "=&r"(uA), [uB] "=&r"(uB)
            : [eA] "r"(eA), [eB] "r"(eB), [vA] "r"(vA), [vB] "r"(vB),
              [one] "r"(C.one));
    op[ia] = oA;
    op[ib] = oB;
}

static __attribute__((noinline)) void gs_s1_sig_loop(uint32_t N, const float *ro, float *op, uint32_t cid)
{
    gs_s1_exp_c C;
    GS_S1_EXP_CONSTS(C);
    for (uint32_t i = cid; i < N; i += 16)
        gs_s1_sig2(i, i + 8, ro, op, &C);
}


static inline void gs_s1_act_core(uint32_t N, uint32_t S,
                                  const float *rs, const float *rq, const float *ro,
                                  float *sc, float *q, float *op, uint32_t cid)
{
    // Loop A: the 3 raw-scale rows, one call per row (row r starts at r * S).
    // PULP has columns [SPATZ, CB) of every row, so N < S and the rows are not
    // contiguous: with the defaults N = 1536, S = 2048.
    for (uint32_t r = 0; r < 3; r++)
        gs_s1_exp_array(rs + r * S, sc + r * S, N, cid);
    gs_s1_quat_loop(N, S, rq, q, cid);   // loop B: rotation
    gs_s1_sig_loop(N, ro, op, cid);      // loop C: opacity
}

#endif

