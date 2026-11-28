// gs_covariance3D -- PULP cluster math of stage 4.
//   s' = s + s                                  3 fadd
//   R / 2, diagonal                             5 fnmsub
//   R / 2, off-diagonal: r*q, then x y -+ r z   3 fmul + 6 fmadd / fmsub
//   M = (R / 2) diag(s')                        9 fmul
//   cov_ij = M_i . M_j, 6 chains interleaving   6 fmul + 12 fmadd
// 4 FPUs for 8 cores, 44 / 4 = 11 cycles per Gaussian is the floor of this loop

#ifndef GS_S4_PULP_MATH_H_
#define GS_S4_PULP_MATH_H_

#include <stdint.h>
#include "gs_s4_params.h"

#define NB_CORES (8)

static __attribute__((noinline)) void gs_s4_cov_loop(uint32_t N, uint32_t S, const float *in, float *out, uint32_t cid)
{
    uint32_t half;
    __asm__("li %0, %1" : "=r"(half) : "i"(GS_S4_HALF_BITS));

    const float *pi = in + cid;
    const float *pend = in + N;
    float *po = out + cid;
    const uint32_t S4 = S * 4;
    uint32_t tmp;
    float s0, s1, s2, qr, qx, qy, qz, tq;
    float d0, d1, d2, u01, u10, u02, u20, u12, u21;

    if (pi >= pend) {
        return;
    }
    __asm__ volatile(
        "1:\n\t"
        "lw      %[s0], 0(%[pi])\n\t"                   // scale_x
        "add     %[tp], %[pi], %[S4]\n\t"
        "lw      %[s1], 0(%[tp])\n\t"                   // scale_y
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[s2], 0(%[tp])\n\t"                   // scale_z
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[qr], 0(%[tp])\n\t"                   // q real part
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[qx], 0(%[tp])\n\t"                   // q_x
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[qy], 0(%[tp])\n\t"                   // q_y
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[qz], 0(%[tp])\n\t"                   // q_z

        // R00 = 1 - 2(yy+zz) = 2(0.5 - yy - zz)
        // R01 = 2(xy - wz) = 2*(xy - wz)
        // ......
        // multiply with 2 at the end to save registers during this flow
        // R / 2, diagonal (0.5 - zz is shared by d0 and d1)
        "fnmsub.s %[d1], %[qz], %[qz], %[hf]\n\t"       // 0.5 - zz
        "fnmsub.s %[d2], %[qx], %[qx], %[hf]\n\t"       // 0.5 - xx
        "fmul.s  %[tq], %[qr], %[qz]\n\t"               // rz
        "fadd.s  %[s0], %[s0], %[s0]\n\t"               // sx' = 2sx
        "fnmsub.s %[d0], %[qy], %[qy], %[d1]\n\t"       // d0 = 0.5 - zz - yy = R00/2
        "fnmsub.s %[d1], %[qx], %[qx], %[d1]\n\t"       // d1 = 0.5 - zz - xx = R11/2
        "fnmsub.s %[d2], %[qy], %[qy], %[d2]\n\t"       // d2 = 0.5 - xx - yy = R22/2
        "fadd.s  %[s1], %[s1], %[s1]\n\t"               // sy' = 2sy

        // R / 2, off-diagonal
        "fmsub.s %[u01], %[qx], %[qy], %[tq]\n\t"
        "fmadd.s %[u10], %[qx], %[qy], %[tq]\n\t"
        "fmul.s  %[tq], %[qr], %[qy]\n\t"
        "fadd.s  %[s2], %[s2], %[s2]\n\t"
        "fmadd.s %[u02], %[qx], %[qz], %[tq]\n\t"
        "fmsub.s %[u20], %[qx], %[qz], %[tq]\n\t"
        "fmul.s  %[tq], %[qr], %[qx]\n\t"
        "fmul.s  %[d0], %[d0], %[s0]\n\t"               // M00 = (0.5 - zz - yy) * 2sx
        "fmsub.s %[u12], %[qy], %[qz], %[tq]\n\t"
        "fmadd.s %[u21], %[qy], %[qz], %[tq]\n\t"
        "fmul.s  %[u10], %[u10], %[s0]\n\t"
        "fmul.s  %[u20], %[u20], %[s0]\n\t"
        "fmul.s  %[u01], %[u01], %[s1]\n\t"
        "fmul.s  %[d1], %[d1], %[s1]\n\t"               // M11 = (0.5 - zz - xx) * 2sy
        "fmul.s  %[u21], %[u21], %[s1]\n\t"
        "fmul.s  %[u02], %[u02], %[s2]\n\t"
        "fmul.s  %[u12], %[u12], %[s2]\n\t"
        "fmul.s  %[d2], %[d2], %[s2]\n\t"               // M22 = (0.5 - xx - yy) * 2sz
        // cov3D: rows M0 = (d0 u01 u02), M1 = (u10 d1 u12), M2 = (u20 u21 d2)
        "fmul.s  %[qr], %[d0], %[d0]\n\t"               // cov00
        "fmul.s  %[qx], %[d0], %[u10]\n\t"              // cov01
        "fmul.s  %[qy], %[d0], %[u20]\n\t"              // cov02
        "fmul.s  %[qz], %[u10], %[u10]\n\t"             // cov11
        "fmul.s  %[tq], %[u10], %[u20]\n\t"             // cov12
        "fmul.s  %[s0], %[u20], %[u20]\n\t"             // cov22
        "fmadd.s %[qr], %[u01], %[u01], %[qr]\n\t"
        "fmadd.s %[qx], %[u01], %[d1], %[qx]\n\t"
        "fmadd.s %[qy], %[u01], %[u21], %[qy]\n\t"
        "fmadd.s %[qz], %[d1], %[d1], %[qz]\n\t"
        "fmadd.s %[tq], %[d1], %[u21], %[tq]\n\t"
        "fmadd.s %[s0], %[u21], %[u21], %[s0]\n\t"
        "fmadd.s %[qr], %[u02], %[u02], %[qr]\n\t"
        "fmadd.s %[qx], %[u02], %[u12], %[qx]\n\t"
        "fmadd.s %[qy], %[u02], %[d2], %[qy]\n\t"
        "fmadd.s %[qz], %[u12], %[u12], %[qz]\n\t"
        "fmadd.s %[tq], %[u12], %[d2], %[tq]\n\t"
        "fmadd.s %[s0], %[d2], %[d2], %[s0]\n\t"
        "sw      %[qr], 0(%[po])\n\t"                   // out row 0: cov00
        "add     %[tp], %[po], %[S4]\n\t"
        "sw      %[qx], 0(%[tp])\n\t"                   // cov01
        "add     %[tp], %[tp], %[S4]\n\t"
        "sw      %[qy], 0(%[tp])\n\t"                   // cov02
        "add     %[tp], %[tp], %[S4]\n\t"
        "sw      %[qz], 0(%[tp])\n\t"                   // cov11
        "add     %[tp], %[tp], %[S4]\n\t"
        "sw      %[tq], 0(%[tp])\n\t"                   // cov12
        "add     %[tp], %[tp], %[S4]\n\t"
        "sw      %[s0], 0(%[tp])\n\t"                   // cov22
        "addi    %[pi], %[pi], %[st]\n\t"               // next column of this core
        "addi    %[po], %[po], %[st]\n\t"
        "bltu    %[pi], %[pend], 1b"
        : [pi] "+&r"(pi), [po] "+&r"(po), [tp] "=&r"(tmp),
          [s0] "=&r"(s0), [s1] "=&r"(s1), [s2] "=&r"(s2),
          [qr] "=&r"(qr), [qx] "=&r"(qx), [qy] "=&r"(qy), [qz] "=&r"(qz), [tq] "=&r"(tq),
          [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2),
          [u01] "=&r"(u01), [u10] "=&r"(u10), [u02] "=&r"(u02), [u20] "=&r"(u20),
          [u12] "=&r"(u12), [u21] "=&r"(u21)
        : [pend] "r"(pend), [S4] "r"(S4), [st] "i"(NB_CORES * 4), [hf] "r"(half)
        : "memory");
}

#endif

