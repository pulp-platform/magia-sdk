// gs_ndc_transform -- PULP cluster math of stage 3.
#ifndef GS_S3_PULP_MATH_H_
#define GS_S3_PULP_MATH_H_

#include <stdint.h>
#include "gs_s3_params.h"

#define NB_CORES (8)

#if GS_S3_PULP_FDIV
// r = 1 / w with the divider (correctly rounded; one divider for 8 cores)
#define GS_S3_PULP_RCP \
        "fdiv.s  %[ra], %[one], %[wa]\n\t" \
        "fdiv.s  %[rb], %[one], %[wb]\n\t"
#else
// r = 1 / w: magic initial guess, then 3 Newton-Raphson steps (A and B paired)
//   and / sub    : r0 = MAGIC - bits(|w|) ~ 1 / |w|
//   fsgnj        : r0 takes the sign of w
//   3 * {fnmsub : e = 1 - w * r ;  fmadd : r = r + r * e}
#define GS_S3_PULP_RCP                                  \
        "and     %[ra], %[wa], %[mask]\n\t"             \
        "and     %[rb], %[wb], %[mask]\n\t"             \
        "sub     %[ra], %[mg], %[ra]\n\t"               \
        "sub     %[rb], %[mg], %[rb]\n\t"               \
        "fsgnj.s %[ra], %[ra], %[wa]\n\t"               \
        "fsgnj.s %[rb], %[rb], %[wb]\n\t"               \
        "fnmsub.s %[ea], %[wa], %[ra], %[one]\n\t"      \
        "fnmsub.s %[eb], %[wb], %[rb], %[one]\n\t"      \
        "fmadd.s %[ra], %[ra], %[ea], %[ra]\n\t"        \
        "fmadd.s %[rb], %[rb], %[eb], %[rb]\n\t"        \
        "fnmsub.s %[ea], %[wa], %[ra], %[one]\n\t"      \
        "fnmsub.s %[eb], %[wb], %[rb], %[one]\n\t"      \
        "fmadd.s %[ra], %[ra], %[ea], %[ra]\n\t"        \
        "fmadd.s %[rb], %[rb], %[eb], %[rb]\n\t"        \
        "fnmsub.s %[ea], %[wa], %[ra], %[one]\n\t"      \
        "fnmsub.s %[eb], %[wb], %[rb], %[one]\n\t"      \
        "fmadd.s %[ra], %[ra], %[ea], %[ra]\n\t"        \
        "fmadd.s %[rb], %[rb], %[eb], %[rb]\n\t"
        // ra = 1/wa
        // rb = 1/wb
#endif

// perspective division and pixel map of Gaussians [0, N), core cid of 8
static __attribute__((noinline)) void gs_s3_pix_loop(uint32_t N, uint32_t S, const float *in, float *out,
                                                     const volatile gs_s3_params_t *p, uint32_t cid)
{
    const float sx = p->pix[0], cx = p->pix[1], sy = p->pix[2], cy = p->pix[3];
    uint32_t eps, one, magic, mask;
    __asm__("li %0, %1" : "=r"(eps) : "i"(GS_S3_EPS_BITS));
    __asm__("li %0, %1" : "=r"(one) : "i"(GS_S3_ONE_BITS));
    __asm__("li %0, %1" : "=r"(magic) : "i"(GS_S3_RCP_MAGIC));
    __asm__("li %0, %1" : "=r"(mask) : "i"(GS_S3_ABS_MASK));

    const float *pi = in + cid;
    const float *pend = in + N;
    float *po = out + cid;
    const uint32_t S4 = S * 4;
    uint32_t tmp;
    float xa, ya, wa, ra, ea, xb, yb, wb, rb, eb;

    if (pi >= pend) {
        return;
    }
    __asm__ volatile(
        "1:\n\t"
        // hx
        "lw      %[xa], 0(%[pi])\n\t"              // xa = *(pi+0), Zfinx fp -> xreg
        "lw      %[xb], 32(%[pi])\n\t"             // xb = *(pi+32)
        "add     %[tp], %[pi], %[S4]\n\t"          // jump to next row but same col
        // hy
        "lw      %[ya], 0(%[tp])\n\t"              
        "lw      %[yb], 32(%[tp])\n\t"
        "add     %[tp], %[tp], %[S4]\n\t"
        // hw
        "lw      %[wa], 0(%[tp])\n\t"
        "lw      %[wb], 32(%[tp])\n\t"
        // w = hw + eps
        "fadd.s  %[wa], %[wa], %[eps]\n\t"
        "fadd.s  %[wb], %[wb], %[eps]\n\t"
        GS_S3_PULP_RCP
        // ndc x = hx * r
        "fmul.s  %[xa], %[xa], %[ra]\n\t"
        "fmul.s  %[xb], %[xb], %[rb]\n\t"
        // ndc y = hy * r
        "fmul.s  %[ya], %[ya], %[ra]\n\t"
        "fmul.s  %[yb], %[yb], %[rb]\n\t"
        // px = ndc x * sx + cx
        "fmadd.s %[xa], %[xa], %[sx], %[cx]\n\t"
        "fmadd.s %[xb], %[xb], %[sx], %[cx]\n\t"
        // py = ndc y * sy + cy
        "fmadd.s %[ya], %[ya], %[sy], %[cy]\n\t"
        "fmadd.s %[yb], %[yb], %[sy], %[cy]\n\t"
        // out row 0 (px)
        "sw      %[xa], 0(%[po])\n\t"
        "sw      %[xb], 32(%[po])\n\t"
        "add     %[tp], %[po], %[S4]\n\t"
        // out row 1 (py)
        "sw      %[ya], 0(%[tp])\n\t"
        "sw      %[yb], 32(%[tp])\n\t"
        "addi    %[pi], %[pi], %[st]\n\t"          // next 2 columns of this core
        "addi    %[po], %[po], %[st]\n\t"
        "bltu    %[pi], %[pend], 1b"
        : [pi] "+&r"(pi), [po] "+&r"(po), [tp] "=&r"(tmp),
          [xa] "=&r"(xa), [ya] "=&r"(ya), [wa] "=&r"(wa), [ra] "=&r"(ra), [ea] "=&r"(ea),
          [xb] "=&r"(xb), [yb] "=&r"(yb), [wb] "=&r"(wb), [rb] "=&r"(rb), [eb] "=&r"(eb)
        : [pend] "r"(pend), [S4] "r"(S4), [st] "i"(2 * NB_CORES * 4),
          [eps] "r"(eps), [one] "r"(one), [mg] "r"(magic), [mask] "r"(mask),
          [sx] "r"(sx), [cx] "r"(cx), [sy] "r"(sy), [cy] "r"(cy)
        : "memory");
}

#endif
