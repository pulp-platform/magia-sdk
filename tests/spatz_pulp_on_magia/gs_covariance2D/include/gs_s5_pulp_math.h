// gs_covariance2D -- PULP cluster math of stage 5, one Gaussian per core per loop.
//   r = 1 / tz: magic seed, sign of tz, 3 Newton   fsgnj + 3 fnmsub + 3 fmadd
//   u v r2                                         3 fmul
//   clamp u v                                      2 fmax + 2 fmin
//   a = fx W0 - u fx W2,  b = fy W1 - v fy W2      6 fnmsub
//   S a, S b                                       6 fmul + 12 fmadd
//   a.(S a), b.(S a), b.(S b)                      3 fmul + 6 fmadd
//   times r2                                       3 fmul
// 50 fp operations, the same ones in the same order as the Spatz kernel. Zfinx:
// the camera constants are loaded from the parameter block (L1) when needed, as
// the 31 integer registers cannot hold them next to the per-Gaussian values.

#ifndef GS_S5_PULP_MATH_H_
#define GS_S5_PULP_MATH_H_

#include <stdint.h>
#include "gs_s5_params.h"

#define NB_CORES (8)

// Camera constants are read from the parameter block p (pc in the asm):
// cam[i] of gs_s5_params_t is at byte 16 + 4 * i
//   16 20 24  fx W0     28 32 36  fx W2     40 44 48  fy W1     52 56 60  fy W2
//   64        1.3 tanx  68        1.3 tany

// N: number of Gaussians, S: row stride in floats, in: L1 pulp input address, out: L1 pulp output address
// p: the parameter block, cid: core id(fixed)
static __attribute__((noinline)) void gs_s5_cov2d_loop(uint32_t N, uint32_t S, const float *in, float *out, const volatile gs_s5_params_t *p, uint32_t cid)
{
    uint32_t one, magic;
    __asm__("li %0, %1" : "=r"(one) : "i"(GS_S5_ONE_BITS));
    __asm__("li %0, %1" : "=r"(magic) : "i"(GS_S5_RCP_MAGIC));

    const float *pi = in + cid;
    const float *pend = in + N;
    float *po = out + cid;
    const uint32_t S4 = S * 4;
    uint32_t tmp;
    float x, y, z, tx, ty, tz, r, e, k;
    float b0, b1, b2, c0, c1, c2, c3, c4, c5;

    if (pi >= pend) {
        return;
    }
    __asm__ volatile(
        "1:\n\t"
        "add     %[tp], %[pi], %[S4]\n\t"              // ty
        "add     %[tp], %[tp], %[S4]\n\t"              // tz   
        "lw      %[z], 0(%[tp])\n\t"
        "lw      %[x], 0(%[pi])\n\t"                   // tx
        "sub     %[k], %[tp], %[S4]\n\t"               // template for ty pointer    
        "lw      %[y], 0(%[k])\n\t"                    // ty
        // r = 1 / tz: MAGIC - bits(|tz|) with the sign of tz, 3 Newton steps
        "slli    %[r], %[z], 1\n\t"
        "srli    %[r], %[r], 1\n\t"                    // bits(|tz|)
        "sub     %[r], %[mg], %[r]\n\t"
        "fsgnj.s %[r], %[r], %[z]\n\t"
        "fnmsub.s %[e], %[z], %[r], %[one]\n\t"        // e = 1 - tz r
        "fmadd.s %[r], %[r], %[e], %[r]\n\t"           // r = r + r e
        "fnmsub.s %[e], %[z], %[r], %[one]\n\t"
        "fmadd.s %[r], %[r], %[e], %[r]\n\t"
        "fnmsub.s %[e], %[z], %[r], %[one]\n\t"
        "fmadd.s %[r], %[r], %[e], %[r]\n\t"
        "fmul.s  %[tx], %[x], %[r]\n\t"                // u
        "fmul.s  %[ty], %[y], %[r]\n\t"                // v
        "fmul.s  %[r], %[r], %[r]\n\t"                 // r2
        // clamp u to [-Lx, Lx], v to [-Ly, Ly]
        "lw      %[k], 64(%[pc])\n\t"                   // 1.3 tanx
        "fneg.s  %[e], %[k]\n\t"
        "fmax.s  %[tx], %[tx], %[e]\n\t"
        "fmin.s  %[tx], %[tx], %[k]\n\t"
        "lw      %[k], 68(%[pc])\n\t"                   // 1.3 tany
        "fneg.s  %[e], %[k]\n\t"
        "fmax.s  %[ty], %[ty], %[e]\n\t"
        "fmin.s  %[ty], %[ty], %[k]\n\t"
        // a = fx*W0 - ufx*W2 -> x y z,  b = fy*W1 - vfy*W2 -> b0 b1 b2
        "lw      %[x], 16(%[pc])\n\t"                   // fx W00
        "lw      %[k], 28(%[pc])\n\t"                   // fx W20
        "lw      %[b0], 40(%[pc])\n\t"                  // fy W10
        "fnmsub.s %[x], %[tx], %[k], %[x]\n\t"
        "lw      %[k], 52(%[pc])\n\t"                   // fy W20
        "fnmsub.s %[b0], %[ty], %[k], %[b0]\n\t"
        "lw      %[y], 20(%[pc])\n\t"                   // fx W01
        "lw      %[k], 32(%[pc])\n\t"                   // fx W21
        "lw      %[b1], 44(%[pc])\n\t"                  // fy W11
        "fnmsub.s %[y], %[tx], %[k], %[y]\n\t"
        "lw      %[k], 56(%[pc])\n\t"                   // fy W21
        "fnmsub.s %[b1], %[ty], %[k], %[b1]\n\t"
        "lw      %[z], 24(%[pc])\n\t"                   // fx W02
        "lw      %[k], 36(%[pc])\n\t"                   // fx W22
        "lw      %[b2], 48(%[pc])\n\t"                  // fy W12
        "fnmsub.s %[z], %[tx], %[k], %[z]\n\t"
        "lw      %[k], 60(%[pc])\n\t"                   // fy W22
        "fnmsub.s %[b2], %[ty], %[k], %[b2]\n\t"
        // cov3D (tp points at row tz)
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c0], 0(%[tp])\n\t"                   // c00
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c1], 0(%[tp])\n\t"                   // c01
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c2], 0(%[tp])\n\t"                   // c02
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c3], 0(%[tp])\n\t"                   // c11
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c4], 0(%[tp])\n\t"                   // c12
        "add     %[tp], %[tp], %[S4]\n\t"
        "lw      %[c5], 0(%[tp])\n\t"                   // c22
        // S a -> tx ty tz
        "fmul.s  %[tx], %[c0], %[x]\n\t"
        "fmul.s  %[ty], %[c1], %[x]\n\t"
        "fmul.s  %[tz], %[c2], %[x]\n\t"
        "fmadd.s %[tx], %[c1], %[y], %[tx]\n\t"
        "fmadd.s %[ty], %[c3], %[y], %[ty]\n\t"
        "fmadd.s %[tz], %[c4], %[y], %[tz]\n\t"
        "fmadd.s %[tx], %[c2], %[z], %[tx]\n\t"
        "fmadd.s %[ty], %[c4], %[z], %[ty]\n\t"
        "fmadd.s %[tz], %[c5], %[z], %[tz]\n\t"
        // xx = a.(S a) -> x,  xy = b.(S a) -> e
        "fmul.s  %[x], %[x], %[tx]\n\t"
        "fmul.s  %[e], %[b0], %[tx]\n\t"
        "fmadd.s %[x], %[y], %[ty], %[x]\n\t"
        "fmadd.s %[e], %[b1], %[ty], %[e]\n\t"
        "fmadd.s %[x], %[z], %[tz], %[x]\n\t"
        "fmadd.s %[e], %[b2], %[tz], %[e]\n\t"
        // S b -> tx ty tz, yy = b.(S b) -> k
        "fmul.s  %[tx], %[c0], %[b0]\n\t"
        "fmul.s  %[ty], %[c1], %[b0]\n\t"
        "fmul.s  %[tz], %[c2], %[b0]\n\t"
        "fmadd.s %[tx], %[c1], %[b1], %[tx]\n\t"
        "fmadd.s %[ty], %[c3], %[b1], %[ty]\n\t"
        "fmadd.s %[tz], %[c4], %[b1], %[tz]\n\t"
        "fmadd.s %[tx], %[c2], %[b2], %[tx]\n\t"
        "fmadd.s %[ty], %[c4], %[b2], %[ty]\n\t"
        "fmadd.s %[tz], %[c5], %[b2], %[tz]\n\t"
        "fmul.s  %[k], %[b0], %[tx]\n\t"
        "fmadd.s %[k], %[b1], %[ty], %[k]\n\t"
        "fmadd.s %[k], %[b2], %[tz], %[k]\n\t"
        // times r2, store
        "fmul.s  %[x], %[x], %[r]\n\t"
        "fmul.s  %[e], %[e], %[r]\n\t"
        "fmul.s  %[k], %[k], %[r]\n\t"
        "sw      %[x], 0(%[po])\n\t"                    // xx
        "add     %[tp], %[po], %[S4]\n\t"
        "sw      %[e], 0(%[tp])\n\t"                    // xy
        "add     %[tp], %[tp], %[S4]\n\t"
        "sw      %[k], 0(%[tp])\n\t"                    // yy
        "addi    %[pi], %[pi], %[st]\n\t"               // next column
        "addi    %[po], %[po], %[st]\n\t"
        "bltu    %[pi], %[pend], 1b"
        : [pi] "+&r"(pi), [po] "+&r"(po), [tp] "=&r"(tmp),
          [x] "=&r"(x), [y] "=&r"(y), [z] "=&r"(z), [tx] "=&r"(tx), [ty] "=&r"(ty), [tz] "=&r"(tz),
          [r] "=&r"(r), [e] "=&r"(e), [k] "=&r"(k), [b0] "=&r"(b0), [b1] "=&r"(b1), [b2] "=&r"(b2),
          [c0] "=&r"(c0), [c1] "=&r"(c1), [c2] "=&r"(c2), [c3] "=&r"(c3), [c4] "=&r"(c4), [c5] "=&r"(c5)
        : [pend] "r"(pend), [S4] "r"(S4), [st] "i"(NB_CORES * 4), [pc] "r"(p),
          [one] "r"(one), [mg] "r"(magic)
        : "memory");
}

#endif

