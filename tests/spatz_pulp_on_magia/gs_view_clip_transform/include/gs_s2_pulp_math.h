#ifndef GS_S2_PULP_MATH_H_
#define GS_S2_PULP_MATH_H_

#include <stdint.h>
#include "gs_s2_params.h"

#define NB_CORES (8)
#define M_(k, j) (p->m[k * GS_S2_NM + j])

// for pulp cluster in one tile, they have 8 cores.
// Each compute batch, one core computes one Gaussian
// For one chunk, pulp needs to process 704 Gaussians, which means it needs 704/8 = 88 cycles
static __attribute__((noinline)) void gs_s2_view_loop(uint32_t N, uint32_t S, const float *in, float *out, 
                                                      const volatile gs_s2_params_t *p, uint32_t cid)
{
    const float m00 = M_(0, 0), m01 = M_(0, 1), m02 = M_(0, 2);
    const float m10 = M_(1, 0), m11 = M_(1, 1), m12 = M_(1, 2);
    const float m20 = M_(2, 0), m21 = M_(2, 1), m22 = M_(2, 2);
    const float m30 = M_(3, 0), m31 = M_(3, 1), m32 = M_(3, 2);
    float near_z;
    __asm__("li %0, 0x3E4CCCCD" : "=r"(near_z));   // GS_S2_NEAR_Z = 0.2f

    const float *pi = in + cid;
    const float *pend = in + N; // N = count = 704
    float *po = out + cid;
    uint32_t *pn = (uint32_t *)(out + 7 * S) + cid;   // near flag row
    const uint32_t S4 = S * 4;
    float x, y, z, v0, v1, v2;
    uint32_t nf;

    if (pi >= pend) {
        return;
    }
    __asm__ volatile(
        "1:\n\t"
        "lw      %[x],  0(%[pi])\n\t"              // x  = *(pi)
        "add     %[v0], %[pi], %[S4]\n\t"          // v0 = pi + 4096 (row y same col)
        "lw      %[y],  0(%[v0])\n\t"              // y  = *(v0)
        "add     %[v0], %[v0], %[S4]\n\t"          // v0 = pi + 8192 (row z same col)
        "lw      %[z],  0(%[v0])\n\t"              // z  = *(v0)
        // -------------- compute view.x/y/z -------------------
        // Instruction interleaving
        "fmadd.s %[v0], %[m00], %[x], %[m30]\n\t"  // vx = m00*x + m30
        "fmadd.s %[v1], %[m01], %[x], %[m31]\n\t"  // vy = m01*x + m31
        "fmadd.s %[v2], %[m02], %[x], %[m32]\n\t"  // vz = m02*x + m32
        "fmadd.s %[v0], %[m10], %[y], %[v0]\n\t"   // vx += m10*y
        "fmadd.s %[v1], %[m11], %[y], %[v1]\n\t"   // vy += m11*y
        "fmadd.s %[v2], %[m12], %[y], %[v2]\n\t"   // vz += m12*y
        "fmadd.s %[v0], %[m20], %[z], %[v0]\n\t"   // vx += m20*z
        "fmadd.s %[v1], %[m21], %[z], %[v1]\n\t"   // vy += m21*z
        "fmadd.s %[v2], %[m22], %[z], %[v2]\n\t"   // vz += m22*z
        // -------------- view.x/y/z end -----------------------
        "flt.s   %[nf], %[nz],  %[v2]\n\t"         // near = (0.2 < vz)
        "sw      %[v0], 0(%[po])\n\t"              // out row 0
        "add     %[v0], %[po], %[S4]\n\t"
        "sw      %[v1], 0(%[v0])\n\t"              // out row 1
        "add     %[v0], %[v0], %[S4]\n\t"
        "sw      %[v2], 0(%[v0])\n\t"              // out row 2
        "sw      %[nf], 0(%[pn])\n\t"              // out row 7 (near flag)
        "addi    %[pi], %[pi], %[st]\n\t"          // next column of this core
        "addi    %[po], %[po], %[st]\n\t"
        "addi    %[pn], %[pn], %[st]\n\t"
        "bltu    %[pi], %[pend], 1b"
        : [pi] "+&r"(pi), [po] "+&r"(po), [pn] "+&r"(pn),
          [x] "=&r"(x), [y] "=&r"(y), [z] "=&r"(z),
          [v0] "=&r"(v0), [v1] "=&r"(v1), [v2] "=&r"(v2), [nf] "=&r"(nf)
        : [pend] "r"(pend), [S4] "r"(S4), [st] "i"(NB_CORES * 4),
          [m00] "r"(m00), [m01] "r"(m01), [m02] "r"(m02),
          [m10] "r"(m10), [m11] "r"(m11), [m12] "r"(m12),
          [m20] "r"(m20), [m21] "r"(m21), [m22] "r"(m22),
          [m30] "r"(m30), [m31] "r"(m31), [m32] "r"(m32), [nz] "r"(near_z)
        : "memory");
}

static __attribute__((noinline)) void gs_s2_hom_loop(uint32_t N, uint32_t S, const float *in, float *out,
                                                     const volatile gs_s2_params_t *p, uint32_t cid)
{
    const float m03 = M_(0, 3), m04 = M_(0, 4), m05 = M_(0, 5), m06 = M_(0, 6);
    const float m13 = M_(1, 3), m14 = M_(1, 4), m15 = M_(1, 5), m16 = M_(1, 6);
    const float m23 = M_(2, 3), m24 = M_(2, 4), m25 = M_(2, 5), m26 = M_(2, 6);
    const float m33 = M_(3, 3), m34 = M_(3, 4), m35 = M_(3, 5), m36 = M_(3, 6);

    // 16 constants + 4 pointers / sizes + 7 temporaries = 27 registers.
    // h0 doubles as the row address before it is computed and after it is stored.
    const float *pi = in + cid;
    const float *pend = in + N;
    float *po = out + 3 * S + cid;                 // out row 3
    const uint32_t S4 = S * 4;
    float x, y, z, h0, h1, h2, h3;

    if (pi >= pend) {
        return;
    }
    __asm__ volatile(
        "1:\n\t"
        "lw      %[x],  0(%[pi])\n\t"              // x = in row 0
        "add     %[h0], %[pi], %[S4]\n\t"
        "lw      %[y],  0(%[h0])\n\t"              // y = in row 1
        "add     %[h0], %[h0], %[S4]\n\t"
        "lw      %[z],  0(%[h0])\n\t"              // z = in row 2
        "fmadd.s %[h0], %[m03], %[x], %[m33]\n\t"  // hx = m03*x + m33
        "fmadd.s %[h1], %[m04], %[x], %[m34]\n\t"  // hy = m04*x + m34
        "fmadd.s %[h2], %[m05], %[x], %[m35]\n\t"  // hz = m05*x + m35
        "fmadd.s %[h3], %[m06], %[x], %[m36]\n\t"  // hw = m06*x + m36
        "fmadd.s %[h0], %[m13], %[y], %[h0]\n\t"   // hx += m13*y
        "fmadd.s %[h1], %[m14], %[y], %[h1]\n\t"   // hy += m14*y
        "fmadd.s %[h2], %[m15], %[y], %[h2]\n\t"   // hz += m15*y
        "fmadd.s %[h3], %[m16], %[y], %[h3]\n\t"   // hw += m16*y
        "fmadd.s %[h0], %[m23], %[z], %[h0]\n\t"   // hx += m23*z
        "fmadd.s %[h1], %[m24], %[z], %[h1]\n\t"   // hy += m24*z
        "fmadd.s %[h2], %[m25], %[z], %[h2]\n\t"   // hz += m25*z
        "fmadd.s %[h3], %[m26], %[z], %[h3]\n\t"   // hw += m26*z
        "sw      %[h0], 0(%[po])\n\t"              // out row 3
        "add     %[h0], %[po], %[S4]\n\t"
        "sw      %[h1], 0(%[h0])\n\t"              // out row 4
        "add     %[h0], %[h0], %[S4]\n\t"
        "sw      %[h2], 0(%[h0])\n\t"              // out row 5
        "add     %[h0], %[h0], %[S4]\n\t"
        "sw      %[h3], 0(%[h0])\n\t"              // out row 6
        "addi    %[pi], %[pi], %[st]\n\t"          // next column of this core
        "addi    %[po], %[po], %[st]\n\t"
        "bltu    %[pi], %[pend], 1b"
        : [pi] "+&r"(pi), [po] "+&r"(po),
          [x] "=&r"(x), [y] "=&r"(y), [z] "=&r"(z),
          [h0] "=&r"(h0), [h1] "=&r"(h1), [h2] "=&r"(h2), [h3] "=&r"(h3)
        : [pend] "r"(pend), [S4] "r"(S4), [st] "i"(NB_CORES * 4),
          [m03] "r"(m03), [m04] "r"(m04), [m05] "r"(m05), [m06] "r"(m06),
          [m13] "r"(m13), [m14] "r"(m14), [m15] "r"(m15), [m16] "r"(m16),
          [m23] "r"(m23), [m24] "r"(m24), [m25] "r"(m25), [m26] "r"(m26),
          [m33] "r"(m33), [m34] "r"(m34), [m35] "r"(m35), [m36] "r"(m36)
        : "memory");
}

#undef M_

static inline void gs_s2_w2c_loop(uint32_t N, uint32_t S, const float *in, float *out, const volatile gs_s2_params_t *p, uint32_t cid)
{
    gs_s2_view_loop(N, S, in, out, p, cid);
    gs_s2_hom_loop(N, S, in, out, p, cid);
}

#endif

