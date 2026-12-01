// Spatz task of stage 4: 3D covariance for Gaussians [0, count).
// The accumulating forms (vfmacc / vfmsac / vfnmsac) overwrite their addend, so
// a term used twice (rz, 0.5 - zz) is computed twice. Only fp instructions:
// MAGIA's Spatz has 4 FPUs but a single integer unit.
//
// e32, LMUL = 2 (16 elements per strip at VLEN = 256), one RVV instruction per
// asm statement, no masks. All 16 register groups are in use at the peak:
//   v0 v2 v4  s'x s'y s'z          (then cov12 cov22 accumulators)
//   v6 .. v12 q r x y z            (then cov00 cov01 cov02 cov11 accumulators)
//   v14 v16 v18  R/2 diagonal  d0 d1 d2          (then M)
//   v20 v22 v24 v26 v28 v30  u01 u10 u02 u20 u12 u21   (then M)
// No instruction of a faster fp group (sign injection, min / max) is used, so
// no SPATZ_FPU_FENCE is needed (scripts/spatz_fpu_hazards.py).

#include "tile.h"
#include "gs_s4_params.h"

#define VV(op, d, a, b) asm volatile(op " " d ", " a ", " b ::: d)

static void s4_batch(const volatile gs_s4_params_t *p)
{
    const uint32_t N = p->count;
    const uint32_t S = p->stride;

    union {
        uint32_t u;
        float f;
    } c_half = {GS_S4_HALF_BITS};

    const float half = c_half.f;
    const float *in = (const float *)p->in;
    float *out = (float *)p->out;

    for (uint32_t d = 0; d < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e32, m2, ta, ma" : "=r"(vl) : "r"(N - d));
        asm volatile("vle32.v v0,  (%0)" :: "r"(in + 0 * S + d) : "v0", "memory");   // sx
        asm volatile("vle32.v v2,  (%0)" :: "r"(in + 1 * S + d) : "v2", "memory");   // sy
        asm volatile("vle32.v v4,  (%0)" :: "r"(in + 2 * S + d) : "v4", "memory");   // sz
        asm volatile("vle32.v v6,  (%0)" :: "r"(in + 3 * S + d) : "v6", "memory");   // r
        asm volatile("vle32.v v8,  (%0)" :: "r"(in + 4 * S + d) : "v8", "memory");   // x
        asm volatile("vle32.v v10, (%0)" :: "r"(in + 5 * S + d) : "v10", "memory");  // y
        asm volatile("vle32.v v12, (%0)" :: "r"(in + 6 * S + d) : "v12", "memory");  // z
        // R/2, diagonal elements
        asm volatile("vfmv.v.f v14, %0" :: "f"(half) : "v14");
        asm volatile("vfmv.v.f v16, %0" :: "f"(half) : "v16");
        asm volatile("vfmv.v.f v18, %0" :: "f"(half) : "v18");
        VV("vfnmsac.vv", "v14", "v12", "v12");      // 0.5 - zz
        VV("vfnmsac.vv", "v16", "v12", "v12");      // 0.5 - zz
        VV("vfnmsac.vv", "v18", "v8", "v8");        // 0.5 - xx
        VV("vfnmsac.vv", "v14", "v10", "v10");      // d0 = 0.5 - zz - yy
        VV("vfnmsac.vv", "v16", "v8", "v8");        // d1 = 0.5 - zz - xx
        VV("vfnmsac.vv", "v18", "v10", "v10");      // d2 = 0.5 - xx - yy
        // R/2, off-diagonal elements
        VV("vfmul.vv", "v20", "v6", "v12");         // rz
        VV("vfmul.vv", "v22", "v6", "v12");         // rz
        VV("vfmul.vv", "v24", "v6", "v10");         // ry
        VV("vfmul.vv", "v26", "v6", "v10");         // ry
        VV("vfmul.vv", "v28", "v6", "v8");          // rx
        VV("vfmul.vv", "v30", "v6", "v8");          // rx
        VV("vfmsac.vv", "v20", "v8", "v10");        // u01 = xy - rz
        VV("vfmacc.vv", "v22", "v8", "v10");        // u10 = xy + rz
        VV("vfmacc.vv", "v24", "v8", "v12");        // u02 = xz + ry
        VV("vfmsac.vv", "v26", "v8", "v12");        // u20 = xz - ry
        VV("vfmsac.vv", "v28", "v10", "v12");       // u12 = yz - rx
        VV("vfmacc.vv", "v30", "v10", "v12");       // u21 = yz + rx
        // s' = 2s, then M = (R/2) diag(s')
        VV("vfadd.vv", "v0", "v0", "v0");
        VV("vfadd.vv", "v2", "v2", "v2");
        VV("vfadd.vv", "v4", "v4", "v4");
        VV("vfmul.vv", "v14", "v14", "v0");         // column 0
        VV("vfmul.vv", "v22", "v22", "v0");
        VV("vfmul.vv", "v26", "v26", "v0");
        VV("vfmul.vv", "v20", "v20", "v2");         // column 1
        VV("vfmul.vv", "v16", "v16", "v2");
        VV("vfmul.vv", "v30", "v30", "v2");
        VV("vfmul.vv", "v24", "v24", "v4");         // column 2
        VV("vfmul.vv", "v28", "v28", "v4");
        VV("vfmul.vv", "v18", "v18", "v4");
        // cov3D: M0 = (v14 v20 v24), M1 = (v22 v16 v28), M2 = (v26 v30 v18)
        VV("vfmul.vv", "v6", "v14", "v14");         // cov00
        VV("vfmul.vv", "v8", "v14", "v22");         // cov01
        VV("vfmul.vv", "v10", "v14", "v26");        // cov02
        VV("vfmul.vv", "v12", "v22", "v22");        // cov11
        VV("vfmul.vv", "v0", "v22", "v26");         // cov12
        VV("vfmul.vv", "v2", "v26", "v26");         // cov22
        VV("vfmacc.vv", "v6", "v20", "v20");
        VV("vfmacc.vv", "v8", "v20", "v16");
        VV("vfmacc.vv", "v10", "v20", "v30");
        VV("vfmacc.vv", "v12", "v16", "v16");
        VV("vfmacc.vv", "v0", "v16", "v30");
        VV("vfmacc.vv", "v2", "v30", "v30");
        VV("vfmacc.vv", "v6", "v24", "v24");
        VV("vfmacc.vv", "v8", "v24", "v28");
        VV("vfmacc.vv", "v10", "v24", "v18");
        VV("vfmacc.vv", "v12", "v28", "v28");
        VV("vfmacc.vv", "v0", "v28", "v18");
        VV("vfmacc.vv", "v2", "v18", "v18");
        asm volatile("vse32.v v6,  (%0)" :: "r"(out + 0 * S + d) : "memory");        // cov00
        asm volatile("vse32.v v8,  (%0)" :: "r"(out + 1 * S + d) : "memory");        // cov01
        asm volatile("vse32.v v10, (%0)" :: "r"(out + 2 * S + d) : "memory");        // cov02
        asm volatile("vse32.v v12, (%0)" :: "r"(out + 3 * S + d) : "memory");        // cov11
        asm volatile("vse32.v v0,  (%0)" :: "r"(out + 4 * S + d) : "memory");        // cov12
        asm volatile("vse32.v v2,  (%0)" :: "r"(out + 5 * S + d) : "memory");        // cov22
        d += vl;
    }
}

int gs_s4_spatz_task(void)
{
    volatile gs_s4_params_t *params;
    uintptr_t params_addr;

    params_addr = mmio32(SPATZ_DATA);
    params      = (volatile gs_s4_params_t *)params_addr;
    s4_batch(params);

    return 0;
}

