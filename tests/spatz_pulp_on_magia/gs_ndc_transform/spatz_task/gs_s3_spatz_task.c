// Spatz task of stage 3: perspective division and NDC-to-pixel mapping
// for Gaussians [0, count).
//
//   w  = hw + eps
//   r  = MAGIC - (bits(w) & 0x7FFFFFFF), with the sign of w    vand, vrsub, vfsgnj
//   3 * {e = 1 - w * r ;  r = r + r * e}                       vfmv + vfnmsac, vfmacc
//   px = (hx * r) * sx + cx ,  py = (hy * r) * sy + cy         vfmul, vfmv + vfmacc
// Completely same steps as spatz_recip_f32() of the SDK (MAGIA's Spatz has no
// vfdiv), and the same operations and order as PULP, so two engines give same results.
// e32, LMUL = 4 (32 elements per strip at VLEN = 256)
//
// Register mapping (m4 groups): v4 hx | v8 hy | v12 w | v16 r | v20 e, px | v24 py

#include "tile.h"
#include "gs_s3_params.h"

#ifndef SPATZ_FPU_FENCE
#define SPATZ_FPU_FENCE ""
#endif

static void s3_batch(const volatile gs_s3_params_t *p)
{
    const uint32_t N = p->count;
    const uint32_t S = p->stride;
    const float sx = p->pix[0], cx = p->pix[1], sy = p->pix[2], cy = p->pix[3];

    union {
        uint32_t u;
        float f;
    } c_eps = {GS_S3_EPS_BITS}, c_one = {GS_S3_ONE_BITS};

    const float eps = c_eps.f, one = c_one.f;
    const uint32_t magic = GS_S3_RCP_MAGIC;
    const uint32_t mask = GS_S3_ABS_MASK;

    const float *hx = (const float *)p->in;
    const float *hy = hx + S;
    const float *hw = hy + S;

    float *px = (float *)p->out;
    float *py = px + S;

    for (uint32_t i = 0; i < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e32, m4, ta, ma" : "=r"(vl) : "r"(N - i));
        asm volatile("vle32.v v4,  (%0)" :: "r"(hx + i) : "v4", "memory");
        asm volatile("vle32.v v8,  (%0)" :: "r"(hy + i) : "v8", "memory");
        asm volatile("vle32.v v12, (%0)" :: "r"(hw + i) : "v12", "memory");
        asm volatile("vfadd.vf v12, v12, %0" :: "f"(eps) : "v12");      // w = hw + eps
        asm volatile("vand.vx v16, v12, %0" :: "r"(mask) : "v16");      // bits(|w|)
        asm volatile("vrsub.vx v16, v16, %0" :: "r"(magic) : "v16");    // r0 = MAGIC - bits(|w|)

        asm volatile(SPATZ_FPU_FENCE "vfsgnj.vv v16, v16, v12" ::: "v16"); // sign of w
        for (uint32_t j = 0; j < 3; j++) {                               // Newton
            asm volatile("vfmv.v.f v20, %0" :: "f"(one) : "v20");        // e = 1
            asm volatile("vfnmsac.vv v20, v12, v16" ::: "v20");          // e = 1 - w * r
            asm volatile("vfmacc.vv v16, v16, v20" ::: "v16");           // r = r + r * e
        }
        asm volatile("vfmul.vv v4, v4, v16" ::: "v4");                   // ndc x = hx * r
        asm volatile("vfmul.vv v8, v8, v16" ::: "v8");                   // ndc y = hy * r
        asm volatile("vfmv.v.f v20, %0" :: "f"(cx) : "v20");
        asm volatile("vfmacc.vf v20, %0, v4" :: "f"(sx) : "v20");        // px = sx * ndc x + cx
        asm volatile("vfmv.v.f v24, %0" :: "f"(cy) : "v24");
        asm volatile("vfmacc.vf v24, %0, v8" :: "f"(sy) : "v24");        // py = sy * ndc y + cy
        asm volatile("vse32.v v20, (%0)" :: "r"(px + i) : "memory");
        asm volatile("vse32.v v24, (%0)" :: "r"(py + i) : "memory");
        i += vl;
    }
}

int gs_s3_spatz_task(void)
{
    volatile gs_s3_params_t *params;
    uintptr_t params_addr;

    params_addr = mmio32(SPATZ_DATA);
    params      = (volatile gs_s3_params_t *)params_addr;

    s3_batch(params);
    return 0;
}
