// Spatz task of stage 5: 2D covariance for Gaussians [0, count).
//
//   r  = 1 / tz: MAGIC - bits(|tz|) with the sign of tz, then
//        3 * {e = 1 - tz r ; r = r + r e}       (same steps as stage 3 and the PULP kernel)
//   u  = tx r,  v = ty r,  r2 = r r, then u v clamped to +-1.3 tan(fov/2)  (vfmax / vfmin)
//   a  = fx*W0 - u fx*W2,  b = fy*W1 - v fy*W2   (vfmv + vfnmsac.vf)
//   xx = r2 a.(S a),  xy = r2 b.(S a),  yy = r2 b.(S b)       S = cov3D
//
// The six cov3D rows are loaded while the Newton chain runs. No vfdiv / vfsqrt.
// e32, LMUL = 2 (16 elements per strip at VLEN = 256), one RVV instruction per
// asm statement, no masks.
//
// Register map (m2 groups):
//   v0 v2 v4    tx ty tz          -> u v | b0      -> (S a), (S b) rows 0 1
//   v6 v8 v10   a0 a1 a2          -> xx xy yy
//   v12         r                 -> r2
//   v14         Newton e          -> (S a), (S b) row 2
//   v16 .. v26  c00 c01 c02 c11 c12 c22
//   v28 v30     b1 b2


#include "tile.h"
#include "gs_s5_params.h"

#ifndef SPATZ_FPU_FENCE
#define SPATZ_FPU_FENCE ""
#endif

#define VV(op, d, a, b) asm volatile(op " " d ", " a ", " b ::: d)
#define VF(op, d, f, b) asm volatile(op " " d ", %0, " b :: "f"(f) : d)
#define VMV(d, f)       asm volatile("vfmv.v.f " d ", %0" :: "f"(f) : d)
#define VLD(d, p)       asm volatile("vle32.v " d ", (%0)" :: "r"(p) : d, "memory")
#define VST(s, p)       asm volatile("vse32.v " s ", (%0)" :: "r"(p) : "memory")

static void s5_batch(const volatile gs_s5_params_t *p)
{
    const uint32_t N = p->count;
    const uint32_t S = p->stride;
    const float a0 = p->cam[GS_S5_CAM_A0], a1 = p->cam[GS_S5_CAM_A0 + 1], a2 = p->cam[GS_S5_CAM_A0 + 2];
    const float ua0 = p->cam[GS_S5_CAM_U0], ua1 = p->cam[GS_S5_CAM_U0 + 1], ua2 = p->cam[GS_S5_CAM_U0 + 2];
    const float b0 = p->cam[GS_S5_CAM_B1], b1 = p->cam[GS_S5_CAM_B1 + 1], b2 = p->cam[GS_S5_CAM_B1 + 2];
    const float vb0 = p->cam[GS_S5_CAM_V1], vb1 = p->cam[GS_S5_CAM_V1 + 1], vb2 = p->cam[GS_S5_CAM_V1 + 2];
    const float lx = p->cam[GS_S5_CAM_LX], ly = p->cam[GS_S5_CAM_LY];
    const float nlx = -lx, nly = -ly;

    union {
        uint32_t u;
        float f;
    } c_one = {GS_S5_ONE_BITS};

    const float one = c_one.f;
    const uint32_t magic = GS_S5_RCP_MAGIC;
    const uint32_t mask = GS_S5_ABS_MASK;
    const float *in = (const float *)p->in;
    float *out = (float *)p->out;

    for (uint32_t d = 0; d < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e32, m2, ta, ma" : "=r"(vl) : "r"(N - d));
        VLD("v4", in + 2 * S + d);                  // tz first: it starts the Newton chain
        VLD("v0", in + 0 * S + d);                  // tx
        VLD("v2", in + 1 * S + d);                  // ty
        // r = 1 / tz: magic seed with the sign of tz
        // cov3D loads overlap the Newton steps
        asm volatile("vand.vx v12, v4, %0" :: "r"(mask) : "v12");          // bits(|tz|)
        asm volatile("vrsub.vx v12, v12, %0" :: "r"(magic) : "v12");       // MAGIC - bits(|tz|)
        asm volatile(SPATZ_FPU_FENCE "vfsgnj.vv v12, v12, v4" ::: "v12");  // sign of tz
        VLD("v16", in + 3 * S + d);                 // c00
        VLD("v18", in + 4 * S + d);                 // c01
        VLD("v20", in + 5 * S + d);                 // c02
        VLD("v22", in + 6 * S + d);                 // c11
        VLD("v24", in + 7 * S + d);                 // c12
        VLD("v26", in + 8 * S + d);                 // c22
        for (uint32_t j = 0; j < 3; j++) {
            VMV("v14", one);                        // e = 1
            VV("vfnmsac.vv", "v14", "v4", "v12");   // e = 1 - tz r
            VV("vfmacc.vv", "v12", "v12", "v14");   // r = r + r e
        }
        VV("vfmul.vv", "v0", "v0", "v12");          // u = tx r
        VV("vfmul.vv", "v2", "v2", "v12");          // v = ty r
        VV("vfmul.vv", "v12", "v12", "v12");        // r2
        asm volatile(SPATZ_FPU_FENCE "vfmax.vf v0, v0, %0" :: "f"(nlx) : "v0");
        asm volatile("vfmax.vf v2, v2, %0" :: "f"(nly) : "v2");
        asm volatile("vfmin.vf v0, v0, %0" :: "f"(lx) : "v0");
        asm volatile("vfmin.vf v2, v2, %0" :: "f"(ly) : "v2");
        // a = fx*W0 - u fx*W2 -> v6 v8 v10,  b = fy*W1 - v fy*W2 -> v4 v28 v30
        VMV("v6", a0);
        VMV("v8", a1);
        VMV("v10", a2);
        VMV("v4", b0);
        VMV("v28", b1);
        VMV("v30", b2);
        VF("vfnmsac.vf", "v6", ua0, "v0");
        VF("vfnmsac.vf", "v8", ua1, "v0");
        VF("vfnmsac.vf", "v10", ua2, "v0");
        VF("vfnmsac.vf", "v4", vb0, "v2");
        VF("vfnmsac.vf", "v28", vb1, "v2");
        VF("vfnmsac.vf", "v30", vb2, "v2");
        // S a -> v0 v2 v14
        VV("vfmul.vv", "v0", "v16", "v6");
        VV("vfmul.vv", "v2", "v18", "v6");
        VV("vfmul.vv", "v14", "v20", "v6");
        VV("vfmacc.vv", "v0", "v18", "v8");
        VV("vfmacc.vv", "v2", "v22", "v8");
        VV("vfmacc.vv", "v14", "v24", "v8");
        VV("vfmacc.vv", "v0", "v20", "v10");
        VV("vfmacc.vv", "v2", "v24", "v10");
        VV("vfmacc.vv", "v14", "v26", "v10");
        // xx = a.(S a) -> v6
        // xy = b.(S a) -> v8
        VV("vfmul.vv", "v6", "v6", "v0");
        VV("vfmacc.vv", "v6", "v8", "v2");          // last read of a1
        VV("vfmul.vv", "v8", "v4", "v0");           // so xy can take v8
        VV("vfmacc.vv", "v6", "v10", "v14");
        VV("vfmacc.vv", "v8", "v28", "v2");
        VV("vfmacc.vv", "v8", "v30", "v14");
        // S b -> v0 v2 v14
        // yy = b.(S b) -> v10
        VV("vfmul.vv", "v0", "v16", "v4");
        VV("vfmul.vv", "v2", "v18", "v4");
        VV("vfmul.vv", "v14", "v20", "v4");
        VV("vfmacc.vv", "v0", "v18", "v28");
        VV("vfmacc.vv", "v2", "v22", "v28");
        VV("vfmacc.vv", "v14", "v24", "v28");
        VV("vfmacc.vv", "v0", "v20", "v30");
        VV("vfmacc.vv", "v2", "v24", "v30");
        VV("vfmacc.vv", "v14", "v26", "v30");
        VV("vfmul.vv", "v10", "v4", "v0");
        VV("vfmacc.vv", "v10", "v28", "v2");
        VV("vfmacc.vv", "v10", "v30", "v14");
        // times r^2
        VV("vfmul.vv", "v6", "v6", "v12");
        VV("vfmul.vv", "v8", "v8", "v12");
        VV("vfmul.vv", "v10", "v10", "v12");
        VST("v6", out + 0 * S + d);                 // xx
        VST("v8", out + 1 * S + d);                 // xy
        VST("v10", out + 2 * S + d);                // yy
        d += vl;
    }
}

int gs_s5_spatz_task(void)
{
    volatile gs_s5_params_t *params;
    uintptr_t params_addr;

    params_addr = mmio32(SPATZ_DATA);
    params      = (volatile gs_s5_params_t *)params_addr;
    s5_batch(params);

    return 0;
}

