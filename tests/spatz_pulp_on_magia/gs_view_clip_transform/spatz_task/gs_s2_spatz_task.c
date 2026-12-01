// Spatz task of stage 2: fusion kernel
//   out_j = m0j*x + m1j*y + m2j*z + m3j   j = 0..6: seven chains, interleaved
//           (vfmv.v.f m3j, then vfmacc with x, y, z: same rounding as the
//           fmadd chain of the PULP cluster)
// e32, LMUL = 2 (16 elements per strip at VLEN = 256), one RVV instruction per
// asm statement, no masks: every coefficient is a scalar f operand.
// * (e32,m4) will cause serious RAW issues
// 
// Register map(m2 version): v2 x | v4 y | v6 z | v8 vx | v10 vy | v12 vz | v14 hx | v16 hy | v18 hz | v20 hw | v22 near

#include "tile.h"
#include "gs_s2_params.h"

#define M_(k, j) (p->m[k * GS_S2_NM + j])
#define S2_MACC_ROW(k, vin)                                             \
    asm volatile("vfmacc.vf v8,  %0, " vin :: "f"(m[k][0]) : "v8");                   \
    asm volatile("vfmacc.vf v10, %0, " vin :: "f"(m[k][1]) : "v10");                  \
    asm volatile("vfmacc.vf v12, %0, " vin :: "f"(m[k][2]) : "v12");                  \
    asm volatile("vfmacc.vf v14, %0, " vin :: "f"(m[k][3]) : "v14");                  \
    asm volatile("vfmacc.vf v16, %0, " vin :: "f"(m[k][4]) : "v16");                  \
    asm volatile("vfmacc.vf v18, %0, " vin :: "f"(m[k][5]) : "v18");                  \
    asm volatile("vfmacc.vf v20, %0, " vin :: "f"(m[k][6]) : "v20")
// compute 7 output chains at the same time

static void s2_batch(const volatile gs_s2_params_t *p)
{
    const uint32_t N = p->count;
    const uint32_t S = p->stride;
    const float NEAR = GS_S2_NEAR_Z;
    float m[4][GS_S2_NM]; // 28

    const float *x = (const float *)p->in;
    const float *y = x + S;
    const float *z = y + S;
    float *o = (float *)p->out;

    uint32_t *onear = (uint32_t *)(o + 7*S);
    uint32_t k, j;

    for (k = 0; k < 4; k++) {
        for (j = 0; j < GS_S2_NM; j++) {
            m[k][j] = M_(k, j);
        }
    }

    for (uint32_t d = 0; d < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e32, m2, ta, ma" : "=r"(vl) : "r"(N - d));
        asm volatile("vle32.v v2, (%0)" :: "r"(x + d) : "v2", "memory");
        asm volatile("vle32.v v4, (%0)" :: "r"(y + d) : "v4", "memory");
        asm volatile("vle32.v v6, (%0)" :: "r"(z + d) : "v6", "memory");
        // config

        // ones column: every chain starts from its row-3 coefficient
        // Broadcast a scalar across an entire vector
        asm volatile("vfmv.v.f v8,  %0" :: "f"(m[3][0]) : "v8");
        asm volatile("vfmv.v.f v10, %0" :: "f"(m[3][1]) : "v10");
        asm volatile("vfmv.v.f v12, %0" :: "f"(m[3][2]) : "v12");
        asm volatile("vfmv.v.f v14, %0" :: "f"(m[3][3]) : "v14");
        asm volatile("vfmv.v.f v16, %0" :: "f"(m[3][4]) : "v16");
        asm volatile("vfmv.v.f v18, %0" :: "f"(m[3][5]) : "v18");
        asm volatile("vfmv.v.f v20, %0" :: "f"(m[3][6]) : "v20");

        S2_MACC_ROW(0, "v2");                                           // += m0j * x
        S2_MACC_ROW(1, "v4");                                           // += m1j * y
        S2_MACC_ROW(2, "v6");                                           // += m2j * z
        
        asm volatile("vfrsub.vf v22, v12, %0" :: "f"(NEAR) : "v22");    // 0.2 - vz
        asm volatile("vsrl.vi v22, v22, 31" ::: "v22");                 // sign bit: 1 iff vz > 0.2
        asm volatile("vse32.v v8,  (%0)" :: "r"(o + 0 * S + d) : "memory");
        asm volatile("vse32.v v10, (%0)" :: "r"(o + 1 * S + d) : "memory");
        asm volatile("vse32.v v12, (%0)" :: "r"(o + 2 * S + d) : "memory");
        asm volatile("vse32.v v14, (%0)" :: "r"(o + 3 * S + d) : "memory");
        asm volatile("vse32.v v16, (%0)" :: "r"(o + 4 * S + d) : "memory");
        asm volatile("vse32.v v18, (%0)" :: "r"(o + 5 * S + d) : "memory");
        asm volatile("vse32.v v20, (%0)" :: "r"(o + 6 * S + d) : "memory");
        asm volatile("vse32.v v22, (%0)" :: "r"(onear + d) : "memory");
        d += vl;
    }
}

int gs_s2_spatz_task(void)
{
    volatile gs_s2_params_t *params;
    uintptr_t params_addr;

    params_addr = mmio32(SPATZ_DATA);
    params      = (volatile gs_s2_params_t *)params_addr;
    s2_batch(params);
    return 0;
}

