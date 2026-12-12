// Spatz task of stage 1: the whole activation for Gaussians [0, count).
//
//   scale   = exp(x): x clamped to [-87, 88] (keeps 2^k a normal number:
//             exp uses 1.6e+38 / 1.6e-38 instead of inf / 0
//             reduction with the round-to-nearest magic number, degree-5
//             minimax polynomial, times 2^k built in the exponent bits
//   rot     = q * rsqrt(max(|q|^2, 1e-24)): magic seed + 3 Newton steps
//   opacity = num * 1/(1 + e), e = exp(max(-|v|, -87)), num = v < 0 ? e : 1;
//             the reciprocal is a linear seed + 3 Newton steps
//
// No vfdiv / vfsqrt. e32, LMUL = 2 (16 elements per strip at VLEN = 256), one
// RVV instruction per asm statement. The polynomial constants c4..c0 stay in
// vector registers for the whole kernel, so a Horner step is one vfmadd.vv;
// two exp chains are interleaved; all loads of a strip are issued first.
// Difference to the PULP kernel at the edges: there exp has a full-range slow
// path (inf, 0, denormals, NaN propagated); here the clamp saturates instead
// and a NaN input becomes a finite value. Neither occurs in trained 3DGS data
// (raw log-scales are O(10)).
//
// Register map (m2 groups): v0 mask (v < 0) | v2..v12 two exp chains | v14 scale row 2,
// q.y | v16 raw opacity, Newton t | v18 temp | v20..v28 c4..c0 | v30 k, q.z

#include "tile.h"
#include "gs_s1_params.h"


static inline float f32_from_bits(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } c;
    c.u = bits;
    return c.f;
}

static void s1_batch(const volatile gs_s1_params_t *p)
{
    const uint32_t N = p->count, S = p->stride;
    const float *rs0 = (const float *)p->in, *rs1 = rs0 + S, *rs2 = rs1 + S;
    const float *rw = rs2 + S, *rx = rw + S, *ry = rx + S, *rz = ry + S;
    const float *ro = rz + S;
    float *sc0 = (float *)p->out, *sc1 = sc0 + S, *sc2 = sc1 + S;
    float *qw = sc2 + S, *qx = qw + S, *qy = qx + S, *qz = qy + S;
    float *op = qz + S;

    // ---- scalar constants: local floats -> f reg ----
    const float INVLN2 = f32_from_bits(0x3FB8AA3B), MAG   = f32_from_bits(0x4B400000);
    const float LN2HI  = f32_from_bits(0x3F318000), LN2LO = f32_from_bits(0xB95E8083);
    const float C5     = f32_from_bits(0x3C07D419);
    const float LOCLMP = f32_from_bits(0xC2AE0000);                                     // -87: lower exp clamp
    const float HICLMP = f32_from_bits(0x42B00000);                                     // +88: upper exp clamp
    const float ONE    = f32_from_bits(0x3F800000), TWO  = f32_from_bits(0x40000000);
    const float R24_17 = f32_from_bits(0x3FB4B4B5), R8_17 = f32_from_bits(0x3EF0F0F1);
    const float ZERO   = f32_from_bits(0x00000000);
    const float FLOOR  = f32_from_bits(0x179ABE15);                                     // 1e-24 = (1e-12)^2
    const float HALF   = f32_from_bits(0x3F000000), C15  = f32_from_bits(0x3FC00000);
    const uint32_t MAGI = 0x4B400000u, BIAS = 127u, RSQ = 0x5F3759DFu;

    {   // ---- vector-resident polynomial constants ----
        uint32_t vl0;
        asm volatile("vsetvli %0, %1, e32, m2, ta, ma" : "=r"(vl0) : "r"(N));
        asm volatile("vfmv.v.f v20, %0" :: "f"(f32_from_bits(0x3D2B9D2A)) : "v20");   // c4
        asm volatile("vfmv.v.f v22, %0" :: "f"(f32_from_bits(0x3E2AAD35)) : "v22");   // c3
        asm volatile("vfmv.v.f v24, %0" :: "f"(f32_from_bits(0x3EFFFEE3)) : "v24");   // c2
        asm volatile("vfmv.v.f v26, %0" :: "f"(f32_from_bits(0x3F7FFFFB)) : "v26");   // c1
        asm volatile("vfmv.v.f v28, %0" :: "f"(ONE)                       : "v28");   // c0
    }

    for (uint32_t d = 0; d < N;) {
        uint32_t vl;
        asm volatile("vsetvli %0, %1, e32, m2, ta, ma" : "=r"(vl) : "r"(N - d));
        /// In this fp32 test, m4 is not used. m4 will easily cause RAW issue.

        // ---- all 4 stage loads first ----
        asm volatile("vle32.v v2, (%0)"  :: "r"(rs0 + d) : "v2" , "memory");
        asm volatile("vle32.v v8, (%0)"  :: "r"(rs1 + d) : "v8" , "memory");
        asm volatile("vle32.v v14, (%0)" :: "r"(rs2 + d) : "v14", "memory");
        asm volatile("vle32.v v16, (%0)" :: "r"(ro  + d) : "v16", "memory");

        // ===== phase 1: exp(row 0) | exp(row 1) ===== 
        asm volatile("vfmax.vf v2,  v2, %0" :: "f"(LOCLMP) : "v2");         // x = clamp(x)
        asm volatile("vfmax.vf v8,  v8, %0" :: "f"(LOCLMP) : "v8");
        asm volatile("vfmin.vf v2,  v2, %0" :: "f"(HICLMP) : "v2");
        asm volatile("vfmin.vf v8,  v8, %0" :: "f"(HICLMP) : "v8");
        asm volatile("vfmul.vf v4,  v2, %0" :: "f"(INVLN2) : "v4");         // t = x/ln2
        asm volatile("vfmul.vf v10, v8, %0" :: "f"(INVLN2) : "v10");
        asm volatile("vfadd.vf v4,  v4, %0" :: "f"(MAG) : "v4");            // s = t + M  
        asm volatile("vfadd.vf v10, v10, %0" :: "f"(MAG) : "v10");
        asm volatile("vfsub.vf v6,  v4, %0" :: "f"(MAG) : "v6");            // fk = s - M    
        asm volatile("vfsub.vf v12, v10, %0" :: "f"(MAG) : "v12");
        asm volatile("vsub.vx  v4,  v4, %0" :: "r"(MAGI) : "v4");           // k (int)  
        asm volatile("vsub.vx  v10, v10, %0" :: "r"(MAGI) : "v10");
        asm volatile("vfnmsac.vf v2, %0, v6" :: "f"(LN2HI) : "v2");         // r = x - hi*fk
        asm volatile("vfnmsac.vf v8, %0, v12" :: "f"(LN2HI) : "v8");
        asm volatile("vfnmsac.vf v2, %0, v6" :: "f"(LN2LO) : "v2");         // r -= lo*fk
        asm volatile("vfnmsac.vf v8, %0, v12" :: "f"(LN2LO) : "v8");
        asm volatile("vmv.v.v   v6,  v20" ::: "v6");                        // p = c4
        asm volatile("vmv.v.v   v12, v20" ::: "v12");
        asm volatile("vfmacc.vf v6, %0, v2" :: "f"(C5) : "v6");             // p = c5*r + c4
        asm volatile("vfmacc.vf v12, %0, v8" :: "f"(C5) : "v12");
        asm volatile("vfmadd.vv v6,  v2, v22" ::: "v6");                    // p = p*r + c3
        asm volatile("vfmadd.vv v12, v8, v22" ::: "v12");
        asm volatile("vfmadd.vv v6,  v2, v24" ::: "v6");                    // + c2     
        asm volatile("vfmadd.vv v12, v8, v24" ::: "v12");
        asm volatile("vfmadd.vv v6,  v2, v26" ::: "v6");                    // + c1           
        asm volatile("vfmadd.vv v12, v8, v26" ::: "v12");
        asm volatile("vfmadd.vv v6,  v2, v28" ::: "v6");                    // + c0        
        asm volatile("vfmadd.vv v12, v8, v28" ::: "v12");
        asm volatile("vadd.vx  v4,  v4, %0" :: "r"(BIAS) : "v4");
        asm volatile("vadd.vx  v10, v10, %0" :: "r"(BIAS) : "v10");
        asm volatile("vsll.vi  v4,  v4,  23" ::: "v4");                     // 2^k bits  
        asm volatile("vsll.vi  v10, v10, 23" ::: "v10");
        asm volatile("vfmul.vv v6,  v6,  v4" ::: "v6");                     // e = p * 2^k
        asm volatile("vfmul.vv v12, v12, v10" ::: "v12");
        asm volatile("vse32.v v6, (%0)" :: "r"(sc0 + d) : "memory");
        asm volatile("vse32.v v12, (%0)" :: "r"(sc1 + d) : "memory");

        // ===== phase 2: exp(row 2) | e = exp(-|v|) for the sigmoid =====
        // chain A' = (v14, v30, v2), chain B' = (v8, v4, v10) 
        // v6/v12 are still being stored and are not touched
        asm volatile("vfsgnjx.vv v8, v16, v16" ::: "v8");                   // |v|        
        asm volatile("vfsgnjn.vv v8, v8,  v8" ::: "v8");                    // x = -|v|    
        asm volatile("vfmax.vf  v8, v8, %0" :: "f"(LOCLMP) : "v8");         // x >= -87    
        asm volatile("vfmax.vf  v14, v14, %0" :: "f"(LOCLMP) : "v14");      // clamp row 2   
        asm volatile("vfmin.vf  v14, v14, %0" :: "f"(HICLMP) : "v14");
        asm volatile("vfmul.vf v30, v14, %0" :: "f"(INVLN2) : "v30");
        asm volatile("vfmul.vf v4,  v8, %0" :: "f"(INVLN2) : "v4");
        asm volatile("vfadd.vf v30, v30, %0" :: "f"(MAG) : "v30");
        asm volatile("vfadd.vf v4,  v4, %0" :: "f"(MAG) : "v4");
        asm volatile("vfsub.vf v2,  v30, %0" :: "f"(MAG) : "v2");
        asm volatile("vfsub.vf v10, v4, %0" :: "f"(MAG) : "v10");
        asm volatile("vsub.vx  v30, v30, %0" :: "r"(MAGI) : "v30");
        asm volatile("vsub.vx  v4,  v4, %0" :: "r"(MAGI) : "v4");
        asm volatile("vfnmsac.vf v14, %0, v2" :: "f"(LN2HI) : "v14");
        asm volatile("vfnmsac.vf v8, %0, v10" :: "f"(LN2HI) : "v8");
        asm volatile("vfnmsac.vf v14, %0, v2" :: "f"(LN2LO) : "v14");
        asm volatile("vfnmsac.vf v8, %0, v10" :: "f"(LN2LO) : "v8");
        asm volatile("vmv.v.v   v2,  v20" ::: "v2");
        asm volatile("vmv.v.v   v10, v20" ::: "v10");
        asm volatile("vfmacc.vf v2, %0, v14" :: "f"(C5) : "v2");
        asm volatile("vfmacc.vf v10, %0, v8" :: "f"(C5) : "v10");
        asm volatile("vfmadd.vv v2,  v14, v22" ::: "v2");
        asm volatile("vfmadd.vv v10, v8,  v22" ::: "v10");
        asm volatile("vfmadd.vv v2,  v14, v24" ::: "v2");
        asm volatile("vfmadd.vv v10, v8,  v24" ::: "v10");
        asm volatile("vfmadd.vv v2,  v14, v26" ::: "v2");
        asm volatile("vfmadd.vv v10, v8,  v26" ::: "v10");
        asm volatile("vfmadd.vv v2,  v14, v28" ::: "v2");
        asm volatile("vfmadd.vv v10, v8,  v28" ::: "v10");
        asm volatile("vadd.vx  v30, v30, %0" :: "r"(BIAS) : "v30");
        asm volatile("vadd.vx  v4,  v4, %0" :: "r"(BIAS) : "v4");
        asm volatile("vsll.vi  v30, v30, 23" ::: "v30");
        asm volatile("vsll.vi  v4,  v4,  23" ::: "v4");
        asm volatile("vfmul.vv v2,  v2,  v30" ::: "v2");                     // scale row 2 
        asm volatile("vfmul.vv v10, v10, v4" ::: "v10");                     // e  
        asm volatile("vse32.v v2, (%0)" :: "r"(sc2 + d) : "memory");

        // quaternion loads now: they land while the sigmoid tail runs
        // v6 / v12 stores were queued earlier in the same in-order VLSU
        asm volatile("vle32.v v6, (%0)" :: "r"(rw + d) : "v6", "memory");
        asm volatile("vle32.v v12, (%0)" :: "r"(rx + d) : "v12", "memory");
        asm volatile("vle32.v v14, (%0)" :: "r"(ry + d) : "v14", "memory");
        asm volatile("vle32.v v30, (%0)" :: "r"(rz + d) : "v30", "memory");

        // ===== phase 3: sigmoid tail, o = num / (1 + e) =====
        asm volatile("vfadd.vf v4, v10, %0" :: "f"(ONE) : "v4");              // d = e + 1
        asm volatile("vfmv.v.f v8, %0" :: "f"(R24_17) : "v8");
        asm volatile("vfnmsac.vf v8, %0, v4" :: "f"(R8_17) : "v8");           // y = 24/17 - 8/17 d
        asm volatile("vfmv.v.f v18, %0" :: "f"(TWO) : "v18");
        asm volatile("vfnmsac.vv v18, v4, v8" ::: "v18");                     // t = 2 - d*y
        asm volatile("vfmul.vv   v8,  v8, v18" ::: "v8");                     // (1)
        asm volatile("vfmv.v.f v18, %0" :: "f"(TWO) : "v18");
        asm volatile("vfnmsac.vv v18, v4, v8" ::: "v18");
        asm volatile("vfmul.vv   v8,  v8, v18" ::: "v8");                     // (2)
        asm volatile("vfmv.v.f v18, %0" :: "f"(TWO) : "v18");
        asm volatile("vfnmsac.vv v18, v4, v8" ::: "v18");
        asm volatile("vfmul.vv   v8,  v8, v18" ::: "v8");                     // (3) y = 1/d
        asm volatile("vmflt.vf  v0, v16, %0" :: "f"(ZERO) : "v0");            // v < 0 
        asm volatile("vmv.v.v   v4, v28" ::: "v4");                           // num = 1      
        asm volatile("vmerge.vvm v4, v4, v10, v0" ::: "v4");                  // num = v<0 ? e : 1 (vd == vs2)
        asm volatile("vfmul.vv  v4, v4, v8" ::: "v4");                        // o = num * y 
        asm volatile("vse32.v v4, (%0)" :: "r"(op + d) : "memory");

        // ===== phase 4: quaternion normalize =====
        asm volatile("vfmul.vv  v8, v6,  v6" ::: "v8");                       // n2 = w*w        
        asm volatile("vfmacc.vv v8, v12, v12" ::: "v8");                      // + x*x      
        asm volatile("vfmacc.vv v8, v14, v14" ::: "v8");                      // + y*y       
        asm volatile("vfmacc.vv v8, v30, v30" ::: "v8");                      // + z*z      
        asm volatile("vfmax.vf  v8, v8, %0" :: "f"(FLOOR) : "v8");
        asm volatile("vsrl.vi   v10, v8, 1" ::: "v10");
        asm volatile("vrsub.vx  v10, v10, %0" :: "r"(RSQ) : "v10");           // y0 = M - bits/2 
        asm volatile("vfmul.vf  v8, v8, %0" :: "f"(HALF) : "v8");             // h = n2/2 
        asm volatile("vfmv.v.f v18, %0" :: "f"(C15) : "v18");
        asm volatile("vfmul.vv   v16, v10, v10" ::: "v16");        // t = y*y         
        asm volatile("vfnmsub.vv v16, v8,  v18" ::: "v16");        // t = 1.5 - t*h  
        asm volatile("vfmul.vv   v10, v10, v16" ::: "v10");        // (1)            
        asm volatile("vfmul.vv   v16, v10, v10" ::: "v16");
        asm volatile("vfnmsub.vv v16, v8,  v18" ::: "v16");
        asm volatile("vfmul.vv   v10, v10, v16" ::: "v10");        // (2)            
        asm volatile("vfmul.vv   v16, v10, v10" ::: "v16");
        asm volatile("vfnmsub.vv v16, v8,  v18" ::: "v16");
        asm volatile("vfmul.vv   v10, v10, v16" ::: "v10");        // (3) rsqrt   
        asm volatile("vfmul.vv v6,  v6,  v10" ::: "v6");
        asm volatile("vfmul.vv v12, v12, v10" ::: "v12");
        asm volatile("vfmul.vv v14, v14, v10" ::: "v14");
        asm volatile("vfmul.vv v30, v30, v10" ::: "v30");
        asm volatile("vse32.v v6, (%0)" :: "r"(qw + d) : "memory");
        asm volatile("vse32.v v12, (%0)" :: "r"(qx + d) : "memory");
        asm volatile("vse32.v v14, (%0)" :: "r"(qy + d) : "memory");
        asm volatile("vse32.v v30, (%0)" :: "r"(qz + d) : "memory");

        d += vl;
    }
}

int gs_s1_spatz_task(void)
{
    volatile gs_s1_params_t *params;
    uintptr_t params_addr;

    params_addr = mmio32(SPATZ_DATA);
    params      = (volatile gs_s1_params_t *)params_addr;

    s1_batch(params);

    return 0;
}

