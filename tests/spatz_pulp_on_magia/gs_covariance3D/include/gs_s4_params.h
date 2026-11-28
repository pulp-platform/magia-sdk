// gs_covariance3D -- shared between the CV32 core, Spatz and PULP
//
// Stage 4 of the 3DGS preprocessing chain: 3D covariance of every Gaussian from
// its scale s and quaternion q = r + xi + yj + zk (scale_modifier = 1, standard)
//
//   cov3D = R diag(s)^2 R^T = M M^T,   M = R diag(s)   (R: rotation matrix of q)
//
//      diag(sx,sy,sz) = |sx , 0 , 0| means building a diagonal matrix
//                       | 0 ,sy , 0|
//                       | 0,  0 ,sz|
//
// Data layout: structure of arrays. Row r of a block of `stride` Gaussians starts
// at base + r * stride * 4, column = Gaussian idx.
//   in : sx sy sz | qr qx qy qz                       (7 rows)
//   out: cov00 cov01 cov02 cov11 cov12 cov22          (6 rows)
//
// Every tile streams GS_S4_NT Gaussians from L2 through L1 in chunks of GS_S4_CB,
// with double buffering. On each chunk Spatz takes [0, GS_S4_SPATZ) and the PULP
// cluster takes [GS_S4_SPATZ, GS_S4_CB) at the same time.

#ifndef GS_S4_PARAMS_H_
#define GS_S4_PARAMS_H_

#include <stdint.h>

#define GS_S4_NT      4096
#define GS_S4_CB      1024
#define GS_S4_SPATZ   368     // Spatz share of a chunk (balance point: Spatz 16.9 c/G, PULP 9.4 c/G)
#define GS_S4_NIN     7
#define GS_S4_NOUT    6
#define GS_S4_FLOP    67

#if (GS_S4_SPATZ % 16) != 0 || ((GS_S4_CB - GS_S4_SPATZ) % 8) != 0
#error "GS_S4_SPATZ must be a multiple of 16 and (GS_S4_CB - GS_S4_SPATZ) a multiple of 8"
#endif

#define GS_S4_HALF_BITS  0x3F000000   // 0.5f

// L1 layout offset
#define GS_S4_L1_OFF_SPATZ_P  (0x000)   // for Spatz
#define GS_S4_L1_OFF_PULP_P   (0x080)   // for PULP
#define GS_S4_L1_OFF_BUF      (0x400)   // 2 buffers: IN [NIN][CB] then OUT [NOUT][CB]
#define GS_S4_L1_BUF_SIZE     ((GS_S4_NIN + GS_S4_NOUT) * 4 * GS_S4_CB)

typedef struct {
    uint32_t in;
    uint32_t out;
    uint32_t count;
    uint32_t stride;
} gs_s4_params_t;

#endif

