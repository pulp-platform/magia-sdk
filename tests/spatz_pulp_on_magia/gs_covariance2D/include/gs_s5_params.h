// gs_covariance2D -- shared between the CV32 core, Spatz and PULP
//
//   r   = 1 / tz
//   u   = clamp(tx * r, +-1.3 tanx)        v = clamp(ty * r, +-1.3 tany)
//   J   = | fx r   0    -fx  u  r |        T = J W  (2 x 3, W: world-to-view rotation)
//         |  0    fy r  -fy  v  r |
//   cov2D = T cov3D T^T  ->  xx xy yy
//
// With a = fx (W0 - u W2) and b = fy (W1 - v W2), T0 = r a and T1 = r b, so
//   xx = r^2 a^T S a,  xy = r^2 b^T S a,  yy = r^2 b^T S b   (S = cov3D)
// fx W0, fx W2, fy W1, fy W2 come with the dataset (gs_s5_cam); the CV32 core
// copies them into the parameter block of both engines.
//
// Data layout: structure of arrays. Row r of a block of `stride` Gaussians starts
// at base + r * stride * 4, column = Gaussian idx.
//   in : tx ty tz | c00 c01 c02 c11 c12 c22     (9 rows)
//   out: xx xy yy                               (3 rows)

#ifndef GS_S5_PARAMS_H_
#define GS_S5_PARAMS_H_

#include <stdint.h>

#define GS_S5_NT      4096
#define GS_S5_CB      1024
#ifndef GS_S5_SPATZ
#define GS_S5_SPATZ   416     // Spatz share of a chunk: fastest of the sweep (alone: Spatz 19.3 c/G, PULP 13.6 c/G)
#endif
#define GS_S5_NIN     9
#define GS_S5_NOUT    3
#define GS_S5_FLOP    79

#if (GS_S5_SPATZ % 16) != 0 || ((GS_S5_CB - GS_S5_SPATZ) % 8) != 0
#error "GS_S5_SPATZ must be a multiple of 16 and (GS_S5_CB - GS_S5_SPATZ) a multiple of 8"
#endif

#define GS_S5_ONE_BITS   0x3F800000u   // 1.0f
#define GS_S5_RCP_MAGIC  0x7EF311C3u   // bits(1/|z|) ~ MAGIC - bits(|z|) (same as stage 3)
#define GS_S5_ABS_MASK   0x7FFFFFFFu

// camera block (gs_s5_params_t.cam)
#define GS_S5_CAM_A0     0    // fx W0  (3 floats)
#define GS_S5_CAM_U0     3    // fx W2
#define GS_S5_CAM_B1     6    // fy W1
#define GS_S5_CAM_V1     9    // fy W2
#define GS_S5_CAM_LX     12   // 1.3 tanx
#define GS_S5_CAM_LY     13   // 1.3 tany
#define GS_S5_CAM_N      14

// L1 layout offset
#define GS_S5_L1_OFF_SPATZ_P  (0x000)   // for Spatz
#define GS_S5_L1_OFF_PULP_P   (0x080)   // for PULP
#define GS_S5_L1_OFF_BUF      (0x400)   // 2 buffers: IN [NIN][CB] then OUT [NOUT][CB]
#define GS_S5_L1_BUF_SIZE     ((GS_S5_NIN + GS_S5_NOUT) * 4 * GS_S5_CB)

typedef struct {
    uint32_t in;
    uint32_t out;
    uint32_t count;
    uint32_t stride;
    float    cam[GS_S5_CAM_N];
} gs_s5_params_t;

#endif

