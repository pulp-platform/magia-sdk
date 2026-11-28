#ifndef GS_S3_PARAMS_H_
#define GS_S3_PARAMS_H_

#include <stdint.h>

#define GS_S3_NT      4096
#define GS_S3_CB      1024    // chunk size (Gaussians per L1 buffer)
#define GS_S3_SPATZ   256     // Spatz share of a chunk (balance point: Spatz 7.7 c/G, PULP 3.0 c/G)
#define GS_S3_NIN     3       // SoA rows in
#define GS_S3_NOUT    2       // SoA rows out
#define GS_S3_FLOP    8       // useful FLOP per Gaussian: 1 add, 1 reciprocal, 2 mul, 2 fma (x2)

// Spatz works in strips of 32 (e32, LMUL = 4); each PULP core takes 2 Gaussians
// per loop, so it must be a multiple of 8 x 2.
#if (GS_S3_SPATZ % 32) != 0 || ((GS_S3_CB - GS_S3_SPATZ) % 16) != 0
#error "GS_S3_SPATZ must be a multiple of 32 and (GS_S3_CB - GS_S3_SPATZ) a multiple of 16"
#endif

// Reciprocal of w on the PULP cluster: 0 = magic initial guess + 3 Newton steps
// (fma only), 1 = fdiv.s. The cluster has a single, no-pipeline divider shared
// by its 8 cores (14 cycles per fdiv.s), so 1 is only for comparison.
// Spatz always uses Newton: MAGIA builds it with no DIVSQRT unit in magia-v4
// You can review it in targets/magia/include/utils/spatz_recip.h
#ifndef GS_S3_PULP_FDIV
#define GS_S3_PULP_FDIV  0
#endif

#define GS_S3_EPS_BITS   0x33D6BF95u   // 1e-7f
#define GS_S3_ONE_BITS   0x3F800000u   // 1.0f
#define GS_S3_RCP_MAGIC  0x7EF311C3u   // initial guess: bits(1/w) ~ MAGIC - bits(w), same as spatz_recip.h
#define GS_S3_ABS_MASK   0x7FFFFFFFu   // for mask

#define GS_S3_L1_OFF_SPATZ_P  (0x000)
#define GS_S3_L1_OFF_PULP_P   (0x080)
#define GS_S3_L1_OFF_BUF      (0x400)
#define GS_S3_L1_BUF_SIZE     ((GS_S3_NIN + GS_S3_NOUT) * 4 * GS_S3_CB)

typedef struct {
    uint32_t in;
    uint32_t out;
    uint32_t count;
    uint32_t stride;
    float    pix[4];    // sx, cx, sy, cy
    // px = (hx * rw) * sx + cx        sx = W / 2, cx = (W - 1) / 2
    // py = (hy * rw) * sy + cy        sy = H / 2, cy = (H - 1) / 2
} gs_s3_params_t;
// L1 address offset
#endif
