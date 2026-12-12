// Stage 2 gs_view_clip_transform -- shared between the CV32 control core, the Spatz and the
// PULP cluster.
//
//   [vx vy vz hx hy hz hw] = [x y z 1] * M     M = [V^T | (P V)^T], 4 x 7
//   near = vz > 0.2  (0 / 1)
//
// Every tile streams GS_S2_NT Gaussians from L2 through L1 in chunks of GS_S2_CB,
// with double buffering. On each chunk Spatz takes [0, GS_S2_SPATZ) and the PULP
// cluster takes [GS_S2_SPATZ, GS_S2_CB) at the same time.

// The memory mapping is be like:
//       0x000             0x080           0x100              0x400                   0x3400                        0xB400                      0x16400               
// [ Spatz params ]       [    PULP params   ][    not used     ][     buf0: IN         ][      7 rows near(u32)       ] [     buf1: same layout   ] 
//       128B                     128B                                x,y,z: 3rows*4B          vx,vy,vz,hx,hy,hz,hw                 ......
// 
// for example: In Spatz params area
// +0 in     : input row0 addr
// +4 out    : output row0 addr
// +8 count  : Gaussians num of engine
// +12stride : S = 1024
// +16...+127: fused M, row-major 4*7
// 
// Spatz block: in = buf, count = 320
// PULP  block: in = buf+320*4, count = 704

#ifndef GS_S2_PARAMS_H_
#define GS_S2_PARAMS_H_

#include <stdint.h>

#define GS_S2_NT      4096    // Gaussians streamed per tile
#define GS_S2_CB      1024    // chunk size (Gaussians per L1 buffer)
#define GS_S2_SPATZ   384     // Spatz share of a chunk, multiple of 16
#define GS_S2_NIN     3       // SoA rows in
#define GS_S2_NOUT    8       // SoA rows out
#define GS_S2_NM      7       // columns of the fused matrix output
#define GS_S2_NEAR_Z  0.2f
#define GS_S2_FLOP    42

// L1 layout (offsets from the tile's L1 base; L1 data is 0xDFFFF bytes)
#define GS_S2_L1_OFF_SPATZ_P  (0x000)   // gs_s2_params_t for Spatz
#define GS_S2_L1_OFF_PULP_P   (0x080)   // gs_s2_params_t for PULP
#define GS_S2_L1_OFF_BUF      (0x400)   // 2 buffers: IN [NIN][CB] then OUT [NOUT][CB]
#define GS_S2_L1_BUF_SIZE     ((GS_S2_NIN + GS_S2_NOUT) * 4 * GS_S2_CB)

typedef struct {
    uint32_t in;        // L1 address of input  row 0(the offset)
    uint32_t out;       // L1 address of output row 0(the offset)
    uint32_t count;
    uint32_t stride;    // SoA row length(= GS_S2_CB)
    float    m[4 * GS_S2_NM];   // fused matrix M, row-major 4 x 7 (row 3 = addend)
} gs_s2_params_t;
// 128B

#endif

