// gs_stage1_activation_streaming -- shared between the CV32 control core, the Spatz
// and the PULP cluster.
//
// Stage 1 of the 3DGS preprocessing chain: activation of the raw 3DGS parameters.
//
//   scale   = exp(raw_scale)                 3 rows
//   rot     = raw_rot / |raw_rot|            4 rows (w, x, y, z)
//   opacity = sigmoid(raw_opacity)
//           = 1 / (1 + exp(-raw_opacity))    1 row
//
// Every tile streams GS_S1_NT Gaussians from L2 through L1 in chunks of GS_S1_CB, with double-buffering
// On each chunk Spatz takes [0, GS_S1_SPATZ) and the PULP cluster
// takes [GS_S1_SPATZ, GS_S1_CB) at the same time.

#ifndef GS_S1_PARAMS_H_
#define GS_S1_PARAMS_H_
#include <stdint.h>

#define GS_S1_NT      4096   // Streaming Gaussians per tile
#define GS_S1_CB      2048   // chunk size (Gaussians per L1 buffer)      
#define GS_S1_SPATZ   512    // Spatz share of a chunk, multiple of 16    
#define GS_S1_NIN     8      // SoA rows in  (same as in gs_s1_data.h)
#define GS_S1_NOUT    8      // SoA rows out
#define GS_S1_FLOP    95     // useful FLOP per Gaussian

// L1 layout (offsets from the tile's L1 base; L1 data is 0xDFFFF bytes)
#define GS_S1_L1_OFF_SPATZ_P  (0x000)   // gs_s1_params_t for Spatz
#define GS_S1_L1_OFF_PULP_P   (0x080)   // gs_s1_params_t for PULP 
#define GS_S1_L1_OFF_BUF      (0x400)   // 2 buffers: IN [NIN][CB] then OUT [NOUT][CB] 
#define GS_S1_L1_BUF_SIZE     ((GS_S1_NIN + GS_S1_NOUT) * 4 * GS_S1_CB)

// Engine parameter block (one per engine, in L1, written by CV32)
typedef struct {
    uint32_t in;        // L1 address of input row 0 
    uint32_t out;       // L1 address of output row 0                       
    uint32_t count;     // Gaussians num                   
    uint32_t stride;    // SoA row length in elements (= GS_S1_CB)                                       
} gs_s1_params_t; // 16 B

#endif

