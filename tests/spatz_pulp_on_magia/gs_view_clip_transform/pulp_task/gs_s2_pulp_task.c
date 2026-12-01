// PULP cluster task of stage 2: fusion kernel ----- world-to-view / world-to-clip 
// transform and near flag for Gaussians [0, count) of the chunk
//
// Programming model: pure SPMD, no inter-core/tile2tile communication(baseline version) 
// Core c takes Gaussians c, c + 8, c + 16, ... (consecutive words to different L1 banks)

#include "tile.h"
#include "gs_s2_params.h"
#include "gs_s2_pulp_math.h"

static void gs_s2_entry(void *arg)
{
    const volatile gs_s2_params_t *p = (const volatile gs_s2_params_t *)arg;

    // N: Gaussians of this engine
    // S: SoA row length
    // in / out: row 0 of input (x y z) and output (vx vy vz hx hy hz hw near)
    gs_s2_w2c_loop(p->count, p->stride, (const float *)p->in, (float *)p->out, p, cl_core_id());
}

int gs_s2_pulp_task(void *data)
{
    cl_eu_team_fork(NB_CORES, gs_s2_entry, data);
    return 0;
}

