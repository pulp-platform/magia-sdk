// PULP task of stage 5: 2D covariance for GS [0, count) of the chunk
// Programming model: pure SPMD, no inter-core/tile2tile communication
// Core c takes Gaussians c, c + 8, c + 16, ...

#include "tile.h"
#include "gs_s5_params.h"
#include "gs_s5_pulp_math.h"

static void gs_s5_entry(void *arg)
{
    const volatile gs_s5_params_t *p = (const volatile gs_s5_params_t *)arg;
    gs_s5_cov2d_loop(p->count, p->stride, (const float *)p->in, (float *)p->out, p, cl_core_id());
}

int gs_s5_pulp_task(void *data)
{
    cl_eu_team_fork(NB_CORES, gs_s5_entry, data);
    return 0;
}

