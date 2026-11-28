// PULP cluster task of stage 3: perspective division and NDC-to-pixel 
// mapping for Gaussians [0, count)
//
// Programming model: pure SPMD, no inter-core/tile2tile communication. 
// Core c takes Gaussians c, c + 8, c + 16, ... 

#include "tile.h"
#include "gs_s3_params.h"
#include "gs_s3_pulp_math.h"

static void gs_s3_entry(void *arg)
{
    const volatile gs_s3_params_t *p = (const volatile gs_s3_params_t *)arg;
    gs_s3_pix_loop(p->count, p->stride, (const float *)p->in, (float *)p->out, p, cl_core_id());
}

int gs_s3_pulp_task(void *data)
{
    cl_eu_team_fork(NB_CORES, gs_s3_entry, data);
    return 0;
}
