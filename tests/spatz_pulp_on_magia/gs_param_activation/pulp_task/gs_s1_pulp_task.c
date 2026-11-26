#include "tile.h"
#include "gs_s1_params.h"
#include "gs_s1_pulp_math.h"

#define NB_CORES (8)

static void gs_s1_entry(void *arg)
{
    const volatile gs_s1_params_t *p = (const volatile gs_s1_params_t *)arg;
    const uint32_t N = p->count; 
    const uint32_t S = p->stride;
    const float *in = (const float *)p->in;
    float *out = (float *)p->out;

    gs_s1_act_core(N, S, in, in + 3 * S, in + 7 * S, out, out + 3 * S, out + 7 * S, cl_core_id());
    // N: number of Gaussians
    // S: elements per row (stride)
    // in: pointer to input data (raw_scale, raw_rot, raw_opacity)
    // in + 3 * S: pointer to raw_rot (w, x, y, z)
    // in + 7 * S: pointer to raw_opacity
    // out: pointer to output data (scale, rot, opacity)
    // out + 3 * S: pointer to output rot (w, x, y, z)
    // out + 7 * S: pointer to output opacity
    // cl_core_id(): returns the core ID (0 to 7)
}

int gs_s1_pulp_task(void *data)
{
    cl_eu_team_fork(NB_CORES, gs_s1_entry, data);
    return 0;
}

