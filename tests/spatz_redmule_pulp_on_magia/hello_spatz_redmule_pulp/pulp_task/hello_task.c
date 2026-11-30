#include "tile.h"

#define HSRP_PRINT_GAP (2000)

static void hello_pulp_entry(void *arg)
{
    const uint32_t local_id = cl_core_id();
    const uint32_t tile_id  = cl_tile_id();
    const uint32_t hartid   = get_hartid();

    (void)arg;
    wait_nop((tile_id * PULP_CORE_COUNT + local_id) * HSRP_PRINT_GAP);
    printf("[PULP][tile %u core %u hartid %u] Hello from PULP!\n", tile_id, local_id, hartid);
}

void hello_srp_pulp_task(void)
{
    cl_eu_team_fork(PULP_CORE_COUNT, hello_pulp_entry, 0);
}
