#include <stdint.h>

#include "tile.h"
#include "redmule.h"

void hello_redmule(uint32_t tid)
{
    uint32_t status;

    redmule_init();
    status = HWPE_READ(REDMULE_STATUS);
    printf("[REDMULE][tile %u] Hello from RedMulE! (STATUS = 0x%08x)\n", tid, status);
}
