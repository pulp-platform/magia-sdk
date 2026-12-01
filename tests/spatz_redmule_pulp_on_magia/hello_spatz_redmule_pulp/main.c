#include "tile.h"
#include "eventunit.h"

#include "hello_srp_spatz_task_bin.h"
#include "hello_srp_pulp_task_bin.h"

#define WAIT_MODE WFE

void hello_redmule(uint32_t tid);

int main(void)
{
    const uint32_t tid = get_hartid();
    int errors = 0;

    printf("[CV32][tile %u] Hello Spatz+RedMulE+PULP Test\n", tid);

    eu_init();

    hello_redmule(tid);

    spatz_init(SPATZ_BINARY_START);
    spatz_run_task(HELLO_SRP_SPATZ_TASK);
    eu_spatz_wait(WAIT_MODE);
    if (spatz_get_exit_code() != 0) {
        printf("[CV32][tile %u] Spatz FAILED (exit code 0x%03x)\n", tid, spatz_get_exit_code());
        errors++;
    }
    spatz_clk_dis();

    pulp_init(PULP_BINARY_START);
    pulp_run_task(HELLO_SRP_PULP_TASK);
    eu_pulp_wait(WAIT_MODE);
    if (pulp_task_crashed()) {
        printf("[CV32][tile %u] PULP task crashed\n", tid);
        errors++;
    }

    printf("[CV32][tile %u] all engines done: %s\n", tid, errors ? "FAIL" : "PASS");
    return errors;
}
