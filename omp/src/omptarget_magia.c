// omptarget_magia.c - device-side OpenMP runtime for MAGIA v4.
//
// Minimal port of HERO2/sw/libhero/src/device/omptarget.c (main +
// gomp_offload_manager); sw_mailbox.c/.h are taken unchanged from HERO.
// Differences from HERO:
//   - core ID and cycles come from the magia-sdk (get_hartid, perf_init,
//     perf_get_cycles) instead of snitch_runtime.h;
//   - the mailbox addresses are read from the "ready" cell in L2
//     (offload_layout.h) instead of LETTER_0/1;
//   - shared variables are plain globals (placed in L2) instead of .noinit_l1;
//   - offloadArgs is loaded in full (HERO wrote only the low 32 bits);
//   - main() returns after STOP: crt0 writes TEST_END and GVSoC exits.
//   - OpenMP execution model instead of HERO's SPMD one: only tile 0 serves
//     the mailbox and runs the target regions (initial thread); the other
//     tiles are the threads of "omp parallel" regions (kmp_magia.c).

#include <stdint.h>
#include "tile.h"              // magia-sdk: get_hartid, perf_init, perf_get_cycles, printf
#include "fsync.h"
#include "eventunit.h"
#include "common/ringbuf.h"
#include "sw_mailbox.h"
#include "offload_layout.h"
#include "kmp_magia.h"

// Stack in L2 for the target regions run by tile 0. The variables of a target
// region are shared with the tiles of an "omp parallel" (the microtask gets
// pointers to them), but the tile stack (0x10000-0x1FFFF) is a per-tile alias:
// another tile reading the same address sees its own stack. On a stack in L2
// (.bss) they have the same address for every tile. Only used with more than
// one tile, because it is slower than the local stack.
#if NUM_HARTS > 1
#define OMP_L2_STACK_SIZE 0x2000
static uint8_t omp_l2_stack[OMP_L2_STACK_SIZE] __attribute__((aligned(16)));
#endif

// fn(arg) on the stack whose top is stack_top (ilp32: a0 = fn, a1/a2 = arg,
// a3 = stack_top). The old sp and ra are saved on the new stack.
void omp_call_on_stack(void (*fn)(uint64_t), uint64_t arg, void *stack_top);
__asm__(
    "    .text\n"
    "    .globl omp_call_on_stack\n"
    "    .type  omp_call_on_stack, @function\n"
    "omp_call_on_stack:\n"
    "    mv   t0, sp\n"
    "    addi sp, a3, -16\n"
    "    sw   ra, 12(sp)\n"
    "    sw   t0, 8(sp)\n"
    "    mv   t1, a0\n"
    "    mv   a0, a1\n"
    "    mv   a1, a2\n"
    "    jalr t1\n"
    "    lw   ra, 12(sp)\n"
    "    lw   t0, 8(sp)\n"
    "    mv   sp, t0\n"
    "    ret\n"
    "    .size  omp_call_on_stack, .-omp_call_on_stack\n");

// Shared between cores (.noinit_l1 in HERO)
static void (*volatile offloadFn)(uint64_t);
static volatile uint64_t offloadArgs;

// Wait for START -> run the kernel -> reply DONE (HERO omptarget.c:48).
// Tile 0 only.
static int gomp_offload_manager(void)
{
    uint32_t cmd = 0, data = 0, word = 0;
    uint32_t cycles = 0;

    while (1) {
        mailbox_read(&cmd, 1);
        if (cmd == MBOX_DEVICE_STOP) {
            break;
        } else if (cmd == MBOX_DEVICE_LOGLVL) {
            mailbox_read(&data, 1);
            continue;
        } else if (cmd != MBOX_DEVICE_START) {
            printf("[magia] unknown command 0x%08x\n", cmd);
            break;
        }
        mailbox_read(&word, 1);  offloadFn   = (void (*)(uint64_t))(uintptr_t)word;
        mailbox_read(&word, 1);  offloadArgs = (uint64_t)word;
        mailbox_read(&data, 1);  // miss handler count, unused
        cycles = perf_get_cycles();

#if NUM_HARTS > 1
        omp_call_on_stack(offloadFn, offloadArgs, omp_l2_stack + OMP_L2_STACK_SIZE);
#else
        offloadFn(offloadArgs);       // single tile: nothing is shared, keep the fast local stack
#endif

        cycles = perf_get_cycles() - cycles;
        mailbox_write(MBOX_DEVICE_DONE);
        mailbox_write(cycles);        // kernel cycles
        mailbox_write(0);             // DMA wait cycles (not measured)
        mailbox_write(0);             // perf: tot
        mailbox_write(0);             // perf: dma
        mailbox_write(0);             // perf: issue
        mailbox_write(0);             // perf: compute
    }
    return 0;
}

// OFFLOAD_SELF_TEST: the core also acts as the host (fake host in test_offload.c).
// TODO(RTEMS host): on the real host this is done by libomptarget + plugin.
#ifdef OFFLOAD_SELF_TEST
void fake_host_before(void);
int  fake_host_after(void);
#endif

int main(void)
{
    uint32_t id = get_hartid();  //Uses CSR

    // FractalSync + event unit for the mesh-wide barriers (every tile)
    fsync_init();
    eu_init();
    eu_fsync_init(0);

    if (id != 0)
        return kmp_worker_loop();         // tiles 1..N-1: threads of "omp parallel"

    perf_init();

    printf("[magia] entered omptarget main (%d tiles)\n", NUM_HARTS);

#ifdef OFFLOAD_SELF_TEST
    fake_host_before();                   // writes the mailboxes and the "ready" flag
#endif

    // Device side of the "ready" cell protocol (offload_layout.h)
    while (*(volatile uint32_t *)OFL_READY_FLAG != OFL_READY_MAGIC) { }
    asm volatile("fence r,r" ::: "memory");
    g_h2a_mbox = (volatile struct ring_buf *)(uintptr_t)*(volatile uint32_t *)OFL_H2A_ADDR;
    g_a2h_mbox = (volatile struct ring_buf *)(uintptr_t)*(volatile uint32_t *)OFL_A2H_ADDR;

    // Consume the flag after reading the addresses, so the next run does not see it valid
    asm volatile("fence r,w" ::: "memory");
    *(volatile uint32_t *)OFL_READY_FLAG = 0;

    printf("[magia] mailboxes found, entering gomp_offload_manager\n");
    gomp_offload_manager();
    printf("[magia] STOP received, exiting\n");

    kmp_workers_exit();                   // release the other tiles

#ifdef OFFLOAD_SELF_TEST
    return fake_host_after();             // 0 = PASS
#else
    return 0;
#endif
}
