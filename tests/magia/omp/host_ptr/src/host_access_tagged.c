// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// host_access_tagged.c - rv32_host_load/store_uintN for test_omp_host_ptr that
// check the upper half of every host address.
//
// MAGIA has no address extension, so the test cannot reach host memory above
// 4 GiB. What it can check is that the upper half of a __host pointer reaches
// the access functions intact: after a load of a pointer from host memory, a
// getelementptr, or inside the loops the legalizer makes of memcpy / memmove /
// memset. With all-zero upper halves a legalizer that dropped them would pass.
//
// So the fake host (test_host_ptr.c) gives the device host addresses with
// HP_HOST_HI in the upper half: the descriptor address (kernel argument) and
// the pointer members src, dst, blk. The kernel passes the upper half of its
// argument to hp_set_host_hi() before any access. Then every access must have:
//   - address in L2 (lower half >= HP_L2_START): upper half == HP_HOST_HI;
//   - address below L2 (tile memory, from a native pointer cast to __host,
//     zero-extended): upper half == 0.
// Anything else is recorded (count, first operation and address) and the
// access goes on with the lower half, as in omp/src/rv32_host_api.c: the
// fake host reports it after the region. Stopping the hart instead would hang
// the run (the other tiles wait at the final barrier, and in the self test
// tile 0 is also the fake host).
//
// With hp_set_host_hi(0) (the RTEMS host gives plain L2 addresses) the
// functions behave as those of the runtime: a non-zero upper half is an access
// above 4 GiB and stops the hart (MAGIA_EXIT_HOST_ADDR).
//
// These definitions are strong and replace the weak ones of the omptarget
// library. Built with GCC as part of the test, never through addrspace(1).

#include <stdint.h>
#include "magia_trap.h"
#include "host_ptr.h"

// Start of L2 in the MAGIA v4 memory map (omp/include/offload_layout.h): host
// data (offload heap from OFL_HEAP_BASE) is above, tile memory (stacks, L1) far
// below. L2_BASE of tile_addr_map.h is the code region (0xCC00_0000), not this.
#define HP_L2_START 0xC0000000u

// Upper half expected for L2 addresses; 0 = no tag (behaviour of the runtime)
static volatile uint32_t hp_host_hi;
// Set to 1 by the first access checked against a non-zero tag (all tiles
// write the same value): the fake host checks that the tagged mode ran.
volatile uint32_t hp_host_hi_checked;
// Accesses with a lost or wrong upper half; the first one is kept (the tiles
// race on these, which is fine for a non-zero count and one example)
volatile uint32_t hp_host_hi_errors;
volatile uint64_t hp_host_hi_err_addr;
const char *volatile hp_host_hi_err_op;

void hp_set_host_hi(uint32_t hi)
{
    hp_host_hi = hi;
}

// Access above 4 GiB without a tag: as omp/src/rv32_host_api.c (never returns)
__attribute__((noinline, noreturn)) static void host_addr_halt(const char *op, uint64_t addr)
{
    uint32_t hartid;
    __asm__ volatile("csrr %0, mhartid" : "=r"(hartid));
    magia_puts("[MAGIA host access] hart ");
    magia_putdec(hartid);
    magia_puts(": ");
    magia_puts(op);
    magia_puts(" at hi=");
    magia_puthex((uint32_t)(addr >> 32)); // magia_puthex prints 0x%08x
    magia_puts(" lo=");
    magia_puthex((uint32_t)addr);
    magia_puts(" above 4 GiB, no address extension on MAGIA -> exit code ");
    magia_puthex(MAGIA_EXIT_HOST_ADDR);
    magia_putc('\n');
    magia_exit_code(MAGIA_EXIT_HOST_ADDR);
}

__attribute__((noinline)) static void host_tag_error(const char *op, uint64_t addr)
{
    if (!hp_host_hi_errors) {
        hp_host_hi_err_addr = addr;
        hp_host_hi_err_op   = op;
    }
    hp_host_hi_errors = hp_host_hi_errors + 1;
}

// Checks the upper half of addr and returns the lower one
static inline uint32_t host_lo(const char *op, uint64_t addr)
{
    const uint32_t hi       = (uint32_t)(addr >> 32);
    const uint32_t lo       = (uint32_t)addr;
    const uint32_t expected = hp_host_hi;

    if (!expected) {
        if (hi)
            host_addr_halt(op, addr);
    } else if (lo >= HP_L2_START) {
        if (hi != expected)
            host_tag_error(op, addr);
        hp_host_hi_checked = 1;
    } else if (hi) {
        host_tag_error(op, addr);
    }
    return lo;
}

#define HP_HOST_ACCESS(bits)                                                                       \
    uint##bits##_t rv32_host_load_uint##bits(uint64_t addr)                                        \
    {                                                                                              \
        return *(volatile uint##bits##_t *)(uintptr_t)host_lo("load" #bits, addr);                 \
    }                                                                                              \
    void rv32_host_store_uint##bits(uint64_t addr, uint##bits##_t val)                             \
    {                                                                                              \
        *(volatile uint##bits##_t *)(uintptr_t)host_lo("store" #bits, addr) = val;                 \
    }

HP_HOST_ACCESS(8)
HP_HOST_ACCESS(16)
HP_HOST_ACCESS(32)

// 64 bits: two 32-bit accesses, low word first (as in the runtime). The upper
// half is checked once; addr + 4 cannot carry into it (L2 is far below 4 GiB).
uint64_t rv32_host_load_uint64(uint64_t addr)
{
    const uint32_t lo = host_lo("load64", addr);
    const uint64_t l  = *(volatile uint32_t *)(uintptr_t)lo;
    const uint64_t h  = *(volatile uint32_t *)(uintptr_t)(lo + 4);
    return (h << 32) | l;
}

void rv32_host_store_uint64(uint64_t addr, uint64_t val)
{
    const uint32_t lo                        = host_lo("store64", addr);
    *(volatile uint32_t *)(uintptr_t)lo       = (uint32_t)val;
    *(volatile uint32_t *)(uintptr_t)(lo + 4) = (uint32_t)(val >> 32);
}
