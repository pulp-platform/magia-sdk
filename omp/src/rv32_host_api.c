// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// rv32_host_api.c - host memory access API called by the code that the RISC-V
// host pointer legalizer generates for `__host` pointers (see
// include/rv32_host_api.h).
//
// Aligned with host_access.c of the RV32 device runtime in the CV32 LLVM 23
// series (patch 0011, offload/plugins-nextgen/riscv32/device/src):
//   - accesses whose upper address half is zero are plain loads / stores with
//     the lower 32 bits (the host memory MAGIA sees: L2 with UMA);
//   - MAGIA has no address-extension register (rv32_plat_addrext_reg() == 0
//     in the terms of patch 0011), so an access above 4 GiB stops the hart:
//     here with a message on the GVSoC stdout and exit code
//     MAGIA_EXIT_HOST_ADDR (magia_trap.h), instead of the silent wfi loop of
//     rv32_plat_halt(), so that the test fails at once and not by timeout;
//   - all functions are weak: a platform with an extension mechanism (a
//     register, a remapping window, a DMA engine) replaces them as a whole.
//
// These functions must never access memory through addrspace(1) themselves:
// the legalizer skips functions named rv32_host_load_* / rv32_host_store_*
// (patch 0002). Built with GCC into the omptarget library, so every OpenMP
// test links it; only kernels built with omp_tc=llvm23 call it.

#include <stdint.h>
#include "magia_trap.h"
#include "rv32_host_api.h"

// Access above 4 GiB: report and end the hart (never returns)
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

#define RV32_HOST_ACCESS(bits)                                                                     \
    __attribute__((weak)) uint##bits##_t rv32_host_load_uint##bits(uint64_t addr)                  \
    {                                                                                              \
        if ((uint32_t)(addr >> 32))                                                                \
            host_addr_halt("load" #bits, addr);                                                    \
        return *(volatile uint##bits##_t *)(uintptr_t)(uint32_t)addr;                              \
    }                                                                                              \
    __attribute__((weak)) void rv32_host_store_uint##bits(uint64_t addr, uint##bits##_t val)       \
    {                                                                                              \
        if ((uint32_t)(addr >> 32))                                                                \
            host_addr_halt("store" #bits, addr);                                                   \
        *(volatile uint##bits##_t *)(uintptr_t)(uint32_t)addr = val;                               \
    }

RV32_HOST_ACCESS(8)
RV32_HOST_ACCESS(16)
RV32_HOST_ACCESS(32)

// 64 bits: two 32-bit accesses, low word first, as in patch 0011 (the address
// only needs 4-byte alignment). Each half goes through the checks above.
__attribute__((weak)) uint64_t rv32_host_load_uint64(uint64_t addr)
{
    const uint64_t lo = rv32_host_load_uint32(addr);
    const uint64_t hi = rv32_host_load_uint32(addr + 4);
    return (hi << 32) | lo;
}

__attribute__((weak)) void rv32_host_store_uint64(uint64_t addr, uint64_t val)
{
    rv32_host_store_uint32(addr, (uint32_t)val);
    rv32_host_store_uint32(addr + 4, (uint32_t)(val >> 32));
}
