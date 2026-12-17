// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// rv32_host_api.h - host memory access API of the mixed data model (CV32
// LLVM 23, omp_tc=llvm23).
//
// On the 32-bit MAGIA device offloaded from the 64-bit host, `__host`
// pointers (address space 1) are 64 bits wide. The RISC-V host pointer
// legalizer of llc (patch 0002, needs llc -riscv-host-pointers, see
// omp/hero_magia.cmake) rewrites every load and store through them into a
// call to these functions, implemented in src/rv32_host_api.c:
//
//   uintN_t rv32_host_load_uintN(uint64_t addr);            N = 8, 16, 32, 64
//   void    rv32_host_store_uintN(uint64_t addr, uintN_t val);
//
// Pointers, floats, doubles and small vectors are bit-cast to the integer of
// the same size by the legalizer. Kernels do not call these functions
// directly: they write `T __host *p` and use *p.

#ifndef RV32_HOST_API_H
#define RV32_HOST_API_H

#include <stdint.h>

uint8_t rv32_host_load_uint8(uint64_t addr);
uint16_t rv32_host_load_uint16(uint64_t addr);
uint32_t rv32_host_load_uint32(uint64_t addr);
uint64_t rv32_host_load_uint64(uint64_t addr);

void rv32_host_store_uint8(uint64_t addr, uint8_t val);
void rv32_host_store_uint16(uint64_t addr, uint16_t val);
void rv32_host_store_uint32(uint64_t addr, uint32_t val);
void rv32_host_store_uint64(uint64_t addr, uint64_t val);

#endif // RV32_HOST_API_H
