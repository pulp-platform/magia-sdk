// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// omp_offload_entries.h
//
// Device-side table of the "#pragma omp target" kernels, read by the fake
// hosts (test_*.c, OMP_SELF_TEST=ON) to find the kernels. The compiler emits
// one entry per kernel; layout and section depend on the toolchain chosen with
// `make build omp_tc=...` (omp/hero_magia.cmake):
//   - hero15: HERO LLVM 15, section "omp_offloading_entries",
//     struct of 20 bytes { addr, name, size, flags, reserved }
//   - llvm23 (default): LLVM 23 clang, section "llvm_offload_entries" (LLVM >= 20),
//     struct of 48 bytes { reserved, version, kind, flags, addr, name, size,
//     data, aux_addr } (llvm/Frontend/Offloading/Utility.h)
// Both sections are kept by targets/magia/link.ld; the linker defines
// __start_<section> / __stop_<section>.
// Iterate with:
//   for (struct tgt_offload_entry *e = OMP_ENTRIES_BEGIN; e < OMP_ENTRIES_END; e++)
//       ... e->addr, e->name ...

#pragma once
#include <stddef.h> // offsetof
#include <stdint.h>

#ifdef OMP_TC_LLVM23

struct tgt_offload_entry { // %struct.__tgt_offload_entry on RV32 (48 bytes)
    uint64_t reserved;     // must be 0
    uint16_t version;      // 1
    uint16_t kind;         // 1 = OpenMP
    uint32_t flags;
    void *addr;            // kernel address
    char *name;            // "__omp_offloading_<dev>_<file>_<fn>_l<line>"
    uint64_t size;
    uint64_t data;
    void *aux_addr;
} __attribute__((aligned(8)));

// Same layout as llvm::offloading::EntryTy and as struct __tgt_offload_entry
// of the RTEMS host (cpu-benchmarks-collection, ports/rtems/libopenmptargetmagia/
// omptarget_minimal.h), where the pointers are 64-bit (56 bytes)
_Static_assert(offsetof(struct tgt_offload_entry, addr) == 16 &&
               offsetof(struct tgt_offload_entry, size) == 24 &&
               offsetof(struct tgt_offload_entry, aux_addr) == 40 &&
               sizeof(struct tgt_offload_entry) == 48,
               "tgt_offload_entry differs from llvm::offloading::EntryTy on RV32");

extern struct tgt_offload_entry __start_llvm_offload_entries[];
extern struct tgt_offload_entry __stop_llvm_offload_entries[];
#define OMP_ENTRIES_BEGIN __start_llvm_offload_entries
#define OMP_ENTRIES_END   __stop_llvm_offload_entries

#else

struct tgt_offload_entry { // %struct.__tgt_offload_entry of the HERO clang (20 bytes)
    void *addr;            // kernel address (OmpKernelWrapper wrapper)
    char *name;            // "__omp_offloading_<dev>_<file>_<fn>_l<line>"
    uint32_t size;
    int32_t flags;
    int32_t reserved;
};

extern struct tgt_offload_entry __start_omp_offloading_entries[];
extern struct tgt_offload_entry __stop_omp_offloading_entries[];
#define OMP_ENTRIES_BEGIN __start_omp_offloading_entries
#define OMP_ENTRIES_END   __stop_omp_offloading_entries

#endif
