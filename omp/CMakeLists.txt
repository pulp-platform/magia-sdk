# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# Device-side OpenMP runtime for MAGIA (port of HERO libhero/src/device).
# OBJECT, not STATIC: main() is defined here and called by the crt0 of `runtime`.
# The host is RTEMS on Cheshire (cpu-benchmarks-collection, libopenmptargetmagia):
# it loads this ELF, prepares the mailboxes and sends START/STOP.
# OMP_SELF_TEST=ON: tile 0 also acts as a fake host (test_*.c of each test), to
# run the tests on GVSoC alone, without QEMU/RTEMS.

option(OMP_SELF_TEST "omptarget: the device also acts as a fake host" OFF)

# Provides HERO_FOUND and omp_hero_kernels()
include(${CMAKE_CURRENT_LIST_DIR}/hero_magia.cmake)

add_library(omptarget OBJECT
  src/omptarget_magia.c
  src/sw_mailbox.c
  src/kmp_magia.c
  src/rv32_host_api.c   # rv32_host_load/store_uintN: __host pointers (omp_tc=llvm23)
)

target_include_directories(omptarget PUBLIC include)

# hal: FractalSync and event unit drivers for the mesh-wide barriers (kmp_magia.c).
# The SDK links with -nostdlib. Kernels built by the HERO LLVM 15 turn C float
# arithmetic into soft-float calls (__mulsf3, __addsf3, ...): take them from libgcc.
# With the CV32 llc now used (hero_magia.cmake) floats use zfinx instructions,
# so libgcc is only a safety net for helpers the compiler may still call, e.g.
# 64-bit division (__udivdi3) or double arithmetic.
target_include_directories(omptarget PRIVATE $<TARGET_PROPERTY:hal,INTERFACE_INCLUDE_DIRECTORIES>)
# mglib headers: mg_idma_wait() (static inline) for omp_magia_idma_wait() in kmp_magia.c
target_include_directories(omptarget PRIVATE $<TARGET_PROPERTY:mglib,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(omptarget INTERFACE hal)
# compiler=LLVM: the same helpers come from compiler-rt, linked by `runtime`
if(NOT COMPILER_NAME STREQUAL "LLVM")
  target_link_libraries(omptarget INTERFACE gcc)
endif()

if(OMP_SELF_TEST)
  target_compile_definitions(omptarget PRIVATE OFFLOAD_SELF_TEST)
endif()

# Kernels from the LLVM 23 clang (make build omp_tc=llvm23): PUBLIC so that the
# fake hosts (test_*.c) read the llvm_offload_entries table (omp_offload_entries.h)
if(OMP_TOOLCHAIN STREQUAL "llvm23")
  target_compile_definitions(omptarget PUBLIC OMP_TC_LLVM23)
endif()

# Use the include dirs and compile options of `runtime` without linking it:
# runtime lists crt0.S and io.c as PUBLIC sources, so linking it here would
# compile them into omptarget and again into the test (duplicate symbols).
target_include_directories(omptarget PRIVATE $<TARGET_PROPERTY:runtime,INTERFACE_INCLUDE_DIRECTORIES>)
target_compile_options(omptarget PRIVATE $<TARGET_PROPERTY:runtime,INTERFACE_COMPILE_OPTIONS>)

# UBSan (make build ubsan=1, see the top CMakeLists.txt); empty otherwise.
target_compile_options(omptarget PRIVATE ${MAGIA_UBSAN_FLAGS})

# Workaround for an internal compiler error in the SDK CORE-V GCC 14.1: with
# xcvmem it emits register+register stores (cv.sb) in the byte copy of
# rb_device_put (ringbuf.h) and crashes. Files including ringbuf.h are built
# without xcvmem. The last -march on the command line wins.
string(REPLACE "_xcvmem" "" OMP_ISA "${ISA}")
set(OMP_ISA "${OMP_ISA}" CACHE INTERNAL "ISA for the OpenMP code (without xcvmem)")
set_source_files_properties(src/omptarget_magia.c src/sw_mailbox.c
  PROPERTIES COMPILE_OPTIONS "-march=${OMP_ISA}")
