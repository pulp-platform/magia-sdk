# Copyright 2024-2025 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Moritz Scherer <scheremo@iis.ee.ethz.ch>
# Viviane Potocnik <vivianep@iis.ee.ethz.ch>
# Philip Wiese <wiesep@iis.ee.ethz.ch>
# Alberto Dequino <alberto.dequino@unibo.it>

add_library(runtime STATIC)

file(GLOB_RECURSE ASM_SOURCES
  "src/crt0.S"
)

file(GLOB_RECURSE C_SOURCES
  "src/*.c"
)

set_property(SOURCE ${ASM_SOURCES} PROPERTY LANGUAGE ASM)

target_sources(runtime
  PUBLIC
  ${ASM_SOURCES}
  ${C_SOURCES}
)

target_include_directories(runtime
  PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}/include
  ${CMAKE_SOURCE_DIR}/hal/include
)

target_compile_options(runtime
  PUBLIC
  -O3
  # Prevent GCC from turning the hand-written memset/memcpy/memmove loops in
  # io.c into calls to memset/memcpy/memmove (infinite self-recursion → stack
  # overflow). -ffreestanding does NOT disable this; -O2/-O3 enable
  # -ftree-loop-distribute-patterns which does the loop->libcall rewrite.
  # The values below come from the Makefile (make build), which sets their defaults. They have no
  # default here: a variable missing on a hand-written cmake command line becomes an empty macro
  # (e.g. -DCLEAR_BSS=) and the first `#if` testing it fails to compile (docs/usage.md).
  -DEVAL=${EVAL}
  -DFSYNC_MM=${FSYNC_MM}
  -DIDMA_MM=${IDMA_MM}
  -DREDMULE_MM=${REDMULE_MM}
  -DSTALLING=${STALLING}
  -D${CONTROL_CORE}
  -DPROFILE_CMP=${PROFILE_CMP}
  -DPROFILE_CMI=${PROFILE_CMI}
  -DPROFILE_CMO=${PROFILE_CMO}
  -DPROFILE_SNC=${PROFILE_SNC}
  -DCLEAR_BSS=${CLEAR_BSS}
  -DAMO_BARRIER=${AMO_BARRIER}
  -DFSYNC=${FSYNC}
)

target_compile_options(runtime
  PUBLIC
  -march=${ISA}
  -mabi=${ABI}
  -D__riscv__
  -fdata-sections -ffunction-sections #ZL-MOD 03072025
  -Wno-incompatible-pointer-types #ZL-MOD 03072025
  -Wno-int-conversion #ZL-MOD 03072025
  -fno-builtin-printf
)

if (NOT (${COMPILER_NAME} STREQUAL "LLVM"))
target_compile_options(runtime
  PUBLIC
  -fno-tree-loop-distribute-patterns
)
endif ()


target_link_options(runtime
  PUBLIC
  -L${CMAKE_CURRENT_LIST_DIR}
  -Tlink.ld
  -march=${ISA}
  -mabi=${ABI}
  -nostartfiles
  -nostdlib
  -ffreestanding
  -Wno-incompatible-pointer-types #ZL-MOD 03072025
  -Wno-int-conversion #ZL-MOD 03072025
  -Wl,--gc-sections #ZL-MOD 03072025
)

if (${COMPILER_NAME} STREQUAL "LLVM")
target_link_libraries(runtime PUBLIC c clang_rt.builtins)
endif ()

# Build bootrom only when Spatz tests are enabled.
if(SPATZ_TESTS)
    add_spatz_bootrom()
endif()
