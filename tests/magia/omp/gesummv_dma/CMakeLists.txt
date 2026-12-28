# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# OpenMP gesummv offload with the iDMA moving data L2 <-> L1 (see gesummv for
# the version accessing L2 directly). src/kernels_gesummv_dma.c +
# src/gesummv_dma.h are compiled by the HERO clang and call the SDK iDMA
# driver: the include dirs of idma.h and tile_addr_map.h (macros and integer
# prototypes only, safe for the HERO clang) are passed to omp_hero_kernels().
# src/test_gesummv_dma.c is the fake host (same as gesummv).
#
#   make build tiles=2 spatz=0 omp_self_test=1 test=test_omp_gesummv_dma
#   make run   tiles=2 platform=gvsoc test=test_omp_gesummv_dma

set(TEST_NAME test_omp_gesummv_dma)

set(KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/kernels_gesummv_dma.o)
omp_hero_kernels(${KERNELS_OBJ}
  ${CMAKE_CURRENT_LIST_DIR}/src/kernels_gesummv_dma.c
  ${CMAKE_SOURCE_DIR}/hal/include
  ${CMAKE_SOURCE_DIR}/targets/${TARGET_PLATFORM}/include)

set(HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/src/test_gesummv_dma.c)

add_executable(${TEST_NAME} ${HOST_SRC} ${KERNELS_OBJ})

# Workaround for the CORE-V GCC xcvmem ICE: see OMP_ISA in omp/CMakeLists.txt.
# UBSan (make build ubsan=1) on the host sources only, not on the runtime
# sources (crt0.S, io.c, trap.c, ubsan_minimal.c) compiled into the test.
set(HOST_SRC_OPTIONS -march=${OMP_ISA} ${MAGIA_UBSAN_FLAGS})
set_source_files_properties(${HOST_SRC} PROPERTIES COMPILE_OPTIONS "${HOST_SRC_OPTIONS}")

target_link_libraries(${TEST_NAME} PUBLIC omptarget runtime)

add_custom_command(
        TARGET ${TEST_NAME}
        POST_BUILD
        COMMAND ${CMAKE_OBJDUMP} -dhS ${OBJDUMP_ARCH_FLAGS} $<TARGET_FILE:${TEST_NAME}> > $<TARGET_FILE:${TEST_NAME}>.s)
