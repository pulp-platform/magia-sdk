# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# OpenMP offload with 64-bit __host pointers (mixed data model of the CV32
# LLVM 23, patches 0001-0006): only with omp_tc=llvm23, see
# tests/magia/omp/CMakeLists.txt. src/kernels_host_ptr.c is the host wrapper +
# device kernel (omp_hero_kernels() in omp/hero_magia.cmake), src/test_host_ptr.c
# the fake host; main() and the device loop are in the omptarget library.
#
#   make build tiles=4 spatz=0 omp_tc=llvm23 omp_self_test=1 test=test_omp_host_ptr
#   make run   tiles=4 platform=gvsoc test=test_omp_host_ptr

set(TEST_NAME test_omp_host_ptr)

set(KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/kernels_host_ptr.o)
omp_hero_kernels(${KERNELS_OBJ}
  ${CMAKE_CURRENT_LIST_DIR}/src/kernels_host_ptr.c)

set(HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/src/test_host_ptr.c)
# rv32_host_* that check the upper half of the host addresses (replace the
# weak ones of omptarget, see src/host_access_tagged.c)
set(HOST_ACCESS_SRC ${CMAKE_CURRENT_LIST_DIR}/src/host_access_tagged.c)

add_executable(${TEST_NAME} ${HOST_SRC} ${HOST_ACCESS_SRC} ${KERNELS_OBJ})

# Workaround for the CORE-V GCC xcvmem ICE: see OMP_ISA in omp/CMakeLists.txt.
# UBSan (make build ubsan=1) on the host sources only.
set(HOST_SRC_OPTIONS -march=${OMP_ISA} ${MAGIA_UBSAN_FLAGS})
set_source_files_properties(${HOST_SRC} PROPERTIES COMPILE_OPTIONS "${HOST_SRC_OPTIONS}")

target_link_libraries(${TEST_NAME} PUBLIC omptarget runtime)

add_custom_command(
        TARGET ${TEST_NAME}
        POST_BUILD
        COMMAND ${CMAKE_OBJDUMP} -dhS ${OBJDUMP_ARCH_FLAGS} $<TARGET_FILE:${TEST_NAME}> > $<TARGET_FILE:${TEST_NAME}>.s)
