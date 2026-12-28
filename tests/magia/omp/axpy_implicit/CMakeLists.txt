# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# axpy written as plain OpenMP: the target region uses the host pointers x
# and y without a map clause, translated by the host libomptarget (compare
# with ../axpy, the HERO style). src/kernels_axpy_implicit_implicit.c is compiled by
# the CV32 LLVM 23 chain (omp_hero_kernels() in omp/hero_magia.cmake).
# src/test_axpy_implicit.c is the fake host; main() and the device loop are
# in the omptarget library. omp_tc=llvm23 only.
#
#   make build tiles=4 spatz=0 omp_self_test=1 test=test_omp_axpy_implicit_implicit
#   make run   tiles=4 platform=gvsoc test=test_omp_axpy_implicit_implicit

set(TEST_NAME test_omp_axpy_implicit)

set(KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/kernels_axpy_implicit.o)
omp_hero_kernels(${KERNELS_OBJ}
  ${CMAKE_CURRENT_LIST_DIR}/src/kernels_axpy_implicit.c)

set(HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/src/test_axpy_implicit.c)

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
