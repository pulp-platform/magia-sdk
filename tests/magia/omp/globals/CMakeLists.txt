# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# OpenMP offload with "declare target" globals (g_in, g_out, g_k), read and
# written by the device code and by the host. src/kernels_globals.c holds the
# globals, the HERO target region and the device kernel, compiled by the HERO
# chain (omp_hero_kernels() in omp/hero_magia.cmake). src/test_globals.c is
# the fake host; main() and the device loop are in the omptarget library.
#
#   make build tiles=4 spatz=0 omp_self_test=1 test=test_omp_globals
#   make run   tiles=4 platform=gvsoc test=test_omp_globals

set(TEST_NAME test_omp_globals)

set(KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/kernels_globals.o)
omp_hero_kernels(${KERNELS_OBJ}
  ${CMAKE_CURRENT_LIST_DIR}/src/kernels_globals.c)

set(HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/src/test_globals.c)

add_executable(${TEST_NAME} ${HOST_SRC} ${KERNELS_OBJ})
target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src)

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
