# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

set(TEST_NAME test_hetero_mesh)

# Spatz task (generates test_hetero_mesh_spatz_task_bin.h)
add_spatz_task(
    TEST_NAME test_hetero_mesh_spatz
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/vecsum16_task.c
    FIRST_TASK_NAME vecsum16_task
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# PULP task (generates test_hetero_mesh_pulp_task_bin.h)
add_pulp_task(
    TEST_NAME test_hetero_mesh_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/hetero_cluster_task.c
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME ${TEST_NAME}
    SPATZ_TEST_NAME test_hetero_mesh_spatz
    PULP_TEST_NAME  test_hetero_mesh_pulp
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/main.c
    INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common
)
target_link_libraries(${TEST_NAME} PUBLIC mglib)
