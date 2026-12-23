# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

set(TEST_NAME test_hello_redmule_pulp)

add_pulp_task(
    TEST_NAME ${TEST_NAME}
    TASK_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/hello_redmule_pulp_task.c
    INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_cv32_executable_with_pulp(
    TARGET_NAME ${TEST_NAME}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/main.c
    INCLUDE_DIRS
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common
)
target_link_libraries(${TEST_NAME} PUBLIC mglib)
