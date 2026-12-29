# Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Luca Balboni, Fondazione Chips-IT

set(TEST_NAME test_tile_ctrl_stress)

add_spatz_task(
    TEST_NAME tile_stress_spatz
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/tile_stress_spatz_task.c
)

add_pulp_task(
    TEST_NAME tile_stress_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/tile_stress_pulp_task.c
)

add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME ${TEST_NAME}
    SPATZ_TEST_NAME tile_stress_spatz
    PULP_TEST_NAME  tile_stress_pulp
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/main.c
)
