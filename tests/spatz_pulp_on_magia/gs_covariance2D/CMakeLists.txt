set(TEST_NAME gs_covariance2D)
set(GS_S5_INC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Spatz kernel -> gs_s5_spatz_task_bin.h
add_spatz_task(
    TEST_NAME       gs_s5_spatz
    FIRST_TASK_NAME gs_s5_spatz_task
    TASK_SOURCES    ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/gs_s5_spatz_task.c
    INCLUDE_DIRS    ${GS_S5_INC})

# PULP cluster kernel, 8 cores SPMD -> gs_s5_pulp_task_bin.h
add_pulp_task(
    TEST_NAME    gs_s5_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/gs_s5_pulp_task.c
    INCLUDE_DIRS ${GS_S5_INC})

# CV32 control core, embedding both binaries
add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME     ${TEST_NAME}
    SPATZ_TEST_NAME gs_s5_spatz
    PULP_TEST_NAME  gs_s5_pulp
    SOURCES         ${CMAKE_CURRENT_SOURCE_DIR}/main.c
    INCLUDE_DIRS    ${GS_S5_INC})

