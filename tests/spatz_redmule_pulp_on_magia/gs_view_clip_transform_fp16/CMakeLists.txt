set(TEST_NAME gs_view_clip_transform_fp16)
set(GS_S2H_INC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Spatz kernel -> gs_s2h_spatz_task_bin.h
add_spatz_task(
    TEST_NAME       gs_s2h_spatz
    FIRST_TASK_NAME gs_s2h_spatz_task
    TASK_SOURCES    ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/gs_s2h_spatz_task.c
    INCLUDE_DIRS    ${GS_S2H_INC})

# PULP cluster kernel, 8 cores SPMD -> gs_s2h_pulp_task_bin.h
add_pulp_task(
    TEST_NAME    gs_s2h_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/gs_s2h_pulp_task.c
    INCLUDE_DIRS ${GS_S2H_INC})

# CV32 control core: main + the RedMulE job, embedding both binaries
add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME     ${TEST_NAME}
    SPATZ_TEST_NAME gs_s2h_spatz
    PULP_TEST_NAME  gs_s2h_pulp
    SOURCES         ${CMAKE_CURRENT_SOURCE_DIR}/main.c
                    ${CMAKE_CURRENT_SOURCE_DIR}/redmule_task/gs_s2h_redmule.c
    INCLUDE_DIRS    ${GS_S2H_INC})
