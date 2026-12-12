# Stage 1 of the 3DGS preprocessing chain (parameter activation), streamed on
# every tile with Spatz and the PULP cluster. Geometry: include/gs_s1_params.h,
# dataset and expected results: include/gs_s1_data.h.

# Don't forget cmake --build build --target spatz_bootrom to get spatz rom started
set(TEST_NAME gs_param_activation)
set(GS_S1_INC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Spatz kernel -> gs_s1_spatz_task_bin.h
add_spatz_task(
    TEST_NAME       gs_s1_spatz
    FIRST_TASK_NAME gs_s1_spatz_task
    TASK_SOURCES    ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/gs_s1_spatz_task.c
    INCLUDE_DIRS    ${GS_S1_INC})

# PULP cluster kernel, 8 cores SPMD -> gs_s1_pulp_task_bin.h
add_pulp_task(
    TEST_NAME    gs_s1_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/gs_s1_pulp_task.c
    INCLUDE_DIRS ${GS_S1_INC})

# CV32 control core, embedding both binaries
add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME     ${TEST_NAME}
    SPATZ_TEST_NAME gs_s1_spatz
    PULP_TEST_NAME  gs_s1_pulp
    SOURCES         ${CMAKE_CURRENT_SOURCE_DIR}/main.c
    INCLUDE_DIRS    ${GS_S1_INC})
