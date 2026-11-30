set(TEST_NAME hello_spatz_redmule_pulp)

add_spatz_task(
    TEST_NAME       hello_srp_spatz
    TASK_SOURCES    ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/hello_task.c)

# Redmule with no core, so CV32 will read its STATUS Register and print.
add_pulp_task(
    TEST_NAME    hello_srp_pulp
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/pulp_task/hello_task.c)

add_cv32_executable_with_pulp_and_spatz(
    TARGET_NAME     ${TEST_NAME}
    SPATZ_TEST_NAME hello_srp_spatz
    PULP_TEST_NAME  hello_srp_pulp
    SOURCES         ${CMAKE_CURRENT_SOURCE_DIR}/main.c
                    ${CMAKE_CURRENT_SOURCE_DIR}/redmule_task/hello_task.c)
