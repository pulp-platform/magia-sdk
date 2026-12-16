# Helpers for building Spatz tasks and CV32 executables that embed them.

# add_spatz_task(
#   TEST_NAME <name>
#   TASK_SOURCES <src...>
#   [FIRST_TASK_NAME <entry_symbol>]
#   [INCLUDE_DIRS <dirs...>]
#   [HOT_TASKS <symbols...>]
# )
# Builds a Spatz task ELF/BIN/DUMP, generates <name>_task_bin.h and exports
# per-test variables (<TEST_NAME>_SPATZ_HEADER, <TEST_NAME>_TASK_BIN, ...).
# HOT_TASKS are linked first, in order, right after crt0's trap handler, so that
# tasks run back to back stay contiguous and do not alias in the Spatz I$.
function(add_spatz_task)
    set(options)
    set(oneValueArgs TEST_NAME FIRST_TASK_NAME)
    set(multiValueArgs TASK_SOURCES INCLUDE_DIRS HOT_TASKS)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT ARG_TEST_NAME)
        message(FATAL_ERROR "add_spatz_task requires TEST_NAME")
    endif()
    if(NOT ARG_TASK_SOURCES)
        message(FATAL_ERROR "add_spatz_task(${ARG_TEST_NAME}) requires TASK_SOURCES")
    endif()
    if(NOT ARG_FIRST_TASK_NAME)
        set(ARG_FIRST_TASK_NAME "${ARG_TEST_NAME}_task")
    endif()

    # --------------------------------------------------------------------------
    # Paths and names
    # --------------------------------------------------------------------------
    set(SPATZ_OUTPUT_DIR "${SPATZ_TASK_OUTPUT_ROOT}/${ARG_TEST_NAME}/spatz_task")
    file(MAKE_DIRECTORY "${SPATZ_OUTPUT_DIR}")

    string(REGEX MATCH "_task$" HAS_TASK_SUFFIX "${ARG_TEST_NAME}")
    if(HAS_TASK_SUFFIX)
        set(FILE_PREFIX "${ARG_TEST_NAME}")
    else()
        set(FILE_PREFIX "${ARG_TEST_NAME}_task")
    endif()

    set(TASK_CRT0_OBJ "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}_crt0.o")
    set(TASK_ELF "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}.elf")
    set(TASK_BIN "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}.bin")
    set(TASK_DUMP "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}.dump")
    set(TASK_HEADER "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}_bin.h")

    set(TASK_ORDER_FILE "")
    set(TASK_ORDER_FLAGS "")
    if(ARG_HOT_TASKS)
        set(TASK_ORDER_FILE "${SPATZ_OUTPUT_DIR}/${FILE_PREFIX}.order")
        list(JOIN ARG_HOT_TASKS "\n" _hot_tasks)
        file(GENERATE OUTPUT ${TASK_ORDER_FILE} CONTENT "${_hot_tasks}\n")
        set(TASK_ORDER_FLAGS "-Wl,--symbol-ordering-file=${TASK_ORDER_FILE}")
    endif()

    set(TASK_INCLUDE_FLAGS "")
    foreach(INCLUDE_DIR ${MAGIA_TARGET_INCLUDE_DIRS})
        list(APPEND TASK_INCLUDE_FLAGS "-I${INCLUDE_DIR}")
    endforeach()
    foreach(INCLUDE_DIR ${ARG_INCLUDE_DIRS})
        list(APPEND TASK_INCLUDE_FLAGS "-I${INCLUDE_DIR}")
    endforeach()

    # --------------------------------------------------------------------------
    # Custom commands
    # --------------------------------------------------------------------------

    # Compile crt0.S [MAGIA/spatz/sw/Makefile: $(CRT0_OBJ)]
    add_custom_command(
        OUTPUT ${TASK_CRT0_OBJ}
        COMMAND ${SPATZ_CLANG}
            ${SPATZ_ARCH_FLAGS}
            -c -o ${TASK_CRT0_OBJ}
            ${SPATZ_CRT0_SRC}
        DEPENDS ${SPATZ_CRT0_SRC}
        COMMENT "[SPATZ] Compiling crt0..."
        VERBATIM
    )

    # Build ELF [MAGIA/spatz/sw/Makefile: $(ELF)]
    add_custom_command(
        OUTPUT ${TASK_ELF}
        COMMAND ${SPATZ_CLANG}
            ${SPATZ_COMPILE_FLAGS}
            ${SPATZ_CFLAGS_DEFINES}
            ${SPATZ_VST_FENCE_FLAGS}
            ${SPATZ_FPU_FENCE_FLAGS}
            ${SPATZ_VLD_FENCE_FLAGS}
            ${SPATZ_TASK_DEFINE}
            ${TASK_INCLUDE_FLAGS}
            ${SPATZ_LINK_FLAGS}
            -T${SPATZ_LINK_SCRIPT}
            -Wl,--defsym,__first_task=${ARG_FIRST_TASK_NAME}
            ${TASK_ORDER_FLAGS}
            -o ${TASK_ELF}
            ${TASK_CRT0_OBJ}
            ${MAGIA_IO_SRC}
            ${ARG_TASK_SOURCES}
        DEPENDS
            ${TASK_CRT0_OBJ}
            ${MAGIA_IO_SRC}
            ${ARG_TASK_SOURCES}
            ${SPATZ_LINK_SCRIPT}
            ${TASK_ORDER_FILE}
        COMMENT "[SPATZ] Building ELF..."
        VERBATIM
    )

    # Generate binary [MAGIA/spatz/sw/Makefile: $(BIN)]
    add_custom_command(
        OUTPUT ${TASK_BIN}
        COMMAND ${SPATZ_OBJCOPY} -O binary --set-section-flags .bss=alloc,load,contents ${TASK_ELF} ${TASK_BIN}
        DEPENDS ${TASK_ELF}
        COMMENT "[SPATZ] Generating binary..."
        VERBATIM
    )

    # Generate disassembly [MAGIA/spatz/sw/Makefile: $(DUMP)]
    add_custom_command(
        OUTPUT ${TASK_DUMP}
        COMMAND ${SPATZ_OBJDUMP} -D -S --mattr=+i,+m,+a,+f,+v,+zfh  ${TASK_ELF} > ${TASK_DUMP}
        DEPENDS ${TASK_ELF}
        COMMENT "[SPATZ] Generating disassembly..."
        VERBATIM
    )

    # Generate header [MAGIA/spatz/sw/Makefile: $(HEADER)]
    add_custom_command(
        OUTPUT ${TASK_HEADER}
        COMMAND python3 ${SPATZ_TASK_BIN2HEADER_SCRIPT}
            ${TASK_BIN} ${TASK_HEADER}
            --name ${ARG_TEST_NAME}_task_bin
            --section ${SPATZ_TASK_HEADER_SECTION}
            --address "${SPATZ_TASK_HEADER_ADDRESS}"
        COMMAND bash ${SPATZ_TASK_EXTRACT_SYMBOLS_SCRIPT}
            ${ARG_TEST_NAME} ${TASK_ELF} ${TASK_HEADER} ${SPATZ_OBJDUMP}
        DEPENDS
            ${TASK_BIN}
            ${TASK_ELF}
            ${SPATZ_TASK_BIN2HEADER_SCRIPT}
            ${SPATZ_TASK_EXTRACT_SYMBOLS_SCRIPT}
        COMMENT "[SPATZ] Generating header and extracting task symbols..."
        VERBATIM
    )

    # --------------------------------------------------------------------------
    # Target and exported variables
    # --------------------------------------------------------------------------
    string(MD5 _spatz_scope_hash "${CMAKE_CURRENT_SOURCE_DIR}_${ARG_TEST_NAME}")
    string(SUBSTRING "${_spatz_scope_hash}" 0 8 _spatz_scope_hash)
    set(_spatz_header_target "spatz_header_${ARG_TEST_NAME}_${_spatz_scope_hash}")

    add_custom_target(${_spatz_header_target} ALL
        DEPENDS
            ${TASK_HEADER}
            ${TASK_BIN}
            ${TASK_DUMP}
    )

    set(${ARG_TEST_NAME}_SPATZ_HEADER        ${TASK_HEADER}          PARENT_SCOPE)
    set(${ARG_TEST_NAME}_SPATZ_TARGET        ${_spatz_header_target} PARENT_SCOPE)
    set(${ARG_TEST_NAME}_TASK_BIN            ${TASK_BIN}             PARENT_SCOPE)
    set(${ARG_TEST_NAME}_TASK_HEADER         ${TASK_HEADER}          PARENT_SCOPE)
    set(${ARG_TEST_NAME}_SPATZ_OUTPUT_DIR    ${SPATZ_OUTPUT_DIR}     PARENT_SCOPE)
    set(${ARG_TEST_NAME}_SPATZ_INCLUDE_DIRS  ${ARG_INCLUDE_DIRS}     PARENT_SCOPE)
endfunction()

# target_embed_spatz_task(
#   TARGET <existing-target>
#   TASK_NAME <name-passed-to-add_spatz_task>
# )
# Attaches a generated Spatz image to an existing CV32 executable.
function(target_embed_spatz_task)
    set(options)
    set(oneValueArgs TARGET TASK_NAME)
    set(multiValueArgs)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT ARG_TARGET OR NOT TARGET ${ARG_TARGET})
        message(FATAL_ERROR "target_embed_spatz_task requires an existing TARGET")
    endif()
    if(NOT ARG_TASK_NAME OR NOT DEFINED ${ARG_TASK_NAME}_SPATZ_HEADER)
        message(FATAL_ERROR "target_embed_spatz_task requires a TASK_NAME built by add_spatz_task")
    endif()

    get_filename_component(_spatz_header_dir "${${ARG_TASK_NAME}_SPATZ_HEADER}" DIRECTORY)
    target_include_directories(${ARG_TARGET} PRIVATE
        ${_spatz_header_dir}
        ${${ARG_TASK_NAME}_SPATZ_INCLUDE_DIRS}
    )
    add_dependencies(${ARG_TARGET} ${${ARG_TASK_NAME}_SPATZ_TARGET})
endfunction()

# add_cv32_executable_with_spatz(
#   TARGET_NAME <name>
#   SOURCES <src...>
#   [INCLUDE_DIRS <dirs...>]
#   [TASK_NAME <task>]
#   [DEFINES <defs...>]
# )
# Builds a CV32 executable linked with runtime/hal.
# Requires `add_spatz_task(TEST_NAME <task>)` to be called first in the same CMake
# scope; TASK_NAME defaults to TARGET_NAME. DEFINES are compile definitions of the
# CV32 sources (NAME or NAME=VALUE).
function(add_cv32_executable_with_spatz)
    set(options)
    set(oneValueArgs TARGET_NAME TASK_NAME)
    set(multiValueArgs SOURCES INCLUDE_DIRS DEFINES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT ARG_TASK_NAME)
        set(ARG_TASK_NAME ${ARG_TARGET_NAME})
    endif()

    if(NOT ARG_TARGET_NAME)
        message(FATAL_ERROR "add_cv32_executable_with_spatz requires TARGET_NAME")
    endif()
    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "add_cv32_executable_with_spatz(${ARG_TARGET_NAME}) requires SOURCES")
    endif()
    if(NOT DEFINED ${ARG_TASK_NAME}_SPATZ_HEADER)
        message(FATAL_ERROR "add_cv32_executable_with_spatz(${ARG_TARGET_NAME}) requires add_spatz_task(TEST_NAME ${ARG_TASK_NAME}) first.")
    endif()

    # --------------------------------------------------------------------------
    # Target definition
    # --------------------------------------------------------------------------
    add_executable(${ARG_TARGET_NAME}
        ${CV32_CRT0_SRC}
        ${ARG_SOURCES}
        ${MAGIA_IO_SRC}
    )

    if(TARGET spatz_bootrom)
        add_dependencies(${ARG_TARGET_NAME} spatz_bootrom)
    endif()

    target_include_directories(${ARG_TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${MAGIA_TARGET_INCLUDE_DIRS}
        ${MAGIA_CV32_EXTRA_INCLUDE_DIRS}
        ${ARG_INCLUDE_DIRS}
    )

    # The sources include the generated <name>_task_bin.h, so the task has to be
    # built first. Without this, building a single test (`make build test=<name>`)
    # never triggers the header generation.
    target_embed_spatz_task(
        TARGET ${ARG_TARGET_NAME}
        TASK_NAME ${ARG_TASK_NAME}
    )
    if(ARG_DEFINES)
        target_compile_definitions(${ARG_TARGET_NAME} PRIVATE ${ARG_DEFINES})
    endif()
    target_compile_options(${ARG_TARGET_NAME} PRIVATE ${CV32_COMPILE_FLAGS})
    target_link_options(${ARG_TARGET_NAME} PRIVATE ${CV32_LINK_FLAGS})
    target_link_libraries(${ARG_TARGET_NAME} PUBLIC runtime hal)

    # --------------------------------------------------------------------------
    # Post-build dump
    # --------------------------------------------------------------------------
    set(ELF_DUMP "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${ARG_TARGET_NAME}.s")
    add_custom_command(TARGET ${ARG_TARGET_NAME} POST_BUILD
        COMMAND ${CMAKE_OBJDUMP} -D -S $<TARGET_FILE:${ARG_TARGET_NAME}> > ${ELF_DUMP}
        VERBATIM
    )
endfunction()

# add_cv32_case_variants(
#   TARGET_NAME <test>
#   NUM_CASES <n>
#   SOURCES <src...>
#   [INCLUDE_DIRS <dirs...>]
# )
# Next to <test> (built by add_cv32_executable_with_spatz), builds <test>_case0 ..
# <test>_case<n-1>: the same sources and Spatz task, compiled with KT_ONLY_CASE=<i> so that
# each runs only its case (KT_CASE_ENABLED in tests/common/kernel_test_utils.h). The RTL CI
# runs these one per job, since a whole multi-case test does not fit the job's time limit.
function(add_cv32_case_variants)
    set(options)
    set(oneValueArgs TARGET_NAME NUM_CASES)
    set(multiValueArgs SOURCES INCLUDE_DIRS)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT ARG_TARGET_NAME OR NOT ARG_NUM_CASES)
        message(FATAL_ERROR "add_cv32_case_variants requires TARGET_NAME and NUM_CASES")
    endif()

    math(EXPR _last_case "${ARG_NUM_CASES} - 1")
    foreach(_case RANGE 0 ${_last_case})
        add_cv32_executable_with_spatz(
            TARGET_NAME ${ARG_TARGET_NAME}_case${_case}
            TASK_NAME ${ARG_TARGET_NAME}
            SOURCES ${ARG_SOURCES}
            INCLUDE_DIRS ${ARG_INCLUDE_DIRS}
            DEFINES KT_ONLY_CASE=${_case}
        )
    endforeach()
endfunction()
