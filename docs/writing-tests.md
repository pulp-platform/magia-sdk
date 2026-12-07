# Writing tests

You can add tests inside the SDK, or keep them in your own folder (recommended) with the SDK found
through `MAGIA_SDK_HOME` (see the [environment script](setup.md#environment-script)). The `tests`
folder contains many examples:

| Folder | Tests |
|---|---|
| `tests/magia/mesh` | Mesh tests on the control cores, RedMulE, iDMA and FractalSync, and the hand-written mglib tests (`mm_*_mglib`). |
| `tests/magia/mgc` | Tests generated with mgc, see [Programming models](programming-models.md). |
| `tests/spatz_on_magia` | Tests that offload work to Spatz, see [Spatz](spatz.md). |

## Adding a test to the SDK

The SDK uses nested `CMakeLists.txt` files. To add a new test:

1. Go to the test folder of the target, and create a directory for the test:

    ```sh
    cd tests/magia/mesh
    mkdir <test_dir>
    ```

2. Add `add_subdirectory(<test_dir>)` to `tests/magia/mesh/CMakeLists.txt`. You can also comment out
   the other tests there to skip building them.

3. In `<test_dir>`, add an `src/` directory with the sources, an `include/` directory with the headers,
   and a `CMakeLists.txt` like this one (from `tests/magia/mesh/hello_world`):

    ```cmake
    set(TEST_NAME test_<name>)

    file(GLOB_RECURSE TEST_SRCS
      "src/*.c"
    )

    add_executable(${TEST_NAME} ${TEST_SRCS})
    target_include_directories(${TEST_NAME} PUBLIC include)

    target_compile_options(${TEST_NAME}
      PRIVATE
      -O2
    )
    target_link_libraries(${TEST_NAME} PUBLIC runtime)

    add_custom_command(
            TARGET ${TEST_NAME}
            POST_BUILD
            COMMAND ${CMAKE_OBJDUMP} -dhS ${OBJDUMP_ARCH_FLAGS} $<TARGET_FILE:${TEST_NAME}> > $<TARGET_FILE:${TEST_NAME}>.s)
    ```

    `TEST_NAME` is the name used by `make build test=...` and `make run test=...`. Use the `test_`
    prefix: `make rtl-clean` only removes the run directories of tests named `test_*`.

4. Build and run it:

    ```sh
    make build tiles=2 test=test_<name>
    make run tiles=2 test=test_<name> platform=gvsoc
    ```

For a test that offloads work to Spatz, see [Spatz](spatz.md).
