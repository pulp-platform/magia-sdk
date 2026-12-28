# Spatz integration in MAGIA

The SDK compiles C code for the Spatz vector accelerator, embeds the resulting binary into the CV32
executable, and lets the CV32 core offload tasks to Spatz.

Examples are in `tests/spatz_on_magia/`: each test has a `main.c` for the CV32 host and a
`spatz_task/` directory with the Spatz code. The reusable fp16 Spatz kernels are in `kernels/`.

For the hardware integration, configuration parameters, control interface and programming APIs, see
the [MAGIA-Spatz README](https://github.com/pulp-platform/MAGIA/tree/lb/magia-spatz/spatz).

> **Warning:** that README is written for bare-metal hardware development. Some of it overlaps with,
> or differs slightly from, the abstractions and automation of this SDK.

The Spatz tasks are compiled with the `clang` of `LLVM_INSTALL_DIR`, see
[Setup](setup.md#llvm--clang).

## CMake integration

Two CMake functions in `cmake/spatz_helpers.cmake` implement the flow.

`add_spatz_task` compiles the Spatz code and prepares it for embedding:

1. Compiles the Spatz sources into an ELF with the `clang` of `LLVM_INSTALL_DIR`.
2. Converts the ELF into a raw binary (`.bin`).
3. Turns the binary into a C header with `scripts/bin2header.py`: a `uint32_t` array holding the Spatz
   machine code, placed in the `.spatz_binary` linker section.
4. Appends symbol addresses to the header with `scripts/extract_task_symbols.sh`:
    - `SPATZ_BINARY_START`: the address where the Spatz binary is loaded, resolved by the CV32 linker.
    - `SPATZ_DISPATCHER_LOOP`: the entry point of the Spatz control loop.
    - The task function addresses (e.g. `MY_TASK`): the entry points the CV32 host can call. Every
      function whose name contains `task` gets one, named after the function in upper case, so keep
      `task` out of helper function names.

`add_cv32_executable_with_spatz` compiles the CV32 application, includes the generated header (so the
Spatz binary becomes part of the CV32 sources) and links it; `targets/magia/link.ld` places the
`.spatz_binary` section.

Example, from `tests/spatz_on_magia/hello_spatz/CMakeLists.txt`:

```cmake
set(TEST_NAME hello_spatz)

# Compile Spatz task
add_spatz_task(
    TEST_NAME ${TEST_NAME}
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/hello_task.c
    FIRST_TASK_NAME hello_task
)

# Compile CV32 executable with embedded Spatz binary
add_cv32_executable_with_spatz(
    TARGET_NAME ${TEST_NAME}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/main.c
)
```

The task sources are listed explicitly; nothing is detected from the CV32 code. `FIRST_TASK_NAME`
(default `<TEST_NAME>_task`) becomes the linker symbol `__first_task`, which the Spatz start-up code
does not use: it only has to name a function that exists, or the link fails.

Run it like any other test: `make run test=hello_spatz platform=<gvsoc|rtl|verilator>`.

## Programming notes

The Spatz RTL has hazards that GVSoC does not model: a task that is correct on GVSoC can deadlock or
give wrong results on RTL. The SDK force-includes three fence macros into every Spatz task (enabled by
default; each can be turned off with the matching `make build` option, e.g. `spatz_vld_fence=0`):

| Macro | Put it | Workaround for |
|---|---|---|
| `SPATZ_VLD_FENCE` | right after every strided or indexed vector load, and after any vector load whose destination is read next by a reduction | an instruction chained on a load reading a half-written word, and a reduction chained on a load losing an operation (`targets/magia/include/utils/spatz_vld_fence.h`) |
| `SPATZ_FPU_FENCE` | in front of a vector FP instruction faster than the FP instruction before it (never right before a reduction) | a VFU chaining deadlock between FPU op groups of different latency (`spatz_fpu_fence.h`) |
| `SPATZ_VST_FENCE` | right after every vector store | a VFU/VLSU deadlock with a store in flight (`spatz_vst_fence.h`) |

`scripts/spatz_fpu_hazards.py` lists the instructions of a task that need `SPATZ_FPU_FENCE`:

```sh
python3 scripts/spatz_fpu_hazards.py <llvm-objdump> build/bin/<path>/<task>.elf
```

It does not cover every hazard. It is still a WIP, please open an issue in case you find any undocumented hazard.
