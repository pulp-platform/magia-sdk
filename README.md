<p align="center">
  <img src=".img/magia_logo.png" alt="MAGIA logo" width="400" />
</p>

# Magia-SDK
This repository contains the WIP development platform for the mesh-based architecture [MAGIA](https://github.com/pulp-platform/MAGIA/tree/main).
It provides useful tools for programming and running software applications on simulated MAGIA architectures for benchmarking, debugging and profiling.

Magia and Magia-SDK are developed by the University of Bologna and Chips-IT as part of the [PULP project](https://pulp-platform.org/index.html).

## Prerequisites

The following steps assume the default target platform, `magia`, on which Spatz support is enabled by default (`spatz=1`).

0. Python environment: we recommend using either `uv` or `pyenv + venv` to create a working environment.

    With `uv`, simply run

    `make gvsoc_uv`

    With `pyenv`, you can build a new environment by first installing pyenv by running the following command. FOLLOW THE INSTRUCTIONS GIVEN BY THE TERMINAL TO THE LETTER (including updating the PATH environment variable)

    `curl https://pyenv.run | bash`

    After you have done that, you can install a python environment with all the necessary requirements by running:

    `pyenv install 3.12`

    `make gvsoc_venv`

    In both cases, to activate the generated environment, run:

    `source ./gvsoc_venv/bin/activate`

    From the SDK's root directory. If you have done it correctly, you'll see a "(gvsoc_venv)" preceding your terminal command line.

    If you intend to generate new GEMM tests (`tests/magia/mesh/mm_generator`, which relies on PyTorch), pass `TORCH=1` to also install PyTorch (CPU build) into the environment:

    `make gvsoc_uv TORCH=1`  (or `make gvsoc_pyenv TORCH=1`)

    This is not needed to build or run the existing tests, so it is disabled by default to keep the environment lightweight.

1. RISC-V GCC toolchain: make sure it is installed and visible in the `$PATH` environment variable. You can check if and where the compiler is installed by running the following command on your root (`/`) directory:

    `find . ! -readable -prune -o -name "riscv64-unknown-elf-gcc" -print`

    Then add the compiler to the `$PATH` environment variable with:

    `export PATH=<absolute path to directory containing the compiler binary>:$PATH`

    In case you don't have a toolchain, or the toolchain in your machine has compiler errors (such as requiring strange strange ISA extensions), you can build your own toolchain by following the steps listed [HERE](https://github.com/FrancescoConti/corev-gnu-toolchain).

    In case you want to use a different toolchain, or want to specify a particular toolchain installed in your filesystem, you can edit the file *magia-sdk/cmake/toolchain_gcc_multilib.cmake* to point to your desired toolchain binary file. Make sure the ILP and API extensions in *CMakeLists.txt* are supported by the toolchain.

2. Spatz LLVM toolchain: since Spatz support is enabled by default, the compilation flow requires a dedicated Spatz LLVM toolchain.
   You can install it automatically by running the following command from the SDK root:

    ```sh
    make llvm
    ```

    This will clone the required repository and build the toolchain in the `llvm/install` directory. Alternatively, if you have a pre-built toolchain, you can specify its location by exporting the `LLVM_INSTALL_DIR` variable to your setup environment:

    `export LLVM_INSTALL_DIR=path/to/llvm/install/dir`

    (The install dir of the LLVM is the parent of the "bin" directory of LLVM's tools, such as Clang).

3. (Optional) If you are using this SDK as non-submodule, and you want to simulate the RTL or Verilator model: Clone the [MAGIA](https://github.com/pulp-platform/MAGIA/tree/main) repository:

    `git clone git@github.com:pulp-platform/MAGIA.git`

    Then modify the magia-sdk **Makefile** to point to the correct paths:

        MAGIA_RTL_DIR ?= path/to/MAGIA/repository

        BUILD_DIR ?= $(MAGIA_RTL_DIR)/work/sw/tests/$(test).c

    It is also required to have a `cmake` version >= 3.13.

    In case you are NOT interested in the RTL and only want to simulate the architecture on GVSoC, you can ignore the previous command.

4. If you wish to develop your tests outside the SDK folder (RECOMMENDED), you can run the script:

    `source scripts/setup_env.sh <MAGIA_RTL_PATH>`

    Which sets the `MAGIA_SDK_HOME` and `MAGIA_RTL_DIR` environment variables, the first pointing to this repository, the second to the `MAGIA_RTL_PATH` passed as argument, or on this repository's parent directory by default.

    **YOU MUST RUN THIS SCRIPT ON EVERY NEW SHELL, UNLESS YOU ADD THIS SCRIPT TO YOUR OWN BASHRC.**

## Quickstart and Usage

To integrate Magia-SDK and its features, you need to setup your test application directory with the following:

1. A `CMakeLists.txt` file to be used as entrypoint for the SDK's CMake building flow, you can check the [Adding your own test to the SDK](#Adding-your-own-test-to-the-SDK) and [Spatz CMake Integration Details](#Spatz-CMake-Integration-Details) sections for examples, or check the `tests` folder for more complex examples.

2. A `Makefile` with the content of `Makefile_default`, which can be then edited to use a different test name (that must be the same as the one set in the CMakeLists file), change the number of mesh tiles, use a different control core or compiler etc... See [In-Depth Usage](#In-Depth-Usage) for more info about the available options.

3. Source and header files for your test application

From your test folder, to setup your simulation platform, simply run:

`make setup_platform platform=rtl/verilator/gvsoc`

Which will build and setup the platform for emulation. You can omit this step if you are sure the platform chose is already correctly setup to run your test.

Then you can build and run your test with:

`make clean all run platform=rtl/verilator/gvsoc`

## In-Depth Usage

The following *optional* parameters can be specified when running the make command inside the Magia-SDK repository:

`target_platform`: **magia** (**Default**: magia). Selects the target platform to build and run tests on.

`build_mode`: **update**|**profile**|**synth** (**Default**: profile). Selects the mode that the MAGIA architecture is built.

`fsync_mode`: **stall**|**interrupt** (**Default** stall). Selects the Fractal Sync module synchronization behaviour.

`compiler`: **GCC_MULTILIB**|**GCC_PULP**|**LLVM** (**Default**: GCC_MULTILIB). Selects the compiler to be used. LLVM is currently WIP. PULP is the risc-v 32 bits only toolchain NOT supporting floating point instructions, wheras the MULTILIB toolchain is the nightly risc-v one.

`ISA`: **rv32imcxgap9**|**rv32imafc** (**Default**: rv32imcxgap9) ISA target for the GCC toolcahin.

`platform`: **rtl**|**verilator**|**gvsoc**. Selects the simulation platform. `rtl` simulates the RTL with QuestaSim, `verilator` simulates the same RTL with Verilator (see [Simulating with Verilator](#simulating-with-verilator)). GVSoC is currently WIP, some tests may fail. `make MAGIA` and `make rtl-clean` accept `rtl` and `verilator` and default to `rtl`; `make run` requires the flag explicitly.

`tiles`: **2**|**4**|**8**|**16** (**Default**: 2). Selects number of rows and columns for the mesh architecture.

`test_name`: Name of the test binary to be run.

`eval`: **0**|**1** (**Default**: 0). Activates printing of error values in the testsuite.

`gui`: **0**|**1** (**Default**: 0). Activates the graphic user interface on the simulator (rtl only).

`fast_sim`: **0**|**1** (**Default**: 0). Deactivates signal tracking for faster simulation (rtl only).

`redmule|fsync|idma_mm`: **0**|**1** (**Default**: 1). Uses memory mapped instructions for redmule|fsync|idma. **NOT SUPPORTED IN MAGIA_V1**

`stalling`: **0**|**1** (**Default**: 0). Activates stalling mode on tiles instead of using the event unit. **STALLING MUST BE SET ON 1 FOR MAGIA_V1**

`profile_cmp|cmi|cmo|snc`: **0**|**1** (**Default**: 0). Activates the profiling utilities for computing|comunication(input line)|comunication(output line)|synchronization

`spatz`: **0**|**1** (**Default**: 1). Enable compilation of GVSoC and tests with Spatz enabled

`pulp_cluster`: **0**|**1** (**Default**: 1). Enable compilation of GVSoC and tests with PULP clusters enabled.

`control_core`: **CV32E40P**|**CV32E40X** (**Default**: CV32E40P). Selects the control core version.

`clear_bss` : **1**|**0** (**Default**: 0). Inserts a .bss clean routine in the crt0.S. Necessary when offloading multiple tasks.

`verbose`: **0**|**1** (**Default**: 0). When 1, `make build` restores the full CMake configure trace and per-file compiler command lines. Leave at 0 for concise progress output.

`test`: When set on `make build` (e.g. `make build test=<test_name>`), builds only that single test target instead of the whole test suite. The name is the same test binary name used by `make run test=...`.

Once the [Prerequisites](#prerequisites) are in place:

1. (Optional but recommended) Initialize the GVSoC submodule with the latest stable and tested commits:

    `make gvsoc_init`

2. Build the Magia RTL architecture (*this command may take time and return a fake error during NoC initialization, please be patient.*):

    `make MAGIA <target_platform> <tiles> <build_mode> <fsync_mode> <control_core>`

    This builds the QuestaSim libraries. To build a Verilator model of the same RTL instead, add
    `platform=verilator` (see [Simulating with Verilator](#simulating-with-verilator)):

    `make MAGIA platform=verilator <target_platform> <tiles> <fsync_mode>`

    and/or the GVSoC module **NOTE: GCC AND G++ 11.2.0 AND ABOVE IS MANDATORY**:

    `make gvsoc <tiles>`

    You can clean the MAGIA rtl and all the tests+logs by running:

    `make rtl-clean`

3. To compile and build the test binaries for a desired architecture run:

    `make clean build <target_platform> <tiles> <compiler> <eval> <control_core>`

    To build a single test instead of the whole suite, pass `test=<test_name>`; add `verbose=1` for full compiler/CMake output:

    `make build test=<test_name> <control_core>` (or `make build verbose=1`)

    To run one of the tests:

    `make run test=<test_name> <platform> <control_core>`

***WARNING: YOU HAVE TO REBUILD BOTH RTL/GVSOC AND THE TEST BINARY EACH TIME YOU WANT TO TEST A MAGIA MESH WITH A DIFFERENT NUMBER OF TILES.***

GVSOC will use **GVSOC_WORK_DIR** as working directory (default: `./gvsoc_work`). You will find traces, outputs, etc. there.

To ensure a clean re-build of the RTL, you can run:

`make rtl-clean`

before building the RTL back using the `make MAGIA` command.

**RTL simulation also uses a Rust script. You need rustc 1.85 or newer installed to run it.**

## Simulating with Verilator

`platform=verilator` runs the same RTL as `platform=rtl`, but on a
[Verilator](https://verilator.org) model instead of QuestaSim — no simulator license needed. The
two flows share the entire software side: the SDK produces exactly the same `verif` ELF, `$readmemh`
stimuli and disassembly, and both drive the same `magia_tb` testbench with the same plusargs.

The flow has the same build-then-run shape as `platform=rtl`, and takes the same `tiles`,
`target_platform` and `fsync_mode`:

```sh
make MAGIA platform=verilator tiles=4        # build the model  (minutes)
make build test=test_helloworld tiles=4      # build the test
make run test=test_helloworld platform=verilator tiles=4
```

`make MAGIA platform=verilator` applies exactly the same parameter edits to the RTL as the QuestaSim
build does, then Verilates instead of running `build-hw`. The mesh geometry is compiled into the
model, so **`tiles` must be the same for `MAGIA`, `build` and `run`**, and the model has to be
rebuilt whenever `tiles`, `target_platform`, `fsync_mode` or the RTL itself changes — `make run`
never rebuilds it, and errors out if there is no model at all.

To remove a Verilator build: `make rtl-clean platform=verilator` (without `platform=verilator` this
still does the QuestaSim `hw-clean-all`, which deletes `.bender` and thereby invalidates any
Verilator model built from the same checkout).

Requirements:

- A MAGIA checkout containing the Verilator flow (`verilator/verilator.mk`).
- Verilator >= 5.046 — earlier versions miss the hierarchical-block fixes the flow depends on.

Options:

`verilator_jobs`: **N** (**Default**: 16). Parallelism used to *build* the model. Unrelated to simulation speed.

`verilator_threads`: **N** (**Default**: 4). Threads the *simulation* runs on. Compiled into the model, so it only has an effect on `make MAGIA platform=verilator`.

`TESTBENCH_NAME`: Name of the testbench binary. **Default**: `Vmagia_tb`. On standalone tile, it is called `Vmagia_tile_tb`. This parameter is automatically managed by the SDK.

`MAGIA_VERILATOR_BIN_DIR`: Path to the model. **Default**: `$(MAGIA_RTL_DIR)/verilator/build/obj_dir/`. Override to run a model kept outside the MAGIA checkout. The build folder might have a different generated name if building a standalone-tile model or with CV32E40X as control core.

`gui`: **0**|**1** (**Default**: 0). Dumps an FST waveform of the run to `<test_name>.fst` in the test directory, and prints ready-to-paste `gtkwave` and `surfer` commands when the simulation ends. This is what `gui` means for Verilator — there is no interactive simulator window as with QuestaSim. Dumping is off otherwise and costs nothing. Override the filename with `VERILATOR_FST`.

`fast_sim` is QuestaSim-only and is ignored.

Outputs, all in `$(MAGIA_RTL_DIR)/sw/tests/<test_name>/`:

- **stdout**, also teed to `transcript_verilator`. Printing from the tiles appears as
  `[mhartid N] ...`.
- `trace_core_<hartid>.log`, one per core.
- `<test_name>.fst`, the waveform, if `gui=1` was given.
- `build/` with the ELF and the stimuli, exactly as in the `rtl` flow. No `modelsim.ini`/`work`
  symlinks are created — the verilated model is self-contained.

Pass/fail is decided by the testbench's end-of-simulation line rather than by the exit code alone,
because the model also exits 0 when it runs out of events without reaching `$finish`:

```sh
./scripts/sim_ret_errors_verilator.sh $MAGIA_RTL_DIR/sw/tests/test_helloworld/transcript_verilator
```

It exits 0 on success, 1 on a failing simulation, 2 if the log is missing, and 3 if the simulation
never reported an end-of-simulation line (hung or killed).

Two things to keep in mind:

- **Nothing bounds a hung run.** If a tile never signals end-of-computation the simulation waits
  forever; interrupt it with Ctrl-C, or risk a memory overflow with the log!
- **Let a waveform run reach `$finish`.** A run killed earlier leaves the FST unclosed, and its
  signal hierarchy is still sitting in the `<dump>.fst.hier` companion file — such a dump only reads
  in place and loses every signal name the moment it is moved.

## Adding your own test to the SDK

This SDK uses a nested CMakeList mechanism to build and check for dependencies.
To add a new test to the SDK:

1. Change directory to the desired architecture test folder

    `cd tests/<target_platform>/mesh`

2. Create a new test directory

    `mkdir <test_name>`

3. Modify the *CMakeList.txt* file in the current mesh directory, adding the following line:

    `add_subdirectory(<test_name>)`

    You can also *exclude* the generation of other tests binaries by commenting/deleting the lines for those tests.

4. Add to the *\<test_name\>* directory:

    1. A new CMakeList.txt file following this template:

            set(TEST_NAME <test_name>)

            file(GLOB_RECURSE TEST_SRCS
            "src/*.c"
            )

            add_executable(${TEST_NAME} ${TEST_SRCS})
            target_include_directories(${TEST_NAME} PUBLIC include)

            target_compile_options(${TEST_NAME}
            PRIVATE
            -O2
            )
            target_link_libraries(${TEST_NAME} PUBLIC runtime hal)

            add_custom_command(
                    TARGET ${TEST_NAME}
                    POST_BUILD
                    COMMAND ${CMAKE_OBJDUMP} -dhS ${OBJDUMP_ARCH_FLAGS} $<TARGET_FILE:${TEST_NAME}> > $<TARGET_FILE:${TEST_NAME}>.s)

    2. An **src** directory containing your test's source (.c) files

    3. An **include** directory containing your test's header (.h) files


## Programming models: mglib and mgc

Besides the HAL and driver APIs (`hal/`, `drivers/`), tests can be written at two higher levels:

- **[mglib](mglib/README.md)** is a C library on top of the HAL: asynchronous iDMA transfers
  (`mg_idma_*`, also row/column multicast) and RedMulE GEMM/MATMUL jobs (`mg_redmule_*`) tracked by
  software events (`mg_event_*`), with a WFE or polling wait mode. Hand-written examples are the
  `tests/magia/mesh/mm_*_mglib` tests.
- **[mgc](mgc/README.md)** is a Python-syntax DSL and compiler that generates mglib C code from a
  description of the per-tile schedule: tile splits, L1 buffers, transfers, accelerator jobs and
  software pipelines. mgc is a submodule; its tests are in `tests/magia/mgc`, each with its `.mgc`
  source and the generated `src/test.c`, and build and run like any other test:

```sh
git submodule update --init mgc
python3 -m venv mgc/.venv && mgc/.venv/bin/pip install -r mgc/requirements.txt
mgc/.venv/bin/python mgc/mgcc.py tests/magia/mgc/mm_os_mgc/mm_os.mgc -o tests/magia/mgc/mm_os_mgc/src/test.c
make build tiles=2 test=test_mm_os_mgc
make run tiles=2 test=test_mm_os_mgc platform=gvsoc
```

`mgc/scripts/mgc_sweep.py` runs the mgc tests over mesh and problem sizes on GVSoC and reports
cycles and accelerator utilization (see the [mgc README](mgc/README.md#sweeps-scripts)).

## Profiling

If you wish to profile your code in terms of cycles, it is possible to do it on both GVSoC and RTL.

However, be aware that the utilities are different based on the simulation platform you want to use.

In case you are simulating on GVSoC, please use the `perf_get_cycles()` utility, after initializinf with `perf_init()`:

    perf_init();

    perf_init()

    int start = perf_get_cycles();

    // CODE YOU WANT TO PROFILE //

    int end = perf_get_cycles();

    printf("Cycles: %d\n", (int) (end - start));

In case you are working on RTL, please use the sentinel utilities:

    sentinel_start();

    // CODE YOU WANT TO PROFILE //

    sentinel_end();

### GVSoC Perfetto Profiling

The GVSOC model of MAGIA can be profiled by means of VCD tracing that, for ease of visualization, are converted to the Perfetto protobuf format.
To generate a trace dump for post-simulation analysis, use the `run_profiling` target instead of `run`:

`make run_profiling test=<test_name> tiles=<N>`

This is equivalent to `make run platform=gvsoc` but adds `--vcd --event=.*` to the GVSoC invocation, capturing all signal events.

To restrict the trace to a specific tile, pass `profile_tile=<tile_id>`:

`make run_profiling test=<test_name> tiles=<N> profile_tile=<tile_id>`

This appends `--trace=tile-<tile_id>-idma-ctrl-mm` to the GVSoC command. For example, to profile tile 12:

`make run_profiling test=my_test tiles=4 profile_tile=12`

If `profile_tile` is not specified, no tile-specific trace filter is applied.
The traces will be available in `$(GVSOC_WORK_DIR)/trace.perfetto-trace` (default: `gvsoc_work/trace.perfetto-trace`) and can be visualized with [Perfetto](https://ui.perfetto.dev/) (also available as [Perfetto Trace VSCode extension](https://marketplace.visualstudio.com/items?itemName=drain99.perfetto-trace)).

To additionally dump the cv32 cores' instruction execution trace, pass `gvsoc_trace=1` (default: `0`):

`make run_profiling test=<test_name> tiles=<N> gvsoc_trace=1`

This enables GVSoC instruction traces for the cv32 cores by appending one `--trace='tile-<id>-cv32-core:...'` per tile to the GVSoC command, writing **one trace file per tile** to `$(GVSOC_WORK_DIR)/cv32_trace_tile<id>.log` (default: `gvsoc_work/cv32_trace_tile<id>.log`).

![Example of Perfetto traces](.img/perfetto_traces.png)

## Continuous Integration

CI runs via GitHub Actions (`.github/workflows/github-ci.yml`). It does **not** execute tests locally — instead it mirrors the branch to a GitLab instance at `iis-git.ee.ethz.ch/github-mirror/magia-sdk-mirror` and waits for that pipeline to complete. A `GITLAB_TOKEN` secret with `read_api` scope must be configured on the GitHub repository. CI is automatically skipped for forks.

### Reading CI failure logs

When the GitLab pipeline fails, the workflow automatically:

1. Fetches the trace (console log) for every failed GitLab job via `scripts/ci/fetch_gitlab_logs.sh`.
2. Saves each trace as `gitlab-logs/<stage>__<job>.trace`.
3. Prints the **last 200 lines** of each trace in the **"🔶 Show error log"** GitHub Actions step (visible in the collapsible group labelled `FAILED: <job_name>`).

To read the full logs, download the `gitlab-logs` artifact from the failed GitHub Actions run — it contains the complete `.trace` files for all failed jobs, plus any job artifacts (e.g. build outputs) if the GitLab job uploaded them.

## Code Style

The repository ships a `.clang-format` file (LLVM-based, 100-column limit). 
Formatting is not enforced in CI on the C/C++ files changed in your branch (vs. `main`), but we strongly suggest you run the *make format* command on the repository before pushing for a PR.

### `make format`

Run from the repo root to apply `.clang-format` to all C/C++ files (`*.c *.h *.cpp *.hpp *.cc *.hh`) changed on the current branch relative to its merge-base with `main`. This includes both committed changes and any local staged/unstaged edits, so it is safe to run while work is in progress:

```bash
make format
```

Files outside the branch's diff are never touched, avoiding noisy reformats of pre-existing code. The selection logic lives in `scripts/ci/format-changed.sh`.

### VS Code setup

1. Install the [C/C++ extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cpptools) (by Microsoft).
2. Add the following to `.vscode/settings.json`:

```json
{
  "editor.formatOnSave": true,
  "C_Cpp.clang_format_style": "file",
  "C_Cpp.clang_format_fallbackStyle": "LLVM"
}
```

`"file"` instructs the extension to locate `.clang-format` by walking up from the file being edited, picking up the one at the repo root. With `formatOnSave` enabled, every C/C++ file is formatted automatically on save. You can also trigger formatting manually with `Shift+Alt+F`.

## GVSOC Regression Test

It is possible to test the correctness of the repository by running the extensive regression test on the GVSoC simulator.

To do so, you need pyenv (see [Prerequisites](#prerequisites)), with Python 3.12 installed:

    pyenv install 3.12

After doing that, you can run the entire testsuite on all the available mesh architectures (from 1x1 to 16x16) with:

    source scripts/regression_gvsoc.sh

**Must be run from the root directory of magia-sdk**.

The test outputs are stored in the *scripts/regression_output_* folders.

## Spatz integration in MAGIA

This SDK provides a flow to compile C code for the Spatz vector accelerator, embed the resulting binary into the main CV32 executable, and manage the execution. This allows the main RISC-V core (CV32) to offload tasks to the Spatz accelerator.

Examples using this flow are available in the `tests/spatz_on_magia/` directory. Each test sub-folder contains a `main.c` for the CV32 host and a `spatz_task/` directory with the source code for the Spatz accelerator.

For more informations about hardware integration, configuration parameters, control interface, programming APIs and execution flow please refer to the [MAGIA-Spatz README](https://github.com/pulp-platform/MAGIA/tree/lb/magia-spatz/spatz)

> **Warning:** The external README linked above is tailored for baremetal hardware development. Some information may overlap or contain minor inaccuracies regarding the specific abstractions and automation provided by this SDK.

See the [Prerequisites](#prerequisites) section for setting up the required Spatz LLVM toolchain, and [Spatz CMake Integration Details](#spatz-cmake-integration-details) below for how the compilation flow is implemented and how to use it in your own `CMakeLists.txt`.

## Folder Structure

### README.md
This file.

### Makefile
Makefile script to run the sdk.

### CMakeLists.txt
Root CMakeLists file to compile and build the executable test/application binaries for one of the available architectures.

### targets
This directory contains the *startup routine*, *linker script*, *address map*, *register definitions*, *custom ISA instructions*, *MAGIA mesh and tile util instructions* for each available architecture.

### scripts
Contains scripts to automatize the test building and running.

### hal
Contains the weak definitions of this SDK APIs. These are the API instruction that should be used by the programmer when developing applications to be run on MAGIA. These instructions are then overloaded by the corresponding driver implementation specific for the chosen architecture. The APIs currently available are for controlling and using the *idma*, *redmule* and *fractalsync* modules.

### drivers
Contains the architecture-specific implementation and source code for the HAL APIs. Despite each implementation having different names, thanks to an aliasing system the programmer can use the same name for the same API instruction on different architectures.

### mglib
C library on top of the HAL for asynchronous iDMA transfers and RedMulE jobs with software events, see [mglib/README.md](mglib/README.md).

### mgc
A submodule containing mgc, the Python-syntax DSL and compiler that generates mglib-based tests, see [mgc/README.md](mgc/README.md).

### kernels
fp16 Spatz compute kernels, one directory per operator, used by the `tests/spatz_on_magia` and `tests/magia/mgc` tests and by the Deeploy deployment flow.

### devices
Nothing there.

If MAGIA ever evolves to have a host-offload mechanism, this folder will contain the trampoline functions.

### cmake
Contains utility files for *cmake* automatic compilation.

### gvsoc
A submodule containing the Germain Virtual System on Chip, built to simulate MAGIA (and other PULP-related platforms).

## Spatz CMake Integration Details

The compilation process for the Spatz flow described above is managed by two CMake functions defined in `cmake/spatz_helpers.cmake`: `add_spatz_task` and `add_cv32_executable_with_spatz`.

### 1. `add_spatz_task`
This function compiles the C code for the Spatz accelerator and prepares it for embedding.

*   **What it does**:
    1.  Compiles the Spatz source code into an ELF binary using a dedicated `clang` compiler from the Spatz LLVM toolchain.
    2.  Converts the ELF file into a raw binary format (`.bin`).
    3.  Uses the `scripts/bin2header.py` script to transform the raw binary into a C header file. This header contains a `uint32_t` array holding the machine code of the Spatz task. This array is placed in a special linker section named `.spatz_binary`.
    4.  Runs the `scripts/extract_task_symbols.sh` script to append additional information to the header. This script inspects the Spatz ELF file and extracts the addresses of key symbols, defining them as macros. These symbols include:
        *   `SPATZ_BINARY_START`: The starting memory address where the Spatz binary will be loaded. This is resolved by the CV32 linker.
        *   `SPATZ_DISPATCHER_LOOP`: The entry point for the Spatz control loop.
        *   Task function addresses (e.g., `MY_TASK`): Entry points for specific functions within the Spatz code that can be called from the CV32 host.

### 2. `add_cv32_executable_with_spatz`
This function compiles the main application for the CV32 core and embeds the Spatz binary within it.

*   **What it does**:
    1.  Compiles the C source code for the CV32 processor.
    2.  Includes the header file generated by `add_spatz_task`. By including this header, the Spatz binary (as a C array) becomes part of the CV32 application's source.
    3.  Links the compiled CV32 code with the Spatz binary data. The main linker script (`targets/magia/link.ld`) ensures that the `.spatz_binary` section is placed at the correct memory address.

### Example Usage
To use this flow, you need to call the two functions in your `CMakeLists.txt`. The convention is to have separate sources for the host (CV32) and the accelerator (Spatz).

Here is an example from `tests/spatz_on_magia/hello_spatz/CMakeLists.txt`:
```cmake
set(TEST_NAME hello_spatz)

# Step 1: Compile the Spatz task and generate the C header
add_spatz_task(
    TEST_NAME ${TEST_NAME}
    TASK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/spatz_task/hello_task.c
    FIRST_TASK_NAME hello_task
)

# Step 2: Compile the CV32 executable and embed the Spatz binary
add_cv32_executable_with_spatz(
    TARGET_NAME ${TEST_NAME}
    SPATZ_HEADER ${SPATZ_HEADER}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/main.c
)
```

### Run Tests
To run test a special Makefile rule can be used: `make run test=<test_name> platform=<rtl|gvsoc>`.


## Deployment

On top of the single-kernel tests, the SDK can deploy a **whole neural network** via
[Deeploy](https://github.com/pulp-platform/Deeploy): Deeploy parses the network graph and,
node by node, emits a C call to a MAGIA kernel. Two `Makefile` rules drive this flow (see
[`deployment/README.md`](deployment/README.md) for details, the operator list and how to
add a new operator):

- **`make deploy_with_spatz test=<name>/<fmt>/<arch> platform=<rtl|gvsoc> tiles=<N>`** — the
  **CV32 + Spatz** path. Runs `deployment/generate_with_spatz.py` to generate the network C
  code (into `tests/spatz_on_magia/deeploy_<name>_<fmt>_<arch>/`, with the per-operator
  Spatz kernels embedded), builds the CV32 executable with the embedded Spatz binary and
  runs it. This is the path used to deploy the reference networks (ResNet, BERT,
  EfficientNet, tiny-ViT, YOLOv8n).

- **`make deploy test=<name> platform=<rtl|gvsoc> tiles=<N>`** — the **CV32-host-only** path.
  Runs `deployment/generate.py` to generate the network and runs it on the plain CV32 host,
  without offloading to an accelerator.

Example:

```bash
make deploy_with_spatz test=yolo-reduced/fp16/spatz platform=gvsoc tiles=2
```
