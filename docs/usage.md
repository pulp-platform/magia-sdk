# Usage

The `make` targets, the rules for rebuilding, and every option. All options are passed as
`key=value`.

## Targets

| Command | What it does |
|---|---|
| `make gvsoc_init` | Clones GVSoC into `gvsoc/` at the commits pinned in `scripts/deps.env` (recommended). |
| `make gvsoc tiles=N` | Builds the GVSoC target for an NxN mesh with `pulp_cores` PULP cores (default 8) and Spatz enabled or not (`spatz`). |
| `make MAGIA tiles=N [platform=verilator]` | Builds the MAGIA RTL in `MAGIA_RTL_DIR`: the QuestaSim libraries by default (`platform=rtl`), or a Verilator model. It edits the MAGIA sources for `tiles` and `fsync_mode`, and uses `build_mode`, `control_core` and `fsync`. It takes time and may print a spurious error during the NoC initialization. |
| `make build tiles=N` | Builds all the test binaries into `CMAKE_BUILDDIR` (default `build/`); `test=<name>` builds one test only, `verbose=1` prints the full CMake and compiler output. |
| `make run test=<name> platform=<gvsoc\|rtl\|verilator> tiles=N` | Runs a test. `platform` is required. |
| `make run_profiling test=<name> tiles=N` | Runs a test on GVSoC and produces a Perfetto trace, see [Profiling](profiling.md). |
| `make clean` | Removes `build/`. |
| `make rtl-clean [platform=verilator]` | Cleans the MAGIA RTL build (QuestaSim by default, the Verilator model with `platform=verilator`) and removes the `$(MAGIA_RTL_DIR)/sw/tests/test_*` run directories. Tests whose name does not start with `test_` are not removed. |
| `make format` | Formats the C/C++ files changed on the branch, see [Contributing](contributing.md#code-style). |
| `make docs` | Generates the Doxygen documentation in `docs/html/`. |
| `make deploy`, `make deploy_with_spatz` | Deploy a neural network, see [Deployment](deployment.md). |

Build with `make build`, not by calling `cmake` by hand: the build options (`clear_bss`,
`amo_barrier`, `stalling`, `eval`, the `profile_*` flags and the others) get their defaults in the
`Makefile`, which passes all of them to CMake. The CMake files have no defaults: a variable left out
on a hand-written `cmake` command line reaches the compiler as an empty macro (for example
`-DCLEAR_BSS=`), and the build stops at the first `#if` that tests it, such as
`#if CLEAR_BSS == 1` in `crt0.S`, with `error: invalid token at start of a preprocessor expression`.
For tests kept outside the SDK, copy `scripts/Makefile_default` into the test folder as its
`Makefile` (instructions at the top of the file): it calls `make build` in the SDK as well.

## What must be rebuilt

| Parameter | GVSoC target (`make gvsoc`) | RTL / Verilator model (`make MAGIA`) | Test binaries (`make build`) |
|---|---|---|---|
| `tiles` | yes | yes | yes |
| `pulp_cores` | yes | — | yes |
| `spatz` | yes | — | yes |
| `control_core` | — | yes | yes |
| `fsync` | — | yes | yes |
| `fsync_mode`, `build_mode` | — | yes | — |
| `compiler` and the other build options | — | — | yes |

`make run platform=gvsoc` selects the GVSoC target from `tiles` and `pulp_cores`: run with the same
values you built GVSoC with (with `pulp_cores=0` you need a target built with `pulp_cores=0`,
otherwise GVSoC fails with "Missing platform_tree library").

`make build` writes the mesh configuration (`tiles`, `pulp_cores`) into
`targets/magia/include/addr_map/tile_config.h`, inside the source tree. Two builds with different
`tiles` or `pulp_cores` must therefore not run at the same time, even into different
`CMAKE_BUILDDIR`s.

GVSoC uses `GVSOC_WORK_DIR` (default `./gvsoc_work`) as its working directory: traces and outputs are
there. RTL and Verilator runs work in `$(MAGIA_RTL_DIR)/sw/tests/<test>/`.

## Options

### Build and tests

| Option | Values (default) | Description |
|---|---|---|
| `target_platform` | `magia` (`magia`) | Target platform. Only `magia` (MAGIA v4) is supported, for now. |
| `tiles` | `1`, `2`, `4`, `8`, `16` (`4`) | Mesh side: NxN tiles. `1` builds and runs a single tile. |
| `pulp_cores` | `0`..`8` (`8`) | Cores of the PULP cluster of each tile; `0` disables the cluster and its tests. |
| `spatz` | `0`, `1` (`1`) | Builds the Spatz tests (and the GVSoC target with Spatz). |
| `control_core` | `CV32E40PX`, `CV32E40P`, `CV32E40X` (`CV32E40PX`) | Control core of the tile, see [Setup](setup.md#isa). The MAGIA RTL supports `CV32E40PX` only; `CV32E40X` is not supported with `compiler=LLVM`. The PULP cluster always uses CV32E40PX cores. |
| `compiler` | `LLVM`, `GCC_MULTILIB`, `GCC_PULP` (`LLVM`) | Toolchain, see [Setup](setup.md#compilers). |
| `test` | test name | With `make build`, builds only this test; with `make run`, the test to run. |
| `CMAKE_BUILDDIR` | path (`./build`) | CMake build directory. |
| `verbose` | `0`, `1` (`0`) | `make build` prints the full CMake configure trace and compiler command lines. |
| `eval` | `0`, `1` (`0`) | Prints the error values in the test suite. |
| `stalling` | `0`, `1` (`0`) | The tiles stall instead of using the event unit. |
| `redmule_mm`, `fsync_mm`, `idma_mm` | `0`, `1` (`1`) | Use the memory-mapped interface of RedMulE, FractalSync and iDMA. |
| `clear_bss` | `0`, `1` (`0`) | Adds a `.bss` clearing routine to `crt0.S`; needed when offloading several tasks. |
| `amo_barrier` | `0`, `1` (`1`) | With `CV32E40PX` and `CV32E40X`, `crt0.S` initializes the software barrier counters before `main()`; with `0`, programs using the barriers call `amo_barrier_init()` themselves, see [Software barriers](programming-models.md#software-barriers). |
| `spatz_vld_fence`, `spatz_fpu_fence`, `spatz_vst_fence` | `0`, `1` (`1`) | Spatz RTL workarounds, see [Spatz](spatz.md#programming-notes). |

### RTL (QuestaSim and Verilator)

| Option | Values (default) | Description |
|---|---|---|
| `platform` | `rtl`, `verilator`, `gvsoc` | Simulation platform. Required by `make run`; `make MAGIA` and `make rtl-clean` default to `rtl`. |
| `MAGIA_RTL_DIR` | path (`..`) | MAGIA checkout. |
| `build_mode` | `update`, `profile`, `synth` (`update`) | How `make MAGIA` builds the RTL. |
| `fsync` | `0`, `1` (`1`) | Includes the FractalSync network (in the mesh and in every tile) in the RTL, and is passed to the tests as the macro `FSYNC`. The tests synchronize through `utils/mesh_sync.h`, which uses FractalSync with `1` and FlooNoC or AMO barriers with `0` (see [Programming models](programming-models.md#mesh-barriers-mesh_synch)). With `0`, the mgc kernels and the tests of FractalSync itself (`fsync_*`) cannot run on RTL. On GVSoC use `1`: it models neither the FlooNoC collectives nor atomics. |
| `fsync_mode` | `stall`, `interrupt` (`stall`) | FractalSync synchronization behaviour, built into the RTL. |
| `gui` | `0`, `1` (`0`) | QuestaSim: opens the simulator GUI. Verilator: dumps an FST waveform (see [Verilator](verilator.md)). |
| `fast_sim` | `0`, `1` (`0`) | QuestaSim only: disables signal tracking for faster simulation. |

The Verilator-only options are listed in [Verilator](verilator.md#options).

### GVSoC and profiling

| Option | Values (default) | Description |
|---|---|---|
| `GVSOC_WORK_DIR` | path (`./gvsoc_work`) | GVSoC working directory. |
| `profile_cmp`, `profile_cmi`, `profile_cmo`, `profile_snc` | `0`, `1` (`0`) | Profiling utilities for compute, input communication, output communication and synchronization. |
| `profile_tile` | tile id | `make run_profiling`: restrict the trace to one tile. |
| `gvsoc_trace` | `0`, `1` (`0`) | `make run_profiling`: also dump the instruction traces of the CV32 cores. |
| `enable_node_profiling` | `1` | Deployment: per-node cycle profiling in the Spatz kernels. |
| `layer_depth` | N (`2`) | Deployment: depth of the export hierarchy used to group the network nodes into layers. |

## Known limitations

- The tracer currently considers F32-F16 (and viceversa) convert instructions illegal (`fcvt.s.h`, `fcvt.h.s`) which causes RTL simulations to hang in the rare case the test calls them; GVSoC executes it.
  This affects, for example, `test_mhsa_pipeopt4_masked` built with `GCC_MULTILIB`. clang often folds
  such conversions of constants at compile time.
- **Spatz RTL hazards** are not modelled by GVSoC, see [Spatz](spatz.md#programming-notes).
- **Calling `cmake` directly** fails at compile time unless every build option is passed with `-D`:
  the defaults are only in the `Makefile`. Use `make build`, see [Targets](#targets).
