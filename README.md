<p align="center">
  <img src=".img/magia_logo.png" alt="MAGIA logo" width="400" />
</p>

# Magia-SDK
This repository contains the WIP development platform for the mesh-based architecture [MAGIA](https://github.com/pulp-platform/MAGIA/tree/main).
It provides the tools to program, build and run software on simulated MAGIA architectures (GVSoC, QuestaSim or Verilator) for benchmarking, debugging and profiling.

Magia and Magia-SDK are developed by the University of Bologna and Chips-IT as part of the [PULP project](https://pulp-platform.org/index.html).

## Quickstart

### 1. Install the prerequisites

- Python 3.12 with `uv` (or `pyenv`, see [Setup](docs/setup.md#python-environment)).
- A RISC-V GCC with the CORE-V extensions, `riscv64-unknown-elf-gcc`, on your `PATH`
  ([build one](https://github.com/FrancescoConti/corev-gnu-toolchain) if needed).
- `cmake` >= 3.13, and GCC/G++ >= 11.2 to build GVSoC.
- For RTL simulation only: a [MAGIA](https://github.com/pulp-platform/MAGIA/tree/main) checkout,
  `rustc` >= 1.85, and Verilator >= 5.046 (or QuestaSim).

Then, from the SDK root:

```sh
make gvsoc_uv && source gvsoc_venv/bin/activate   # Python environment
make llvm                                         # clang toolchain for the Spatz tasks (into cv32-toolchain/)
```

`make llvm` builds LLVM from source and takes a while. If you already have a Spatz-capable LLVM, skip
it and `export LLVM_INSTALL_DIR=<its install dir>` instead (see [Setup](docs/setup.md#llvm--clang)).

Activate the environment (`source gvsoc_venv/bin/activate`) in every new shell.

### 2. Run a test on GVSoC

```sh
make gvsoc_init                                   # clone GVSoC at the pinned commits (once)
make gvsoc tiles=2                                # build the GVSoC target for a 2x2 mesh
make build tiles=2                                # build all the tests
make run test=test_helloworld platform=gvsoc tiles=2
```

### 3. Run a test on the RTL (Verilator)

```sh
source scripts/setup_env.sh <path/to/MAGIA>       # in every new shell
make MAGIA platform=verilator tiles=2             # build the model (takes some minutes)
make build test=test_helloworld tiles=2
make run test=test_helloworld platform=verilator tiles=2
```

For QuestaSim, use `platform=rtl` instead of `platform=verilator`.

### Good to know

- All `make` options are passed as `key=value`.
- Use the same `tiles` (and `pulp_cores`) for `make gvsoc` / `make MAGIA`, `make build` and `make run`:
  changing them means rebuilding, see [what must be rebuilt](docs/usage.md#what-must-be-rebuilt).
- `make build test=<name>` builds a single test; the binaries are in `build/bin/`.
- The default toolchain is GCC for the cores and clang for Spatz (`compiler=GCC_MULTILIB`);
  `compiler=LLVM` uses clang for everything (see [Setup](docs/setup.md#compilers)).

## Documentation

| Page | Content |
|---|---|
| [Setup](docs/setup.md) | Python environment, compilers and ISAs, other tools, MAGIA checkout, environment script, GVSoC. |
| [Usage](docs/usage.md) | The `make` targets, what to rebuild when a parameter changes, every option, known limitations. |
| [Verilator](docs/verilator.md) | Building and running the Verilator model: model paths, options, outputs, pass/fail, hung runs. |
| [Writing tests](docs/writing-tests.md) | The test folders and how to add a test. |
| [Spatz](docs/spatz.md) | Offloading to Spatz: the CMake flow and the RTL hazards to avoid. |
| [Programming models](docs/programming-models.md) | mglib and mgc. |
| [Profiling](docs/profiling.md) | Cycle counters and GVSoC Perfetto traces. |
| [Deployment](docs/deployment.md) | Deploying a neural network with Deeploy. |
| [Contributing](docs/contributing.md) | Repository layout, code style, GVSoC regression, CI. |

The API reference is generated with Doxygen: run `make docs`, then open `docs/html/index.html`.
