# Setup

Everything needed before building and running tests. For the short version, see the
[Quickstart](../README.md#quickstart).

## Python environment

Use either `uv` or `pyenv + venv`:

- With `uv`: `make gvsoc_uv`
- With `pyenv`: install pyenv (`curl https://pyenv.run | bash`, then follow the instructions it
  prints, including the `PATH` update), then:

  ```sh
  pyenv install 3.12
  make gvsoc_venv
  ```

In both cases, activate the environment from the SDK root with `source ./gvsoc_venv/bin/activate`;
your prompt then starts with `(gvsoc_venv)`.

To generate new GEMM tests (`tests/magia/mesh/matmul/mm_generator`, which uses PyTorch), add `TORCH=1` to
install PyTorch (CPU build) too: `make gvsoc_uv TORCH=1` or `make gvsoc_venv TORCH=1`. It is not
needed to build or run the existing tests.

## Compilers

Pick the toolchain with the `compiler` option:

| `compiler` | Control core and PULP cluster | Spatz tasks | Notes |
|---|---|---|---|
| `LLVM` (default) | `clang` from `cv32-toolchain/` | `clang` from `LLVM_INSTALL_DIR` (default: `cv32-toolchain/`) | One toolchain for everything. The flow used by the CI. |
| `GCC_MULTILIB` | `riscv64-unknown-elf-gcc` (CORE-V GCC, multilib) | `clang` from `LLVM_INSTALL_DIR` | |
| `GCC_PULP` | `riscv32-unknown-elf-gcc` (PULP GCC) | `clang` from `LLVM_INSTALL_DIR` | ISA `rv32imcxgap9`. |

### GCC

Only needed with `compiler=GCC_MULTILIB` or `compiler=GCC_PULP`. The compiler must be on your `PATH`: check with `which riscv64-unknown-elf-gcc`, and add it with
`export PATH=<dir containing the compiler>:$PATH`.

With CV32E40P or CV32E40PX the compiler must support the CORE-V `xcv*` extensions. If yours does not, build one
following [these steps](https://github.com/FrancescoConti/corev-gnu-toolchain). To use a different
toolchain, edit `cmake/toolchain_gcc_multilib.cmake` (or `cmake/toolchain_gcc_pulp.cmake`) and make
sure it supports the ISA and ABI set in `CMakeLists.txt`.

### LLVM / clang

`make llvm` runs `scripts/build-cv32-toolchain.sh`, which builds a clang toolchain with the CV32 and
Spatz extensions into `cv32-toolchain/`. It is required by the default `compiler=LLVM`, which compiles
the control core, the PULP cluster and the Spatz tasks with it. With the GCC flows, the Spatz tasks
are still compiled with it unless you export
another Spatz-capable LLVM install directory (the parent of its `bin/`):

```sh
export LLVM_INSTALL_DIR=path/to/llvm/install
```

`LLVM_INSTALL_DIR` is read from the environment when CMake configures the build directory, and
cached there: when you change it, rebuild from a clean build directory (`make clean`).

### ISA

The ISA of the control core follows `control_core` and `compiler` (see `CMakeLists.txt`):

| `control_core` | GCC (`GCC_MULTILIB`) | LLVM |
|---|---|---|
| `CV32E40PX` (default) | `rv32imac_xcv*_zfinx_zhinxmin` | `rv32imac_zicsr_zifencei_zfinx_zhinx_xcv*` |
| `CV32E40P` | `rv32imac_xcv*_zfinx_zhinxmin` | `rv32imac_zicsr_zifencei_zfinx_zhinx_xcv*` |
| `CV32E40X` | `rv32imac_zfinx_zhinxmin` | not supported |

`GCC_PULP` always uses `rv32imcxgap9`.

The MAGIA RTL (`platform=rtl` and `platform=verilator`) is built with CV32E40PX control cores only;
`CV32E40P` and `CV32E40X` can still be selected to build the software.

The build defines a C macro named after the control core (`-DCV32E40P`, `-DCV32E40PX` or
`-DCV32E40X`); test for it with `defined(...)`. CV32E40P and CV32E40PX share the CORE-V `xcv*`
extensions (e.g. `cv.elw` for the Event Unit); the atomic operations (`amo_utils.h`, the software
barriers of `barrier_utils.h`, and the `amo*` and `soft_barrier` tests) are only enabled with
CV32E40PX and CV32E40X.

The PULP cluster is compiled for CV32E40PX cores, independently of `control_core`, with the ISA
`rv32imc_xcv*_zfinx_zhinxmin` (`PULP_XTEN` in `cmake/pulp_config.cmake`). The cluster cores do not
support atomic operations: do not use `amo_utils.h` or `barrier_utils.h` in cluster tasks.

## Other tools

- `cmake` >= 3.13.
- `rustc` >= 1.85: RTL and Verilator runs build a small Rust tool (`scripts/s19tomem.rs`) that
  converts the ELF into the simulator stimuli. Profiling with Perfetto also needs `cargo`.
- GCC and G++ >= 11.2.0 to build GVSoC.
- For RTL simulation: QuestaSim (`platform=rtl`) or Verilator >= 5.052 (`platform=verilator`).

## MAGIA RTL checkout

Only needed for `platform=rtl` or `platform=verilator`. Clone
[MAGIA](https://github.com/pulp-platform/MAGIA/tree/main):

```sh
git clone git@github.com:pulp-platform/MAGIA.git
```

The CI uses the MAGIA commit pinned in `scripts/deps.env` (`MAGIA_COMMIT`): check it out to reproduce
the CI results. Then point the SDK at it, either on each command (`make ... MAGIA_RTL_DIR=path/to/MAGIA`)
or once per shell with the environment script below. By default the SDK expects MAGIA in its parent
directory (`MAGIA_RTL_DIR=..`).

## Environment script

Recommended, and required to develop tests outside the SDK folder:

```sh
source scripts/setup_env.sh [path/to/MAGIA]
```

It exports `MAGIA_SDK_HOME` (this repository) and `MAGIA_RTL_DIR` (the path given, or the parent
directory of the SDK by default). **Run it in every new shell, or add it to your `.bashrc`.**

## GVSoC

```sh
make gvsoc_init          # clone GVSoC into gvsoc/ at the commits pinned in scripts/deps.env
make gvsoc tiles=N       # build the target for an NxN mesh
```

`make gvsoc` builds the target for the given `tiles`, `pulp_cores` (default 8) and `spatz` (default 1).
Run tests with the same values, see [Usage](usage.md#what-must-be-rebuilt).
