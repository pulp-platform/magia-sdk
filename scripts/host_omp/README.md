# OpenMP offload from an RTEMS host (QEMU + GVSoC)

Scripts to run the MAGIA OpenMP tests (`tests/magia/omp`) with their real host:
RTEMS on QEMU (Cheshire), sharing the L2 with MAGIA on GVSoC (UMA).

| File | What it does |
|---|---|
| `run_rtems_omp_samples.sh` | Builds RTEMS with the MAGIA ELFs of a build dir embedded, runs the samples one after the other and prints OK / KO for each one; `-c` also prints the kernel cycles. |
| `launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py` | Launcher of a single RTEMS executable: creates the shared memories, starts GVSoC and QEMU, stops both at the end. Used by the script above; see `-h`. |
| `ubsan_gvsoc.supp`, `valgrind_qemu.supp` | Suppressions for the launcher options `--sanitize` and `--valgrind`; they must stay next to it. |

## GVSoC: not the one of magia-sdk

**The GVSoC built by `make gvsoc_init gvsoc` cannot be used at the moment**: the
commits pinned in `scripts/deps.env` have no UMA support in `magia_v4`. Both
scripts check it at the start and stop with an error (exit code 2).

Use a GVSoC checkout whose `pulp` submodule is on this branch of
[gvsoc-pulp](https://github.com/FondazioneChipsIT/gvsoc-pulp):

    lz/magia-v4-memrework

built with the `uma=true` target, from the top of the GVSoC checkout:

    make build TARGETS="magia_v4:n_tiles_x=4,n_tiles_y=4,nb_pulp_cores=8,uma=true"

To check a GVSoC without running anything, from the top of magia-sdk:

    GVSOC=<dir> scripts/host_omp/launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py --check-gvsoc

## Memory map

| Addresses | Content |
|---|---|
| `0x8000_0000` - `0x8BEF_FFFF` | RAM of RTEMS (191 MiB), not visible to MAGIA |
| `0x8C00_0000` - `0xFFFF_EFFF` | L2 of MAGIA: code and data from `0x8C00_0000`, offload area from `0xC000_0000` |
| `0xFFFF_F000` - `0xFFFF_FFFF` | control words (fetch enable, entry point) |

GVSoC, QEMU, RTEMS and the MAGIA ELFs must all use this map: the branches below go
together, older ones (L2 from `0xC000_0000`) cannot be mixed with them.

## Checkouts

| Repository | Branch | Default path | Variable |
|---|---|---|---|
| GVSoC | see above | `~/gvsoc` | `GVSOC` |
| QEMU (Chips-IT) | `rr/cheshire_ram_base` | `~/qemu` (binary in `build/`) | `QEMU_DIR` |
| cpu-benchmarks-collection | `rr/LLVM23_rtl_new_toolchain-memrework` | `~/cpu-benchmarks-collection` | `CBC` |

RTEMS must have been built once (`make rtems` in cpu-benchmarks-collection). For
`--compiler clang` its LLVM 23 toolchain is needed too (`make rtems-toolchain-llvm`).

## Usage

From the top of magia-sdk, with the CV32 LLVM 23 toolchain (`omp_tc=llvm23`, the
default of this branch; see `omp/hero_magia.cmake`):

    export CV32_LLVM_INSTALL=<CV32 LLVM install dir>
    make build compiler=GCC_MULTILIB tiles=4 spatz=0 test="test_omp_offload test_omp_axpy test_omp_axpy_dma \
        test_omp_matvec test_omp_gesummv test_omp_gesummv_dma test_omp_mathf \
        test_omp_host_ptr test_omp_globals test_omp_implicit_ptr test_omp_axpy_implicit"
    scripts/host_omp/run_rtems_omp_samples.sh --compiler clang   # RTEMS built by clang, 19 samples
    scripts/host_omp/run_rtems_omp_samples.sh                    # RTEMS built by GCC, 8 samples
    scripts/host_omp/run_rtems_omp_samples.sh --compiler clang ompc_axpy axpy   # some of them

`compiler=GCC_MULTILIB`: the host part of the tests is built by the CORE-V GCC. With
`compiler=LLVM` (the default of the SDK) the samples pass as well. It needs the
toolchain of `make llvm` (or `LLVM_INSTALL_DIR=<dir>`), and `riscv64-unknown-elf-gcc`
in PATH: the kernels use its newlib headers.

Without `test=` every test of the SDK is built: this fails if the Spatz LLVM
(`llvm/install`) is missing, because some `tests/magia/mgc` tests need it even with
`spatz=0`.

The samples are of two kinds, on the same MAGIA ELFs:

- `<name>` (8): the host calls the offload plugin directly (`__tgt_rtl_*`);
- `ompc_<name>` (11, only with `--compiler clang`): the offload is compiled by clang
  from the `#pragma omp` of the magia-sdk `kernels_*.c`. RTEMS compiles those files
  from this checkout, and the kernel names depend on the file (device and inode):
  after a checkout that rewrites them, build the MAGIA tests again.

The MAGIA ELFs are taken from `build` (`-b` for another build dir), logs go to
`$GVSOC/simout/rtems-omp` (`-o`). `--memfd-suffix "$USER"` avoids clashes on
`/tmp/magia_uma` between users of the same machine.

For the HERO (LLVM 15) kernels use the branch `fs/omp-offload-memrework` with
cpu-benchmarks-collection on `rr/rtems_ubsan-memrework`.
