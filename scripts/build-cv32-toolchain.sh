#!/usr/bin/env bash
# Build a bare-metal CV32 (CORE-V) toolchain:
#   LLVM (clang + lld + binutils replacements), compiler-rt builtins, picolibc
#   and libc++ (with libc++abi and libunwind), with one library set per
#   multilib variant.
#
# Usage:
#   ./build-cv32-toolchain.sh              # all stages
#   ./build-cv32-toolchain.sh llvm         # only some stages, in the order given
#   stages: llvm config compiler-rt picolibc libcxx
#
# Layout of the result ($PREFIX):
#   bin/clang, bin/ld.lld, bin/llvm-*         the toolchain
#   bin/riscv32-unknown-unknown-elf.cfg       default options (all CV32 extensions)
#   lib/clang-runtimes/multilib.yaml          multilib selection rules
#   lib/clang-runtimes/<variant>/include      picolibc headers, c++/v1 (libc++)
#   lib/clang-runtimes/<variant>/lib          crt0.o, libc.a, libm.a, libc++.a,
#                                             libclang_rt.builtins.a, picolibc*.ld
#
# Using it:
#   clang   -O2 app.c   -T picolibc.ld   -o app.elf
#   clang++ -O2 app.cpp -T picolibcpp.ld -o app.elf   (C++: keeps .eh_frame)
# The application provides stdout/stderr/stdin and _exit (picolibc leaves the
# I/O back end to it), or links -lsemihost on a simulator.
#
# Requirements: cmake >= 3.20, ninja, python3, meson >= 1.0, git, a host C++
# compiler (gcc or clang).

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration (override from the environment)
# ---------------------------------------------------------------------------
TOP=${TOP:-$PWD}
LLVM_SRC=${LLVM_SRC:-$TOP/llvm-project}          # EEESlab llvm-project
LLVM_REPO=${LLVM_REPO:-https://github.com/EEESlab/llvm-project.git}
LLVM_BRANCH=${LLVM_BRANCH:-xcv_support}
PICOLIBC_SRC=${PICOLIBC_SRC:-$TOP/picolibc}
PICOLIBC_REPO=${PICOLIBC_REPO:-https://github.com/picolibc/picolibc.git}
PICOLIBC_TAG=${PICOLIBC_TAG:-1.8.12}
BUILD=${BUILD:-$TOP/build-cv32}
PREFIX=${PREFIX:-$TOP/cv32-toolchain}
JOBS=${JOBS:-$(nproc)}
LINK_JOBS=${LINK_JOBS:-2}                         # LLVM links need ~2-4 GB each

TRIPLE=riscv32-unknown-elf
# clang looks up default config files by the normalised triple.
CFG_TRIPLE=riscv32-unknown-unknown-elf
ABI=ilp32

# Default -march: every extension of the CV32 core (CV32E40P with Zfinx FPU,
# plus the packed half/bfloat extensions of xcv_support).
CV32_FULL_ARCH=rv32imc_zicsr_zifencei_zfinx_zhinx_xcvalu_xcvbf_xcvbfv_xcvbi_xcvbitmanip_xcvelw_xcvhv_xcvhwlp_xcvmac_xcvmem_xcvsimd
CV32_INT_ARCH=rv32imc_zicsr_zifencei_xcvalu_xcvbi_xcvbitmanip_xcvelw_xcvhwlp_xcvmac_xcvmem_xcvsimd
GENERIC_ARCH=rv32imc_zicsr_zifencei

# Multilib variants: "<directory>:<-march used to build the libraries>".
# All use the ilp32 ABI. The order matters: multilib.yaml lists them in this
# order and the driver picks the LAST one whose requirements are met.
VARIANTS=(
  "rv32imc:$GENERIC_ARCH"          # any RV32IMC core (fallback)
  "cv32e40p:$CV32_INT_ARCH"        # CV32E40P without FPU
  "cv32e40p_fpu:$CV32_FULL_ARCH"   # full CV32 (default)
)

# picolibc.ld defaults; override at link time with
#   -Wl,--defsym=__flash=0x...,--defsym=__flash_size=... (same for __ram)
FLASH_ADDR=${FLASH_ADDR:-0x00000000}
FLASH_SIZE=${FLASH_SIZE:-0x00080000}
RAM_ADDR=${RAM_ADDR:-0x00080000}
RAM_SIZE=${RAM_SIZE:-0x00080000}

SYSROOT=$PREFIX/lib/clang-runtimes

log() { printf '\n=== %s\n' "$*"; }

# ---------------------------------------------------------------------------
# Stage 1: LLVM, clang, lld and the binutils replacements
# ---------------------------------------------------------------------------
stage_llvm() {
  if [ ! -d "$LLVM_SRC" ]; then
    log "Cloning $LLVM_REPO ($LLVM_BRANCH)"
    git clone --depth 1 --branch "$LLVM_BRANCH" "$LLVM_REPO" "$LLVM_SRC"
  fi

  log "Configuring LLVM"
  cmake -G Ninja -S "$LLVM_SRC/llvm" -B "$BUILD/llvm" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_TARGETS_TO_BUILD=RISCV \
    -DLLVM_DEFAULT_TARGET_TRIPLE=$TRIPLE \
    -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DCLANG_DEFAULT_LINKER=lld \
    -DCLANG_DEFAULT_RTLIB=compiler-rt \
    -DLLVM_PARALLEL_LINK_JOBS="$LINK_JOBS" \
    -DLLVM_DISTRIBUTION_COMPONENTS="clang;clang-resource-headers;lld;llvm-ar;llvm-ranlib;llvm-nm;llvm-objcopy;llvm-objdump;llvm-readobj;llvm-readelf;llvm-size;llvm-strip;llvm-symbolizer;llvm-addr2line;llvm-mc;llvm-mca;llc;opt"

  log "Building and installing LLVM into $PREFIX"
  ninja -C "$BUILD/llvm" -j "$JOBS" install-distribution
}

# ---------------------------------------------------------------------------
# Stage 2: default target options and multilib description
# ---------------------------------------------------------------------------
stage_config() {
  log "Writing $PREFIX/bin/$CFG_TRIPLE.cfg"
  # Loaded automatically whenever the target is $TRIPLE (the default target,
  # --target=$TRIPLE or a $TRIPLE-clang symlink); the file name must use the
  # normalised triple. Options given on the command line come after these, so
  # -march/-mabi/-mtune can still be overridden. --no-default-config skips it.
  cat > "$PREFIX/bin/$CFG_TRIPLE.cfg" <<EOF
# CORE-V CV32 defaults: all extensions.
-march=$CV32_FULL_ARCH
-mabi=$ABI
-mtune=cv32e40p
-fuse-ld=lld
--rtlib=compiler-rt
EOF
  # clang++ reads this file instead of the one above. libc++ needs the locale
  # API of picolibc (locale_t, uselocale, strtod_l, ...), which picolibc only
  # declares with _GNU_SOURCE when the language mode is strict (-std=c++17
  # rather than gnu++17).
  cat > "$PREFIX/bin/$CFG_TRIPLE-clang++.cfg" <<EOF
@$CFG_TRIPLE.cfg
-D_GNU_SOURCE
EOF

  log "Writing $SYSROOT/multilib.yaml"
  mkdir -p "$SYSROOT"
  # The driver matches the normalised -march string, e.g.
  #   -march=rv32i2p1_m2p0_c2p0_zicsr2p0_..._xcvsimd1p0
  # Each mapping below turns "extension X is present" into the flag ":X";
  # a variant is usable when all its flags are present. With the Exclusive
  # group, only the last usable variant in the list is selected, so a superset
  # -march (e.g. with +a or +zcmp) still finds the closest library set.
  local exts_int="xcvalu xcvbi xcvbitmanip xcvelw xcvhwlp xcvmac xcvmem xcvsimd"
  local exts_fp="zfinx zhinx xcvhv xcvbf xcvbfv"
  {
    echo "MultilibVersion: 1.0"
    echo
    echo "Groups:"
    echo "- Name: cv32_libs"
    echo "  Type: Exclusive"
    echo
    echo "Variants:"
    for v in "${VARIANTS[@]}"; do
      local dir=${v%%:*} arch=${v#*:}
      local flags="-mabi=$ABI, ':m', ':c'"
      for x in $exts_int $exts_fp; do
        case "_${arch}_" in *"_${x}_"*) flags="$flags, ':$x'";; esac
      done
      echo "- Dir: $dir"
      echo "  Flags: [$flags]"
      echo "  Group: cv32_libs"
    done
    echo
    echo "Mappings:"
    echo "- Match: -march=rv32i[0-9]+p[0-9]+_m[0-9]+p[0-9]+(_.*)?"
    echo "  Flags: [':m']"
    for x in c $exts_int $exts_fp; do
      echo "- Match: -march=rv32i.*_${x}[0-9]+p[0-9]+(_.*)?"
      echo "  Flags: [':$x']"
    done
  } > "$SYSROOT/multilib.yaml"
}

# Common CMake/Meson inputs for cross-building the runtime libraries.
cross_cflags() { echo "--target=$TRIPLE -march=$1 -mabi=$ABI -O2 -g -ffunction-sections -fdata-sections"; }

# ---------------------------------------------------------------------------
# Stage 3: compiler-rt builtins, one per variant
# ---------------------------------------------------------------------------
stage_compiler_rt() {
  for v in "${VARIANTS[@]}"; do
    local dir=${v%%:*} arch=${v#*:}
    local bdir="$BUILD/compiler-rt-$dir"
    log "compiler-rt builtins: $dir ($arch)"
    cmake -G Ninja -S "$LLVM_SRC/compiler-rt" -B "$bdir" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_SYSTEM_NAME=Generic \
      -DCMAKE_SYSTEM_PROCESSOR=riscv32 \
      -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
      -DCMAKE_C_COMPILER="$PREFIX/bin/clang" \
      -DCMAKE_CXX_COMPILER="$PREFIX/bin/clang++" \
      -DCMAKE_ASM_COMPILER="$PREFIX/bin/clang" \
      -DCMAKE_C_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_CXX_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_ASM_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_AR="$PREFIX/bin/llvm-ar" \
      -DCMAKE_NM="$PREFIX/bin/llvm-nm" \
      -DCMAKE_RANLIB="$PREFIX/bin/llvm-ranlib" \
      -DCMAKE_C_FLAGS="$(cross_cflags "$arch")" \
      -DCMAKE_CXX_FLAGS="$(cross_cflags "$arch")" \
      -DCMAKE_ASM_FLAGS="$(cross_cflags "$arch")" \
      -DCOMPILER_RT_BAREMETAL_BUILD=ON \
      -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
      -DCOMPILER_RT_BUILD_BUILTINS=ON \
      -DCOMPILER_RT_BUILD_CRT=OFF \
      -DCOMPILER_RT_BUILD_SANITIZERS=OFF \
      -DCOMPILER_RT_BUILD_XRAY=OFF \
      -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
      -DCOMPILER_RT_BUILD_PROFILE=OFF \
      -DCOMPILER_RT_BUILD_MEMPROF=OFF \
      -DCOMPILER_RT_BUILD_ORC=OFF \
      -DCOMPILER_RT_BUILD_CTX_PROFILE=OFF \
      -DCOMPILER_RT_BUILD_GWP_ASAN=OFF \
      -DCOMPILER_RT_INCLUDE_TESTS=OFF \
      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON
    # Expect one harmless warning, "LLVM cmake package not found": it only
    # matters for compiler-rt's own tests.
    ninja -C "$bdir" -j "$JOBS" builtins
    mkdir -p "$SYSROOT/$dir/lib"
    local rt="$SYSROOT/$dir/lib/libclang_rt.builtins.a"
    cp "$(find "$bdir/lib" -name 'libclang_rt.builtins*.a' | head -1)" "$rt"

    # Without the A extension every atomic operation is a library call that
    # compiler-rt does not provide for bare metal (libc++ needs a few).
    # Add single-core versions to the builtins, which are always linked.
    case "${arch%%_*}" in
      rv32*a*) ;;
      *)
        write_atomic_source "$BUILD/cv32-atomic.c"
        "$PREFIX/bin/clang" $(cross_cflags "$arch") -c "$BUILD/cv32-atomic.c" \
          -o "$bdir/cv32-atomic.o"
        "$PREFIX/bin/llvm-ar" rs "$rt" "$bdir/cv32-atomic.o"
        ;;
    esac
  done
}

write_atomic_source() {
  cat > "$1" <<'EOF'
/*
 * __atomic_* library calls for single-core RV32 cores without the A
 * extension. Without A, clang turns every C11/C++ atomic operation into a
 * call to these functions (libc++ itself uses a few). Each operation runs with
 * machine-mode interrupts disabled, which makes it atomic on a single hart.
 * It is NOT atomic between several harts or against DMA.
 */
#include <stdint.h>
/* Built before picolibc exists: no libc headers. */
#define memcpy __builtin_memcpy
#define memcmp __builtin_memcmp

static inline unsigned irq_save(void) {
  unsigned m;
  __asm__ volatile("csrrci %0, mstatus, 8" : "=r"(m)::"memory");
  return m;
}
static inline void irq_restore(unsigned m) {
  if (m & 8)
    __asm__ volatile("csrsi mstatus, 8" ::: "memory");
}

#define SIZED(N, T)                                                            \
  T __atomic_load_##N(const volatile void *p, int mo) {                        \
    (void)mo; unsigned s = irq_save(); T v = *(const volatile T *)p;           \
    irq_restore(s); return v; }                                                \
  void __atomic_store_##N(volatile void *p, T v, int mo) {                     \
    (void)mo; unsigned s = irq_save(); *(volatile T *)p = v; irq_restore(s); } \
  T __atomic_exchange_##N(volatile void *p, T v, int mo) {                     \
    (void)mo; unsigned s = irq_save(); T o = *(volatile T *)p;                 \
    *(volatile T *)p = v; irq_restore(s); return o; }                          \
  _Bool __atomic_compare_exchange_##N(volatile void *p, void *exp, T des,      \
                                      int smo, int fmo) {                      \
    (void)smo; (void)fmo; unsigned s = irq_save();                             \
    T cur = *(volatile T *)p; _Bool ok = cur == *(T *)exp;                     \
    if (ok) *(volatile T *)p = des; else *(T *)exp = cur;                      \
    irq_restore(s); return ok; }                                               \
  OP(N, T, add, o + v) OP(N, T, sub, o - v) OP(N, T, and, o & v)               \
  OP(N, T, or, o | v) OP(N, T, xor, o ^ v) OP(N, T, nand, ~(o & v))

#define OP(N, T, NAME, EXPR)                                                   \
  T __atomic_fetch_##NAME##_##N(volatile void *p, T v, int mo) {               \
    (void)mo; unsigned s = irq_save(); T o = *(volatile T *)p;                 \
    *(volatile T *)p = (T)(EXPR); irq_restore(s); return o; }

SIZED(1, uint8_t)
SIZED(2, uint16_t)
SIZED(4, uint32_t)
SIZED(8, uint64_t)

/* Generic (any size) forms. Their names are clang builtins, hence the labels. */
void atomic_load_any(int n, const volatile void *p, void *r, int mo)
    __asm__("__atomic_load");
void atomic_load_any(int n, const volatile void *p, void *r, int mo) {
  (void)mo; unsigned s = irq_save(); memcpy(r, (const void *)p, n); irq_restore(s);
}
void atomic_store_any(int n, volatile void *p, void *v, int mo)
    __asm__("__atomic_store");
void atomic_store_any(int n, volatile void *p, void *v, int mo) {
  (void)mo; unsigned s = irq_save(); memcpy((void *)p, v, n); irq_restore(s);
}
void atomic_exchange_any(int n, volatile void *p, void *v, void *r, int mo)
    __asm__("__atomic_exchange");
void atomic_exchange_any(int n, volatile void *p, void *v, void *r, int mo) {
  (void)mo; unsigned s = irq_save();
  memcpy(r, (const void *)p, n); memcpy((void *)p, v, n); irq_restore(s);
}
_Bool atomic_cmpxchg_any(int n, volatile void *p, void *exp, void *des, int smo,
                         int fmo) __asm__("__atomic_compare_exchange");
_Bool atomic_cmpxchg_any(int n, volatile void *p, void *exp, void *des, int smo,
                         int fmo) {
  (void)smo; (void)fmo; unsigned s = irq_save();
  _Bool ok = memcmp((const void *)p, exp, n) == 0;
  if (ok) memcpy((void *)p, des, n); else memcpy(exp, (const void *)p, n);
  irq_restore(s); return ok;
}
EOF
}

# ---------------------------------------------------------------------------
# Stage 4: picolibc, one per variant
# ---------------------------------------------------------------------------
stage_picolibc() {
  if [ ! -d "$PICOLIBC_SRC" ]; then
    log "Cloning picolibc $PICOLIBC_TAG"
    git clone --depth 1 --branch "$PICOLIBC_TAG" "$PICOLIBC_REPO" "$PICOLIBC_SRC"
  fi

  for v in "${VARIANTS[@]}"; do
    local dir=${v%%:*} arch=${v#*:}
    local bdir="$BUILD/picolibc-$dir"
    local cross="$BUILD/picolibc-cross-$dir.txt"
    log "picolibc: $dir ($arch)"
    mkdir -p "$BUILD"
    cat > "$cross" <<EOF
[binaries]
c = ['$PREFIX/bin/clang', '--target=$TRIPLE', '-march=$arch', '-mabi=$ABI', '-nostdlib']
c_ld = 'lld'
ar = '$PREFIX/bin/llvm-ar'
nm = '$PREFIX/bin/llvm-nm'
strip = '$PREFIX/bin/llvm-strip'

[host_machine]
system = 'none'
cpu_family = 'riscv32'
cpu = 'riscv'
endian = 'little'

[properties]
skip_sanity_check = true
has_link_defsym = true
default_flash_addr = '$FLASH_ADDR'
default_flash_size = '$FLASH_SIZE'
default_ram_addr   = '$RAM_ADDR'
default_ram_size   = '$RAM_SIZE'
EOF
    rm -rf "$bdir"
    meson setup "$bdir" "$PICOLIBC_SRC" \
      --cross-file "$cross" \
      --buildtype=release \
      -Dprefix="$SYSROOT/$dir" \
      -Dincludedir=include \
      -Dlibdir=lib \
      -Dmultilib=false \
      -Dspecsdir=none \
      -Dpicocrt=true \
      -Dsemihost=true \
      -Dtests=false
    meson compile -C "$bdir" -j "$JOBS"
    meson install -C "$bdir" --quiet
  done
}

# ---------------------------------------------------------------------------
# Stage 5: libc++, libc++abi and libunwind, one per variant
# ---------------------------------------------------------------------------
# libc++abi and libunwind are merged into libc++.a, so the plain -lc++ the
# driver adds is enough. Exceptions and RTTI are enabled; code built with
# -fno-exceptions/-fno-rtti links against the same libraries. For exceptions,
# link with -T picolibcpp.ld (it keeps .eh_frame and defines the symbols the
# unwinder needs).
stage_libcxx() {
  for v in "${VARIANTS[@]}"; do
    local dir=${v%%:*} arch=${v#*:}
    local bdir="$BUILD/runtimes-$dir"
    log "libc++: $dir ($arch)"
    rm -rf "$bdir"
    cmake -G Ninja -S "$LLVM_SRC/runtimes" -B "$bdir" \
      -DLLVM_ENABLE_RUNTIMES="libcxx;libcxxabi;libunwind" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$SYSROOT/$dir" \
      -DCMAKE_SYSTEM_NAME=Generic \
      -DCMAKE_SYSTEM_PROCESSOR=riscv32 \
      -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
      -DCMAKE_C_COMPILER="$PREFIX/bin/clang" \
      -DCMAKE_CXX_COMPILER="$PREFIX/bin/clang++" \
      -DCMAKE_ASM_COMPILER="$PREFIX/bin/clang" \
      -DCMAKE_C_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_CXX_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_ASM_COMPILER_TARGET=$TRIPLE \
      -DCMAKE_AR="$PREFIX/bin/llvm-ar" \
      -DCMAKE_NM="$PREFIX/bin/llvm-nm" \
      -DCMAKE_RANLIB="$PREFIX/bin/llvm-ranlib" \
      -DCMAKE_C_FLAGS="$(cross_cflags "$arch")" \
      -DCMAKE_CXX_FLAGS="$(cross_cflags "$arch") -D_GNU_SOURCE" \
      -DCMAKE_ASM_FLAGS="$(cross_cflags "$arch")" \
      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=OFF \
      -DLLVM_INCLUDE_TESTS=OFF \
      -DRUNTIMES_USE_LIBC=picolibc \
      -DLIBCXX_ENABLE_SHARED=OFF \
      -DLIBCXX_ENABLE_STATIC=ON \
      -DLIBCXX_SHARED_OUTPUT_NAME=c++-shared \
      -DLIBCXX_CXX_ABI=libcxxabi \
      -DLIBCXX_ENABLE_STATIC_ABI_LIBRARY=ON \
      -DLIBCXX_STATICALLY_LINK_ABI_IN_STATIC_LIBRARY=ON \
      -DLIBCXX_ENABLE_EXCEPTIONS=ON \
      -DLIBCXX_ENABLE_RTTI=ON \
      -DLIBCXX_ENABLE_THREADS=OFF \
      -DLIBCXX_ENABLE_MONOTONIC_CLOCK=OFF \
      -DLIBCXX_ENABLE_RANDOM_DEVICE=OFF \
      -DLIBCXX_ENABLE_FILESYSTEM=OFF \
      -DLIBCXX_ENABLE_WIDE_CHARACTERS=OFF \
      -DLIBCXX_USE_COMPILER_RT=ON \
      -DLIBCXX_INCLUDE_BENCHMARKS=OFF \
      -DLIBCXX_INCLUDE_TESTS=OFF \
      -DLIBCXXABI_BAREMETAL=ON \
      -DLIBCXXABI_ENABLE_SHARED=OFF \
      -DLIBCXXABI_ENABLE_STATIC=ON \
      -DLIBCXXABI_SHARED_OUTPUT_NAME=c++abi-shared \
      -DLIBCXXABI_ENABLE_EXCEPTIONS=ON \
      -DLIBCXXABI_ENABLE_THREADS=OFF \
      -DLIBCXXABI_USE_COMPILER_RT=ON \
      -DLIBCXXABI_USE_LLVM_UNWINDER=ON \
      -DLIBCXXABI_ENABLE_STATIC_UNWINDER=ON \
      -DLIBCXXABI_STATICALLY_LINK_UNWINDER_IN_STATIC_LIBRARY=ON \
      -DLIBCXXABI_INCLUDE_TESTS=OFF \
      -DLIBUNWIND_IS_BAREMETAL=ON \
      -DLIBUNWIND_ENABLE_SHARED=OFF \
      -DLIBUNWIND_ENABLE_STATIC=ON \
      -DLIBUNWIND_SHARED_OUTPUT_NAME=unwind-shared \
      -DLIBUNWIND_ENABLE_THREADS=OFF \
      -DLIBUNWIND_REMEMBER_HEAP_ALLOC=ON \
      -DLIBUNWIND_USE_COMPILER_RT=ON \
      -DLIBUNWIND_INCLUDE_TESTS=OFF
    ninja -C "$bdir" -j "$JOBS" install
  done
}

# ---------------------------------------------------------------------------
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(llvm config compiler-rt picolibc libcxx)
for s in "${stages[@]}"; do
  case "$s" in
    llvm) stage_llvm ;;
    config) stage_config ;;
    compiler-rt) stage_compiler_rt ;;
    picolibc) stage_picolibc ;;
    libcxx) stage_libcxx ;;
    *) echo "unknown stage: $s" >&2; exit 1 ;;
  esac
done
