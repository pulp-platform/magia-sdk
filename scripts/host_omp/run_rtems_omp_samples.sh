#!/usr/bin/env bash
# run_rtems_omp_samples.sh - run the RTEMS OpenMP samples of
# cpu-benchmarks-collection (ports/rtems/test_omp_*) in the QEMU (RTEMS) +
# GVSoC (UMA) flow, one after the other, and print OK / KO for each one.
#
# Each sample is the RTEMS host of the magia-sdk test with the same name. RTEMS
# is built once with all the MAGIA ELFs of BUILD_DIR
# (make rtems MAGIA_BIN_DIR=<build>/bin: each test_omp_<name>.exe embeds its own
# ELF, the samples without an ELF are not built), then the launcher boots each
# test_omp_<name>.exe. OK = launcher rc 0, "[host] TEST PASS" and
# "*** END OF TEST" in the log.
# With --compiler clang there are also the samples ompc_<name>
# (ports/rtems/test_ompc_*): the same flow, with the offload compiled by clang
# on the host from the magia-sdk kernels_<name>.c (minimal libomptarget of
# libopenmptargetmagia); built only for an omp_tc=llvm23 build dir.
#
# Usage: run_rtems_omp_samples.sh [-b BUILD_DIR] [-t SEC] [-o DIR] [-c]
#                                 [--cycles-ref FILE] [--memfd-suffix SUFFIX]
#                                 [--compiler gcc|clang] [test ...]
#   test         matvec gesummv gesummv_dma mathf axpy axpy_dma offload host_ptr
#                ompc_matvec ompc_gesummv ompc_gesummv_dma ompc_mathf ompc_axpy
#                ompc_axpy_dma ompc_offload ompc_host_ptr ompc_globals
#                ompc_implicit_ptr ompc_axpy_implicit
#                (default: all, in this order; host_ptr only if the build dir has
#                test_omp_host_ptr, i.e. magia-sdk built with omp_tc=llvm23, and
#                the ompc_* ones only with --compiler clang as well;
#                ompc_implicit_ptr and ompc_axpy_implicit only if the build dir
#                has their MAGIA tests)
#   -b BUILD_DIR magia-sdk build dir of the MAGIA ELFs, built with tiles=4
#                (default: build, in the magia-sdk of this script)
#   -t SEC       launcher timeout per test (default 600)
#   -o DIR       logs: <DIR>/rtems.log (make rtems) and <DIR>/<test>.log
#                (default $GVSOC/simout/rtems-omp)
#   --memfd-suffix SUFFIX  passed to the launcher: memfds /tmp/magia_uma_SUFFIX,
#                /tmp/magia_csr_SUFFIX (default /tmp/magia_uma, /tmp/magia_csr),
#                e.g. --memfd-suffix "$USER"
#   --compiler C RTEMS compiler, gcc (default) or clang: make rtems RTEMS_COMPILER=C,
#                samples taken from the waf build dir of that compiler
#                (benchmarks/deps/rtems/build or build-clang)
#   -c           print the kernel cycles of every offload, from the lines
#                "[host] region <kernel address> DONE, kernel cycles = N" that
#                libopenmptargetmagia (rtl.cpp) prints for each target region,
#                and write them to <DIR>/cycles.tsv. An offload is identified by
#                test, device (the "--- MEMCPY ---" / "--- SHMMEM ---" section
#                of the sample, "-" if none) and its number in that section:
#                the kernel address differs between two builds of magia-sdk.
#                An ompc_<name> offload missing in FILE is compared with the
#                same offload of <name> (offload written by hand)
#   --cycles-ref FILE  implies -c: compare each offload with the same one in
#                the cycles.tsv of another run, e.g. hero15 vs llvm23:
#                  run_rtems_omp_samples.sh -c -b ~/magia-sdk/build_4tile \
#                      -o ~/gvsoc/simout/cyc-hero15
#                  run_rtems_omp_samples.sh -b ~/magia-sdk/build_llvm23 \
#                      -o ~/gvsoc/simout/cyc-llvm23 \
#                      --cycles-ref ~/gvsoc/simout/cyc-hero15/cycles.tsv
# Environment (checkouts used):
#   CBC=<dir>       cpu-benchmarks-collection (default ~/cpu-benchmarks-collection)
#   GVSOC=<dir>     GVSoC (default ~/gvsoc); NOT the one of magia-sdk, which has no
#                   UMA support yet: checked at the start, see README.md
#   QEMU_DIR=<dir>  QEMU (default ~/qemu)
# The UBSAN setting of the current RTEMS configuration is kept (no full rebuild),
# and at the end RTEMS is rebuilt with the compiler and the MAGIA_ELF /
# MAGIA_BIN_DIR it had before.
# Exit code: 0 if every test is OK, 1 otherwise, 2 if the run cannot start
# (wrong options, GVSoC without UMA support, MAGIA tests or RTEMS not built).

set -u

CBC=${CBC:-$HOME/cpu-benchmarks-collection}
# read by the launcher as well
export GVSOC=${GVSOC:-$HOME/gvsoc}
export QEMU_DIR=${QEMU_DIR:-$HOME/qemu}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
MAGIA_SDK=$(cd "$SCRIPT_DIR/../.." && pwd)
LAUNCHER=$SCRIPT_DIR/launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py
CONFIG_INI=$CBC/benchmarks/deps/rtems/config.ini

build_dir=$MAGIA_SDK/build
timeout=600
out=$GVSOC/simout/rtems-omp

memfd_suffix=
compiler=gcc
cycles=0
cycles_ref=

# Long options --memfd-suffix, --compiler, --cycles-ref (getopts takes short ones only): taken out first
args=()
while [ $# -gt 0 ]; do
    case $1 in
        --memfd-suffix)
            [ $# -ge 2 ] || { echo "--memfd-suffix needs a value" >&2; exit 2; }
            memfd_suffix=$2; shift 2 ;;
        --memfd-suffix=*) memfd_suffix=${1#*=}; shift ;;
        --compiler)
            [ $# -ge 2 ] || { echo "--compiler needs a value" >&2; exit 2; }
            compiler=$2; shift 2 ;;
        --compiler=*) compiler=${1#*=}; shift ;;
        --cycles-ref)
            [ $# -ge 2 ] || { echo "--cycles-ref needs a file" >&2; exit 2; }
            cycles=1; cycles_ref=$2; shift 2 ;;
        --cycles-ref=*) cycles=1; cycles_ref=${1#*=}; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
set -- ${args[@]+"${args[@]}"}

while getopts "b:t:o:ch" opt; do
    case $opt in
        c) cycles=1 ;;
        b) build_dir=$OPTARG ;;
        t) timeout=$OPTARG ;;
        o) out=$OPTARG ;;
        *) sed -n '2,/^# Exit code/p' "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
tests=("$@")

# Before the RTEMS build, which takes minutes: the launcher prints why the GVSoC
# cannot be used
"$LAUNCHER" --check-gvsoc || exit 2
ls "$build_dir"/bin/test_omp_* > /dev/null 2>&1 ||
    { echo "no test_omp_* in $build_dir/bin: build magia-sdk with tiles=4 or use -b BUILD_DIR" >&2; exit 2; }
# absolute: make runs in $CBC
build_dir=$(cd "$build_dir" && pwd)

case $compiler in
    gcc) waf_out=build ;;
    clang) waf_out=build-clang ;;
    *) echo "--compiler must be gcc or clang, not '$compiler'" >&2; exit 2 ;;
esac
SAMPLES=$CBC/benchmarks/deps/rtems/$waf_out/riscv/rv64imafdc/testsuites/samples
if [ ${#tests[@]} -eq 0 ]; then
    tests=(matvec gesummv gesummv_dma mathf axpy axpy_dma offload)
    # host_ptr exists only in an omp_tc=llvm23 build (64-bit __host pointers)
    [ -f "$build_dir/bin/test_omp_host_ptr" ] && tests+=(host_ptr)
    # offload compiled by clang: same omp_tc=llvm23 condition
    [ "$compiler" = clang ] && [ -f "$build_dir/bin/test_omp_host_ptr" ] &&
        tests+=(ompc_matvec ompc_gesummv ompc_gesummv_dma ompc_mathf ompc_axpy
                ompc_axpy_dma ompc_offload ompc_host_ptr ompc_globals)
    # plain OpenMP pointers in the regions: MAGIA tests added later, skipped
    # with an older magia-sdk build
    if [ "$compiler" = clang ]; then
        for t in implicit_ptr axpy_implicit; do
            [ -f "$build_dir/bin/test_omp_$t" ] && tests+=(ompc_$t)
        done
    fi
fi

[ -f "$CONFIG_INI" ] || { echo "RTEMS not configured: $CONFIG_INI (make rtems first)" >&2; exit 2; }
mkdir -p "$out"

cycles_tsv=$out/cycles.tsv
if [ -n "$cycles_ref" ]; then
    [ -f "$cycles_ref" ] || { echo "cycles reference not found: $cycles_ref" >&2; exit 2; }
    if [ "$(readlink -f "$cycles_ref")" = "$(readlink -f "$cycles_tsv")" ]; then
        echo "--cycles-ref is the cycles.tsv this run writes: use another -o" >&2; exit 2
    fi
fi
[ $cycles -eq 0 ] || printf 'test\tdevice\tn\tkernel\tcycles\n' > "$cycles_tsv"

# Kernel cycles of a sample log, one line per offload:
# test, device, number of the offload in that device section, kernel address, cycles
kernel_cycles() {
    awk -v t="$2" '
        { gsub(/\r/, "") }
        /\[host\] --- [A-Z]+ ---/ { for (i = 1; i < NF; i++) if ($i == "---") { dev = $(i + 1); break } }
        match($0, /\[host\] region 0x[0-9a-fA-F]+ DONE, kernel cycles = [0-9]+/) {
            split(substr($0, RSTART, RLENGTH), f, " ")
            d = (dev == "" ? "-" : dev)
            printf "%s\t%s\t%d\t%s\t%s\n", t, d, ++n[d], f[3], f[8]
        }' "$1"
}

# Keep UBSAN as configured; remember the compiler and MAGIA_ELF / MAGIA_BIN_DIR to
# restore them
ubsan=$(grep -q '^UBSAN_FLAGS = .*fsanitize' "$CONFIG_INI" && echo 1 || echo "")
prev_compiler=$(sed -n 's/^COMPILER = //p' "$CONFIG_INI")
prev_elf=$(sed -n 's/^MAGIA_ELF_PATH = //p' "$CONFIG_INI")
prev_dir=$(sed -n 's/^MAGIA_BIN_DIR = //p' "$CONFIG_INI")

# One RTEMS build for all the samples
echo "make rtems RTEMS_COMPILER=$compiler MAGIA_BIN_DIR=$build_dir/bin (log: $out/rtems.log)"
if ! make -C "$CBC" rtems RTEMS_COMPILER="$compiler" UBSAN="$ubsan" MAGIA_ELF= \
        MAGIA_BIN_DIR="$build_dir/bin" \
        > "$out/rtems.log" 2>&1; then
    echo "make rtems failed, see $out/rtems.log" >&2
    exit 1
fi

fails=0
for t in "${tests[@]}"; do
    case $t in
        ompc_*) exe=$SAMPLES/test_$t.exe; elf=test_omp_${t#ompc_} ;;
        *) exe=$SAMPLES/test_omp_$t.exe; elf=test_omp_$t ;;
    esac
    log=$out/$t.log
    start=$SECONDS
    if [ ! -f "$exe" ]; then
        # not built: no ELF in the build dir (ompc_*: or not clang / llvm23,
        # see the "MAGIA ELF of" lines of rtems.log)
        res="KO (not built: no $build_dir/bin/$elf or see $out/rtems.log)"
    else
        # stdin from /dev/null: timeout runs the launcher in a background process
        # group, and QEMU -nographic setting up the terminal would be stopped
        # (SIGTTOU) when the script is started from an interactive shell
        timeout $((timeout + 100)) "$LAUNCHER" --bios "$exe" \
            --timeout "$timeout" ${memfd_suffix:+--memfd-suffix "$memfd_suffix"} \
            < /dev/null > "$log" 2>&1
        rc=$?
        if [ $rc -eq 0 ] && grep -aq '\[host\] TEST PASS' "$log" &&
           grep -aq '\*\*\* END OF TEST' "$log"; then
            res=OK
        else
            res="KO (rc=$rc, see $log)"
        fi
    fi
    [ "$res" = OK ] || fails=$((fails + 1))
    printf '%-10s %-4s %4ss\n' "$t" "$res" $((SECONDS - start))

    if [ $cycles -eq 1 ] && [ -f "$log" ]; then
        kernel_cycles "$log" "$t" | tee -a "$cycles_tsv" |
        while IFS=$'\t' read -r _ dev n kernel c; do
            ref=
            # ompc_<name>: the offload of <name> if FILE has no ompc_<name> one
            [ -z "$cycles_ref" ] || ref=$(awk -F'\t' -v t="$t" -v d="$dev" -v n="$n" \
                'BEGIN { h = t; sub(/^ompc_/, "", h) }
                 $2 == d && $3 == n && $1 == t { print $5; found = 1; exit }
                 $2 == d && $3 == n && $1 == h && fb == "" { fb = $5 }
                 END { if (!found && fb != "") print fb }' "$cycles_ref")
            if [ -n "$ref" ] && [ "$ref" -gt 0 ]; then
                printf '    %-6s #%-2s %-10s %9s cycles   ref %9s   %+7.1f%%\n' "$dev" "$n" "$kernel" \
                    "$c" "$ref" "$(awk -v a="$c" -v b="$ref" 'BEGIN { print (a - b) * 100 / b }')"
            elif [ -n "$cycles_ref" ]; then
                printf '    %-6s #%-2s %-10s %9s cycles   ref         -\n' "$dev" "$n" "$kernel" "$c"
            else
                printf '    %-6s #%-2s %-10s %9s cycles\n' "$dev" "$n" "$kernel" "$c"
            fi
        done
    fi
done

# Restore the previous RTEMS configuration (a missing ELF / dir is dropped)
[ -f "$prev_elf" ] || prev_elf=
[ -d "$prev_dir" ] || prev_dir=
if [ "$prev_elf" != "" ] || [ "$prev_dir" != "" ] || [ "${prev_compiler:-gcc}" != "$compiler" ]; then
    make -C "$CBC" rtems RTEMS_COMPILER="${prev_compiler:-gcc}" UBSAN="$ubsan" \
        MAGIA_ELF="$prev_elf" MAGIA_BIN_DIR="$prev_dir" \
        > "$out/restore.rtems.log" 2>&1 ||
        echo "RTEMS restore failed, see $out/restore.rtems.log" >&2
fi

echo "---"
if [ $cycles -eq 1 ]; then
    echo "kernel cycles in $cycles_tsv"
    if [ -n "$cycles_ref" ]; then
        # same fallback as above: ompc_<name> -> <name>
        awk -F'\t' 'NR == FNR { if (FNR > 1) ref[$1 FS $2 FS $3] = $5; next }
            FNR > 1 { key = $1 FS $2 FS $3
                      if (!(key in ref)) { h = $1; sub(/^ompc_/, "", h); key = h FS $2 FS $3 } }
            FNR > 1 && key in ref && ref[key] > 0 {
                k++; c += $5; r += ref[key] }
            END { if (k) printf "total of %d offloads: %d cycles, ref %d, %+.1f%%\n", k, c, r, (c - r) * 100 / r
                  else print "no offload in common with the reference" }' \
            "$cycles_ref" "$cycles_tsv"
    fi
fi
echo "$(( ${#tests[@]} - fails ))/${#tests[@]} OK"
[ $fails -eq 0 ]
