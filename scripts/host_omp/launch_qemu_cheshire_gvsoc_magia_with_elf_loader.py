#!/usr/bin/env python3
"""
launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py - launcher (QEMU cheshire + GVSoC magia_v4)
for the RTEMS ELF loader flow.

The MAGIA binary is NOT given to GVSoC: the RTEMS executable (--bios) embeds
the MAGIA ELF, copies its segments in the shared L2 and writes the entry point
(0xFFFFF008) before the fetch enable word (0xFFFFF000). GVSoC does not preload
any binary and takes the entry from the host. The embedded MAGIA ELF must be
built for magia_v4 (magia-sdk). GVSoC runs the target with uma=true
(GVSOC_TARGET); without it magia_v4 is standalone (ELF loader, private L2).

GVSoC: NOT the one of magia-sdk (make gvsoc_init gvsoc, commits pinned in
scripts/deps.env), which has no UMA support yet: a GVSoC with the gvsoc-pulp
branch UMA_BRANCH is needed, and a QEMU with the ram-base option (QEMU_BRANCH). The launcher checks it before starting (see
check_gvsoc_uma, --check-gvsoc). Default paths, changed with the environment:
  GVSOC=<dir>     GVSoC checkout (default ~/gvsoc): install/bin/gvrun, simout/
  QEMU_DIR=<dir>  QEMU checkout (default ~/qemu): build/qemu-system-riscv64

The launcher OWNS the shared memory, two memfds, at the fixed paths opened by
GVSoC (MagiaArch.UMA_MEMFD_PATH, MagiaArch.UMA_CSR_MEMFD_PATH):
  - RAM + L2 (/tmp/magia_uma, 0x7FFFF000 bytes): QEMU RAM from 0x80000000
    (-M cheshire,ram-base=...) to 0xFFFFEFFF. The RAM of RTEMS is
    0x80000000 - 0x8BEFFFFF, GVSoC maps the MAGIA L2 (0x8C000000 - 0xFFFFEFFF,
    default l2_size 0x73FFF000) from offset 0x0C000000.
  - CSR (/tmp/magia_csr, one page): the host page 0xFFFFF000 (last 4 KiB of the
    32-bit space) holding the fetch enable (+0x0) and entry (+0x8) words. GVSoC
    reads them from it, QEMU maps it as a whole page with
    -M cheshire,csr-memdev=... No overlap with the RAM.
QEMU runs with load-fdt=off: it does not copy its device tree (FDT) to the end
of the RAM (it would land in the L2, at 0xFFE00000) and a1 is 0. RTEMS does not
use that FDT (embedded DTB).

  1. memfd_create() + ftruncate() of both memfds
  2. symlinks /tmp/magia_uma, /tmp/magia_csr -> /proc/<launcher pid>/fd/<fd>
     (--memfd-suffix S: /tmp/magia_uma_S, /tmp/magia_csr_S, passed to GVSoC
     with --attr magia_v4/uma_memfd, magia_v4/uma_csr_memfd)
  3. start GVSoC (magia_v4) and wait until it has both memfds mapped
  4. start QEMU (-M cheshire,htif=on,load-fdt=off,ram-base=0x80000000) on the same memfds
  5. when QEMU exits (or --timeout expires), stop GVSoC and clean up

Example:
  ./launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py \\
      --bios   .../testsuites/samples/test_elf_loader.exe \\
      --timeout 60

  # extra QEMU options go after '--'
  ./launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py --bios ... -- -s -S

  # Valgrind on both simulators (one log per process in simout/), debug GVSoC
  ./launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py --bios ... \\
      --valgrind both --valgrind-tool helgrind \\
      --gvrun ~/gvsoc/install-dbg/bin/gvrun --gvsoc-wait 600 --timeout 7200
Valgrind sees only the host code of each simulator (QEMU, GVSoC), not RTEMS
or MAGIA, nor the writes of the other process to the memfds.

  # ASan + UBSan (diagnostic mode) on both simulators: needs the sanitized builds
  #   QEMU:  ~/qemu/build-san  (configure --enable-asan --enable-ubsan --disable-werror)
  #   GVSoC: build_gvsoc_sanitized.sh asan  (-> ~/gvsoc/install-san; the script is
  #          in gvsoc-pulp, scripts/magia_v4)
  # reports: ASan/LSan in simout/sanitizer-<qemu|gvsoc>.<pid>; UBSan errors in the
  # copy of stderr simout/sanitizer-<qemu|gvsoc>-stderr.<pid>.log (see tee_stderr).
  # GVSoC runs with detect_leaks=0 (--gvsoc-leaks to keep LeakSanitizer on)
  ./launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py --bios ... --sanitize

  # TSan: --tsan (= --tsan gvsoc), --tsan qemu, --tsan both
  #   GVSoC: build_gvsoc_sanitized.sh tsan  (-> ~/gvsoc/install-tsan)
  #   QEMU:  ~/qemu/build-tsan (configure --enable-tsan --disable-werror
  #          --extra-cflags=-O0), run with the TSan glib of ~/glib-tsan
  # under WSL the TSan processes run under 'setarch -R' (see tsan_setarch)
  # reports in simout/tsan-<qemu|gvsoc>.<pid>
  ./launch_qemu_cheshire_gvsoc_magia_with_elf_loader.py --bios ... --tsan both --timeout 3600
The sanitizers, like Valgrind, see only the host code of each simulator.
"""
import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

# UBSan suppressions for GVSoC (vptr false positives of the wire ports), next to
# this script also when it is run through a symlink
GVSOC_UBSAN_SUPP = os.path.join(os.path.dirname(os.path.realpath(__file__)), "ubsan_gvsoc.supp")
# Valgrind suppressions for QEMU (Helgrind false positives on RCU and vCPU kick),
# applied automatically to QEMU under Valgrind
QEMU_VALGRIND_SUPP = os.path.join(os.path.dirname(os.path.realpath(__file__)), "valgrind_qemu.supp")

BACKEND_ID = "uma_ram"
CSR_BACKEND_ID = "uma_csr"
# Host address of offset 0 of the RAM memfd (ram-base of the QEMU cheshire
# machine, MagiaArch.UMA_HOST_ADDR_START)
HOST_RAM_BASE = 0x8000_0000
# Host page held by the CSR memfd (MagiaArch.CSR_PAGE_ADDR, CHESHIRE_CSR_PAGE_ADDR)
CSR_PAGE_ADDR = 0xFFFF_F000
CSR_PAGE_SIZE = 0x1000
# RAM memfd = QEMU RAM, up to the CSR page: 0x7FFF_F000 bytes. GVSoC maps from it
# the L2 with the default l2_size (MagiaArch.UMA_L2_SIZE, up to 0xFFFF_EFFF).
RAM_SIZE = CSR_PAGE_ADDR - HOST_RAM_BASE
# memfd names: the symlinks /tmp/<name> are the paths opened by GVSoC
# (MagiaArch.UMA_MEMFD_PATH, MagiaArch.UMA_CSR_MEMFD_PATH)
RAM_MEMFD_NAME = "magia_uma"
CSR_MEMFD_NAME = "magia_csr"
# load-fdt=off: no device tree copied to the end of the RAM (i.e. in the L2)
# ram-base: only in the QEMU branch QEMU_BRANCH
MACHINE = f"cheshire,htif=on,load-fdt=off,ram-base={HOST_RAM_BASE:#x}"
QEMU_BRANCH = "rr/cheshire_ram_base"

# Checkouts of the simulators, from the environment
GVSOC_DIR = os.path.abspath(os.path.expanduser(os.environ.get("GVSOC") or "~/gvsoc"))
QEMU_DIR = os.path.abspath(os.path.expanduser(os.environ.get("QEMU_DIR") or "~/qemu"))
# gvsoc-pulp branch with the UMA support of magia_v4, not in the GVSoC pinned by
# magia-sdk (scripts/deps.env)
UMA_REPO = "https://github.com/FondazioneChipsIT/gvsoc-pulp"
UMA_BRANCH = "lz/magia-v4-memrework"

GVRUN = os.path.join(GVSOC_DIR, "install/bin/gvrun")
# uma=true: L2 shared with QEMU through the memfds and tiles started by RTEMS
# (the default target, without uma, is standalone GVSoC with the ELF loader).
# Both targets must be in the GVSoC build:
#   make build TARGETS="magia_v4:n_tiles_x=4,n_tiles_y=4,nb_pulp_cores=8 \
#       magia_v4:n_tiles_x=4,n_tiles_y=4,nb_pulp_cores=8,uma=true"
# --tile N selects the NxN mesh (default 4): it must be the magia-sdk tiles=N
# of the embedded MAGIA ELF, and its uma=true target must be in the build.
GVSOC_TILES = 4
GVSOC_TARGET = "magia_v4:n_tiles_x={0},n_tiles_y={0},nb_pulp_cores=8,uma=true"
GVSOC_WORK_DIR = os.path.join(GVSOC_DIR, "simout")
# GVSoC traces enabled by default (--trace=<regex>[:file]); without ':file' they go to GVSoC stdout
GVSOC_TRACE_FILE = os.path.join(GVSOC_WORK_DIR, "l2_uma_trace.log")
GVSOC_FETCH_TRACE_FILE = os.path.join(GVSOC_WORK_DIR, "fetch_module_trace.log")
# L2 accesses: memory_v3 traces them at debug level only, so l2_uma_trace.log
# stays empty (not even created) without --gvsoc-trace-level debug
GVSOC_DEFAULT_TRACES = [f"magia-v4-soc/L2-mem/trace:{GVSOC_TRACE_FILE}",
                        # fetch_enable_module_v2.cpp trace.msg(): mapping, polling start, pattern found
                        f"magia-v4-soc/fetch-module/trace:{GVSOC_FETCH_TRACE_FILE}"]
GVSOC_WAIT = 10.0    # default max seconds to wait for GVSoC to map the memfds (--gvsoc-wait)
GVSOC_GRACE = 10.0   # default seconds to let GVSoC finish after QEMU exits (--gvsoc-grace)

LOCAL_QEMU = os.path.join(QEMU_DIR, "build/qemu-system-riscv64")
# --sanitize: ASan + UBSan builds (QEMU build-san, GVSoC build_gvsoc_sanitized.sh asan)
SAN_QEMU = os.path.join(QEMU_DIR, "build-san/qemu-system-riscv64")
SAN_GVRUN = os.path.join(GVSOC_DIR, "install-san/bin/gvrun")
SAN_SLOWDOWN = 3.0   # --gvsoc-wait/--gvsoc-grace defaults multiplied by this with --sanitize
# --tsan: TSan builds of GVSoC (build_gvsoc_sanitized.sh tsan) and/or QEMU (build-tsan)
TSAN_GVRUN = os.path.join(GVSOC_DIR, "install-tsan/bin/gvrun")
TSAN_QEMU = os.path.join(QEMU_DIR, "build-tsan/qemu-system-riscv64")
# QEMU TSan: glib built with TSan (GMutex/GCond otherwise give false positives,
# docs/devel/testing/main.rst) and the QEMU suppressions
TSAN_GLIB_BUILD = os.path.expanduser("~/glib-tsan/build")
TSAN_GLIB_LIBDIRS = [os.path.join(TSAN_GLIB_BUILD, d)
                     for d in ("gio", "glib", "gmodule", "gobject", "gthread")]
TSAN_QEMU_SUPPRESSIONS = os.path.join(QEMU_DIR, "tests/tsan/suppressions.tsan")
TSAN_SLOWDOWN = 10.0  # TSan: typically 5-15x slower


def check_gvsoc_uma(gvrun: str) -> str:
    """Error message if the GVSoC of gvrun cannot run the UMA flow, "" if it can.

    A GVSoC without UMA support does not refuse the uma=true target: it ignores
    the parameter and runs standalone, never mapping the memfds. So the installed
    magia_v4 generator is checked before starting: with UMA it has the uma_memfd
    attribute, and with the memory map used here UMA_L2_ADDR_START (an older one
    has the L2 from 0xC0000000)."""
    gvrun = os.path.realpath(os.path.expanduser(gvrun))
    if not os.path.isfile(gvrun):
        return (f"GVSoC not found: {gvrun}\n"
                "Set GVSOC=<GVSoC checkout> or use --gvrun <install>/bin/gvrun.")
    install = os.path.dirname(os.path.dirname(gvrun))
    arch = os.path.join(install, "generators/pulp/chips/magia_v4/arch.py")
    try:
        with open(arch) as f:
            text = f.read()
        if "uma_memfd" not in text:
            why = "its magia_v4 has no UMA support (L2 shared with QEMU)"
        elif "UMA_L2_ADDR_START" not in text:
            why = "its magia_v4 has the old memory map (L2 from 0xC0000000)"
        else:
            return ""
    except OSError:
        why = f"it has no magia_v4 target ({arch} not found)"
    return (f"this GVSoC cannot be used: {install}\n"
            f"{why}.\n"
            "The GVSoC of magia-sdk (make gvsoc_init gvsoc, commits in scripts/deps.env) does not\n"
            "support the QEMU + GVSoC flow at the moment. Use a GVSoC whose 'pulp' submodule is on:\n"
            f"  repository: {UMA_REPO}\n"
            f"  branch:     {UMA_BRANCH}\n"
            "and set GVSOC=<GVSoC checkout> (default ~/gvsoc). See scripts/host_omp/README.md.")


def is_wsl() -> bool:
    """True when running under WSL (Microsoft kernel)."""
    try:
        with open("/proc/sys/kernel/osrelease") as f:
            rel = f.read().lower()
    except OSError:
        return False
    return "microsoft" in rel or "wsl" in rel


def tsan_setarch() -> list:
    """Prefix for the TSan GVSoC: 'setarch -R' only under WSL.

    The gcc 13 TSan runtime aborts ("unexpected memory mapping") with the high
    mmap ASLR entropy of the WSL2 kernel (6.18): there GVSoC runs without ASLR.
    The personality is inherited by gvrun -> gvsoc_launcher (exec)."""
    return ["setarch", "-R"] if is_wsl() else []


VALGRIND_TOOLS = ("memcheck", "helgrind")


def valgrind_stub(tool: str, proc: str, suppressions: list) -> list:
    """valgrind command prefix for one simulator; log in GVSOC_WORK_DIR, one per pid."""
    stub = ["valgrind", f"--tool={tool}", "--num-callers=30",
            f"--log-file={os.path.join(GVSOC_WORK_DIR, f'valgrind-{tool}-{proc}.%p.log')}"]
    if tool == "memcheck":
        stub += ["--leak-check=full", "--show-leak-kinds=definite,indirect",
                 "--track-origins=yes"]
    if proc == "qemu":
        # TCG generates (and patches) host code at run time
        stub += ["--smc-check=all-non-file"]
        if os.path.isfile(QEMU_VALGRIND_SUPP):
            suppressions = [QEMU_VALGRIND_SUPP] + list(suppressions)
    stub += [f"--suppressions={os.path.abspath(os.path.expanduser(f))}" for f in suppressions]
    return stub


# --report-tag: name (e.g. of the test) inserted in the report file names
REPORT_TAG = ""


def report_base(kind: str, proc: str) -> str:
    """GVSOC_WORK_DIR/<kind>-<proc>[-<tag>]: base of the report files of one simulator
    (the runtime or the launcher appends .<pid>)."""
    tag = f"-{REPORT_TAG}" if REPORT_TAG else ""
    return os.path.join(GVSOC_WORK_DIR, f"{kind}-{proc}{tag}")


def sanitizer_env(proc: str, leaks: bool = True) -> dict:
    """Environment for one sanitized simulator; reports in GVSOC_WORK_DIR, one per pid.

    gcc links two runtimes, libasan and libubsan. libubsan's call to
    __sanitizer_set_report_path binds to libasan's copy (symbol interposition), so
    log_path applies only to the ASan/LSan reports, and the UBSAN_OPTIONS log_path
    overrides the ASan one: the same path in both. UBSan errors always go to
    stderr, copied to a file by tee_stderr."""
    env = os.environ.copy()
    log = f"log_path={report_base('sanitizer', proc)}"
    # detect_odr_violation=0: the same classes are built into several GVSoC model .so
    # detect_leaks=0 (GVSoC): its "leaks" are the memories/traces allocated at start
    # and never freed (1 GB of L2); LSan would also make it exit with rc=1 through
    # _exit, losing the stdout still in the buffer
    # verify_asan_link_order=0: lets the launcher run under 'stdbuf -o0' (libstdbuf
    # preloaded before the ASan runtime, which would otherwise refuse to start)
    env["ASAN_OPTIONS"] = ":".join(filter(None, [
        env.get("ASAN_OPTIONS", ""), "detect_odr_violation=0", "abort_on_error=0",
        "halt_on_error=1", "verify_asan_link_order=0", "" if leaks else "detect_leaks=0", log]))
    # GVSoC: suppressions of the vptr false positives (see ubsan_gvsoc.supp)
    supp = (f"suppressions={GVSOC_UBSAN_SUPP}"
            if proc == "gvsoc" and os.path.isfile(GVSOC_UBSAN_SUPP) else "")
    env["UBSAN_OPTIONS"] = ":".join(filter(None, [
        env.get("UBSAN_OPTIONS", ""), "print_stacktrace=1", supp, log]))
    return env


def tsan_env(proc: str) -> dict:
    """Environment for a TSan simulator; reports in GVSOC_WORK_DIR, one per pid."""
    env = os.environ.copy()
    # exitcode=0: races are reported but do not change the exit code
    opts = [env.get("TSAN_OPTIONS", ""), "halt_on_error=0", "exitcode=0", "history_size=7",
            "second_deadlock_stack=1"]
    if proc == "qemu":
        # options suggested by docs/devel/testing/main.rst
        opts += [f"suppressions={TSAN_QEMU_SUPPRESSIONS}", "detect_deadlocks=false"]
        missing = [d for d in TSAN_GLIB_LIBDIRS if not os.path.isdir(d)]
        if missing:
            print(f"[launcher] warning: TSan glib not found ({missing[0]}), QEMU uses the "
                  "system glib: expect false positives on GMutex/GCond", flush=True)
        else:
            env["LD_LIBRARY_PATH"] = ":".join(
                TSAN_GLIB_LIBDIRS + list(filter(None, [env.get("LD_LIBRARY_PATH", "")])))
    opts.append(f"log_path={report_base('tsan', proc)}")
    env["TSAN_OPTIONS"] = ":".join(filter(None, opts))
    return env


def tee_stderr(p: subprocess.Popen, proc: str) -> threading.Thread:
    """Copy the stderr pipe of p to our stderr and to
    GVSOC_WORK_DIR/sanitizer-<proc>[-<tag>]-stderr.<pid>.log (UBSan errors land there)."""
    path = f"{report_base('sanitizer', proc)}-stderr.{p.pid}.log"

    def run():
        with open(path, "wb") as f:
            for line in iter(p.stderr.readline, b""):
                try:
                    sys.stderr.buffer.write(line)
                    sys.stderr.buffer.flush()
                except (OSError, ValueError):
                    pass
                f.write(line)
                f.flush()
        p.stderr.close()

    t = threading.Thread(target=run, name=f"tee-{proc}", daemon=True)
    t.start()
    return t


def sanitizer_reports(since: float) -> list:
    """sanitizer-*/tsan-* reports written in GVSOC_WORK_DIR after 'since'."""
    out = []
    for f in sorted(os.listdir(GVSOC_WORK_DIR)):
        path = os.path.join(GVSOC_WORK_DIR, f)
        if f.startswith(("sanitizer-", "tsan-")) and os.path.getmtime(path) >= since:
            out.append(path)
    return out


def descendants(root: int) -> list:
    """root pid + all its descendants (gvrun spawns the actual simulator)."""
    children = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += children.get(p, [])
    return out


def wait_for_mapping(proc: subprocess.Popen, name: str, timeout: float) -> bool:
    """Wait until GVSoC (or one of its children) has the memfd <name> mapped."""
    tag = f"/memfd:{name}"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            if proc.returncode == 0:
                print("[launcher] GVSoC exited (rc=0) before the mapping was observed", flush=True)
            else:
                print(f"[launcher] GVSoC failed rc={proc.returncode}", flush=True)
            return False
        for pid in descendants(proc.pid):
            try:
                with open(f"/proc/{pid}/maps") as f:
                    if tag in f.read():
                        print(f"[launcher] GVSoC pid {pid} has '{name}' mapped "
                              f"after {time.time() - t0:.1f}s", flush=True)
                        return True
            except OSError:
                pass
        time.sleep(0.1)
    print(f"[launcher] warning: GVSoC did not map '{name}' within {timeout:.0f}s, "
          f"starting QEMU anyway", flush=True)
    return False


def stop_group(p: subprocess.Popen, what: str) -> None:
    """Terminate a child started with start_new_session=True (whole process group)."""
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    except ProcessLookupError:
        pass
    print(f"[launcher] {what} stopped", flush=True)


def stop_qemu(qemu: subprocess.Popen) -> int:
    qemu.terminate()
    try:
        return qemu.wait(timeout=3)
    except subprocess.TimeoutExpired:
        qemu.kill()
        return qemu.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bios", default=None,
                    help="(required, except with --check-gvsoc) RTEMS executable passed to QEMU -bios; it embeds and loads the MAGIA ELF")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="max seconds QEMU may run before both simulators are stopped "
                         "and the launcher exits with 124 (0 = no limit, default 600)")
    ap.add_argument("--tile", type=int, default=GVSOC_TILES, metavar="N",
                    help=f"GVSoC mesh NxN (default {GVSOC_TILES}): must be the magia-sdk "
                         "tiles=N of the MAGIA ELF embedded in --bios")
    ap.add_argument("--memfd-suffix", default="", metavar="SUFFIX",
                    help=f"memfds /tmp/{RAM_MEMFD_NAME}_SUFFIX and /tmp/{CSR_MEMFD_NAME}_SUFFIX "
                         "instead of the default ones (passed to GVSoC with --attr "
                         "magia_v4/uma_memfd, uma_csr_memfd), e.g. --memfd-suffix $USER")
    ap.add_argument("--qemu", default=None,
                    help=f"QEMU binary (may include args); default: {LOCAL_QEMU} "
                         f"({SAN_QEMU} with --sanitize, {TSAN_QEMU} with --tsan qemu|both)")
    ap.add_argument("--gvrun", default=None,
                    help=f"gvrun of the GVSoC install to use (default {GVRUN}, "
                         f"{SAN_GVRUN} with --sanitize, {TSAN_GVRUN} with --tsan), "
                         "e.g. ~/gvsoc/install-dbg/bin/gvrun for a DEBUG=1 build")
    ap.add_argument("--check-gvsoc", action="store_true",
                    help="only check that the GVSoC to use has the UMA support, then exit "
                         "(0 = yes, 2 = no, with the reason)")
    vg = ap.add_mutually_exclusive_group()
    vg.add_argument("--sanitize", action="store_true",
                    help="use the ASan + UBSan builds of QEMU and GVSoC; ASan reports in "
                         f"{GVSOC_WORK_DIR}/sanitizer-<qemu|gvsoc>.<pid>, UBSan errors in the "
                         "stderr copy sanitizer-<qemu|gvsoc>-stderr.<pid>.log")
    ap.add_argument("--gvsoc-leaks", action="store_true",
                    help="with --sanitize, keep LeakSanitizer on for GVSoC (off by default: "
                         "its leaks are the memories allocated at start, and LSan makes it exit rc=1)")
    vg.add_argument("--tsan", nargs="?", const="gvsoc", choices=("gvsoc", "qemu", "both"),
                    default=None,
                    help="run the TSan build of GVSoC (build_gvsoc_sanitized.sh tsan), of QEMU "
                         "(build-tsan, with the TSan glib) or both, under setarch -R on WSL; "
                         "--tsan alone = gvsoc. Reports in "
                         f"{GVSOC_WORK_DIR}/tsan-<qemu|gvsoc>.<pid>")
    vg.add_argument("--valgrind", choices=("qemu", "gvsoc", "both"), default=None,
                    help="run QEMU, GVSoC or both under valgrind; logs in "
                         f"{GVSOC_WORK_DIR}/valgrind-<tool>-<qemu|gvsoc>.<pid>.log")
    ap.add_argument("--valgrind-tool", choices=VALGRIND_TOOLS, default="memcheck",
                    help="valgrind tool (default memcheck)")
    ap.add_argument("--suppressions", action="append", default=[], metavar="FILE",
                    help="extra valgrind suppressions file (repeatable, applied to every "
                         "process run under valgrind); QEMU always gets "
                         + os.path.basename(QEMU_VALGRIND_SUPP) + " (next to this script)")
    ap.add_argument("--gvsoc-wait", type=float, default=None, metavar="SECONDS",
                    help=f"max seconds to wait for GVSoC to map the memfds (default "
                         f"{GVSOC_WAIT:.0f}, x{SAN_SLOWDOWN:.0f} with --sanitize, x{TSAN_SLOWDOWN:.0f} with --tsan; "
                         "raise it with --valgrind)")
    ap.add_argument("--gvsoc-grace", type=float, default=None, metavar="SECONDS",
                    help=f"seconds to let GVSoC finish on its own after QEMU exits (default "
                         f"{GVSOC_GRACE:.0f}, x{SAN_SLOWDOWN:.0f} with --sanitize, x{TSAN_SLOWDOWN:.0f} "
                         "with --tsan; raise it with --valgrind)")
    ap.add_argument("--gvsoc-trace", dest="gvsoc_traces", action="append", default=None,
                    metavar="REGEX[:FILE]",
                    help="GVSoC trace passed as --trace (repeatable, replaces the defaults; "
                         "FILE is relative to " + GVSOC_WORK_DIR + "). Default: "
                         + " ".join(GVSOC_DEFAULT_TRACES))
    ap.add_argument("--no-gvsoc-trace", action="store_true", help="disable the default GVSoC traces")
    ap.add_argument("--gvsoc-trace-level", default=None, metavar="LEVEL",
                    help="GVSoC --trace-level (e.g. debug, trace). 'debug' is needed for the L2 "
                         "access trace (l2_uma_trace.log); 'trace' also logs every read of "
                         "the fetch enable word, and raises the level of all the enabled traces")
    ap.add_argument("--end-on-gvsoc-exit", action="store_true",
                    help="end the run when GVSoC exits (the kill module quits it when every "
                         "tile has written its exit code), stopping QEMU after --qemu-grace "
                         "seconds, and exit with the GVSoC return code. For RTEMS images that "
                         "start MAGIA and do not end on their own (test_elf_loader)")
    ap.add_argument("--qemu-grace", type=float, default=3.0, metavar="SECONDS",
                    help="with --end-on-gvsoc-exit, seconds left to QEMU after GVSoC exits "
                         "before it is stopped (default 3)")
    ap.add_argument("--report-tag", default="", metavar="NAME",
                    help="with --sanitize/--tsan, insert NAME (e.g. the test name) in the report "
                         "file names: sanitizer-<proc>-NAME.<pid>, sanitizer-<proc>-NAME-stderr.<pid>.log, "
                         "tsan-<proc>-NAME.<pid>")
    ap.add_argument("qemu_extra", nargs=argparse.REMAINDER, help="extra QEMU args after '--'")
    a = ap.parse_args()
    if a.bios is None and not a.check_gvsoc:
        ap.error("the following arguments are required: --bios")
    global REPORT_TAG
    # only characters safe in a file name and in the sanitizer options (':' separates them)
    REPORT_TAG = "".join(c if c.isalnum() or c in "_.-" else "_" for c in a.report_tag)
    tsan_gvsoc = a.tsan in ("gvsoc", "both")
    tsan_qemu = a.tsan in ("qemu", "both")
    slow = SAN_SLOWDOWN if a.sanitize else (TSAN_SLOWDOWN if tsan_gvsoc else 1.0)
    if a.qemu is None:
        a.qemu = SAN_QEMU if a.sanitize else (TSAN_QEMU if tsan_qemu else LOCAL_QEMU)
    if a.gvrun is None:
        a.gvrun = SAN_GVRUN if a.sanitize else (TSAN_GVRUN if tsan_gvsoc else GVRUN)
    err = check_gvsoc_uma(a.gvrun)
    if err:
        print("[launcher] ERROR: " + err.replace("\n", "\n[launcher]   "), file=sys.stderr, flush=True)
        return 2
    if a.check_gvsoc:
        return 0
    if a.gvsoc_wait is None:
        a.gvsoc_wait = GVSOC_WAIT * slow
    if a.gvsoc_grace is None:
        a.gvsoc_grace = GVSOC_GRACE * slow
    start_time = time.time()
    if a.sanitize:
        os.makedirs(GVSOC_WORK_DIR, exist_ok=True)
        print(f"[launcher] sanitize: qemu={a.qemu} gvrun={a.gvrun}", flush=True)
    if a.tsan:
        os.makedirs(GVSOC_WORK_DIR, exist_ok=True)
        print(f"[launcher] tsan ({a.tsan}): qemu={a.qemu} gvrun={a.gvrun}", flush=True)

    extra = a.qemu_extra[1:] if a.qemu_extra[:1] == ["--"] else a.qemu_extra
    links = []

    def cleanup_links():
        for link in links:
            if os.path.islink(link):
                os.unlink(link)

    def new_memfd(name: str, nbytes: int) -> int:
        """memfd owned by the launcher + fixed path for GVSoC (/tmp/<name>)."""
        # CLOEXEC cleared only via pass_fds
        fd = os.memfd_create(name, os.MFD_CLOEXEC)
        os.ftruncate(fd, nbytes)
        print(f"[launcher] memfd '{name}' fd={fd} size={nbytes:#x}", flush=True)
        # must name the launcher PID (not /proc/self)
        link = os.path.join("/tmp", name)
        target = f"/proc/{os.getpid()}/fd/{fd}"
        if os.path.lexists(link):
            if not os.path.islink(link):
                cleanup_links()
                sys.exit(f"[launcher] {link} exists and is not a symlink, refusing to replace it")
            os.unlink(link)
        os.symlink(target, link)
        links.append(link)
        print(f"[launcher] symlink {link} -> {target}", flush=True)
        return fd

    # 1-2. RAM + L2 memfd, CSR memfd
    # --memfd-suffix S: magia_uma_S, magia_csr_S (memfd names and /tmp symlinks)
    sfx = f"_{a.memfd_suffix}" if a.memfd_suffix else ""
    ram_name, csr_name = RAM_MEMFD_NAME + sfx, CSR_MEMFD_NAME + sfx
    fd = new_memfd(ram_name, RAM_SIZE)
    csr_fd = new_memfd(csr_name, CSR_PAGE_SIZE)
    fds = (fd, csr_fd)

    def close_fds():
        for f in fds:
            os.close(f)

    # 3. GVSoC
    traces = [] if a.no_gvsoc_trace else (a.gvsoc_traces or GVSOC_DEFAULT_TRACES)
    # No --param binary: the MAGIA ELF is loaded by RTEMS
    gv_cmd = (tsan_setarch() if tsan_gvsoc else []) + [os.path.expanduser(a.gvrun), "--target", GVSOC_TARGET.format(a.tile), "--work-dir",
              GVSOC_WORK_DIR] + [f"--trace={t}" for t in traces]
    if a.valgrind in ("gvsoc", "both"):
        # gvrun puts the --stub elements, in order, in front of the GVSoC launcher
        gv_cmd += [f"--stub={x}" for x in valgrind_stub(a.valgrind_tool, "gvsoc",
                                                         a.suppressions)]
    if a.gvsoc_trace_level:
        gv_cmd += [f"--trace-level={a.gvsoc_trace_level}"]
    if sfx:
        # default paths otherwise (MagiaArch.UMA_MEMFD_PATH, UMA_CSR_MEMFD_PATH)
        gv_cmd += [f"--attribute=magia_v4/uma_memfd=/tmp/{ram_name}",
                   f"--attribute=magia_v4/uma_csr_memfd=/tmp/{csr_name}"]
    gv_cmd += ["run"]
    print(f"[launcher] gvsoc: {' '.join(gv_cmd)}", flush=True)
    for t in traces:
        regex, _, out = t.partition(":")
        print(f"[launcher] gvsoc trace '{regex}' -> {out or 'stdout'}", flush=True)
    try:
        gvsoc = subprocess.Popen(gv_cmd, pass_fds=fds, start_new_session=True,
                                 stderr=subprocess.PIPE if a.sanitize else None,
                                 env=(sanitizer_env("gvsoc", leaks=a.gvsoc_leaks) if a.sanitize
                                      else tsan_env("gvsoc") if tsan_gvsoc else None))
    except OSError as e:
        cleanup_links()
        sys.exit(f"[launcher] cannot start GVSoC: {e}")
    tees = [tee_stderr(gvsoc, "gvsoc")] if a.sanitize else []
    for name in (ram_name, csr_name):
        if not wait_for_mapping(gvsoc, name, a.gvsoc_wait) and gvsoc.poll() is not None:
            if gvsoc.returncode != 0:
                cleanup_links()
                return gvsoc.returncode
            print("[launcher] GVSoC completed successfully, starting QEMU anyway", flush=True)
            break

    # 4. QEMU on the same memfds (same fd numbers in the child). No -m: the RAM
    # size is the backend size (-m would be rounded up to 8 KiB and no longer
    # match the 0x7FFF_F000 bytes of the backend).
    machine = f"{MACHINE},memory-backend={BACKEND_ID},csr-memdev={CSR_BACKEND_ID}"
    objects = ["-object", f"memory-backend-file,id={BACKEND_ID},size={RAM_SIZE},"
                          f"mem-path=/proc/self/fd/{fd},share=on",
               "-object", f"memory-backend-file,id={CSR_BACKEND_ID},size={CSR_PAGE_SIZE},"
                          f"mem-path=/proc/self/fd/{csr_fd},share=on"]
    qemu_stub = (valgrind_stub(a.valgrind_tool, "qemu", a.suppressions)
                 if a.valgrind in ("qemu", "both") else [])
    qemu_cmd = qemu_stub + (tsan_setarch() if tsan_qemu else []) + shlex.split(a.qemu) + ["-M", machine] + objects + [
        "-nographic",
        "-bios", a.bios,
    ] + extra
    print(f"[launcher] qemu: {' '.join(qemu_cmd)}", flush=True)

    try:
        qemu = subprocess.Popen(qemu_cmd, pass_fds=fds,
                                stderr=subprocess.PIPE if a.sanitize else None,
                                env=(sanitizer_env("qemu") if a.sanitize
                                     else tsan_env("qemu") if tsan_qemu else None))
    except OSError as e:
        print(f"[launcher] cannot start QEMU: {e} (use --qemu <path>)", flush=True)
        stop_group(gvsoc, "GVSoC")
        cleanup_links()
        close_fds()
        return 1

    if a.sanitize:
        tees.append(tee_stderr(qemu, "qemu"))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    gvsoc_ended_run = False
    try:
        if a.end_on_gvsoc_exit:
            # Poll both: the run ends when QEMU exits, when GVSoC exits (then QEMU is
            # stopped after --qemu-grace) or at the timeout
            deadline = time.time() + a.timeout if a.timeout > 0 else None
            while qemu.poll() is None and gvsoc.poll() is None:
                if deadline is not None and time.time() >= deadline:
                    raise subprocess.TimeoutExpired(qemu.args, a.timeout)
                time.sleep(0.2)
            if qemu.poll() is None:
                gvsoc_ended_run = True
                print(f"[launcher] GVSoC exited rc={gvsoc.returncode}, stopping QEMU in "
                      f"{a.qemu_grace:.0f}s", flush=True)
                try:
                    qemu.wait(timeout=a.qemu_grace)
                except subprocess.TimeoutExpired:
                    stop_qemu(qemu)
            rc = qemu.returncode
        else:
            rc = qemu.wait(timeout=a.timeout if a.timeout > 0 else None)
    except subprocess.TimeoutExpired:
        print(f"[launcher] timeout: QEMU still running after {a.timeout:.0f}s, stopping it", flush=True)
        stop_qemu(qemu)
        rc = 124
    except KeyboardInterrupt:
        print("[launcher] interrupted, stopping QEMU", flush=True)
        rc = stop_qemu(qemu)
    print(f"[launcher] qemu exited rc={rc}", flush=True)
    if gvsoc_ended_run:
        # QEMU stopped by the launcher: the result is the GVSoC one
        rc = gvsoc.returncode

    # 5. cleanup: give GVSoC a grace period to finish on its own
    if gvsoc.poll() is None:
        try:
            gvsoc.wait(timeout=a.gvsoc_grace)
            print(f"[launcher] GVSoC exited rc={gvsoc.returncode}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[launcher] GVSoC still running after {a.gvsoc_grace:.0f}s, stopping it", flush=True)
        except KeyboardInterrupt:
            pass
    else:
        print(f"[launcher] GVSoC had already exited rc={gvsoc.returncode}", flush=True)
    stop_group(gvsoc, "GVSoC")
    cleanup_links()
    close_fds()
    for t in tees:
        t.join(timeout=5)
    if a.sanitize or a.tsan:
        reports, stderr_logs = [], []
        for r in sanitizer_reports(start_time):
            (stderr_logs if "-stderr." in os.path.basename(r) else reports).append(r)
        if reports:
            print(f"[launcher] sanitizer reports ({len(reports)}):", flush=True)
            for r in reports:
                print(f"[launcher]   {r}", flush=True)
        else:
            print("[launcher] sanitizers: no reports", flush=True)
        for r in stderr_logs:
            with open(r, errors="replace") as f:
                n = sum("runtime error:" in ln for ln in f)
            print(f"[launcher] stderr copy {r}: {n} UBSan runtime error(s)", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
