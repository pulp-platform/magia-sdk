# Contributing

## Repository layout

| Path | Content |
|---|---|
| `Makefile` | The SDK commands, see [Usage](usage.md). |
| `CMakeLists.txt` | Root CMake file: builds the test binaries for the selected architecture, and sets the ISA and ABI. |
| `cmake/` | CMake toolchain files and helpers (including the Spatz flow). |
| `targets/` | Per target: startup routine, linker script, address map, register definitions, custom ISA instructions, mesh and tile utilities. |
| `hal/` | Weak definitions of the SDK APIs (iDMA, RedMulE, FractalSync). Applications use these names; the drivers override them. |
| `drivers/` | Architecture-specific implementations of the HAL APIs. An aliasing system lets the same API name work on every architecture. |
| `mglib/` | C library on top of the HAL for asynchronous iDMA transfers and RedMulE jobs with software events, see [mglib/README.md](../mglib/README.md). |
| `mgc/` | Submodule: mgc, the DSL and compiler that generates mglib code, see [mgc/README.md](../mgc/README.md). |
| `kernels/` | Submodule ([magia-kernels](https://github.com/pulp-platform/magia-kernels)): the fp16 Spatz kernels, one directory per operator, and the mgc kernels (`kernels/mgc_kernels/`). Used by `tests/spatz_on_magia`, `tests/magia/mgc` and the Deeploy flow. |
| `tests/` | The test suite, see [Writing tests](writing-tests.md). |
| `deployment/` | The Deeploy deployment flow, see [Deployment](deployment.md). |
| `scripts/` | Build, run, CI and analysis scripts, and the pinned dependency commits (`deps.env`). |
| `docs/` | This documentation; `make docs` writes the Doxygen output to `docs/html/`. |
| `devices/` | Placeholder: will contain the trampoline functions if MAGIA gets a host-offload mechanism. |
| `gvsoc/` | GVSoC, the virtual platform that simulates MAGIA; cloned by `make gvsoc_init` (not a submodule). |
| `cv32-toolchain/` | The clang toolchain built by `make llvm`. |

## Code style

The repository ships a `.clang-format` file (LLVM-based, 100-column limit). The CI does not check the
formatting, but please run `make format` before opening a PR.

`make format` applies `.clang-format` to the C/C++ files (`*.c *.h *.cpp *.hpp *.cc *.hh`) changed on
the current branch relative to its merge-base with `main`, including uncommitted staged and unstaged
edits, so it is safe to run while work is in progress. Files outside the branch's diff are never
touched. The selection logic is in `scripts/ci/format-changed.sh`.

To format on save in VS Code, install the
[C/C++ extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cpptools) and add to
`.vscode/settings.json`:

```json
{
  "editor.formatOnSave": true,
  "C_Cpp.clang_format_style": "file",
  "C_Cpp.clang_format_fallbackStyle": "LLVM"
}
```

## GVSoC regression test

`scripts/regression_gvsoc.sh` builds GVSoC and the whole test suite, and runs it, for every mesh size
it lists. Activate the Python environment first (see [Setup](setup.md#python-environment)), then,
from the SDK root:

```sh
source scripts/regression_gvsoc.sh
```

The script currently sets `LLVM_INSTALL_DIR` to a fixed path: edit it to point to your toolchain
before running it. The outputs are stored in the `scripts/regression_output_*` folders.

## Continuous Integration

CI runs via GitHub Actions (`.github/workflows/github-ci.yml`). It does **not** run the tests on
GitHub: it mirrors the branch to a GitLab instance at
`iis-git.ee.ethz.ch/github-mirror/magia-sdk-mirror` and waits for that pipeline (`.gitlab-ci.yml`:
builds, QuestaSim and GVSoC runs, with `compiler=LLVM` and `control_core=CV32E40PX`) to complete. A `GITLAB_TOKEN` secret
with `read_api` scope must be configured on the GitHub repository. CI is skipped for forks.

### Reading CI failure logs

When the GitLab pipeline fails, the workflow:

1. Fetches the trace (console log) of every failed GitLab job with `scripts/ci/fetch_gitlab_logs.sh`.
2. Saves each trace as `gitlab-logs/<stage>__<job>.trace`.
3. Prints the **last 200 lines** of each trace in the **"🔶 Show error log"** step (in the
   collapsible group `FAILED: <job_name>`).

For the full logs, download the `gitlab-logs` artifact of the failed GitHub Actions run: it contains
the complete `.trace` files of all the failed jobs, plus any artifacts the GitLab jobs uploaded.
