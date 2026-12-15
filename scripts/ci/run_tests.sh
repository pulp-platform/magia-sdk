#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE.APACHE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Runs the simulation tests listed in $TESTS one after the other, for the GitLab CI test jobs.
#
#   TESTS="test_a test_b" scripts/ci/run_tests.sh <checker> <make run arguments...>
#
# <checker> is scripts/sim_ret_errors.sh (RTL) or scripts/sim_ret_errors_gvsoc.sh (GVSoC); each
# test runs as `make run test=<test> <make run arguments...> > <test>.log`.
#
# Each test gets what is left of a time budget (CI_TEST_BUDGET seconds, default 3300 = 55 min),
# so that a test that hangs is stopped by `timeout` before GitLab's 1 h job limit kills the job:
# a job killed by that limit uploads no artifacts, while one that fails on its own keeps every
# <test>.log. For the same reason a test that would start with less than a minute left is skipped.
#
# The trace gets a START/END line per test, with the time taken and the verdict, followed by the
# test's own result lines from its log. Exits 1 if any test failed, timed out or was skipped.

set -u

checker="$1"
shift

budget="${CI_TEST_BUDGET:-3300}"
job_start=$(date +%s)
fail=0

for t in ${TESTS}; do
    left=$((budget - ($(date +%s) - job_start)))
    if [ "$left" -le 60 ]; then
        echo "[$(date +%T)] SKIP  $t: job time budget used up"
        fail=1
        continue
    fi

    echo "[$(date +%T)] START $t (${left}s of the job budget left)"
    test_start=$(date +%s)

    rc=0
    timeout --kill-after=60 "$left" make run test="$t" "$@" > "$t.log" || rc=$?

    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        verdict="TIMEOUT"
        fail=1
    elif [ "$rc" -ne 0 ]; then
        verdict="FAILED (make exited with $rc)"
        fail=1
    elif ! "$checker" "$t.log"; then
        verdict="FAILED"
        fail=1
    else
        verdict="PASSED"
    fi

    echo "[$(date +%T)] END   $t after $(($(date +%s) - test_start))s: $verdict"
    # The test's own verdicts (kernel tests: per case and per tile), and the RTL error count
    grep -aE "Errors:|SUCCESS|FAILED|EXCEPTION|SKIPPED|Mismatch|Invalid FP16|more bad|wrote [0-9]|case .*: start|error" \
        "$t.log" | tail -n 80 | sed 's/^/    /' || true
done

exit "$fail"
