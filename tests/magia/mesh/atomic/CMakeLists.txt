# Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Alberto Dequino <alberto.dequino@unibo.it>
add_subdirectory(amo)
add_subdirectory(amo_lock_global)
add_subdirectory(amo_lock_row)
add_subdirectory(amo_lock_column)
add_subdirectory(soft_barrier)
add_subdirectory(barrier_bench)