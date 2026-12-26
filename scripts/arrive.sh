#!/bin/bash
# Simulate "the rover has parked at casualty ID": write the id into the arrival flag that
# `python run_gate2.py SOURCE --serve` is waiting on.   scripts/arrive.sh 31      (no id: it makes one up)
FLAG="${GATE2_FLAG:-$(dirname "$0")/../work/flag/arrive}"
mkdir -p "$(dirname "$FLAG")" && echo "${1:-}" > "$FLAG" && echo "arrival flag set for casualty '${1:-(auto)}'"
