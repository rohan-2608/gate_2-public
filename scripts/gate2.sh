#!/bin/bash
# Bring up what a Gate 2 run needs, run ONE command, tidy up.
#
#   scripts/gate2.sh python run_gate2.py fcb --id 21 --rotate 270 --record ~/run21.mp4
#   scripts/gate2.sh ~/gate2_env/bin/python scripts/debug_run.py clip.mp4 --realtime --out ~/dbg
#   MAIN_CORES=0-3 CHEST_CORES=4-7 scripts/gate2.sh ...      # the chest measurement on cores of its own
#
# 1. The VLM server (scripts/vlm_server.sh) is started in the background (&) if nothing answers on :8080, waited for,
#    and stopped again at the end - only if this script started it.
# 2. The chest measurement runs in its own process (GATE2_CHEST_PROCESS=1, pipeline/chest_worker.py, which the pipeline
#    starts itself); GATE2_CHEST_PROCESS=0 keeps it in-process. CHEST_CORES pins that worker, MAIN_CORES the command.
# 3. The command runs in the foreground; its exit code is this script's. NO_VLM=1 skips step 1.
cd "$(dirname "$0")/.." || exit 1
URL=http://127.0.0.1:8080/health
VLM_PID=""
trap '[ -n "$VLM_PID" ] && kill "$VLM_PID" 2>/dev/null' EXIT INT TERM

if [ -z "$NO_VLM" ] && ! curl -s -m 3 "$URL" | grep -q ok; then
    bash scripts/vlm_server.sh > "${GATE2_VLM_LOG:-$HOME/gate2_vlm.log}" 2>&1 &
    VLM_PID=$!
    for _ in $(seq 1 60); do
        curl -s -m 3 "$URL" | grep -q ok && break
        kill -0 "$VLM_PID" 2>/dev/null || { echo "gate2.sh: the VLM server stopped (see ${GATE2_VLM_LOG:-$HOME/gate2_vlm.log})" >&2; exit 1; }
        sleep 3
    done
    curl -s -m 3 "$URL" | grep -q ok || { echo "gate2.sh: the VLM server did not answer in 3 minutes" >&2; exit 1; }
fi

export GATE2_CHEST_PROCESS="${GATE2_CHEST_PROCESS:-1}"
[ -n "$CHEST_CORES" ] && export GATE2_CHEST_CORES="$CHEST_CORES"
if [ -n "$MAIN_CORES" ]; then taskset -c "$MAIN_CORES" "$@"; else "$@"; fi
