#!/usr/bin/env bash
# Qwen3.5-4B (Q4_K_M GGUF + vision projector) behind llama.cpp's llama-server,
# for machines without MLX (Jetson Orin). pipeline/vlm.py's LlamaVLM talks to it.
#   scripts/vlm_server.sh            # foreground; keep it in its own tmux window
# -np 3: three requests at once (the posture frames are read together); -c is shared, so 6144 = 2048 a slot.
set -euo pipefail
M=${GATE2_MODELS:-$HOME/gate2_models}
exec "${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}" \
  -m "$M/qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf" \
  --mmproj "$M/qwen3.5-4b-gguf/mmproj-F16.gguf" \
  -ngl 99 -c 6144 -np 3 --cache-ram 0 --jinja --host 127.0.0.1 --port 8080
