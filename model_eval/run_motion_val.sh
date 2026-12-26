#!/bin/bash
# Held-out static-camera LYING humans, one process per video (MPS memory).
cd "$(dirname "$0")"
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for stem in 4 normal_breathing VID20260526190343 VID20260405164458 VID20260405164037 akrd; do
  .venv/bin/python eval_motion.py --set val --videos "$stem" >> results/motion_log_val.txt 2>&1
done
echo "ALL VAL VIDEOS DONE" >> results/motion_log_val.txt
