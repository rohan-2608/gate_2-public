#!/bin/bash
# One fresh process per video: PyTorch's MPS memory stays wired for the life
# of a process (it reached 9 GB and swapped the 16 GB Mac), and exiting frees it.
cd "$(dirname "$0")"
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for stem in $(.venv/bin/python -c "from common import labels; print(' '.join(r['stem'] for r in labels()))"); do
  .venv/bin/python eval_motion.py --videos "$stem" >> results/motion_log.txt 2>&1
done
echo "ALL VIDEOS DONE" >> results/motion_log.txt
