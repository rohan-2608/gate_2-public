#!/usr/bin/env bash
# Copy a debug bundle from the Orin to your home folder and make its videos playable in Chrome / Firefox.
#   scripts/get_debug.sh live7        # the folder ~/gate_2/work/debug_out/gate2_debug/live7 on the Orin  ->  ~/live7  (open ~/live7/index.html)
# The live --record writes MPEG-4 Part 2, which browsers cannot decode; this converts it to H.264 here
# (the Orin's OpenCV cannot write H.264, and its VP9 encoder is far too slow).
set -euo pipefail
name=${1:?usage: get_debug.sh BUNDLE   (a folder name under ~/gate_2/work/debug_out/gate2_debug on the Orin)}
host=${ORIN:-user@orin}
rsync -a "$host:gate_2/work/debug_out/gate2_debug/$name" ~/
find ~/"$name" -name '*.mp4' | while read -r f; do
  codec=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "$f")
  if [ "$codec" != h264 ]; then
    ffmpeg -nostdin -v error -y -i "$f" -c:v libx264 -preset veryfast -crf 24 -pix_fmt yuv420p -movflags +faststart "$f.tmp.mp4" && mv "$f.tmp.mp4" "$f"
    echo "converted $f ($codec -> h264)"
  fi
done
echo "open ~/$name/index.html"
