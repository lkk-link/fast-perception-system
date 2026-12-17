#!/bin/bash
set -eo pipefail
umask 077
cd "$TEST"
field="$1"
[[ "$field" =~ ^(link|field)[0-9]+$ ]]
run="$TEST/assets/runs/$field"
dir="$TEST/inputs/$field"
test -f "$run/source.ready"
test ! -e "$run/live.start"
test ! -e "$run/live.finished"
test ! -e "$dir/camera"
test ! -e "$dir/poses"
touch "$run/live.start"
sudo -n docker run --rm --network host -v "$OLD:/work:ro" -v "$TEST:$TEST" -w "$TEST" --entrypoint /bin/bash "$IMG" \
  -c 'source /work/deploy/env_humble.sh; umask 022; /usr/bin/python3 -B tools/record_poses.py "$1" 305 "$2"' recorder "$dir/poses" "$run/live.finished" >"$dir/poses.log" 2>&1 &
poses=$!
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B tools/d435i_capture.py --out "$dir/camera" --count 4500 --finished "$run/live.finished" >"$dir/camera.log" 2>&1 &
cam=$!
wait "$cam"
wait "$poses"
echo "Input recording stopped"
