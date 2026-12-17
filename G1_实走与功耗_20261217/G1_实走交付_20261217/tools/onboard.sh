#!/bin/bash
# Stock-camera Orin deployment. Invoke from a local G1 shell with an active sudo session.
# This script only runs the repository's read-only preflight or its offline suite.
set -eo pipefail
umask 077
export TEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CODE=/home/unitree/g1_field_20261217.FpcSTppD/fast-perception-system
cd "$TEST"
img=sha256:c79c88db128791614adf1628942a04c74566c97ed7a394b85ac7c610f79e23ee
test "$(git -C "$CODE" rev-parse HEAD)" = 77c7e1063b1711a7e0e6374dfc4e68e7d2319386
test -z "$(git -C "$CODE" status --porcelain)"
case "${1:-preflight}" in
    preflight|full) mode="${1:-preflight}";;
    *) echo "Expected preflight or full" >&2; exit 2;;
esac
[[ "$2" =~ ^field[0-9]+$ ]]
run="$TEST/assets/runs/$2"
test -f "$run/source-result.json"
test -f "$run/walk-confirmed"
clip="$run/input_received"
test "$(find "$clip" -name '*.npz' | wc -l)" -ge 180
sudo -v
if [[ -e runtime/jetson-read.sock ]]; then
    echo "Jetson read-only socket already in use. Avoid concurrent experiments." >&2
    exit 3
fi
/usr/bin/python3 -B tools/jetson_read.py serve >>"logs/host-queries-$(date -u +%Y%m%dT%H%M%S).log" 2>&1 &
monitor=$!
trap 'touch "$TEST/runtime/jetson-read.sock.stop.$monitor"; wait "$monitor" || true' EXIT
sleep 0.6
test -S runtime/jetson-read.sock
sudo -n docker run --rm --runtime=nvidia --network none --entrypoint /bin/bash \
   -e "TEST=$TEST" -e "CODE=$CODE" -e "HOME=$TEST/runtime" -e "MODE=$mode" -e "clip=$clip" \
   -e CUDA_HOME=/usr/local/cuda -v "$TEST:$TEST" -v "$CODE:$CODE:ro" -w "$TEST" \
   -v "$TEST/runtime/tegra/usr/local/cuda-12.2:/usr/local/cuda-12.2:ro" \
   -v /etc/nv_tegra_release:/etc/nv_tegra_release:ro --user "$(id -u):$(id -g)" \
   --group-add 44 --group-add 103 "$img" -c '
     source "$TEST/tools/env.sh"
     export PATH="$TEST/runtime/monitor:$PATH" PYTHONPATH="$TEST/runtime/pure:$PYTHONPATH"
     cd "$CODE"
     if [[ "$MODE" = preflight ]]; then
       exec "$py" -B "$bench" --preflight --input "$clip" --rolling-main-map --results "$TEST/results"
     else
       exec "$py" -B "$bench" --suite full --input "$clip" --rolling-main-map --frames 180 --results "$TEST/results"
     fi
   '
