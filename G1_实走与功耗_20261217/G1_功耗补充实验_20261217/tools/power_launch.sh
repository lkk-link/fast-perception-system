#!/bin/bash
# Nonstandard period correction, only for the December 17 field01 recording.
# Original watchdog, algorithm and benchmark files mounted read-only.
set -eo pipefail
umask 077
export TEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CODE=/home/unitree/g1_field_20261217.FpcSTppD/fast-perception-system
cd "$TEST"
img=sha256:c79c88db128791614adf1628942a04c74566c97ed7a394b85ac7c610f79e23ee
test "$(git -C "$CODE" rev-parse HEAD)" = 77c7e1063b1711a7e0e6374dfc4e68e7d2319386
test -z "$(git -C "$CODE" status --porcelain)"
case "${1:-preflight}" in
    preflight|full) mode="${1:-preflight}";;
    *) echo "Expected preflight or full" >&2; exit 2;;
esac
[[ "$2" == field01 ]]
P="$TEST/power_02"
mkdir -p "$P/monitor" "$P/adjusted_81ms"
for x in tegrastats dmesg nvpmodel jetson_clocks; do ln -sfn ../tools/power_observer_81.py "$P/monitor/$x"; done
run="$TEST/assets/runs/$2"
test -f "$run/source-result.json"
test -f "$run/walk-confirmed"
clip="$run/input_received"
test "$(find "$clip" -name '*.npz' | wc -l)" -ge 180
sudo -n -v
if [[ -e power_02/observations.sock ]]; then
    echo "Jetson read-only socket already in use. Avoid concurrent experiments." >&2
    exit 3
fi
echo "SUPPLEMENTAL: actual host tegrastats interval 81 ms instead of 100 ms. No threshold changes."
sudo -n /usr/bin/python3 -IB "$P/tools/power_observer_81.py" serve "$$" >>"$P/logs/observer-$mode.log" 2>&1 &
monitor=$!
trap 'touch "$TEST/power_02/observations.sock.stop.$$"; wait "$monitor" || true' EXIT
sleep 0.6
test -S power_02/observations.sock
sudo -n docker run --name "power81-$mode" --rm --runtime=nvidia --network none --entrypoint /bin/bash \
   -e "TEST=$TEST" -e "CODE=$CODE" -e "HOME=$TEST/runtime" -e "MODE=$mode" -e "clip=$clip" \
   -e CUDA_HOME=/usr/local/cuda -v "$TEST:$TEST" -v "$CODE:$CODE:ro" -w "$TEST" \
   -v "$TEST/runtime/tegra/usr/local/cuda-12.2:/usr/local/cuda-12.2:ro" \
   -v /etc/nv_tegra_release:/etc/nv_tegra_release:ro --user "$(id -u):$(id -g)" \
   --group-add 44 --group-add 103 "$img" -c '
     source "$TEST/tools/env.sh"
     export PATH="$TEST/power_02/monitor:$PATH" PYTHONPATH="$TEST/runtime/pure:$PYTHONPATH"
     cd "$CODE"
     if [[ "$MODE" = preflight ]]; then
       exec "$py" -B "$bench" --preflight --input "$clip" --rolling-main-map --results "$TEST/power_02/adjusted_81ms"
     else
       exec "$py" -B "$bench" --suite full --input "$clip" --rolling-main-map --frames 180 --results "$TEST/power_02/adjusted_81ms"
     fi
   '
