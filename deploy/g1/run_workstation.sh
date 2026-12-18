#!/usr/bin/env bash
set -eo pipefail
umask 077

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ $# -eq 2 ]] || fail 'Usage: bash run_workstation.sh stationary|walk /absolute/path/config.sh'
mode="$1"
case "$mode" in
    stationary) default_frames=10 ;;
    walk) default_frames=120 ;;
    *) fail 'Choose stationary or walk.' ;;
esac
[[ "$2" == /* && -r "$2" ]] || fail 'Provide a readable absolute configuration path.'
source "$2"

: "${COLOR_TOPIC:?Set COLOR_TOPIC in the configuration}"
: "${DEPTH_TOPIC:?Set DEPTH_TOPIC in the configuration}"
: "${INFO_TOPIC:?Set INFO_TOPIC in the configuration}"
: "${ODOM_TOPIC:?Set ODOM_TOPIC in the configuration}"
: "${ODOM_PARENT:?Set ODOM_PARENT in the configuration}"
: "${ODOM_CHILD:?Set ODOM_CHILD in the configuration}"
: "${OPTICAL_FRAME:?Set OPTICAL_FRAME in the configuration}"
: "${CALIBRATION:?Set CALIBRATION in the configuration}"
[[ "$CALIBRATION" == /* && -r "$CALIBRATION" ]] || fail 'Provide a readable absolute calibration JSON path.'

frames="${FRAMES:-$default_frames}"
[[ "$frames" =~ ^[1-9][0-9]{0,8}$ ]] || fail "FRAMES must be a positive integer."
session_timeout="${SESSION_TIMEOUT_SECONDS:-$((600 + frames))}"
[[ "$session_timeout" =~ ^[1-9][0-9]{0,9}$ ]] || fail "SESSION_TIMEOUT_SECONDS must be positive."
process_timeout=$((session_timeout + 180))
audit_flag=()
if [[ "${KEEP_INPUT_FRAMES:-0}" == 0 ]]; then audit_flag=(--skip-input-audit); fi

scripts="$(cd -- "$(dirname -- "$0")" && pwd -P)"
checkout="$(cd -- "$scripts/../.." && pwd -P)"
base="$(realpath -e "${FAST_PERCEPTION_ROOT:-$checkout}")"
export FAST_PERCEPTION_ROOT="$base"
app="$scripts/app"
for file in /opt/ros/humble/setup.bash "$base/env-unified.sh" "$app/run_sim_mapping.py" \
    "$app/ros2_nodes.py" "$app/ros2_rgbd_odom_source.py" "$scripts/g1_rgbd_adapter.py"; do
    [[ -r "$file" ]] || fail "Missing runtime file $file"
done
[[ -x "$base/env-unified/bin/python" && -d "$base/runs" ]] || fail 'Missing workstation GPU environment or run directory.'

cd "$base"
source /opt/ros/humble/setup.bash
run="$(mktemp -d "$base/runs/g1_real_XXXXXXXX")"
prefix="/fast_perception/g1_${run##*/}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ROS_HOME="$run/ros_home" ROS_LOG_DIR="$run/ros_logs"
printf 'Run directory %s\nMode %s, target %s valid frame packets\n' "$run" "$mode" "$frames"

pids=()
cleanup() {
    local status=$? running role
    mapfile -t running < <(jobs -pr)
    if ((${#running[@]})); then
        kill "${running[@]}" 2>/dev/null || true
    fi
    if ((${#pids[@]})); then
        wait "${pids[@]}" 2>/dev/null || true
    fi
    if ((status != 0)); then
        for role in source adapter worker gateway reader; do
            if [[ -s "$run/$role.log" ]]; then
                printf '\n%s.log\n' "$role" >&2
                tail -n 8 "$run/$role.log" >&2
            fi
        done
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_process() {
    local role="$1"
    shift
    timeout -k 5s "${process_timeout}s" "$@" >"$run/$role.log" 2>&1 &
    pids+=("$!")
}

wait_for_marker() {
    local marker="$1" deadline=$((SECONDS + 185)) pid
    while [[ ! -f "$run/$marker" ]]; do
        for pid in "${pids[@]}"; do
            kill -0 "$pid" 2>/dev/null || fail "A process exited before writing $marker. See $run"
        done
        ((SECONDS < deadline)) || fail "Timed out waiting for $marker. See $run"
        sleep 0.2
    done
}

common=(--run "$run" --frames "$frames")
export PYTHONPATH="$app:$scripts/refinement:$checkout/app${PYTHONPATH:+:$PYTHONPATH}"
profile="${FAST_PERCEPTION_LOCAL_PROFILE:-$scripts/profile.json}"
[[ -s "$profile" ]] || fail "Missing refinement profile $profile"
for role in gateway reader; do
    start_process "$role" /usr/bin/python3 -B "$app/ros2_nodes.py" "$role" "${common[@]}" --session-timeout "$session_timeout"
done
rolling_flags=()
if [[ "${ROLLING_MAIN_MAP:-0}" == 1 ]]; then
    rolling_flags=(--rolling-main-map --main-keep-radius-m "${MAIN_KEEP_RADIUS_M:-3.5}")
fi
start_process worker bash -e -c 'source "$1/env-unified.sh"; exec "$1/env-unified/bin/python" -B "${@:2}"' \
    bash "$base" "$app/run_sim_mapping.py" "${common[@]}" --local-profile "$profile" \
    --publish-side-m "${PUBLISH_SIDE_M:-3}" "${audit_flag[@]}" "${rolling_flags[@]}"
start_process source /usr/bin/python3 -B "$app/ros2_rgbd_odom_source.py" "${common[@]}" \
    --color-topic "$prefix/color" --depth-topic "$prefix/depth" --camera-info-topic "$prefix/camera_info" \
    --odom-topic "$ODOM_TOPIC" --odom-parent-frame "$ODOM_PARENT" --body-frame "$ODOM_CHILD" \
    --body-from-camera "$CALIBRATION" --optical-frame "$OPTICAL_FRAME" --idle-timeout 45
mapping_pids=("${pids[@]}")
wait_for_marker source.ready

camera_flags=()
if [[ "${RECTIFIED_INPUT:-0}" == 1 ]]; then
    camera_flags+=(--rectified-input)
fi
if [[ "${RGBD_RELIABLE_INPUT:-0}" == 1 ]]; then
    camera_flags+=(--reliable-input)
fi
start_process adapter env "PYTHONPATH=$app${PYTHONPATH:+:$PYTHONPATH}" /usr/bin/python3 -B "$scripts/g1_rgbd_adapter.py" \
    --color-topic "$COLOR_TOPIC" --depth-topic "$DEPTH_TOPIC" --camera-info-topic "$INFO_TOPIC" \
    --optical-frame "$OPTICAL_FRAME" --depth-scale "${DEPTH_SCALE:-0.001}" \
    --output-prefix "$prefix" --ready-file "$run/adapter.ready" "${camera_flags[@]}"
wait_for_marker adapter.ready
printf 'Subscriptions ready. Follow %s/worker.log for actual frame processing.\n' "$run"

adapter_pid="${pids[-1]}"
while (("${#mapping_pids[@]}")); do
    kill -0 "$adapter_pid" 2>/dev/null || fail "Camera adapter exited. See $run"
    active=()
    for pid in "${mapping_pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            active+=("$pid")
        else
            wait "$pid" || fail "Mapping failed. See $run"
        fi
    done
    mapping_pids=("${active[@]}")
    if (("${#mapping_pids[@]}")); then sleep 0.25; fi
done

printf -v last_index '%04d' "$((frames - 1))"
mesh="$run/frame_${last_index}_surface.ply"
mesh_name="${mesh##*/}"
for file in source-result.json reader.json last_received_map.npz result.json tsdf.blox occupancy.blox fused_final.npz \
    instances_final.npz "$mesh_name" "${mesh_name%.ply}_attributes.npz"; do
    [[ -s "$run/$file" ]] || fail "Missing mapping output $run/$file"
done
printf 'Mapping completed. Surface mesh %s\n' "$mesh"
