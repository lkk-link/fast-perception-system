#!/usr/bin/env bash
# Replay synchronized raw LiDAR, IMU, and RGB-D through the G1 workstation launcher.
set -eo pipefail
umask 077

[[ $# -eq 4 ]] || {
    printf 'Usage: bash %s RAW_DIR REPLAY_CONFIG_DIR DEPLOY_DIR NEW_RESULT_DIR\n' "$0" >&2
    exit 2
}
raw="$(realpath -e "$1")"
fixture="$(realpath -e "$2")"
deploy="$(realpath -e "$3")"
mkdir "$4"
result="$(realpath -e "$4")"
fastlio="$(realpath -e "${FAST_PERCEPTION_FASTLIO_ROOT:?Set FAST_PERCEPTION_FASTLIO_ROOT}")"
binary="$fastlio/ws/install/fast_lio/lib/fast_lio/fastlio_mapping"

source /opt/ros/humble/setup.bash
unset CYCLONEDDS_URI
export ROS_DOMAIN_ID="${G1_REPLAY_DOMAIN_ID:-156}" ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for path in "$raw/scans_and_imu.npz" "$raw/rgbd_ros.npz" "$fixture/fastlio.yaml" \
    "$fixture/replay_with_images.py" "$fixture/calibration.json" "$deploy/run_workstation.sh" "$deploy/profile.json"; do
    [[ -s "$path" ]] || { printf 'Missing %s\n' "$path" >&2; exit 1; }
done
[[ -x "$binary" ]]
frames="$(/usr/bin/python3 -B -c 'import numpy as n, sys; print(len(n.load(sys.argv[1])["camera_stamp_ns"]))' "$raw/rgbd_ros.npz")"
[[ "$frames" =~ ^[1-9][0-9]*$ ]]
cat > "$result/mapping.sh" <<'CONFIG'
COLOR_TOPIC=/fast_perception/input/color
DEPTH_TOPIC=/fast_perception/input/depth
INFO_TOPIC=/fast_perception/input/camera_info
ODOM_TOPIC=/Odometry_loc
ODOM_PARENT=camera_init
ODOM_CHILD=body
OPTICAL_FRAME=diagnostic_g1_camera_optical
RECTIFIED_INPUT=0
RGBD_RELIABLE_INPUT=1
CONFIG
printf 'CALIBRATION=%q\n' "$fixture/calibration.json" >> "$result/mapping.sh"
sha256sum "$raw/scans_and_imu.npz" "$raw/rgbd_ros.npz" "$fixture/replay_with_images.py" \
    "$fixture/fastlio.yaml" "$fixture/calibration.json" "$binary" "$deploy/profile.json" > "$result/inputs.sha256"

pids=()
cleanup() {
    if ((${#pids[@]})); then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$result/fastlio_ros_logs"
(
    source "$fastlio/env.sh"
    export ROS_LOG_DIR="$result/fastlio_ros_logs"
    exec timeout -k 5s 240s "$binary" --ros-args --params-file "$fixture/fastlio.yaml"
) > "$result/fastlio.log" 2>&1 &
fastlio_pid=$!
pids+=("$fastlio_pid")

FRAMES="$frames" KEEP_INPUT_FRAMES=1 FAST_PERCEPTION_LOCAL_PROFILE="$deploy/profile.json" \
    bash "$deploy/run_workstation.sh" walk "$result/mapping.sh" > "$result/mapping.log" 2>&1 &
mapper_pid=$!
pids+=("$mapper_pid")
deadline=$((SECONDS + 185))
until grep -q '^Subscriptions ready' "$result/mapping.log"; do
    kill -0 "$mapper_pid" "$fastlio_pid" 2>/dev/null || { tail -n 12 "$result/mapping.log" "$result/fastlio.log"; exit 1; }
    ((SECONDS < deadline)) || { printf 'Deployment launcher did not reach subscriptions ready\n' >&2; exit 1; }
    sleep .2
done

timeout -k 5s 155s /usr/bin/python3 -B "$fixture/replay_with_images.py" \
    "$raw/scans_and_imu.npz" "$result/fastlio-result.json" "$raw/rgbd_ros.npz" > "$result/replay.log" 2>&1 &
publisher_pid=$!
pids+=("$publisher_pid")
wait "$publisher_pid" || { tail -n 12 "$result/replay.log" "$result/fastlio.log"; exit 1; }
wait "$mapper_pid" || { tail -n 15 "$result/mapping.log"; exit 1; }
map="$(sed -n 's/^Run directory //p' "$result/mapping.log")"
printf '%s\n' "$map" > "$result/mapping-directory.txt"
printf 'Replay completed. Workstation mapping %s\n' "$map"
