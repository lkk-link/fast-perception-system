#!/bin/bash
# One local-only ROS graph for the perception worker, reader, publisher and dashboard.
set -eo pipefail
umask 077
source /opt/ros/humble/setup.bash
unset ROS_DISCOVERY_SERVER CYCLONEDDS_URI FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_DOMAIN_ID=78 ROS_LOCALHOST_ONLY=1 FAST_PERCEPTION_ROOT="$TEST/assets"
run="$FAST_PERCEPTION_ROOT/runs/$FIELD"
app="$CODE/deploy/g1/app"
core="$app:$CODE/deploy/g1/refinement:$CODE/app:$CODE/tools"
export PYTHONPATH="$core:${PYTHONPATH:-}"
export ROS_HOME="$run/ros_home" ROS_LOG_DIR="$run/ros_logs"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 G1_ROLLING_MAIN_MAP=1
mkdir "$run"
cd "$run"
common=(--run "$run" --frames "$COUNT")
stop_jobs(){
    mapfile -t active < <(jobs -pr)
    if ((${#active[@]})); then
        kill -TERM "${active[@]}" 2>/dev/null || true
        wait "${active[@]}" 2>/dev/null || true
    fi
}
trap stop_jobs EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
pending=()
for role in gateway reader; do
    timeout -k 15 900 /usr/bin/python3 -B "$app/ros2_nodes.py" "$role" "${common[@]}" --session-timeout 840 >"$role.log" 2>&1 &
    pending+=("$!")
done
(
  source "$TEST/tools/env.sh"
  export PYTHONPATH="$core:$PYTHONPATH"
  cd "$CODE"
  exec timeout -k 15 900 "$py" -B "$app/run_sim_mapping.py" "${common[@]}" --local-profile "$CODE/deploy/g1/profile.json" \
            --rolling-main-map --amr-mode map_certified --low-res 320x416 --publish-side-m 3
) >worker.log 2>&1 &
pending+=("$!")
timeout -k 15 900 /usr/bin/python3 -B "$TEST/tools/live_source.py" --repo "$CODE" "${common[@]}" --hz "$RATE" \
   --camera "$TEST/inputs/$FIELD/camera/frames" --odom "$TEST/inputs/$FIELD/poses/Odometry_loc.jsonl" \
   --body-from-camera "$TEST/inputs/lio_from_camera_nominal.json" --odom-parent camera_init --body-frame body --inverted-lidar-world \
   --calibration-note 'Existing field nominal URDF matrix, no on-site extrinsic refinement' >source.log 2>&1 &
sourcepid=$!
pending+=("$sourcepid")
/usr/bin/python3 -B "$CODE/deploy/g1/map_viewer.py" --run "$run" --port 8765 >viewer.log 2>&1 &
viewer=$!
failed=0
while ((${#pending[@]})); do
    remaining=()
    for pid in "${pending[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            remaining+=("$pid")
        else
            wait "$pid" || { echo "Process $pid failed"; failed=1; }
        fi
    done
    pending=("${remaining[@]}")
    if ((failed)) && ! test -f gateway.last_frame.ready; then exit 1; fi
    test ! -f finish-view || exit 1
    sleep .25
done
echo "$failed" > live.exit
for t in {1..180}; do test ! -f finish-view || break; sleep 1; done
exit "$failed"
