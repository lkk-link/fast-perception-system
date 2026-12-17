#!/bin/bash
set -eo pipefail
cd "$TEST"
umask 077
f=field01
o=field_delivery
test ! -e "$o"
test -s "assets/runs/$f/live.exit"
test "$(cat "assets/runs/$f/live.exit")" = 0
mkdir -p "$o"/{runs,inputs/field01/camera,logs,tools}
cp -a "assets/runs/$f" "$o/runs/"
cp inputs/lio_from_camera_nominal.json "$o/inputs/"
cp -r inputs/field01/{poses,poses.log,camera.log} "$o/inputs/field01/"
cp inputs/field01/camera/{summary.json,metadata.csv} "$o/inputs/field01/camera/"
cp logs/{lidar-*,services-*,battery.txt,field01*,unit-bench2.txt} "$o/logs/"
cp logs/lio2/field01.txt "$o/logs/fastlio.log"
cp tools/{record_poses.py,d435i_capture.py,env.sh,onboard.sh,live_source.py,field.sh,live_map.sh,sensors.sh,inspect_live.py,pack_raw.sh,pack_field.sh,bms.py,lidar_check.py,lidar_service.py,jetson_read.py} "$o/tools/"
{
    git -C "$CODE" rev-parse HEAD
    git -C "$CODE" status --porcelain
    sha256sum "$CODE/model-lock.json" "$CODE/deploy/g1/profile.json" "$CODE/env-unified.sh" assets/env-unified.sh "$OLD/deploy/g1_live.yaml"
    git -C assets/src/IRSAFormer rev-parse HEAD
    git -C assets/src/IRSAFormer submodule status
    git -C assets/variants/unified/src/nvblox rev-parse HEAD
    date --iso-8601=seconds
    cat /etc/nv_tegra_release
    uname -m
} > "$o/logs/versions.txt"
cp "$OLD"/deploy/{g1_live.yaml,start_live.sh,env_humble.sh} "$o/tools/"
(cd "$o"; find . -type f ! -name 'transfer.sha256' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > transfer.sha256; sha256sum -c --quiet transfer.sha256; tar -cf - . | pigz -1 -p 3 > "../$o.tar.gz")
sha256sum "$o.tar.gz" >"$o.tar.gz.sha256"
sha256sum -c "$o.tar.gz.sha256"
wc -l "$o/transfer.sha256"
du -sh "$o.tar.gz"
