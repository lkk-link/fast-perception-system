#!/bin/bash
set -eo pipefail
umask 077
cd "$TEST"
export FIELD="$1" COUNT="$2" RATE="$3"
[[ "$FIELD" =~ ^(link|field)[0-9]+$ && "$COUNT" =~ ^[1-9][0-9]*$ ]]
test "$(git -C "$CODE" rev-parse HEAD)" = 77c7e1063b1711a7e0e6374dfc4e68e7d2319386
test -z "$(git -C "$CODE" status --porcelain)"
test ! -e "$TEST/assets/runs/$FIELD"
mkdir "$TEST/inputs/$FIELD"
sudo -n docker run --rm --name "g1-map-$FIELD" --runtime=nvidia --network host --ipc private --shm-size=512m --entrypoint /bin/bash \
   -e "TEST=$TEST" -e "CODE=$CODE" -e "HOME=$TEST/runtime" -e "FIELD=$FIELD" -e "COUNT=$COUNT" -e "RATE=$RATE" \
   -e CUDA_HOME=/usr/local/cuda -v "$TEST:$TEST" -v "$CODE:$CODE:ro" -w "$TEST" \
   -v "$TEST/runtime/tegra/usr/local/cuda-12.2:/usr/local/cuda-12.2:ro" \
   -v /etc/nv_tegra_release:/etc/nv_tegra_release:ro --user "$(id -u):$(id -g)" \
   --group-add 44 --group-add 103 "$IMG" "$TEST/tools/live_map.sh"
