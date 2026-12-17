#!/bin/bash
# Run after the second Verified archive. Keep raw files unchanged.
set -euo pipefail
export LC_ALL=C
umask 077
TEST="$(cd "$(dirname "$0")/.." && pwd)"
CODE=/home/unitree/g1_field_20261217.FpcSTppD/fast-perception-system
cd "$TEST/power_02"
test ! -S observations.sock
test ! -e transfer.sha256
pre=20261217T043734_271207Z
full=20261217T043752_427645Z
(
  cd adjusted_81ms
  for stamp in "$pre" "$full"; do
     sha256sum -c "$stamp.tar.gz.sha256"
     (cd "$stamp" && sha256sum -c SHA256SUMS)
  done
) >logs/onboard-check.txt
git -C "$CODE" rev-parse HEAD >logs/git-after.txt
git -C "$CODE" status --porcelain >>logs/git-after.txt
( cd "$TEST/assets/runs/field01/input_received"; sha256sum -- *.npz ) >logs/field01.sha256
test "$(wc -l <logs/field01.sha256)" = 194
grep -E '^2026-12-17T[0-9:]+\+0800 SOC % \[[0-9 ,]+\]' "$TEST/logs/battery.txt" | awk '$1>="2026-12-17T12:33"' >logs/soc.txt
mkdir -p worker_logs
for stamp in "$pre" "$full"; do
   d="$TEST/assets/runs/orin_$stamp"
   if [[ -d "$d" ]]; then
     cp -a "$d" worker_logs/
   fi
done
cp "$TEST/tools/power_collect.sh" tools/
find adjusted_81ms logs tools worker_logs -type f -print0 | sort -z | xargs -0 sha256sum >transfer.sha256
sha256sum -c --quiet transfer.sha256
tar -czf ../power_02_transfer.tar.gz adjusted_81ms logs tools worker_logs transfer.sha256
cd ..
sha256sum power_02_transfer.tar.gz >power_02_transfer.tar.gz.sha256
sha256sum -c power_02_transfer.tar.gz.sha256
wc -l power_02/transfer.sha256 power_02/logs/onboard-check.txt
du -h power_02_transfer.tar.gz
