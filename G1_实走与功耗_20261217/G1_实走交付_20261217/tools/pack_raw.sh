#!/bin/bash
set -eo pipefail
umask 077
cd "$TEST"
[[ "$1" =~ ^(link|field)[0-9]+$ ]]
test -f inputs/"$1"/camera/summary.json
test ! -e "raw_$1.tar.gz"
dir=inputs/"$1"/camera
find "$dir/frames" -type f -name '*.npz' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "raw_$1.sha256"
test -s "raw_$1.sha256"
sha256sum --quiet -c "raw_$1.sha256"
tar -cf - "raw_$1.sha256" "$dir/frames" | pigz -1 -p 4 > "raw_$1.tar.gz"
sha256sum "raw_$1.tar.gz" > "raw_$1.tar.gz.sha256"
sha256sum -c "raw_$1.tar.gz.sha256"
wc -l "raw_$1.sha256"
du -h "raw_$1.tar.gz"
