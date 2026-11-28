#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s BAG OUTPUT_DIR\n' "$0" >&2
  exit 2
fi

bag=$1
out=$2
bench=$(cd -- "$(dirname -- "$0")" && pwd)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-144}
sensor_tf=(--static-tf --x -0.006253 --y 0.011775 --z -0.007645
  --frame-id base_link --child-frame-id os1_sensor)

python3 "$bench/replay.py" lio --bag "$bag" --output "$out/lio" --base-frame base_link "${sensor_tf[@]}"
python3 "$bench/replay.py" disabled --bag "$bag" --output "$out/disabled" --base-frame base_link "${sensor_tf[@]}"
python3 "$bench/replay.py" enabled --bag "$bag" --output "$out/enabled" --base-frame base_link \
  --record-lio-scan "${sensor_tf[@]}"
for mode in replay-disabled replay-enabled; do
  python3 "$bench/replay.py" "$mode" --bag "$out/enabled/outputs" --output "$out/$mode" \
    --base-frame base_link --pace-scans --drain 120
done
python3 "$bench/compare_replays.py" \
  "$out/lio" "$out/disabled" "$out/enabled" "$out/replay-disabled" "$out/replay-enabled" \
  --output "$out/comparison" --sensor-bag "$bag" --regions "$bench/newer_college_regions.yaml"
