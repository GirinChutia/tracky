#!/usr/bin/env bash
# Rerun the README benchmark and compare it with the published results.
#
#   benchmarks/reproduce.sh DATA mot17          the quick check: one dataset
#   benchmarks/reproduce.sh DATA                all four datasets
#
# DATA is a folder for the downloaded videos. Finished downloads and detections are reused.
# SESSIONS=1 times every tracker once instead of three times.
set -euo pipefail
if [ $# -lt 1 ]; then
  sed -n '2,8p' "$0" >&2
  exit 2
fi
mkdir -p "$1"
DATA=$(cd "$1" && pwd)
shift
if [ $# -eq 0 ]; then set -- mot17 sportsmot mot20 dancetrack; fi
SESSIONS=${SESSIONS:-3}
cd "$(dirname "$0")/.."
ENVS=.bench-envs
OUT=benchmarks/results/rerun
[ -f "$ENVS/complete" ] || benchmarks/setup_envs.sh
# A release build of this copy of the repository, so that changes since the last run count.
uv pip install --quiet --python "$ENVS/tracky" --no-deps --reinstall .

echo "1/5 Download"
"$ENVS/tracky/bin/python" -m benchmarks.download "$DATA" "$@"
echo "2/5 Detect"
"$ENVS/boxmot/bin/python" -m benchmarks.detect "$DATA" "$@"

echo "3/5 Track (one run at a time, because parallel runs would disturb the times)"
sequences() { case $1 in mot17 | mot20) echo ablation ;; *) echo val ;; esac; }
folders=()
for ((session = 1; session <= SESSIONS; session++)); do
  folders+=("$OUT/s$session")
  mkdir -p "$OUT/s$session"
  for dataset in "$@"; do
    "$ENVS/tracky/bin/python" -m benchmarks.compare --dataset "$dataset" \
      --root "$DATA/$dataset/$(sequences "$dataset")" --dets-dir "$DATA/$dataset/detections" \
      --env boxmot="$ENVS/boxmot/bin/python" \
      --env trackers="$ENVS/trackers/bin/python" \
      --env supervision="$ENVS/supervision/bin/python" \
      --output-dir "$OUT/s$session/$dataset" >"$OUT/s$session/$dataset.log"
    echo "session $session of $SESSIONS: $dataset"
  done
done

echo "4/5 Score with TrackEval"
pids=()
for dataset in "$@"; do
  "$ENVS/trackeval/bin/python" -m benchmarks.trackeval_scores \
    --results "$OUT/s1/$dataset" --gt "$DATA/$dataset/$(sequences "$dataset")" \
    >"$OUT/s1/$dataset.trackeval.log" 2>&1 &
  pids+=($!)
done
for dataset in "$@"; do
  wait "${pids[0]}" || { tail -n 20 "$OUT/s1/$dataset.trackeval.log" >&2; exit 1; }
  pids=("${pids[@]:1}")
done

echo "5/5 Compare with the published results"
"$ENVS/tracky/bin/python" -m benchmarks.publish "${folders[@]}" \
  --datasets "$@" --out "$OUT/published.json"
"$ENVS/tracky/bin/python" -m benchmarks.check_results "$OUT/published.json"
