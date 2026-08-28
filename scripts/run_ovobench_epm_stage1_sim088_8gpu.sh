#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
run_name=ovobench_vam_epm_stage1_sim088_8gpu
result_dir="$repo/results/${run_name}_shards"
log_dir="$repo/results/${run_name}_logs"
final_result="$repo/results/${run_name}.jsonl"

mkdir -p "$result_dir" "$log_dir"
cd "$repo"
source /data/lanruya/miniconda3/etc/profile.d/conda.sh
conda activate vamenv
source .env

# Pin the paper's fallback similarity threshold for this run even if a future
# local .env changes the repository default.
export VIDEO_SIMILARITY_THRESHOLD=0.88

# Balanced using the observed end-to-end runtimes from the preceding 28-sample
# Stage-1 run. Each row is assigned to the physical GPU with the same index.
sample_groups=(
  "17 27 10 35"
  "18 23 36"
  "19 126 39 34"
  "20 2 28"
  "11 0 1"
  "13 21 56 8"
  "37 12 57 9"
  "5 6 4"
)

pids=()
for gpu in "${!sample_groups[@]}"; do
  shard="$result_dir/worker_${gpu}.jsonl"
  log="$log_dir/worker_${gpu}.log"
  read -r -a ids <<< "${sample_groups[$gpu]}"
  echo "gpu=$gpu ids=${ids[*]} shard=$shard"
  CUDA_VISIBLE_DEVICES="$gpu" JINA_CLIP_DEVICE=cuda:0 \
    python run_ovobench_vam.py \
      --tasks EPM \
      --sample-ids "${ids[@]}" \
      --max-videos 10 \
      --output "$shard" \
      --resume \
      --tmp-dir "/tmp/${run_name}_gpu${gpu}" \
      --index-timeout 14400 \
      --query-timeout 1800 \
      --verbose \
      >"$log" 2>&1 &
  pids+=("$!")
done

status=0
for gpu in "${!pids[@]}"; do
  if wait "${pids[$gpu]}"; then
    echo "gpu=$gpu completed"
  else
    worker_status=$?
    echo "gpu=$gpu failed status=$worker_status log=$log_dir/worker_${gpu}.log" >&2
    status=1
  fi
done

if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

python - "$result_dir" "$final_result" <<'PY'
import json
import os
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
final_result = Path(sys.argv[2])
records = {}
for shard in sorted(result_dir.glob("worker_*.jsonl")):
    with shard.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("sample_key") or f"{record.get('task')}:{record.get('id')}")
            if key in records:
                raise RuntimeError(f"duplicate sample {key} in {shard}:{line_number}")
            records[key] = record

expected = 28
if len(records) != expected:
    raise RuntimeError(f"expected {expected} records, found {len(records)}")

tmp_path = final_result.with_suffix(final_result.suffix + ".tmp")
with tmp_path.open("w", encoding="utf-8") as handle:
    for record in sorted(records.values(), key=lambda item: int(item["id"])):
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp_path, final_result)
print(f"merged={len(records)} output={final_result}")
PY

