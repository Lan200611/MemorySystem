#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
run_name=ovobench_vam_epm_gemini_embedding2_2worker_limited_smoke
result_dir="$repo/results/${run_name}_shards"
log_dir="$repo/results/${run_name}_logs"
final_result="$repo/results/${run_name}.jsonl"

mkdir -p "$result_dir" "$log_dir"
cd "$repo"
source /data/lanruya/miniconda3/etc/profile.d/conda.sh
conda activate vamenv

set -a
source .env
set +a
export EMBEDDING_BACKEND=openrouter
export EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_BASE_URL=http://127.0.0.1:8011/v1
export OPENROUTER_EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
export OPENROUTER_EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_EMBEDDING_DIMENSIONS=3072
export EMBEDDING_PROXY_PROVIDER=openrouter
export FRAME_STORE_PATH=data/frame_store_gemini_embedding_2_3072_limited_smoke.sqlite3
export VIDEO_SIMILARITY_THRESHOLD=0.88
export EMBEDDING_CLIENT_MAX_RETRIES=0
export EMBEDDING_CLIENT_TIMEOUT_S=900
export EMBEDDING_FAIL_FAST=1
unset LOCAL_EMBEDDING_DIMENSIONS
unset LOCAL_EMBEDDING_PYTHON
unset LOCAL_EMBEDDING_MODULE
unset LOCAL_EMBEDDING_TEXT_FUNCTION
unset LOCAL_EMBEDDING_IMAGE_FUNCTION

# Four long samples produce roughly 147 image batches at VIDEO_FPS=0.5. The
# two workers exercise concurrent OpenRouter embedding calls.
sample_groups=(
  "12 37"
  "17 21"
)

pids=()
for worker in "${!sample_groups[@]}"; do
  shard="$result_dir/worker_${worker}.jsonl"
  log="$log_dir/worker_${worker}.log"
  read -r -a ids <<< "${sample_groups[$worker]}"
  echo "worker=$worker ids=${ids[*]} shard=$shard"
  python run_ovobench_vam.py \
    --tasks EPM \
    --sample-ids "${ids[@]}" \
    --max-videos 10 \
    --output "$shard" \
    --resume \
    --tmp-dir "/tmp/${run_name}_worker${worker}" \
    --index-timeout 7200 \
    --query-timeout 1800 \
    --verbose \
    >"$log" 2>&1 &
  pids+=("$!")
done

status=0
for worker in "${!pids[@]}"; do
  if wait "${pids[$worker]}"; then
    echo "worker=$worker completed"
  else
    worker_status=$?
    echo "worker=$worker failed status=$worker_status log=$log_dir/worker_${worker}.log" >&2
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

expected = 4
if len(records) != expected:
    raise RuntimeError(f"expected {expected} records, found {len(records)}")
errors = [record for record in records.values() if record.get("status") == "error"]
if errors:
    raise RuntimeError(
        "smoke contains failed samples: "
        + ", ".join(f"{record.get('sample_key')}={record.get('error')}" for record in errors)
    )

tmp_path = final_result.with_suffix(final_result.suffix + ".tmp")
with tmp_path.open("w", encoding="utf-8") as handle:
    for record in sorted(records.values(), key=lambda item: int(item["id"])):
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp_path, final_result)
print(f"merged={len(records)} output={final_result}")
PY
