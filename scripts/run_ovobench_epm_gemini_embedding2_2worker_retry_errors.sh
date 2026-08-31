#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
base_name=ovobench_vam_epm_gemini_embedding2_2worker_full
retry_name=${base_name}_retry_errors
base_shard_dir="$repo/results/${base_name}_shards"
retry_shard_dir="$repo/results/${retry_name}_shards"
retry_log_dir="$repo/results/${retry_name}_logs"
final_result="$repo/results/${base_name}.jsonl"
backup_result="$repo/results/${base_name}.pre_retry.jsonl"

mkdir -p "$retry_shard_dir" "$retry_log_dir"
cd "$repo"
source /data/lanruya/miniconda3/etc/profile.d/conda.sh
conda activate vamenv

set -a
source .env
set +a
export EMBEDDING_BACKEND=openrouter
export EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_BASE_URL=http://127.0.0.1:8013/v1
export OPENROUTER_EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
export OPENROUTER_EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_EMBEDDING_DIMENSIONS=3072
export EMBEDDING_PROXY_PROVIDER=openrouter
export FRAME_STORE_PATH=data/frame_store_gemini_embedding_2_3072_2worker_retry_errors.sqlite3
export VIDEO_SIMILARITY_THRESHOLD=0.88
export EMBEDDING_CLIENT_MAX_RETRIES=0
export EMBEDDING_CLIENT_TIMEOUT_S=900
export EMBEDDING_FAIL_FAST=1
unset LOCAL_EMBEDDING_DIMENSIONS
unset LOCAL_EMBEDDING_PYTHON
unset LOCAL_EMBEDDING_MODULE
unset LOCAL_EMBEDDING_TEXT_FUNCTION
unset LOCAL_EMBEDDING_IMAGE_FUNCTION

# Preserve successful retries while dropping only failed retry attempts. This
# makes repeated invocations resume at the failed sample instead of accepting a
# recorded 429 as completed.
python - "$retry_shard_dir" <<'PY'
import json
import os
import sys
from pathlib import Path

retry_shard_dir = Path(sys.argv[1])
for path in sorted(retry_shard_dir.glob("worker_*.jsonl")):
    records = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("sample_key") or f"{record.get('task')}:{record.get('id')}")
            if record.get("status") != "error":
                records[key] = record

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
PY

# These are exactly the 20 samples whose original records failed with native
# Google embedding quota errors. The original worker partition is retained so that
# successful samples stay on the same side of the two-worker split.
sample_groups=(
  "126 23 18 37 28 57 5 12 11 34"
  "19 21 20 17 56 13 27 39 36 35"
)

pids=()
for worker in "${!sample_groups[@]}"; do
  shard="$retry_shard_dir/worker_${worker}.jsonl"
  log="$retry_log_dir/worker_${worker}.log"
  read -r -a ids <<< "${sample_groups[$worker]}"
  echo "worker=$worker ids=${ids[*]} shard=$shard"
  python run_ovobench_vam.py \
    --tasks EPM \
    --sample-ids "${ids[@]}" \
    --max-videos 28 \
    --output "$shard" \
    --resume \
    --tmp-dir "/tmp/${retry_name}_worker${worker}" \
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
    echo "worker=$worker failed status=$worker_status log=$retry_log_dir/worker_${worker}.log" >&2
    status=1
  fi
done

if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

python - "$base_shard_dir" "$retry_shard_dir" "$final_result" "$backup_result" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path

base_shard_dir = Path(sys.argv[1])
retry_shard_dir = Path(sys.argv[2])
final_result = Path(sys.argv[3])
backup_result = Path(sys.argv[4])

records = {}
original_error_keys = set()
for shard in sorted(base_shard_dir.glob("worker_*.jsonl")):
    with shard.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("sample_key") or f"{record.get('task')}:{record.get('id')}")
            if key in records:
                raise RuntimeError(f"duplicate original sample {key} in {shard}:{line_number}")
            records[key] = record
            if record.get("status") == "error":
                original_error_keys.add(key)

retry_records = {}
for shard in sorted(retry_shard_dir.glob("worker_*.jsonl")):
    with shard.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("sample_key") or f"{record.get('task')}:{record.get('id')}")
            if key in retry_records:
                raise RuntimeError(f"duplicate retry sample {key} in {shard}:{line_number}")
            if key not in original_error_keys:
                raise RuntimeError(f"retry sample {key} was not an original error")
            retry_records[key] = record

if set(retry_records) != original_error_keys:
    missing = sorted(original_error_keys - set(retry_records))
    raise RuntimeError(f"expected {len(original_error_keys)} retry records; missing={missing}")

records.update(retry_records)
if len(records) != 28:
    raise RuntimeError(f"expected 28 merged records, found {len(records)}")

if final_result.exists() and not backup_result.exists():
    shutil.copy2(final_result, backup_result)

tmp_path = final_result.with_suffix(final_result.suffix + ".tmp")
with tmp_path.open("w", encoding="utf-8") as handle:
    for record in sorted(records.values(), key=lambda item: int(item["id"])):
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp_path, final_result)

counts = {
    "correct": sum(record.get("correct") is True for record in records.values()),
    "incorrect": sum(record.get("correct") is False for record in records.values()),
    "invalid": sum(record.get("prediction") is None for record in records.values()),
    "error": sum(record.get("status") == "error" for record in records.values()),
}
print(f"merged={len(records)} retried={len(retry_records)} counts={counts} output={final_result}")
PY
