#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
run_name=ovobench_vam_epm297_gemini_embedding2_4worker_60s_20260905
result_dir="$repo/results/${run_name}_shards"
log_dir="$repo/results/${run_name}_logs"
final_result="$repo/results/${run_name}.jsonl"
anno=/data/lanruya/datasets/OVO-Bench/ovo_bench_new.json

mkdir -p "$result_dir" "$log_dir"
cd "$repo"
source /data/lanruya/miniconda3/etc/profile.d/conda.sh
conda activate vamenv

set -a
source .env
set +a
export PYTHONSAFEPATH=1
export PYTHONUNBUFFERED=1
export EMBEDDING_BACKEND=openrouter
export EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
export OPENROUTER_MODEL_ID=google/gemini-3-flash-preview
export OPENROUTER_EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
export OPENROUTER_EMBEDDING_MODEL=google/gemini-embedding-2
export OPENROUTER_EMBEDDING_DIMENSIONS=3072
export EMBEDDING_PROXY_PROVIDER=openrouter
export FRAME_STORE_PATH=data/frame_store_gemini_embedding_2_3072_4worker_epm297_60s.sqlite3
export VIDEO_SIMILARITY_THRESHOLD=0.88
export VIDEO_EVENT_MAX_DURATION_S=60.0
unset EMBEDDING_CLIENT_MAX_RETRIES
unset EMBEDDING_CLIENT_TIMEOUT_S
unset EMBEDDING_FAIL_FAST
unset LOCAL_EMBEDDING_DIMENSIONS
unset LOCAL_EMBEDDING_PYTHON
unset LOCAL_EMBEDDING_MODULE
unset LOCAL_EMBEDDING_TEXT_FUNCTION
unset LOCAL_EMBEDDING_IMAGE_FUNCTION

# Deterministically balance all 297 EPM samples by prefix duration. Each sample
# uses an isolated clip and memory store, so workers can run independently.
python - "$anno" "$result_dir" <<'PY'
import json
import sys
from pathlib import Path

annotation_path = Path(sys.argv[1])
result_dir = Path(sys.argv[2])
with annotation_path.open("r", encoding="utf-8") as handle:
    samples = [item for item in json.load(handle) if item.get("task") == "EPM"]

if len(samples) != 297:
    raise RuntimeError(f"expected 297 EPM samples, found {len(samples)}")
sample_ids = {int(item["id"]) for item in samples}
if sample_ids != set(range(297)):
    raise RuntimeError("EPM sample IDs must be exactly 0 through 296")

groups = [[] for _ in range(4)]
loads = [0.0] * 4
for item in sorted(samples, key=lambda value: (-float(value["realtime"]), int(value["id"]))):
    worker = min(range(4), key=lambda index: (loads[index], index))
    groups[worker].append(int(item["id"]))
    loads[worker] += float(item["realtime"])

for worker, ids in enumerate(groups):
    path = result_dir / f"worker_{worker}.ids"
    path.write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
    print(f"worker={worker} samples={len(ids)} estimated_realtime_s={loads[worker]:.1f}")
PY

pids=()
for worker in 0 1 2 3; do
  shard="$result_dir/worker_${worker}.jsonl"
  log="$log_dir/worker_${worker}.log"
  mapfile -t ids < "$result_dir/worker_${worker}.ids"
  echo "starting worker=$worker samples=${#ids[@]} shard=$shard"
  python run_ovobench_vam.py \
    --tasks EPM \
    --sample-ids "${ids[@]}" \
    --max-videos 70 \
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

expected = 297
if len(records) != expected:
    raise RuntimeError(f"expected {expected} records, found {len(records)}")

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
print(f"merged={len(records)} counts={counts} output={final_result}")
PY
