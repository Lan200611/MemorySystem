#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
anno=/data/lanruya/datasets/OVO-Bench/ovo_bench_new.json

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
export VIDEO_SIMILARITY_THRESHOLD=0.88
export VIDEO_EVENT_MAX_DURATION_S=60.0
export EMBEDDING_FAIL_FAST=1
# httpx tries to import socksio if ALL_PROXY=socks5h://... is inherited even when HTTP(S)_PROXY is set.
unset ALL_PROXY all_proxy
unset EMBEDDING_CLIENT_MAX_RETRIES
unset EMBEDDING_CLIENT_TIMEOUT_S
unset LOCAL_EMBEDDING_DIMENSIONS
unset LOCAL_EMBEDDING_PYTHON
unset LOCAL_EMBEDDING_MODULE
unset LOCAL_EMBEDDING_TEXT_FUNCTION
unset LOCAL_EMBEDDING_IMAGE_FUNCTION

run_task_stage() {
  local task="$1"
  local expected_count="$2"
  local max_videos="$3"
  local run_name="$4"

  local result_dir="$repo/results/${run_name}_shards"
  local log_dir="$repo/results/${run_name}_logs"
  local final_result="$repo/results/${run_name}.jsonl"

  export FRAME_STORE_PATH="data/frame_store_gemini_embedding_2_3072_4worker_${task,,}_60s.sqlite3"

  mkdir -p "$result_dir" "$log_dir"
  echo "============================================================"
  echo "[Stage Start] task=$task expected=$expected_count max_videos=$max_videos run_name=$run_name"
  echo "============================================================"

  # Deterministically balance all samples of this task across 4 workers by prefix duration.
  python - "$anno" "$result_dir" "$task" "$expected_count" <<'PY'
import json
import sys
from pathlib import Path

annotation_path = Path(sys.argv[1])
result_dir = Path(sys.argv[2])
task = sys.argv[3].upper()
expected_count = int(sys.argv[4])

with annotation_path.open("r", encoding="utf-8") as handle:
    samples = [item for item in json.load(handle) if str(item.get("task") or "").upper() == task]

if len(samples) != expected_count:
    raise RuntimeError(f"expected {expected_count} {task} samples, found {len(samples)}")

groups = [[] for _ in range(4)]
loads = [0.0] * 4
for item in sorted(samples, key=lambda value: (-float(value["realtime"]), int(value["id"]))):
    worker = min(range(4), key=lambda index: (loads[index], index))
    groups[worker].append(int(item["id"]))
    loads[worker] += float(item["realtime"])

for worker, ids in enumerate(groups):
    path = result_dir / f"worker_{worker}.ids"
    path.write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
    print(f"[{task}] worker={worker} samples={len(ids)} estimated_realtime_s={loads[worker]:.1f}")
PY

  local pids=()
  for worker in 0 1 2 3; do
    local shard="$result_dir/worker_${worker}.jsonl"
    local log="$log_dir/worker_${worker}.log"
    mapfile -t ids < "$result_dir/worker_${worker}.ids"
    echo "[$task] starting worker=$worker samples=${#ids[@]} shard=$shard"
    python run_ovobench_vam.py \
      --tasks "$task" \
      --sample-ids "${ids[@]}" \
      --max-videos "$max_videos" \
      --output "$shard" \
      --resume \
      --tmp-dir "/tmp/${run_name}_worker${worker}" \
      --index-timeout 7200 \
      --query-timeout 1800 \
      --verbose \
      >>"$log" 2>&1 &
    pids+=("$!")
  done

  local status=0
  local billing_aborted=0
  for worker in "${!pids[@]}"; do
    if wait "${pids[$worker]}"; then
      echo "[$task] worker=$worker completed"
    else
      local worker_status=$?
      echo "[$task] worker=$worker failed status=$worker_status log=$log_dir/worker_${worker}.log" >&2
      if [[ "$worker_status" -eq 42 ]]; then
        billing_aborted=1
      fi
      status=1
    fi
  done

  if [[ "$billing_aborted" -ne 0 ]]; then
    echo "[$task] ABORTED due to billing/402 error. Top up OpenRouter credits and re-run this script to resume." >&2
    return 42
  fi
  if [[ "$status" -ne 0 ]]; then
    return "$status"
  fi

  python - "$result_dir" "$final_result" "$task" "$expected_count" <<'PY'
import json
import os
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
final_result = Path(sys.argv[2])
task = sys.argv[3].upper()
expected = int(sys.argv[4])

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

if len(records) != expected:
    raise RuntimeError(f"[{task}] expected {expected} records, found {len(records)}")

tmp_path = final_result.with_suffix(final_result.suffix + ".tmp")
with tmp_path.open("w", encoding="utf-8") as handle:
    for record in sorted(records.values(), key=lambda item: int(item["id"])):
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp_path, final_result)

correct = sum(record.get("correct") is True for record in records.values())
incorrect = sum(record.get("correct") is False for record in records.values())
invalid = sum(record.get("prediction") is None for record in records.values())
errors = sum(record.get("status") == "error" for record in records.values())
ok_total = correct + incorrect
print(
    f"[{task}] merged={len(records)} correct={correct}/{len(records)} ({100.0*correct/len(records):.2f}%) "
    f"ok_acc={correct}/{ok_total} ({100.0*correct/ok_total if ok_total else 0.0:.2f}%) "
    f"invalid={invalid} error={errors} output={final_result}"
)
PY
}

# Stage 1: ASI (148 samples, 148 videos)
run_task_stage "ASI" 148 148 "ovobench_vam_asi148_gemini_embedding2_4worker_60s"

# Stage 2: HLD (186 samples, 103 videos)
run_task_stage "HLD" 186 103 "ovobench_vam_hld186_gemini_embedding2_4worker_60s"

echo "ALL STAGES COMPLETED SUCCESSFULLY (ASI 148 + HLD 186)."
