# OVO-Bench × VAM Batch Evaluation Plan

## 1. Goal

Build a reproducible batch-evaluation pipeline that runs **Visual Agentic Memory (VAM)** on **OVO-Bench** while respecting the benchmark's online-video protocol.

The first implementation target should be a script such as:

```text
run_ovobench_vam.py
```

The runner must:

1. Load OVO-Bench annotations.
2. Resolve each query to its source video.
3. Prevent access to frames after the query's allowed observation time.
4. Feed the visible video segment into VAM.
5. Query VAM with the benchmark question and options.
6. Normalize the model output into an option letter.
7. Save per-query predictions and metadata.
8. Support task filtering, subset testing, resume, and later full-benchmark evaluation.

---

## 2. Verified Local Dataset State

Dataset root:

```text
/data/lanruya/datasets/OVO-Bench/
```

Current relevant structure:

```text
OVO-Bench/
├── ovo_bench_new.json
└── src_videos/
    ├── COIN/
    ├── AutoEvalMetaData/
    ├── hirest/
    ├── cross_task/
    ├── MovieNet/
    ├── OpenEQA/
    ├── youcook2/
    ├── YouTube_Games/
    ├── perception_test/
    ├── star/
    ├── Ego4D/
    └── thumos/
```

Verified annotation statistics:

```text
raw entries: 1640
unique referenced videos: 644
missing videos: 0
expanded evaluation samples: 3035
```

Important interpretation:

- `1640` is the number of top-level JSON entries.
- `3035` is the number of evaluation instances after expanding Forward-task `test_info`.
- All `644` referenced videos exist locally.
- Therefore the local benchmark is usable and video coverage is complete with respect to the current annotation file.

---

## 3. Annotation Schema

A normal entry contains fields such as:

```json
{
  "id": 0,
  "task": "EPM",
  "video": "Ego4D/clips/ec4a3ba3-eb00-4aa8-9b41-36043ece98f7.mp4",
  "realtime": 215,
  "question": "Who did I communicate to when chopping egg plants?",
  "answer": "a person with blue shirt",
  "options": [
    "a person with brown shirt",
    "a person with green shirt",
    "a person with blue shirt",
    "a person with white shirt"
  ],
  "gt": 2
}
```

For ordinary multiple-choice entries:

```text
gt = 0 -> A
gt = 1 -> B
gt = 2 -> C
gt = 3 -> D
```

The benchmark runner should convert:

```python
gt_letter = chr(ord("A") + item["gt"])
```

---

## 4. Task Breakdown

Verified raw top-level entries:

```text
ACR: 109
ASI: 148
ATR: 116
CRR: 48
EPM: 297
FPD: 101
HLD: 186
OCR: 149
OJR: 184
REC: 82
SSR: 42
STU: 178
```

### Backward-style tasks

Best initial match for VAM:

```text
EPM
ASI
HLD
```

These tasks primarily test whether the model can retrieve and reason over earlier visual evidence.

### Realtime tasks

```text
STU
OJR
ATR
ACR
OCR
FPD
```

These require understanding the currently visible video state around the query time.

### Forward tasks

```text
REC
SSR
CRR
```

These require special treatment.

Verified expansion:

```text
CRR: 48 top-level entries -> 240 test items
REC: 82 top-level entries -> 698 test items
SSR: 42 top-level entries -> 629 test items
```

Total Forward `test_info` items:

```text
1567
```

Total expanded benchmark:

```text
1468 ordinary samples
+
1567 Forward test items
=
3035 evaluation samples
```

---

## 5. Critical Protocol Constraint: No Future Leakage

This is the most important implementation constraint.

For a query with:

```json
"realtime": 215
```

the system must not index or inspect frames after the allowed observation point unless the task explicitly requires continued observation as part of a Forward protocol.

Incorrect:

```text
index entire 0-600s video
-> ask query at realtime=215
```

This leaks future information.

Correct for Backward / Realtime sanity evaluation:

```text
original video: 0 ------------------------------ 600s
visible prefix: 0 ------------ 215s
query arrives:                 ^
```

Only the visible prefix should be available to VAM.

---

## 6. Recommended Development Strategy

Do not begin with all 3035 samples.

Use staged evaluation.

### Stage 1: EPM sanity subset

Start with:

```text
task = EPM
10 videos
1-3 queries per video
approximately 20-30 queries
```

Goals:

- verify annotation loading
- verify video path resolution
- verify prefix clipping
- verify VAM indexing
- verify VAM query execution
- verify MCQ formatting
- verify result serialization
- detect future leakage
- estimate API/runtime cost

### Stage 2: Backward subset

Expand to:

```text
EPM + ASI + HLD
```

This is the best first benchmark slice for VAM because it directly stresses:

```text
online indexing
+
memory
+
retrieval
+
visual inspection
+
answering
```

### Stage 3: Full Backward evaluation

Run all Backward queries.

Add:

- checkpointing
- resume
- per-task accuracy
- failure logging
- timing statistics

### Stage 4: Realtime tasks

Add:

```text
STU
OJR
ATR
ACR
OCR
FPD
```

### Stage 5: Forward tasks

Only after the previous stages are stable.

Implement special scheduling for:

```text
REC
SSR
CRR
```

These cannot be treated as ordinary one-query-at-one-timestamp samples.

---

## 7. First Implementation: Simple but Correct

The first runner should prioritize correctness over efficiency.

For each ordinary query:

```text
annotation
-> source video
-> clip prefix [0, realtime]
-> index clipped video with VAM
-> ask multiple-choice question
-> parse answer
-> save result
```

Example FFmpeg command:

```bash
ffmpeg \
  -y \
  -i INPUT.mp4 \
  -t REALTIME \
  -c copy \
  PREFIX.mp4
```

If stream-copy clipping causes timestamp/keyframe issues, fall back to re-encoding.

This approach is computationally redundant, but it has two major advantages:

1. It makes future leakage easy to reason about.
2. It isolates benchmark-adapter bugs from incremental-memory bugs.

Use this implementation for the first 20-100 queries.

---

## 8. Later Optimization: Shared Memory Per Video

The final VAM-oriented implementation should process each source video only once.

Group queries by video:

```text
Video A
├── query @ 120s
├── query @ 215s
├── query @ 244s
└── query @ 369s
```

Sort by `realtime`:

```text
index 0 -> 120
answer q1

index 120 -> 215
answer q2

index 215 -> 244
answer q3

index 244 -> 369
answer q4
```

This is preferred over:

```text
q1 -> re-index 0->120
q2 -> re-index 0->215
q3 -> re-index 0->244
q4 -> re-index 0->369
```

The optimized version should require VAM to support some form of:

```text
incremental indexing
resume_from
start_time / end_time
persistent per-video memory
```

Do not optimize this before the simple implementation is verified.

---

## 9. Proposed Runner Interface

Suggested command:

```bash
python run_ovobench_vam.py \
  --anno /data/lanruya/datasets/OVO-Bench/ovo_bench_new.json \
  --video-root /data/lanruya/datasets/OVO-Bench/src_videos \
  --tasks EPM \
  --max-videos 10 \
  --output results/ovobench_vam_epm_debug.jsonl
```

Recommended arguments:

```text
--anno
--video-root
--tasks
--max-videos
--max-samples
--output
--resume
--tmp-dir
--keep-clips
--seed
--verbose
```

Later:

```text
--mode prefix
--mode incremental
```

---

## 10. Query Prompt Format

For ordinary MCQ samples, format the VAM query as:

```text
Question:
Who did I communicate to when chopping egg plants?

Options:
A. a person with brown shirt
B. a person with green shirt
C. a person with blue shirt
D. a person with white shirt

Return only one option letter: A, B, C, or D.
```

The runner should still tolerate outputs such as:

```text
C
C.
Answer: C
The answer is C
```

Normalize to:

```text
A / B / C / D
```

If no valid option can be parsed:

```text
prediction = null
parse_status = "invalid"
```

Do not silently guess.

---

## 11. Suggested Result Schema

Write one JSON object per evaluated query.

Example:

```json
{
  "id": 0,
  "task": "EPM",
  "video": "Ego4D/clips/ec4a3ba3-eb00-4aa8-9b41-36043ece98f7.mp4",
  "realtime": 215,
  "question": "Who did I communicate to when chopping egg plants?",
  "options": [
    "a person with brown shirt",
    "a person with green shirt",
    "a person with blue shirt",
    "a person with white shirt"
  ],
  "gt_index": 2,
  "gt_letter": "C",
  "prediction": "C",
  "raw_response": "C",
  "correct": true,
  "status": "ok",
  "video_prefix": "/tmp/ovobench/0.mp4",
  "index_time_sec": 0.0,
  "query_time_sec": 0.0,
  "error": null
}
```

JSONL is preferred because it supports append/resume.

---

## 12. Resume and Failure Handling

Batch evaluation will be expensive and should never restart from zero after one failure.

Implementation requirements:

```text
if output JSONL already exists:
    load completed sample IDs
    skip completed samples
```

Each query should be isolated:

```python
try:
    ...
except Exception as e:
    write failure record
    continue
```

Failure record:

```json
{
  "id": 123,
  "status": "error",
  "error": "..."
}
```

Do not terminate the full benchmark because one video or one API call fails.

---

## 13. Video Path Validation

Before evaluation, validate all referenced video paths.

Expected current result:

```text
raw entries: 1640
unique referenced videos: 644
missing videos: 0
```

The runner should fail early if required videos are missing.

Pseudo-check:

```python
missing = {
    item["video"]
    for item in data
    if not (video_root / item["video"]).exists()
}

assert not missing
```

---

## 14. Forward Task Handling

Do not flatten Forward tasks blindly into the ordinary pipeline without first inspecting their schema.

Tasks:

```text
REC
SSR
CRR
```

contain:

```text
test_info
```

A top-level entry can generate many evaluation queries.

Verified:

```text
CRR -> 240 test items
REC -> 698 test items
SSR -> 629 test items
```

Forward tasks are conceptually different because the agent may need to continue observing after the initial query point.

Implementation should therefore separate:

```python
run_backward_or_realtime_sample(...)
run_forward_entry(...)
```

Do not force both through a single temporal protocol.

---

## 15. Recommended Code Structure

Suggested project layout:

```text
ovobench_vam/
├── run_ovobench_vam.py
├── dataset.py
├── video_utils.py
├── vam_adapter.py
├── prompt.py
├── parsing.py
├── metrics.py
└── results/
```

Responsibilities:

### `dataset.py`

- load JSON
- filter task
- expand Forward `test_info`
- group by video
- sort by realtime

### `video_utils.py`

- resolve source video path
- clip `[0, realtime]`
- validate video
- manage temporary files

### `vam_adapter.py`

Provide a stable interface:

```python
class VAMAdapter:
    def reset(self):
        ...

    def index_video(self, video_path):
        ...

    def ask(self, prompt) -> str:
        ...
```

Later extend with:

```python
index_interval(video_path, start_sec, end_sec)
```

### `prompt.py`

- construct MCQ prompt

### `parsing.py`

- normalize model output to `A/B/C/D`

### `metrics.py`

- accuracy
- per-task accuracy
- parse failure rate
- error rate
- average indexing/query time

---

## 16. First Codex Implementation Target

Implement only the following first:

```text
EPM only
prefix mode
10 videos
JSONL output
resume support
MCQ parsing
no future leakage
```

Acceptance criteria:

```text
[ ] annotation loads successfully
[ ] EPM filtering works
[ ] source video paths resolve
[ ] only frames <= realtime are exposed
[ ] prefix clip is generated
[ ] VAM indexes prefix
[ ] VAM receives MCQ prompt
[ ] prediction is normalized to A/B/C/D
[ ] gt is converted to option letter
[ ] JSONL result is written
[ ] errors do not stop the full run
[ ] rerun skips completed samples
```

Do not implement Forward tasks in the first pass.

---

## 17. Phase-1 Evaluation Order

Recommended order:

```text
1. EPM, 5 samples
2. EPM, 20-30 samples
3. EPM, 10 videos
4. EPM full
5. EPM + ASI + HLD
6. all Backward
7. Realtime
8. Forward
9. optimized shared-memory/incremental mode
```

---

## 18. Main Design Principle

The benchmark adapter must not turn an online-video benchmark into an offline full-video QA benchmark.

The central invariant is:

```text
VAM memory at time t must contain only information legally observable by time t.
```

For initial Backward / Realtime evaluation:

```text
memory(t) = index(video[0:t])
```

not:

```text
memory(t) = index(video[0:end])
```

Any implementation that indexes the full source video before answering a query at `realtime=t` introduces future leakage and invalidates the evaluation.

---

## 19. Current Recommended Next Step

Implement:

```text
run_ovobench_vam.py
```

with:

```text
task = EPM
mode = prefix
max_videos = 10
```

Use the existing local dataset:

```text
annotation:
/data/lanruya/datasets/OVO-Bench/ovo_bench_new.json

videos:
/data/lanruya/datasets/OVO-Bench/src_videos
```

Do not download more OVO-Bench data before this pipeline is running.

Do not start with all 3035 evaluation instances.

Do not implement Forward-task support until the basic VAM adapter is stable.
