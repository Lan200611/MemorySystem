#!/usr/bin/env bash
set -euo pipefail

cd /data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
source /data/lanruya/miniconda3/etc/profile.d/conda.sh
conda activate vamenv
source .env
export CUDA_VISIBLE_DEVICES=0
export JINA_CLIP_DEVICE=cuda:0

# Three shortest queries from each of the other nine videos in the first
# annotation-ordered 10-video EPM subset.  EPM:34 from video 9 is already in
# the Stage-1 JSONL and --resume prevents it (or any later completed sample)
# from being evaluated twice.
python run_ovobench_vam.py \
  --tasks EPM \
  --sample-ids \
    0 1 2 \
    4 5 6 \
    8 9 10 \
    11 12 13 \
    126 18 17 \
    19 20 21 \
    56 57 23 \
    39 27 28 \
    35 36 37 \
  --max-videos 9 \
  --output results/ovobench_vam_epm_stage1.jsonl \
  --resume \
  --tmp-dir /tmp/ovobench_vam \
  --index-timeout 14400 \
  --query-timeout 1800 \
  --verbose
