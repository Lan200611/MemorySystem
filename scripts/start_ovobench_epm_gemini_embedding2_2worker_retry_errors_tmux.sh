#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
session=ovobench_gemini_embedding2_2worker_retry_errors

cd "$repo"

if tmux has-session -t "$session" 2>/dev/null; then
  echo "tmux session already exists: $session"
  exit 0
fi

tmux new-session -d -s "$session" -n proxy \
  "bash -lc 'cd $repo && source /data/lanruya/miniconda3/etc/profile.d/conda.sh && conda activate vamenv && set -a && source .env && set +a && export LLM_PROXY_PORT=8013 EMBEDDING_PROXY_PROVIDER=openrouter OPENROUTER_EMBEDDING_BASE_URL=https://openrouter.ai/api/v1 OPENROUTER_EMBEDDING_MODEL=google/gemini-embedding-2 && exec vam-llm-proxy'"

tmux new-window -d -t "$session" -n evaluation \
  "bash -lc 'for attempt in {1..60}; do if curl -fsS http://127.0.0.1:8013/health >/dev/null; then cd $repo && exec bash scripts/run_ovobench_epm_gemini_embedding2_2worker_retry_errors.sh; fi; sleep 1; done; echo proxy_health_timeout; exit 1'"

tmux set-window-option -t "$session" -g remain-on-exit on
tmux set-option -t "$session" history-limit 100000
tmux select-window -t "$session:evaluation"

echo "started tmux session: $session"
echo "attach: tmux attach -t $session"
