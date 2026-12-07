#!/usr/bin/env bash
set -euo pipefail

repo=/data/lanruya/VisualAgentMeomory/Visual-Agentic-Memory
session=ovobench_asi_hld_4worker_60s

cd "$repo"

if tmux has-session -t "$session" 2>/dev/null; then
  echo "tmux session already exists: $session"
  exit 0
fi

tmux new-session -d -s "$session" -n evaluation \
  "bash -lc 'cd $repo && exec bash scripts/run_ovobench_asi_hld_gemini_embedding2_4worker_60s.sh'"

tmux set-window-option -t "$session" -g remain-on-exit on
tmux set-option -t "$session" history-limit 100000
tmux select-window -t "$session:evaluation"

echo "started tmux session: $session"
echo "attach: tmux attach -t $session"
