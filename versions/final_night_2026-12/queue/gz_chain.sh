#!/usr/bin/env bash
# Runs runs/_queue/gz_eval.sh on each given run dir, one at a time, after any Gazebo evaluation already running
# has finished (written with Claude, 2026-12-13). Skips runs that already have eval/gazebo_pushes_slow.json
# (the last tag gz_eval.sh writes).
#   Run:  setsid nohup bash runs/_queue/gz_chain.sh runs/<a> runs/<b> ... > runs/_queue/gz_chain.out 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
while pgrep -f 'bash runs/_queue/gz_eval.sh' > /dev/null; do sleep 30; done
for r in "$@"; do
  r=${r%/}
  [ -f "$r/eval/gazebo_pushes_slow.json" ] && continue
  bash runs/_queue/gz_eval.sh "$r" > "runs/_queue/gz_$(basename "$r").out" 2>&1
done
