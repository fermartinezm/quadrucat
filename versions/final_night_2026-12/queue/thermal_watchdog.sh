#!/usr/bin/env bash
# Thermal watchdog for the overnight queue (written with Claude, 2026-12-06).
#
# Every 10 s it reads the GPU temperature (nvidia-smi) and the CPU temperature (k10temp Tctl,
# AMD Ryzen 9 7940HS, rated up to 100 C). If one stays too hot for a while, it PAUSES the whole
# queue (SIGSTOP to its process group: systemd-inhibit, bash and the running python), waits until
# both have cooled down, then CONTINUES it (SIGCONT). Pausing loses no training progress, unlike
# killing a run (train.py cannot resume from a checkpoint). It exits when the queue has finished.
#
#   Start:   setsid nohup bash runs/_queue/thermal_watchdog.sh > /dev/null 2>&1 < /dev/null &
#   Follow:  tail -f runs/_queue/thermal.log
#
# Note: a pause also counts in the run's wall_time (metrics.jsonl). Pauses are logged here with
# their duration, so they can be subtracted when comparing PPO and SAC wall-clock time.
set -u
cd "$(dirname "$0")/../.."
LOG=${LOG:-runs/_queue/thermal.log}
QUEUE_PATTERN=${QUEUE_PATTERN:-bash runs/_queue/overnight.sh}   # changeable only for testing
# Conservative for an ASUS Vivobook Pro (thin creator laptop, power-limited RTX 4060): the CPU is
# rated to 100 C and normally sits ~91 C here, the GPU slows itself down at ~87 C.
GPU_MAX=${GPU_MAX:-83};   GPU_RESUME=${GPU_RESUME:-70};  GPU_HOLD=${GPU_HOLD:-3}   # polls (x10 s)
CPU_MAX=${CPU_MAX:-95};   CPU_RESUME=${CPU_RESUME:-80};  CPU_HOLD=${CPU_HOLD:-6}
POLL=10; REPORT_EVERY=30   # temperature line in the log every 30 polls (5 min)

log() { echo "[$(date '+%a %H:%M:%S')] $*" >> "$LOG"; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
cpu_temp() {
  for h in /sys/class/hwmon/hwmon*; do
    if [ "$(cat "$h/name" 2>/dev/null)" = k10temp ]; then echo $(( $(cat "$h/temp1_input") / 1000 )); return; fi
  done
}
queue_pgid() {
  # anchored (^): only the queue itself, not a shell whose command line merely mentions it
  local pid; pid=$(pgrep -f "^$QUEUE_PATTERN" | head -1)
  [ -n "$pid" ] && ps -o pgid= -p "$pid" | tr -d ' '
}

paused=0; t_pause=0; hot_gpu=0; hot_cpu=0; n=0; total_paused=0
log "watchdog started: pause at GPU>=${GPU_MAX}C for $((GPU_HOLD*POLL))s or CPU>=${CPU_MAX}C for $((CPU_HOLD*POLL))s; resume at GPU<=${GPU_RESUME}C and CPU<=${CPU_RESUME}C"
while true; do
  pg=$(queue_pgid)
  if [ -z "$pg" ]; then log "queue finished, watchdog exits (paused ${total_paused}s in total)"; exit 0; fi
  g=$(gpu_temp); c=$(cpu_temp); g=${g:-0}; c=${c:-0}
  [ "$g" -ge "$GPU_MAX" ] && hot_gpu=$((hot_gpu + 1)) || hot_gpu=0
  [ "$c" -ge "$CPU_MAX" ] && hot_cpu=$((hot_cpu + 1)) || hot_cpu=0
  if [ $paused -eq 0 ] && { [ $hot_gpu -ge "$GPU_HOLD" ] || [ $hot_cpu -ge "$CPU_HOLD" ]; }; then
    kill -STOP -- "-$pg" && paused=1 && t_pause=$SECONDS && log "PAUSE  queue (GPU ${g}C, CPU ${c}C)"
  elif [ $paused -eq 1 ] && [ "$g" -le "$GPU_RESUME" ] && [ "$c" -le "$CPU_RESUME" ]; then
    kill -CONT -- "-$pg" && paused=0 && total_paused=$((total_paused + SECONDS - t_pause)) && \
      log "RESUME queue after $((SECONDS - t_pause))s (GPU ${g}C, CPU ${c}C)"
    hot_gpu=0; hot_cpu=0
  fi
  [ $((n % REPORT_EVERY)) -eq 0 ] && log "temps  GPU ${g}C  CPU ${c}C  $([ $paused -eq 1 ] && echo '(paused)')"
  n=$((n + 1)); sleep $POLL
done
