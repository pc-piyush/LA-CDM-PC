#!/bin/bash
# Follow a Slurm job: wait while it is queued, stream its log while it runs, then print its final state.
#   bash hpg/watch.sh <jobid>        # e.g. the number sbatch printed
#   bash hpg/watch.sh                # your most recent job
# Ctrl-C stops watching; the job keeps running.
cd "$(dirname "$0")/.."
JOB="${1:-$(squeue -u "$USER" -h -o %i --sort=-V | head -1)}"
if [ -z "$JOB" ]; then JOB=$(sacct -u "$USER" -X -n -o JobID --starttime now-1days | tail -1 | tr -d ' '); fi
[ -n "$JOB" ] || { echo "no job found"; exit 1; }
LOG=""
while :; do
  STATE=$(sacct -j "$JOB" -X -n -o State | head -1 | tr -d ' ')
  case "$STATE" in
    PENDING|"") echo "[watch] job $JOB pending: $(squeue -j "$JOB" -h -o %R 2>/dev/null)"; sleep 20 ;;
    RUNNING)
      LOG=$(scontrol show job "$JOB" 2>/dev/null | sed -n 's/.*StdOut=//p')
      echo "[watch] job $JOB running on $(squeue -j "$JOB" -h -o %N); log: $LOG"
      tail -n +1 -F "$LOG" 2>/dev/null &
      TP=$!
      while [ "$(sacct -j "$JOB" -X -n -o State | head -1 | tr -d ' ')" = RUNNING ]; do sleep 15; done
      sleep 3; kill "$TP" 2>/dev/null; break ;;
    *) break ;;
  esac
done
STATE=$(sacct -j "$JOB" -X -n -o State,ExitCode,Elapsed | head -1)
[ -z "$LOG" ] && LOG=$(ls -t logs/*"$JOB"*.out 2>/dev/null | head -1)
echo "[watch] job $JOB finished: $STATE"
if [ -n "$LOG" ] && [ -f "$LOG" ]; then echo "[watch] last lines of $LOG:"; tail -n 25 "$LOG"
else echo "[watch] no log file found for $JOB -- did logs/ exist when you submitted? (mkdir -p logs, then resubmit)"; fi
