#!/usr/bin/env bash
# After run a: rehearse run b (reasoning off), start it only if three repeats fit the plan's 16 GPU-hours, then stop.
# usage: overnight.sh <epoch second the server came up> <command that stops the server>
set -u
cd "$(dirname "$0")"
UP=$1; STOP=$2
while pgrep -f "run.py full --tag [a] " >/dev/null; do sleep 30; done
echo "run a ended $(date '+%F %H:%M')"
.venv/bin/python run.py rehearse --tag r2 --no-thinking | tail -1 | tee raw/r2.log
RATE=$(grep -oE '[0-9.]+ a minute' raw/r2.log | cut -d' ' -f1)
LEFT=$(( (UP + 16*3600 - $(date +%s)) / 60 ))
NEED=$(python3 -c "print(round(3948 / $RATE))")
echo "run b needs $NEED minutes, $LEFT are left"
if [ "$NEED" -le "$LEFT" ]; then .venv/bin/python run.py full --tag b --repeats 3 --no-thinking > raw/b.log 2>&1; tail -1 raw/b.log; else echo "run b dropped by the budget rule"; fi
echo "ended $(date '+%F %H:%M')"
$STOP
