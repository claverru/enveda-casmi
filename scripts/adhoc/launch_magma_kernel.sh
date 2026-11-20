#!/bin/bash
set -uo pipefail
FOLDER=$1
ROLLS=${2:-15}
POLL=${3:-300}
cd "$(dirname "$0")/../.."
K="uv run --locked kaggle"
SLUG=$(python3 -c "import json;print(json.load(open('$FOLDER/kernel-metadata.json'))['id'])")
LOG=$FOLDER/launch.log
RESULT=$FOLDER/result
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
status() { $K kernels status "$SLUG" 2>&1 | tail -1; }
push() {
  for attempt in $(seq 1 10); do
    out=$($K kernels push -p "$FOLDER" 2>&1); echo "$out" >> "$LOG"
    case "$out" in
      *"active run"*|*409*) $K kernels delete -y "$SLUG" >> "$LOG" 2>&1; sleep 30; continue;;
      *rror*) say "push failed: $out"; return 1;;
    esac
    sleep 60
    case "$(status)" in
      *QUEUED*) say "queued, relaunching"; $K kernels delete -y "$SLUG" >> "$LOG" 2>&1; sleep 30;;
      *) return 0;;
    esac
  done
  say "still queued after 10 pushes"; return 1
}
fetch() { rm -rf "$RESULT"; mkdir -p "$RESULT"; $K kernels output "$SLUG" -p "$RESULT" >> "$LOG" 2>&1; }
host() { grep -ho 'host: [^"\\]*' "$RESULT"/*.log 2>/dev/null | head -1; }
roll=0
while true; do
  roll=$((roll + 1))
  if [ "$roll" -gt "$ROLLS" ]; then
    say "accepting any host after $ROLLS rolls"
    sed -i "s/^os.environ\['MAGMA_HOSTS'\] = .*/os.environ['MAGMA_HOSTS'] = '[]'/" "$FOLDER/kernel.py"
  fi
  push || exit 1
  ended=""
  for i in $(seq 1 12); do
    s=$(status)
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) ended=$s; break;; esac
    sleep 15
  done
  if [ -n "$ended" ]; then
    fetch
    if grep -q "rejected host" "$RESULT"/*.log 2>/dev/null; then
      say "roll $roll rejected: $(grep -ho 'rejected host: [^"\\]*' "$RESULT"/*.log | head -1)"
      continue
    fi
    say "ended early: $ended $(host)"
    exit 1
  fi
  say "running after roll $roll"
  break
done
while true; do
  s=$(status)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep "$POLL"
done
fetch
say "finished: $s $(host)"
case "$s" in *COMPLETE*) exit 0;; *) exit 1;; esac
