#!/usr/bin/env bash
# Run every experiment. All runners are resumable (results/*.jsonl) and
# deterministic per instance, so this script can be interrupted and restarted, and a
# later pass with larger sizes only computes what is missing.
#
#   experiments/run_all.sh gpu      full protocol sizes (one GPU, a few CPU cores)
#   experiments/run_all.sh cpu      same protocol (512 candidates, 250 DDPM steps) on
#                                   fewer instances, grown in passes until stopped
set -u
# keep the machine awake for the duration of the run (a suspend kills the CUDA context)
if [ -z "${BPP_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null; then
  BPP_INHIBITED=1 exec systemd-inhibit --what=sleep:idle:handle-lid-switch \
    --who=diffusionpack --why="experiment run" "$0" "$@"
fi
cd "$(dirname "$0")"
PY=${PYTHON:-python}
PROFILE=${1:-gpu}
export PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p ../results/logs

par() {  # par <n_shards> <log name> <command...>
  local n=$1 log=$2; shift 2
  for i in $(seq 0 $((n-1))); do
    "$@" --shard "$i/$n" >> "../results/logs/${log}.${i}.log" 2>&1 &
  done
  wait
}

if [ "$PROFILE" = gpu ]; then
  export BPP_THREADS=4
  par 4 unconstrained $PY run_unconstrained.py --n-per-file 40
  par 2 prefs_manual  $PY run_preferences.py --source manual --workers 12
  $PY run_llm_codegen.py --n-objects 5 16 32 --per-family 6
  par 2 prefs_llm     $PY run_preferences.py --source llm --per-family 6 --no-api --workers 12
else
  # CPU: sampling is slow, so start with the smallest useful set and widen. Later passes only add instances; nothing is recomputed.
  export BPP_THREADS=4
  S=8
  par $S unconstrained $PY run_unconstrained.py --n-per-file 1
  par $S prefs_manual  $PY run_preferences.py --source manual --n-objects 5 16 --per-family 1 --workers 3
  par $S prefs_llm     $PY run_preferences.py --source llm --n-objects 5 16 --per-family 1 --no-api --workers 3
  $PY make_tables.py > /dev/null
  par $S prefs_manual  $PY run_preferences.py --source manual --n-objects 5 16 --per-family 2 --workers 3
  $PY make_tables.py > /dev/null
  par $S unconstrained $PY run_unconstrained.py --n-per-file 2
  par $S prefs_manual  $PY run_preferences.py --source manual --n-objects 32 --per-family 1 --workers 3
  par $S prefs_llm     $PY run_preferences.py --source llm --n-objects 32 --per-family 1 --no-api --workers 3
fi
$PY make_tables.py
