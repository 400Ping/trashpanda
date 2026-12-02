#!/usr/bin/env bash
# tp-bench.sh: score our trashpanda runs and public baselines the same way,
# then print a side-by-side table and paired comparisons.
#
#   scripts/tp-bench.sh                      # every run under /data/runs + baselines
#   scripts/tp-bench.sh --runs "trial-40m apache-110m" --tasks quick
#   scripts/tp-bench.sh --no-baselines --limit 200   # fast look
#
# Options
#   --runs "A B ..."       run folders under /data/runs        [all with checkpoints, except smoke-*]
#   --baselines "X Y ..."  Hugging Face models                  [gpt2 pythia-70m pythia-160m SmolLM2-135M]
#   --no-baselines
#   --tasks LIST           tasks or suites                      [standard]
#   --data DIR             held-out set for heldout-bpb         [/data/datasets/mix-a60-s1-f60000-mistral]
#   --limit N              items per task (quick look)
#   --out DIR              results                              [/data/bench]
#   --redo                 score again even if a result exists
#   --force                score even while something else is using the GPUs
#   --noise FILE           noise.json from `trashpanda bench noise`: comparisons
#                          between our runs then count only differences beyond
#                          seed noise
#   --fans on|max|off      on: tp-fans.py drives the GPU blowers and case fans on
#                          temperature curves while scoring; max: blowers >=90%,
#                          case fans flat out; off: leave them on automatic   [on]
#
# Each of our runs has the sources it trained on dropped from heldout-bpb, so
# a model is never scored on a repo it saw. Public baselines get no such
# guarantee (SmolLM2 trained on FineWeb-Edu and The Stack): their heldout-bpb
# is a reference, not a fair held-out number.
set -euo pipefail

REPO=${TP_REPO:-/data/src/trashpanda}
PY=${TP_PY:-$REPO/.venv/bin/python}
RUNS_DIR=${TP_RUNS:-/data/runs}
export HF_HOME=${HF_HOME:-/data/models/huggingface}
DEVICE=${TP_DEVICE:-cuda}
NOISE="" OUT=/data/bench TASKS=standard DATA=/data/datasets/mix-a60-s1-f60000-mistral LIMIT="" REDO=0 FORCE=0
FANS=on FANS_PY=${TP_FANS_PY:-$(dirname "$(readlink -f "$0")")/tp-fans.py}
RUNS="" BASELINES="gpt2 EleutherAI/pythia-70m EleutherAI/pythia-160m HuggingFaceTB/SmolLM2-135M"

while (($#)); do
  case $1 in
    --runs) RUNS=$2; shift ;;
    --baselines) BASELINES=$2; shift ;;
    --no-baselines) BASELINES="" ;;
    --tasks) TASKS=$2; shift ;;
    --data) DATA=$2; shift ;;
    --limit) LIMIT=$2; shift ;;
    --out) OUT=$2; shift ;;
    --redo) REDO=1 ;;
    --force) FORCE=1 ;;
    --noise) NOISE=$2; shift ;;
    --fans) FANS=$2; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "tp-bench: unknown option $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ -z $RUNS ]]; then
  for d in "$RUNS_DIR"/*/checkpoints; do
    name=$(basename "$(dirname "$d")")
    [[ $name == smoke-* ]] && continue
    compgen -G "$d/checkpoint-*.pt" > /dev/null && RUNS+="$name "
  done
fi
[[ -d $DATA ]] || { echo "tp-bench: no dataset at $DATA (use --data)" >&2; exit 1; }
mkdir -p "$OUT"

# Never fight a training run for GPU memory: it could crash hours of work.
if [[ $DEVICE == cuda && $FORCE == 0 ]] && command -v nvidia-smi > /dev/null; then
  busy=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
  if [[ -n $busy ]]; then
    echo "tp-bench: the GPUs are in use (training?), so not starting:" >&2
    while IFS= read -r line; do echo "  $line" >&2; done <<< "$busy"
    echo "Wait for it to finish, or run with --force (risky for the other job)." >&2
    exit 1
  fi
fi

# Fans: the same controller tp-run uses. NVML sets the blowers directly (no
# display needed) and the board's fan chip drives the case fans; --watch-pid
# hands everything back to automatic as soon as this script exits, however it
# exits.
case $FANS in on|max|off) ;; *) echo "tp-bench: --fans must be on, max or off" >&2; exit 1 ;; esac
if [[ $FANS != off && $DEVICE == cuda ]]; then
  if [[ ! -f $FANS_PY ]]; then
    echo "WARNING: $FANS_PY not found; fans stay on automatic"
  elif ! sudo -v; then
    echo "WARNING: no sudo; fans stay on automatic"
  else
    ( while kill -0 $$ 2> /dev/null; do sudo -n -v; sleep 60; done ) > /dev/null 2>&1 &
    fan_args=(--watch-pid $$ --log "$OUT/fans.csv" --status-every 600)
    [[ $FANS == max ]] && fan_args+=(--gpu-min 90 --case-min 100)
    # shellcheck disable=SC2024  # the log is meant to belong to you, not root
    sudo -n "$PY" "$FANS_PY" "${fan_args[@]}" >> "$OUT/fans.log" 2>&1 &
    sleep 3
    echo "fans: $FANS (log $OUT/fans.log, samples $OUT/fans.csv)"
    tail -n 2 "$OUT/fans.log" || true
  fi
fi

# The dataset a run trained on, from the settings tp-run saved for it.
trained_on() {
  local settings=$RUNS_DIR/$1/settings.env value
  [[ -f $settings ]] || return 0
  value=$(grep -m1 '^DATASET=' "$settings" | cut -d= -f2- | tr -d '"') || true
  [[ -n $value && -f $value/manifest.json ]] && echo "$value"
  return 0
}

jobs=()   # "name|model spec|exclude dataset"
for run in $RUNS; do
  seen=$(trained_on "$run")
  [[ -z $seen ]] && echo "note: $run has no tp-run settings, so its training sources are unknown; its heldout-bpb may include data it trained on"
  jobs+=("$run|$RUNS_DIR/$run/checkpoints|$seen")
done
for model in $BASELINES; do
  jobs+=("${model##*/}|hf:$model|")
done

echo "scoring ${#jobs[@]} models on: $TASKS"
echo "held-out set: $DATA"
echo "results: $OUT"
echo

echo "== fetching public datasets once (cached under $HF_HOME)"
"$PY" - "$TASKS" <<'PY' || echo "  some datasets could not be fetched; those tasks will be skipped"
import sys
from trashpanda.bench import tasks
names = tasks.resolve(sys.argv[1].split(","))
loaders = {"hellaswag": ("Rowan/hellaswag", None, "validation"), "arc-easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
           "arc-challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"), "sciq": ("allenai/sciq", None, "test"),
           "openbookqa": ("allenai/openbookqa", "main", "test"), "lambada": ("EleutherAI/lambada_openai", "default", "test")}
for name in names:
    if name in loaders:
        rec = {}
        tasks.load_hf(*loaders[name], limit=1, record=rec)
        print(f"  {name}: {rec['dataset']} @ {rec['revision'][:12]}")
    elif name == "blimp":
        tasks.Blimp(per_kind=1).pairs()
        print("  blimp: 67 phenomena cached")
PY

score() {  # name spec exclude gpu
  local name=$1 spec=$2 exclude=$3 gpu=$4 args=()
  if [[ -f $OUT/$name/result.json && $REDO == 0 ]]; then
    echo "  [gpu$gpu] $name: already scored (--redo to repeat)"
    return
  fi
  args=(--model "$spec" --tasks "$TASKS" --data "$DATA" --device "$DEVICE" --output "$OUT/$name")
  [[ -n $exclude ]] && args+=(--exclude-sources-from "$exclude")
  [[ -n $LIMIT ]] && args+=(--limit "$LIMIT")
  echo "  [gpu$gpu] $name: scoring..."
  local t0=$SECONDS
  if CUDA_VISIBLE_DEVICES=$gpu "$PY" -m trashpanda bench run "${args[@]}" > "$OUT/$name.log" 2>&1; then
    echo "  [gpu$gpu] $name: done in $(( (SECONDS - t0) / 60 )) min"
  else
    echo "  [gpu$gpu] $name: finished with skipped tasks or errors, see $OUT/$name.log"
  fi
}

lane() {  # gpu, then job indexes
  local gpu=$1; shift
  for i in "$@"; do
    IFS='|' read -r name spec exclude <<< "${jobs[$i]}"
    score "$name" "$spec" "$exclude" "$gpu"
  done
}

echo
echo "== scoring (two models at a time, one per GPU)"
ngpu=$( (nvidia-smi -L 2>/dev/null || true) | wc -l)
even=() odd=()
for i in "${!jobs[@]}"; do
  if (( ngpu > 1 && i % 2 )); then odd+=("$i"); else even+=("$i"); fi
done
lane 0 "${even[@]}" &
p0=$!
if ((${#odd[@]})); then lane 1 "${odd[@]}" & p1=$!; wait "$p1"; fi
wait "$p0"

results=()
for job in "${jobs[@]}"; do
  name=${job%%|*}
  [[ -f $OUT/$name/result.json ]] && results+=("$OUT/$name")
done

echo
echo "== all models (95% intervals; ↑ higher is better, ↓ lower is better)"
"$PY" -m trashpanda bench table "${results[@]}" | tee "$OUT/table.md"

ours=()
for run in $RUNS; do [[ -f $OUT/$run/result.json ]] && ours+=("$OUT/$run"); done
if ((${#ours[@]} > 1)); then
  for ((i = 1; i < ${#ours[@]}; i++)); do
    echo
    echo "== A = $(basename "${ours[0]}"), B = $(basename "${ours[i]}") (paired, B − A)"
    noise_args=()
    [[ -n $NOISE ]] && noise_args=(--noise "$NOISE")
    "$PY" -m trashpanda bench compare "${ours[0]}" "${ours[i]}" "${noise_args[@]}" | tee "$OUT/compare-$(basename "${ours[0]}")-vs-$(basename "${ours[i]}").md"
  done
fi
echo
echo "tables saved in $OUT (table.md, compare-*.md); per-model logs in $OUT/*.log"
