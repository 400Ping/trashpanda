#!/usr/bin/env bash
# tp-run.sh: one command for an end-to-end trashpanda run on Bob.
#
#   data (Apache repos and/or FineWeb-Edu) -> prepare -> train (fans controlled)
#   -> evaluate -> sample -> export -> provenance verify -> export check -> summary
#
# Run it inside screen; it can take hours. Every stage leaves a marker, so
# re-running with the same --name picks up where it stopped (training resumes
# from the newest checkpoint).
#
# Examples
#   scripts/tp-run.sh --size 40m --tokens 100M --data mix --name trial-40m       # first trial
#   scripts/tp-run.sh --size 110m --tokens 800M --data mix --apache-repos 300 \
#               --fineweb-docs 400000 --name big-110m                      # the big one
#   scripts/tp-run.sh --name trial-40m                                           # resume after a stop
#   scripts/tp-run.sh --size 40m --data apache --dry-run                          # print the plan only
#
# Options
#   --size tiny|22m|40m|110m   model (tiny = CPU smoke test)            [40m]
#   --tokens N                 training tokens, K/M/B suffixes ok      [recipe budget]
#   --data apache|fineweb|mix  sources                                 [mix]
#   --apache-repos N           Apache repos to sample (10% held out)   [60]
#   --fineweb-docs N           FineWeb-Edu training documents          [60000]
#   --seed N                   repo sampling seed                      [1]
#   --dataset DIR              use an already prepared dataset, skip the data stages
#   --runner docker|venv       where trashpanda runs                   [docker]
#   --image REF                [ghcr.io/ata-systems/trashpanda:main-pascal]
#   --gpus N                   [all GPUs nvidia-smi sees]
#   --microbatch N             per-GPU microbatch                      [recipe default]
#   --max-steps N              stop training after N optimizer steps (quick tests)
#   --train-seed N             training seed (init and data order); repeat a run with
#                              2-3 seeds to measure the noise floor  [recipe seed]
#   --bench SUITE|off          score the final model with `trashpanda bench`  [standard]
#   --fans on|max|off          on: temperature curves; max: blowers >=90%, case fans flat out [on]
#   --publish REPO             also publish the export to this Hugging Face repo (opt-in)
#   --name NAME                run name, under /data/runs              [SIZE-DATA-date]
#   --yes                      don't pause before starting
#   --dry-run                  print the plan and exit
#
# Paths can be moved with environment variables: TP_REPO, TP_PY, TP_RUNS,
# TP_DATASETS, HF_HOME, DOCKER (e.g. DOCKER="sudo docker").
set -euo pipefail

REPO=${TP_REPO:-/data/src/trashpanda}
PY=${TP_PY:-$REPO/.venv/bin/python}
RUNS=${TP_RUNS:-/data/runs}
DATASETS=${TP_DATASETS:-/data/datasets}
export HF_HOME=${HF_HOME:-/data/models/huggingface}
DOCKER=${DOCKER:-docker}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FANS_PY=$HERE/tp-fans.py

SIZE=40m TOKENS="" DATA=mix APACHE=60 FINEWEB=60000 SEED=1 DATASET="" RUNNER=docker
IMAGE=ghcr.io/ata-systems/trashpanda:main-pascal GPUS="" MICRO="" MAX_STEPS="" FANS=on
PUBLISH="" NAME="" YES=0 DRY=0 SET=0 TRAIN_SEED="" BENCH=standard

die() { echo "tp-run: $*" >&2; exit 1; }
say() { printf '\n\033[1m== %s  (%s)\033[0m\n' "$*" "$(date +%H:%M:%S)"; }

while (($#)); do
  case $1 in
    --size) SIZE=$2; shift ;;
    --tokens) TOKENS=$2; shift ;;
    --data) DATA=$2; shift ;;
    --apache-repos) APACHE=$2; shift ;;
    --fineweb-docs) FINEWEB=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --dataset) DATASET=$2; shift ;;
    --runner) RUNNER=$2; shift ;;
    --image) IMAGE=$2; shift ;;
    --gpus) GPUS=$2; shift ;;
    --microbatch) MICRO=$2; shift ;;
    --max-steps) MAX_STEPS=$2; shift ;;
    --train-seed) TRAIN_SEED=$2; shift ;;
    --bench) BENCH=$2; shift ;;
    --fans) FANS=$2; shift ;;
    --publish) PUBLISH=$2; shift ;;
    --name) NAME=$2; shift; SET=$((SET - 1)) ;;
    --yes|-y) YES=1; SET=$((SET - 1)) ;;
    --dry-run) DRY=1; SET=$((SET - 1)) ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
  SET=$((SET + 1))
  shift
done

# `--name X` alone resumes run X with the settings it was started with.
if [[ -n $NAME && -f $RUNS/$NAME/settings.env ]] && ((SET == 0)); then
  # shellcheck disable=SC1090
  source <(grep -E '^(SIZE|TOKENS|DATA|APACHE|FINEWEB|SEED|RUNNER|IMAGE|GPUS|MICRO|MAX_STEPS|FANS|TRAIN_SEED|BENCH)=' "$RUNS/$NAME/settings.env")
  echo "tp-run: resuming $NAME with its saved settings"
fi

case $SIZE in
  tiny) RECIPE=tiny; TOKS=12000; DEVICE=cpu ;;
  22m) RECIPE=22m-gtx1060; TOKS=60000; DEVICE=cuda ;;
  40m) RECIPE=40m-titanx; TOKS=33000; DEVICE=cuda ;;
  110m) RECIPE=110m-titanx; TOKS=12000; DEVICE=cuda ;;
  *) die "--size must be tiny, 22m, 40m or 110m" ;;
esac
case $DATA in apache|fineweb|mix) ;; *) die "--data must be apache, fineweb or mix" ;; esac
case $RUNNER in docker|venv) ;; *) die "--runner must be docker or venv" ;; esac
case $FANS in on|max|off) ;; *) die "--fans must be on, max or off" ;; esac

to_int() {  # 100M -> 100000000
  local v=${1^^} m=1
  case $v in *K) m=1000 ;; *M) m=1000000 ;; *B|*G) m=1000000000 ;; esac
  v=${v%[KMBG]}
  [[ $v =~ ^[0-9]+([.][0-9]+)?$ ]] || die "bad number: $1"
  awk -v v="$v" -v m="$m" 'BEGIN{printf "%d", v*m}'
}
[[ -n $TOKENS ]] && TOKENS=$(to_int "$TOKENS")
[[ -n $FINEWEB ]] && FINEWEB=$(to_int "$FINEWEB")

if [[ $DEVICE == cuda ]]; then
  if [[ -z $GPUS ]]; then GPUS=$(nvidia-smi -L 2>/dev/null | wc -l); fi
  ((GPUS > 0)) || die "no GPUs visible (nvidia-smi -L); use --size tiny for a CPU test"
else
  GPUS=0
  FANS=off
fi

TOK_FAMILY=$([[ $RECIPE == tiny ]] && echo tiny || echo mistral)
APACHE_RAW=$DATASETS/raw/apache-$APACHE-s$SEED
FINEWEB_RAW=$DATASETS/raw/fineweb-edu-$FINEWEB
if [[ -z $DATASET ]]; then
  case $DATA in
    apache) DATASET=$DATASETS/apache-$APACHE-s$SEED-$TOK_FAMILY ;;
    fineweb) DATASET=$DATASETS/fineweb-$FINEWEB-$TOK_FAMILY ;;
    mix) DATASET=$DATASETS/mix-a$APACHE-s$SEED-f$FINEWEB-$TOK_FAMILY ;;
  esac
  BUILD_DATA=1
else
  BUILD_DATA=0
fi
NAME=${NAME:-$SIZE-$DATA-$(date +%Y%m%d-%H%M)}
RUN=$RUNS/$NAME
CKPT=$RUN/checkpoints

# ---------------------------------------------------------------- runner
if [[ $RUNNER == docker ]]; then
  DOCKER_ARGS=(run --rm --init --user "$(id -u):$(id -g)" --shm-size 8g
               -e HOME=/tmp -e HF_HOME -e PYTHONUNBUFFERED=1
               -v /data:/data -w /tmp)
  [[ $GPUS -gt 0 ]] && DOCKER_ARGS+=(--gpus all)
  # Mount anything outside /data that this run touches (tests use /tmp).
  for d in "$RUNS" "$DATASETS" "$HF_HOME"; do
    [[ $d == /data/* ]] || DOCKER_ARGS+=(-v "$d:$d")
  done
  tp() { $DOCKER "${DOCKER_ARGS[@]}" "$IMAGE" python -m trashpanda "$@"; }
  tpscript() { local s=$1; shift; $DOCKER "${DOCKER_ARGS[@]}" "$IMAGE" python "/opt/trashpanda/scripts/$s" "$@"; }
else
  tp() { PYTHONUNBUFFERED=1 "$PY" -m trashpanda "$@"; }
  tpscript() { local s=$1; shift; PYTHONUNBUFFERED=1 "$PY" "$REPO/scripts/$s" "$@"; }
fi

done_mark() { touch "$RUN/.done-$1"; }
is_done() { [[ -f $RUN/.done-$1 ]]; }

# ---------------------------------------------------------------- plan
EFFECTIVE_TOKENS=${TOKENS:-recipe budget}
if [[ -n $TOKENS && $DEVICE == cuda ]]; then
  RATE=$((TOKS * GPUS / 2))
  ETA=$(awk -v t="$TOKENS" -v r="$RATE" 'BEGIN{h=t/r/3600; printf "%.1f h (at ~%dk tokens/s)", h, r/1000}')
else
  ETA="n/a"
fi
# shellcheck disable=SC2015
cat <<EOF

trashpanda run: $NAME
  model      $SIZE  (recipe $RECIPE)
  tokens     $EFFECTIVE_TOKENS    est. time ${ETA}
  data       $DATA$([[ $DATA != fineweb ]] && echo "  apache: $APACHE repos (seed $SEED)")$([[ $DATA != apache ]] && echo "  fineweb-edu: $FINEWEB docs")
  dataset    $DATASET $([[ $BUILD_DATA == 0 ]] && echo "(given)" || { [[ -f $DATASET/manifest.json ]] && echo "(already prepared, reused)" || echo "(will be built)"; })
  runner     $RUNNER$([[ $RUNNER == docker ]] && echo "  $IMAGE")
  gpus       $GPUS   microbatch ${MICRO:-recipe default}   max steps ${MAX_STEPS:-none}   train seed ${TRAIN_SEED:-recipe}
  fans       $FANS
  output     $RUN
EOF
((DRY)) && exit 0

mkdir -p "$RUN" "$CKPT"
exec > >(tee -a "$RUN/run.log") 2>&1
declare -p SIZE TOKENS DATA APACHE FINEWEB SEED DATASET RUNNER IMAGE GPUS MICRO MAX_STEPS FANS TRAIN_SEED BENCH \
  | sed 's/^declare -[-a-z]* //' > "$RUN/settings.env"
START=$(date +%s)

if ((!YES)); then
  echo; echo "Starting in 10 s (Ctrl-C to stop)..."; sleep 10
fi

# Ask for sudo now (for the fans), then keep it fresh so nothing waits later.
if [[ $FANS != off ]]; then
  echo "fan control needs root (sudo):"
  if sudo -v; then
    ( while kill -0 $$ 2> /dev/null; do sudo -n -v; sleep 60; done ) > /dev/null 2>&1 &
  else
    echo "WARNING: no sudo; fans stay on automatic"; FANS=off
  fi
fi

# ---------------------------------------------------------------- preflight
say "preflight"
src=$(findmnt -no SOURCE --target "$RUN" 2>/dev/null || true)
label=$( [[ -n $src ]] && lsblk -no LABEL "$src" 2>/dev/null || true)
echo "run dir is on ${src:-?} (${label:-no label})"
[[ $RUN == /data/* && $label != fastdata ]] && echo "WARNING: /data is not the NVMe (fastdata); training I/O will be slow"
avail=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9)
echo "free space: ${avail} GB"
((avail >= ${TP_MIN_FREE_GB:-30})) || die "less than ${TP_MIN_FREE_GB:-30} GB free under $RUN (TP_MIN_FREE_GB overrides)"
if ((GPUS > 0)); then
  nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,memory.total --format=csv,noheader
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  ((busy == 0)) || echo "WARNING: $busy process(es) already on the GPUs (nvidia-smi to see them)"
fi

if [[ $RUNNER == docker ]]; then
  if ! is_done pull; then
    say "pull $IMAGE"
    $DOCKER pull "$IMAGE" || die "docker pull failed (logged in to ghcr? try: DOCKER='sudo docker')"
    $DOCKER image inspect -f 'image {{index .RepoDigests 0}}  built {{.Created}}' "$IMAGE"
    tp show-config --recipe "$RECIPE" > /dev/null \
      || die "image doesn't know recipe $RECIPE: push the trashpanda changes and let CI rebuild the image, or use --runner venv"
    done_mark pull
  fi
else
  [[ -x $PY ]] || die "no python at $PY (set TP_PY)"
  "$PY" -m trashpanda show-config --recipe "$RECIPE" > /dev/null \
    || die "$REPO doesn't know recipe $RECIPE: apply the trashpanda patch (git am) first"
fi

# ---------------------------------------------------------------- data
if ((BUILD_DATA)) && [[ ! -f $DATASET/manifest.json ]]; then
  if [[ $DATA != fineweb && ! -f $APACHE_RAW/manifest.json ]]; then
    say "collect $APACHE Apache repos -> $APACHE_RAW"
    [[ -z ${GITHUB_TOKEN:-} ]] && command -v gh > /dev/null && GITHUB_TOKEN=$(gh auth token 2>/dev/null || true) && export GITHUB_TOKEN
    resume=(); [[ -d $APACHE_RAW ]] && resume=(--resume)
    python3 "$REPO/scripts/collect_apache_repos.py" "$APACHE_RAW" --repos "$APACHE" --seed "$SEED" \
      --clone-dir "$DATASETS/raw/.clones" --jobs 6 "${resume[@]}"
  fi
  if [[ $DATA != apache && ! -f $FINEWEB_RAW/train.jsonl ]]; then
    say "fetch $FINEWEB FineWeb-Edu documents -> $FINEWEB_RAW"
    rm -rf "$FINEWEB_RAW.partial"
    "$PY" "$REPO/scripts/fetch_fineweb_jsonl.py" "$FINEWEB_RAW.partial" \
      --train-documents "$FINEWEB" --validation-documents $((FINEWEB / 50 > 500 ? FINEWEB / 50 : 500))
    mv "$FINEWEB_RAW.partial" "$FINEWEB_RAW"
  fi

  say "prepare (tokenize) -> $DATASET"
  train=() val=() dtrain=() dval=()
  if [[ $DATA != fineweb ]]; then
    for f in "$APACHE_RAW"/train/*.jsonl; do
      train+=(--train "$f"); dtrain+=(--source-descriptor "$APACHE_RAW/descriptors/train/$(basename "$f" .jsonl).json")
    done
    for f in "$APACHE_RAW"/validation/*.jsonl; do
      val+=(--validation "$f"); dval+=(--source-descriptor "$APACHE_RAW/descriptors/validation/$(basename "$f" .jsonl).json")
    done
  fi
  if [[ $DATA != apache ]]; then
    train+=(--train "$FINEWEB_RAW/train.jsonl"); dtrain+=(--source-descriptor "$FINEWEB_RAW/descriptor-train.json")
    val+=(--validation "$FINEWEB_RAW/validation.jsonl"); dval+=(--source-descriptor "$FINEWEB_RAW/descriptor-validation.json")
  fi
  rm -rf "$DATASET.partial"
  tp prepare --recipe "$RECIPE" "${train[@]}" "${val[@]}" "${dtrain[@]}" "${dval[@]}" --output "$DATASET.partial"
  mv "$DATASET.partial" "$DATASET"
fi
[[ -f $DATASET/manifest.json ]] || die "no prepared dataset at $DATASET"

read -r DS_TRAIN DS_VAL < <(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["splits"]
print(m["train"]["token_count"], m["validation"]["token_count"])' "$DATASET/manifest.json")
echo "dataset: $DS_TRAIN training tokens, $DS_VAL validation tokens"
if [[ -n $TOKENS ]]; then
  epochs=$(awk -v t="$TOKENS" -v d="$DS_TRAIN" 'BEGIN{printf "%.1f", t/d}')
  echo "training will see the data ~${epochs}x"
  awk -v e="$epochs" 'BEGIN{exit !(e > 4)}' \
    && echo "WARNING: more than 4 passes over the data; the model will start memorizing. More repos/docs would help."
fi

# ---------------------------------------------------------------- fans
FANS_PID=""
start_fans() {
  [[ $FANS == off ]] && return
  [[ -f $FANS_PY ]] || { echo "WARNING: $FANS_PY not found; leaving fans on automatic"; return; }
  local extra=()
  [[ $FANS == max ]] && extra=(--gpu-min 90 --case-min 100)
  if ! sudo -n true 2> /dev/null; then echo "WARNING: sudo not available; leaving fans on automatic"; return; fi
  # --watch-pid: if this script dies in any way, the controller notices and
  # hands the fans back to automatic within a few seconds.
  # shellcheck disable=SC2024  # the log is meant to belong to you, not root
  sudo -n "$PY" "$FANS_PY" --watch-pid $$ --log "$RUN/fans.csv" --status-every 600 "${extra[@]}" \
    >> "$RUN/fans.log" 2>&1 &
  FANS_PID=$!
  sleep 3
  tail -n 3 "$RUN/fans.log" || true
}

# Keep the newest five checkpoints (enough to measure checkpoint-to-checkpoint
# noise) plus every 10,000th step.
KEEP_LAST=${TP_KEEP_LAST:-5}
prune_checkpoints() {
  local all=() i f step
  mapfile -t all < <(find "$CKPT" -maxdepth 1 -name 'checkpoint-*.pt' | sort)
  for ((i = 0; i < ${#all[@]} - KEEP_LAST; i++)); do
    f=${all[i]}; step=${f##*/checkpoint-}; step=$((10#${step%.pt}))
    ((step % 10000 == 0)) || rm -f -- "$f"
  done
}

# ---------------------------------------------------------------- train
if ! is_done train; then
  say "train $RECIPE on $GPUS GPU(s)"
  args=(train --recipe "$RECIPE" --data "$DATASET" --output "$CKPT")
  [[ -n $TOKENS ]] && args+=(--tokens "$TOKENS")
  [[ -n $MICRO ]] && args+=(--microbatch-size "$MICRO")
  [[ -n $MAX_STEPS ]] && args+=(--max-steps "$MAX_STEPS")
  ((GPUS > 1)) && args+=(--gpus "$GPUS")
  if [[ -n $TRAIN_SEED ]]; then
    printf '{"seed": %d}\n' "$TRAIN_SEED" > "$RUN/train-config.json"
    args+=(--config "$RUN/train-config.json")
  fi
  if compgen -G "$CKPT/checkpoint-*.pt" > /dev/null; then
    echo "resuming from $(find "$CKPT" -name 'checkpoint-*.pt' | sort | tail -1)"
    args+=(--resume "$CKPT")
  fi
  start_fans
  ( while sleep 120 && kill -0 $$ 2> /dev/null; do prune_checkpoints; done ) > /dev/null 2>&1 &
  PRUNER=$!
  trap 'kill $PRUNER 2>/dev/null || true' EXIT
  t0=$(date +%s)
  tp "${args[@]}"
  kill "$PRUNER" 2>/dev/null || true
  prune_checkpoints
  echo "training took $(( ($(date +%s) - t0) / 60 )) min"
  done_mark train
fi
LAST=$(find "$CKPT" -maxdepth 1 -name 'checkpoint-*.pt' | sort | tail -1)
[[ -n $LAST ]] || die "no checkpoint in $CKPT"
echo "final checkpoint: $LAST"

# ---------------------------------------------------------------- evaluate, sample
if ! is_done evaluate; then
  say "evaluate on held-out data"
  tp evaluate --checkpoint "$LAST" --data "$DATASET" --split validation --max-batches 200 --device "$DEVICE" \
    | tee "$RUN/evaluation.txt"
  done_mark evaluate
fi

if ! is_done sample; then
  say "sample"
  prompts=("The history of the printing press" "In mathematics, a prime number is"
           "public class StringUtils {" "def parse_config(path):"
           "/** Returns the number of")
  : > "$RUN/samples.txt"
  for p in "${prompts[@]}"; do
    { echo "### prompt: $p"; tp sample --checkpoint "$LAST" --prompt "$p" --max-new-tokens 120 \
        --temperature 0.7 --top-k 40 --seed 0 --device "$DEVICE"; echo; } | tee -a "$RUN/samples.txt"
  done
  done_mark sample
fi

# ---------------------------------------------------------------- export, verify
if ! is_done export; then
  say "export (Hugging Face format) and checks"
  rm -rf "$RUN/export"
  tp export --checkpoint "$LAST" --output "$RUN/export"
  tp provenance verify "$RUN/export" | tee "$RUN/provenance.txt"
  tpscript run_export.py "$RUN/export" --check "$LAST" --device "$DEVICE" | tee "$RUN/export-check.txt"
  done_mark export
fi

if [[ $BENCH != off ]] && ! is_done bench; then
  say "benchmark ($BENCH suite)"
  # Held-out bits per byte on this run's own validation sources, plus the
  # public tasks. A failure here (no network for the public sets) only warns.
  if tp bench run --model "$LAST" --tasks "$BENCH" --data "$DATASET" --exclude-sources-from "$DATASET" \
      --device "$DEVICE" --output "$RUN/bench"; then
    done_mark bench
  else
    echo "WARNING: some benchmark tasks were skipped; see above. Rerun with: --name $NAME"
  fi
fi

if [[ -n $PUBLISH ]] && ! is_done publish; then
  say "publish to $PUBLISH"
  pub=(--repo "$PUBLISH" --recipe "$RECIPE" --evaluation "$RUN/evaluation.txt")
  [[ -f $RUN/bench/result.json ]] && pub+=(--bench "$RUN/bench")
  [[ $DATA == apache ]] && pub+=(--prompt "/** Returns the number of" --tag code)
  tpscript publish_export.py "$RUN/export" "${pub[@]}"
  done_mark publish
fi

# ---------------------------------------------------------------- summary
say "done: $NAME"
cat <<EOF
  wall time     $(( ($(date +%s) - START) / 60 )) min this session
  checkpoint    $LAST
  export        $RUN/export
  evaluation    $RUN/evaluation.txt
  samples       $RUN/samples.txt
  benchmark     $RUN/bench/result.json
  log           $RUN/run.log$([[ -n $FANS_PID ]] && echo "
  fans          $RUN/fans.csv (controller stops on its own now; fans return to automatic)")
EOF
