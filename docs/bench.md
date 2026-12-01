# Benchmarking checkpoints: `trashpanda bench`

`trashpanda bench` scores trashpanda checkpoints and public models with the same
code, and reports every number with a 95% interval. It keeps every scored item,
so two results can be compared item by item later.

## Quick start

```bash
# One model, offline tasks only (a minute on a GPU)
python -m trashpanda bench run --model /data/runs/trial-40m/checkpoints \
    --tasks quick --device cuda --output /data/bench/trial-40m-quick

# The standard suite, with held-out bits per byte on the run's own validation data
python -m trashpanda bench run --model /data/runs/trial-40m/checkpoints \
    --tasks standard --data /data/datasets/mix-a60-s1-f60000-mistral \
    --device cuda --output /data/bench/trial-40m

# A public baseline, scored the same way
python -m trashpanda bench run --model hf:EleutherAI/pythia-70m --tasks standard \
    --data /data/datasets/mix-a60-s1-f60000-mistral --device cuda --output /data/bench/pythia-70m

# Side by side, and a paired comparison (B minus A)
python -m trashpanda bench table /data/bench/trial-40m /data/bench/pythia-70m
python -m trashpanda bench compare /data/bench/trial-40m /data/bench/apache-110m
```

`--model` takes a checkpoint file, a run folder (its newest checkpoint), or
`hf:NAME[@REVISION]` for any Hugging Face causal LM, including a folder written
by `trashpanda export`. A checkpoint and its export score identically.

## Tasks

| Task | What it measures | Primary metric |
|---|---|---|
| `heldout-bpb` | Bits per byte on the validation split of a prepared dataset, per source (each Apache repo, FineWeb). Needs `--data`. | `bpb` (lower is better) |
| `code-pairs` | 4,800 generated pairs of correct and one-bug code (24 bug kinds, Java and Python). Passes when the correct one is more likely. The interval is clustered by bug kind, so it narrows with more kinds, not more pairs per kind. | `acc`, with `margin` in nats |
| `blimp` | 67,000 English grammar minimal pairs. | `acc`, `margin` |
| `hellaswag`, `arc-easy`, `arc-challenge`, `sciq`, `openbookqa` | Multiple choice, cloze form. | `bpb_correct`; also `acc`, `acc_norm`, `acc_centered`, `margin` |
| `lambada` | Last word of a passage. | `acc`; `bpb_target` |
| `probes` | Five greedy completions graded by pattern, including the bug-fix prompts. Too few to be a score: read the completions. | `pass` |

Suites: `quick` (offline), `code`, `english`, `standard` (all but openbookqa).
`python -m trashpanda bench tasks` lists them.

## Why these metrics

Small models sit near chance on accuracy, and accuracy jumps around between
checkpoints. Continuous likelihood metrics, bits per byte of the right answer
and the margin between right and wrong, move smoothly and rank models more
reliably at small scale (Heineman et al. 2025, "Signal and Noise"; Magnusson et
al. 2025, "DataDecide"). Every task reports both kinds.

Held-out fit is reported per source and in bits per UTF-8 byte (Paloma), so a
model with a different tokenizer is compared fairly. Sequences are split at EOS
and each piece is scored from a document start, the way trashpanda trains.

## Intervals and comparisons

- Each metric has a 95% interval. When items come in groups (sources, bug kinds,
  BLiMP phenomena, HellaSwag activities) and there are at least 5 groups, errors
  are clustered by group, which widens them honestly (Miller 2024).
- Ratio metrics (bits per byte) use a cluster bootstrap.
- `bench compare A B` pairs items by id and reports B − A with its interval, and
  a verdict: better, worse, or within noise.

## The noise floor

An interval covers sampling of items, not training randomness. To know whether a
change to data or recipe matters, measure how much the same recipe varies:

```bash
# Retrain the same recipe with other seeds (same data, same tokens)
echo '{"seed": 2}' > /tmp/seed2.json
python -m trashpanda train --recipe 40m-titanx --data DATA --tokens 100000000 \
    --config /tmp/seed2.json --gpus 2 --output /data/runs/trial-40m-seed2

# Score each, then measure the spread
python -m trashpanda bench noise /data/bench/trial-40m /data/bench/trial-40m-seed2 \
    /data/bench/trial-40m-seed3 --output /data/bench/noise-40m.json

# Comparisons then count a difference only when it is beyond seed noise
python -m trashpanda bench compare A B --noise /data/bench/noise-40m.json
```

Two single runs of the same recipe differ by about √2 × the seed SD, so with
`--noise` a difference counts as better or worse only when its interval
excludes zero **and** it is larger than 1.96 × √2 ≈ 2.77 × the seed SD: the
95% rule for comparing one run with another. `--noise-k` changes the
multiple. Three seeds estimate the SD only roughly (it could be half or
double), so treat a difference near the threshold as unsettled; more seeds
sharpen it.

Scoring the last few checkpoints of one run gives a cheaper, smaller estimate
(checkpoint noise). With final results of several different models,
`bench noise ... --snr FINAL1 FINAL2 ...` reports each metric's signal-to-noise
ratio: prefer metrics with a high one when choosing between recipes.

## Result format

```
OUT/result.json          schema trashpanda.bench.result/1: model identity (checkpoint
                         sha256, step, tokens seen; or Hub name and commit), dataset
                         ids and commits, settings, software versions, and per task:
                         metrics {value, se, ci, n, clusters, method}, by_cluster
OUT/items/<task>.jsonl   one line per scored item: id, cluster, per-item values
```

Public datasets are loaded at the commit they resolve to at run time, and that
commit is recorded in the result.
