# Running on a GPU workstation: training, benchmarking and fans

[Small GPU guide](small-gpu.md) · [Benchmarks](bench.md)

Three scripts in `scripts/` wrap the `trashpanda` commands for a machine you
run long jobs on (ours is "Bob": a Xeon E5-2697A v4 with two blower-cooled
Titan X cards). Run them from the checkout; results go to `/data/runs` and
`/data/bench`, outside the repo.

| Script | What it does | You start it? |
| --- | --- | --- |
| `tp-run.sh` | one training run end to end: data, prepare, train, evaluate, sample, export, verify, then `trashpanda bench` | yes, in `screen` |
| `tp-bench.sh` | scores every run under `/data/runs` and public baselines the same way, then prints a table and comparisons | yes, in `screen` |
| `tp-fans.py` | controls the GPU blowers and case fans from temperatures | no: the two scripts above start and stop it |

```
tp-run.sh ─┬─ starts tp-fans.py (sudo, once) ─────────────────────────────┐
           ├─ data → prepare → train → evaluate → sample → export → verify │ fans on curves
           ├─ trashpanda bench on the final checkpoint                     │
           └─ exits ─────────────────────── tp-fans.py hands fans back ────┘

tp-bench.sh ─┬─ refuses to start if anything is using the GPUs
             ├─ starts tp-fans.py (sudo, once) ──────────────────────────────┐
             ├─ trashpanda bench run, one model per GPU at a time           │ fans on curves
             ├─ table.md, compare-*.md                                       │
             └─ exits ──────────────────────── tp-fans.py hands fans back ───┘
```

## Fans

`tp-fans.py` runs as root because both of its controls need it:

- **GPU blowers** through NVML (`nvmlDeviceSetFanSpeed_v2`), the NVIDIA
  driver's own API. It works with no display or X server attached. Each card
  follows its own temperature: 35% at 40°C, up to 100% at 83°C.
- **Case fans** through the board's fan chip (nct6791, `/sys/class/hwmon`),
  following the hottest GPU or the CPU, whichever asks for more. It drives
  channels `--case-pwm` (default `1,3,4,5`) and never touches the CPU cooler's
  channel (pwm2 on Bob). It never goes below the speed where the case fans
  stall.

It hands every fan back to automatic (each card's own curve, the BIOS curve
for the case) when it stops: on Ctrl-C, on kill, after `--duration`, or as soon
as the process given in `--watch-pid` exits. That is how the two scripts use
it, so a crashed run never leaves the fans pinned.

| Option on `tp-run.sh` / `tp-bench.sh` | Effect |
| --- | --- |
| `--fans on` (default) | temperature curves as above |
| `--fans max` | blowers at least 90%, case fans flat out |
| `--fans off` | leave everything on automatic |

Samples go to `fans.csv` beside the run (or in `/data/bench`), status lines to
`fans.log`. To run it by itself, for example during a stress test (from the
checkout):

```bash
sudo /data/src/trashpanda/.venv/bin/python scripts/tp-fans.py --duration 660 --log ~/burn-fans.csv
sudo /data/src/trashpanda/.venv/bin/python scripts/tp-fans.py --restore     # hand everything back now
/data/src/trashpanda/.venv/bin/python scripts/tp-fans.py --dry-run          # print decisions, change nothing
```

It needs `nvidia-ml-py` in that Python (`uv pip install nvidia-ml-py`).

## Training

```bash
cd /data/src/trashpanda && screen -S train
scripts/tp-run.sh --size 40m --tokens 100M --data mix --runner venv --name trial-40m
scripts/tp-run.sh --name trial-40m          # resume after a stop
scripts/tp-run.sh --size 40m ... --train-seed 2 --name trial-40m-seed2   # same recipe, another seed
```

Every stage leaves a marker, so rerunning with the same `--name` picks up where
it stopped. It keeps the newest five checkpoints plus every 10,000th step
(`TP_KEEP_LAST`). `--bench off` skips the benchmark at the end.

## Benchmarking

```bash
cd /data/src/trashpanda && screen -S bench
scripts/tp-bench.sh                                   # all runs + baselines, about 45 min on Bob
scripts/tp-bench.sh --no-baselines --tasks quick,heldout-bpb   # a five-minute look
scripts/tp-bench.sh --runs "trial-40m" --redo         # score one run again
```

Results go to `/data/bench`: one folder per model, `table.md` side by side,
and `compare-*.md` paired differences. Retrain one recipe with two more seeds,
then `trashpanda bench noise` gives the noise floor for `bench compare --noise`
([bench.md](bench.md)).

## Checking the hardware

After cleaning, repasting or moving cards, before long runs:

```bash
nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
stress-ng --cpu 0 --cpu-method matrixprod --verify --timeout 10m --metrics-brief    # CPU, watch `sensors`
```

Under load the GPUs should level off at about 84°C or below with steady clocks
(`nvidia-smi --query-gpu=temperature.gpu,fan.speed,clocks.sm,clocks_throttle_reasons.active --format=csv -l 5`),
and `sudo dmesg | grep -i xid` should print nothing.

## Paths

Defaults are for one workstation: the repo at `/data/src/trashpanda`, runs in
`/data/runs`, datasets in `/data/datasets`, models in `/data/models`. Move them
with `TP_REPO`, `TP_PY`, `TP_RUNS`, `TP_DATASETS`, `HF_HOME`.
