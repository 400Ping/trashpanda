# Try the experimental latent core offline

This is not the Qwen3 `cognitive-core` recipe. It connects separate English and
Spanish encoders and decoders to a tokenizer-free recurrent transformer through
masked, normalized tensors. It uses no downloaded model, network service or
remote code. Tiny is a wiring check, not evidence of accuracy or general
language ability. See the [wire contract](implementation/cognition.md) and the
[research protocol and status](https://github.com/AtA-Systems/trashpanda-research/blob/eb7ffa5c9b31063518f3450f521741f605ad8fd7/docs/experiments/latent-core-protocol.md).

```sh
uv run trashpanda cognition show-config --recipe latent-core-tiny
uv run trashpanda cognition prepare --recipe latent-core-tiny --output work/data
uv run trashpanda cognition train --recipe latent-core-tiny --data work/data --output work/train --max-updates 2
uv run trashpanda cognition train --resume work/train/boundary-00-00002
uv run trashpanda cognition evaluate --checkpoint work/train/boundary-11-00000 --data work/data --output work/report --split test
uv run trashpanda cognition export --checkpoint work/train/boundary-11-00000 --output work/bundle --include-synthetic-memory
mv work/bundle work/relocated
uv run trashpanda provenance verify work/relocated
```

`prepare` and new `train` accept a strict JSON `--config FILE`; they must agree
on the wire and seed. A full tiny run uses 44 AdamW updates (4 per stage/module,
batch 4, microbatch 2) on FP32 CPU. Selection uses validation loss, ties going
to the earliest update. `--stage NAME` runs only the active stage and requires
`--resume` at its precursor boundary for non-anchor stages. `--max-updates N`
sets an absolute ceiling for the active stage; a lower ceiling never undoes
updates. `--resume` cannot be mixed with `--recipe`, `--config` or `--data`.
Resume loads the original dataset path and checks its contents before an update.
Training stops on an optimizer boundary for SIGINT/SIGTERM; not mid-microbatch.
Resume from the last directory whose `provenance-manifest.json` verifies, not a
partially published directory. Use a fresh `--output` for a fork or a retry
that would otherwise reuse an incomplete boundary name.

Write `work/episodes.jsonl` (one JSON object per line):

```jsonl
{"session_id":"demo","episode_id":"observe","as_of":1,"input_language":"en","output_language":"en","text":"observe key e0 value v2"}
{"session_id":"demo","episode_id":"recall","as_of":2,"input_language":"es","output_language":"en","text":"recuerda clave e0"}
```

```sh
uv run trashpanda cognition run --bundle work/relocated --input work/episodes.jsonl --output work/answers.jsonl --memory work/session --depth 2
```

Omit `--depth` for learned adaptive execution. Each record reports status,
answer (or null), iterations, reads, consulted record IDs and write IDs. Bad
inputs, over-capacity examples and extra fields (including gold labels) fail
before mutation. Tiny can legitimately exhaust its reasoning or decode budget;
this is not considered a successful write. `--swap core`, `--swap encoder` and
`--swap decoder` select one bundled replacement; replacements for language
support English only. To retry a committed episode, submit the identical
request; changing its text, swap/depth or timestamp causes rejection. The
journal also pins the model modules, anchor and resolved execution config;
changing those requires a fresh memory directory, even if the base snapshot
matches. Relocating the same bundle does not invalidate replay. Older journals
without an execution identity are rejected rather than trusting cached answers.

The bundle is read-only. Without `--memory`, inference cannot write episodes.
With it, `committed.json` is a private, local snapshot and replay journal. A
successful grounded observation can persist; model-generated text is not
promoted to fact. Sessions cannot see each other's episodic records. Keep
this directory private, and put `--output` outside it so episode output cannot
overwrite the snapshot or replay journal. Exporting without `--include-synthetic-memory`
requires the exact `snapshot.json` in the external memory directory if the
bundle declares memory. Private snapshots cannot be embedded with that flag.
Hashes/references are not anonymization, trust, rights or quality certification.
Use trusted checkpoint directories only; portable inference uses safetensors.

## Stage selection, evaluation and troubleshooting

Inspect resolved stages/budgets with `show-config`; both recipe names are
`latent-core-tiny` and `latent-core-research`. For example:

```sh
uv run trashpanda cognition show-config --recipe latent-core-tiny --config examples/latent-core-tiny.json
uv run trashpanda cognition train --resume work/train/boundary-01-00000 --stage core --max-updates 2 --output work/core-continuation
uv run trashpanda cognition evaluate --checkpoint work/train/boundary-11-00000 --data work/data --output work/validation --split validation --protocol smoke
uv run trashpanda cognition run --bundle work/relocated --input work/episodes.jsonl --output work/swapped.jsonl --swap core --depth 2
```

Use a **fresh memory directory** when changing a swap or depth. Replacement
modules are named alternatives inside the artifact; they never overwrite the
original modules. The ordered stage names and trainable parameter groups are
listed by `show-config`. The reference calibration corpus is the hashed training
payload; the anchor stage boundary is saved before subsequent stages. Resolved
training metadata in `cognition.json` records the fixed loss coefficients under
`losses`, alongside `config`, `freeze` and `data_payloads`.

`evaluate` accepts `--split validation|test` and `--protocol smoke|research`.
The default smoke protocol demonstrates execution only. Research evaluation
requires a completed research-recipe checkpoint, not a tiny or unfinished run:

```sh
uv run trashpanda cognition evaluate --checkpoint research/boundary-11-00000 --data research/data --output research/report --split test --protocol research
```

**The current research command is intentionally partial:** it measures modular
replacement/intervention variants and reports `partial_single_seed`, missing
comparison evidence, and null aggregate gates. For multi-seed analysis, see the
[comparison findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Comparison)
and [pinned reproduction environment](https://github.com/AtA-Systems/trashpanda-research).
The historical `cognition compare` command belongs to that environment, not
this software CLI.
Checkpoint selection uses validation losses only, never test results.

Common failures:

- Unknown config/episode fields, invalid languages, capacity overflow or
  nonchronological episodes: correct the input rather than bypass validation.
  `as_of` is optional (defaults to the one-based input-row number); explicit
  timestamps are preferable for continued sessions and replay.
- Missing precursor stage: resume the boundary whose active stage matches
  `--stage`; a fresh run cannot skip anchor/core training.
- Missing external memory: provide the exact required `snapshot.json` via
  `--memory`, or explicitly include a synthetic snapshot at export time.
- Incompatible module/index or conflicting replay: restore the pinned artifact
  and index, or use an explicitly rebuilt index and fresh execution namespace.
  Do not edit hashes to force compatibility.
- Interrupted publication: retry from the last verified checkpoint/committed
  episode journal. A lost acknowledgement after commit must replay the stored
  result, not duplicate writes. Never reuse an incomplete checkpoint directory.
- CUDA unavailable: CUDA-configured artifacts require CUDA; CPU/GPU bitwise
  equivalence is not promised. The quickstart above uses CPU defaults.
