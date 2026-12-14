# Cognitive core (`--model qwen3 --recipe cognitive-core`)

Trashpanda includes an explicit **`qwen3`** architecture adapter (`Qwen3ForCausalLM`) and a deep-and-thin **`cognitive-core`** recipe designed for experimenting with compact, reasoning-focused language models trained on organization-approved data.

## What is a cognitive core?

The **cognitive core** hypothesis—popularized by Andrej Karpathy—argues that conventional large language models conflate two very different jobs inside the same parameter budget:

1. **Parametric memorization:** Storing encyclopedic trivia, world facts, and surface statistics from massive web crawls.
2. **Fluid reasoning:** Executing logic, multi-step planning, abstraction, code/math manipulation, and in-context learning.

A cognitive core intentionally trades away encyclopedic memorization to concentrate a small parameter budget on **reasoning capacity**, relying on external tools, retrieval, code execution, and memory layers whenever factual lookup is needed.

In Trashpanda, this pairs naturally with **accountable data provenance**: instead of scraping an uninspected web corpus to memorize general trivia, an organization can curate a smaller, approved, reasoning-dense corpus (code, mathematics, formal logic, structured problem-solving, domain procedures) and retain full lineage from source records through exported Hugging Face weights.

## Why this recipe is shaped the way it is

Research on sub-billion language models (such as MobileLLM and SmolLM) shows that **deep-and-thin** transformers outperform wide-and-shallow ones at the same parameter count, because deeper stacks allow more sequential computation steps per token.

Trashpanda's `cognitive-core` recipe applies those principles within the repository's existing tokenizer, `uint16` shard format, and native Hugging Face export contracts:

| Setting | Value | Rationale |
| --- | --- | --- |
| Default architecture | `qwen3` (`Qwen3ForCausalLM`) | Adds per-head **QK-Norm** (RMSNorm on Q and K) to a Llama-style GQA + SwiGLU decoder for better training stability at small scales; native in `transformers >= 4.51.3` (`trust_remote_code=False`, Apache-2.0) |
| Layers (`num_layers`) | `24` | 2× deeper than `110m-titanx` and 3× deeper than `40m-titanx` to favor multi-step internal computation |
| Width (`hidden_size`) | `512` | Narrow residual stream keeps total parameters compact |
| MLP (`intermediate_size`) | `1536` | 3× hidden SwiGLU feed-forward blocks |
| Attention heads / KV heads | `8` / `2` (4:1 GQA, `head_dim=64`) | Keeps KV-cache memory small during longer reasoning traces |
| Context length | `2048` | Room for multi-step scratchpads, code snippets, or tool outputs |
| Vocabulary & embeddings | `32,000` (pinned Mistral tokenizer), `tie_embeddings=True` | Reuses Trashpanda's existing `uint16` shard format and tokenizer provenance hashes while avoiding a separate 16.4M-parameter LM head |
| Parameters | `88,763,904` (`qwen3`) / `88,760,832` (`llama`) | Compact single-GPU footprint (~88.8M parameters) |
| Training defaults | `bf16`, `cuda`, `batch_size=64`, `microbatch_size=4`, `token_budget=2_000_000_000`, `lr=3e-4` | ~22.5 tokens/parameter baseline; override `--microbatch-size` or `--tokens` as hardware permits |

## CLI workflow

### Inspect the resolved recipe

`cognitive-core` defaults to `qwen3`. You can also pair it with `--model llama` for an A/B comparison without QK-Norm (using `--model gpt2` is rejected because GPT-2 currently supports `tiny` only):

```bash
trashpanda show-config --recipe cognitive-core
trashpanda show-config --model llama --recipe cognitive-core
```

### Offline CPU smoke test (`--model qwen3 --recipe tiny`)

Before running on a GPU, verify the full `qwen3` lifecycle on CPU with the 32-token `tiny` fixture:

```bash
trashpanda prepare --model qwen3 --recipe tiny \
  --train train.jsonl --validation validation.jsonl --output prepared-qwen3/
trashpanda train --model qwen3 --recipe tiny \
  --data prepared-qwen3/ --output run-qwen3/ --tokens 744
trashpanda evaluate --checkpoint run-qwen3/checkpoint-00000006.pt --data prepared-qwen3/
trashpanda export --checkpoint run-qwen3/checkpoint-00000006.pt --output export-qwen3/
trashpanda provenance verify export-qwen3/
```

### GPU training with `cognitive-core`

```bash
trashpanda prepare --model qwen3 --recipe cognitive-core \
  --train approved-train.jsonl --validation approved-val.jsonl \
  --output prepared-cognitive-core/
trashpanda train --model qwen3 --recipe cognitive-core \
  --data prepared-cognitive-core/ --output run-cognitive-core/
trashpanda export --checkpoint run-cognitive-core/checkpoint-00000500.pt \
  --output export-cognitive-core/
```

### Pascal cards (`cognitive-core-titanx`)

Pascal GPUs (Titan X, GTX 10-series) have no bf16. `cognitive-core-titanx` is
the same model in fp32 with an 800M-token budget for two 12 GB cards; on Bob,
`scripts/tp-run.sh --size cogcore` runs it ([workstation guide](workstation.md)).
Shards are 2048 tokens wide, so data prepared for the 512-context recipes has to
be prepared again from the same raw collection.

## Boundaries and current status

- **Scratch initialization only:** Selecting `--model qwen3 --recipe cognitive-core` constructs a randomly initialized `Qwen3ForCausalLM`. Trashpanda does not ship pretrained Qwen3 weights or download remote code.
- **No quality claims without evaluation:** Architecture and recipe shape are only half of a cognitive core; actual reasoning performance depends on the approved training corpus, token budget, and downstream evaluation (see [Benchmarking](bench.md)).
- **Tokenizer note:** The recipe uses Trashpanda's pinned 32k Mistral tokenizer so it works with existing `uint16` shards and provenance checks. Adopting Qwen3's native ~151k vocabulary would require a documented shard-dtype change (`uint32`) and separate tokenizer rights/hash pinning.

## Separate experimental latent-core recipe

The [`cognition` prototype](getting-started-cognition.md) is not the Qwen3
`cognitive-core` recipe described on this page. It uses a recurrent latent
interface, small bilingual modules and local external memory. Its tiny offline
workflow exercises mechanics only; see the separate research status before
interpreting its outputs.
