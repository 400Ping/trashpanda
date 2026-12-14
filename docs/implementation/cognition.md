# Latent cognition v1 contracts

This experimental FP32 interface is distinct from the existing Qwen causal LM.
CPU is the default; explicit single-device CUDA execution is also supported.
The authoritative SQLite memory/index remains on CPU, with explicit tensor
transfers at retrieval boundaries. CUDA runs require an available GPU and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`; deterministic-kernel failures are fatal.
See the [Colab execution amendment](https://github.com/AtA-Systems/trashpanda-research/blob/eb7ffa5c9b31063518f3450f521741f605ad8fd7/docs/experiments/latent-core-colab.md).
`trashpanda.cognition.config.v1` and `trashpanda.cognition.interface.v1` reject
unknown versions/keys. See `examples/latent-core-tiny.json` for resolved defaults.

Text is tokenized only inside an encoder or decoder. Between components the
wire carries finite floating `[batch, slots, width]` tensors and boolean
`[batch, slots]` masks (true means valid). Input and answer require at least one
valid slot per example; empty memory has an entirely false mask. Invalid
positions are zeroed before use. Each output slot uses non-affine LayerNorm
(epsilon `1e-5`, constant vectors give zero). Retrieval cosine keys use L2
normalization (epsilon `1e-8`, a zero vector stays zero and retrieves nothing).
The tiny wire is 8 input, 8 answer and 2 × 8 retrieval slots of width 32;
research uses 32, 32 and 4 × 32 slots of width 256. Core working-state width
and slot count are private; changing width requires a declared boundary adapter.
Compatibility checks role, exact wire and frozen anchor plus language and
expected tokenizer identity for linguistic modules; shape alone is insufficient.

Initialize fresh working slots per episode. Each step updates state and emits
answer, query, read and halt probabilities, and a candidate write tensor.
On halt, finish before considering read. Otherwise read at most once if another
step is allowed; retrieved slots are consumed on the next iteration only. Fixed
depth ignores learned halt and finishes at its declared depth. Adaptive mode
reports `budget_exhausted` when the cap is reached without halting. Finished
examples do not update or read while other examples continue. Writes can only
be emitted as typed proposals and committed after successful completion and
decoding, never on exhaustion. Trace metadata excludes private state tensors.

## Data, modules and persistence

Episode JSONL uses `trashpanda.cognition.data.v1`. Splits keep whole worlds,
languages and sessions together. The structured row ordering is `(operation,
left, operand, edge label, start/target, path label)`; rows are in instruction
order for variables or in supplied edge order for graphs. The path labels in
the final field preserve their own order independently of edge ordering.
Padding is field index zero and never valid. Anchor answer slots encode the
answer category; structured state labels supervise a separate working-state
classifier during training only. No answer/state targets are part of encoded
prompts or record inputs. The exact task templates are in
[`tasks.py`](../../src/trashpanda/cognition/tasks.py); whitespace tokenizers
are pinned per language, with a 96-token input cap and an 8-token output cap.

| Stage | Trainable parameters | Input/target |
|---|---|---|
| anchor | reference projection, field and answer recovery | structured fields and answers |
| core | recurrent core and state classifier | anchored tensors and oracle evidence; fixed depths 1/2/4/8 |
| language | one encoder or decoder, one language at a time | anchor slot alignment/field recovery or teacher-forced answer tokens |
| retrieval | query head and memory boundary adapter | real top-k reads plus contrastive indexed-key supervision |
| halting | halt head only | detached suffix correctness and expected steps from full fixed-depth unroll |
| replacement | one independently initialized English encoder, English decoder, or distinct-width core | same frozen anchor and initial objectives |

Retrieval's SQLite/top-k selection is nondifferentiable. `memory.py` scopes and
filters authoritative records by validity time and session *before* exact
ranking. Derived slots and index identities are not authoritative facts.
Replay keys bind `(session, episode, ordinal)`; conflicting replays fail. Logical
snapshots are independent of physical SQLite layout. Runtime journals publish
committed outputs with the snapshot atomically; in-flight work is not recoverable.

The checkpoint and custom bundle use the existing portable provenance manifest
as the completion marker. `cognition.json` binds module identities, tokens,
wire, frozen anchor, and stage/cursor; `model.safetensors` contains local weights,
`tokenizers.json` supplies local vocabulary, and checkpoints additionally have
`optimizer.pt` for the trusted optimizer/sampler/RNG state. `memory.json` is a
logical snapshot when present. Neither a native Hugging Face export nor an
`AutoModel` bundle; the runtime entry point is `trashpanda cognition run`.

## Audit and recovery guarantees

The [Milestone 1 engineering audit](https://github.com/AtA-Systems/trashpanda-research/blob/eb7ffa5c9b31063518f3450f521741f605ad8fd7/docs/implementation/cognition-milestone-1-audit.md) maps each
child issue to implementation and executable evidence. Snapshot restoration
validates the complete v1 schema and typed records, then atomically validates
write references: each must identify an episode in the same session, with
unique contiguous nonnegative integer ordinals. Supersession identifiers must
be nonempty strings and cannot point to the record itself. Invalid restoration
or index rebuild leaves the prior logical state intact. Trainer resume likewise
requires integer stage/update cursors; booleans and fractional updates are not
valid progress values. These checks do not change valid v1 artifact formats.

The resolved training manifest stores fixed objective coefficients in `losses`,
freeze plans in `freeze`, and the calibration/train/validation payload hashes
in `data_payloads`, alongside `config`. Training and inference continue to use
the single implementations in `training.py`/`objectives.py`; shared optimizer,
RNG and boundary-signal helpers remain the existing LM helpers.
