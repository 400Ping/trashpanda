"""Command-line entry points for the issue contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from dataclasses import replace

from .config import MODEL_ARCHITECTURES, RECIPE_NAMES, load_config, model_recipe, resolve_training_config
from .data import SequenceReader
from .prepare import prepare_splits
from .provenance import inspect_bundle, load_policy, verify_bundle
from .tokenizer import TinyWordLevelTokenizer, load_tokenizer



NOISE_K = 1.96 * 2 ** 0.5   # 95% for the difference of two single runs, given the seed SD

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trashpanda", description="Deterministic CPU/GPU causal-LM training")
    commands = parser.add_subparsers(dest="command", required=True)
    from .cognition.cli import register as register_cognition
    register_cognition(commands)

    prepare = commands.add_parser("prepare", help="prepare train/validation JSONL into uint16 shards")
    prepare.add_argument("--train", type=Path, action="append", required=True)
    prepare.add_argument("--validation", type=Path, action="append", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--recipe", choices=RECIPE_NAMES, default="tiny")
    prepare.add_argument("--model", choices=MODEL_ARCHITECTURES, default=None)
    prepare.add_argument("--tokenizer")
    prepare.add_argument("--revision")
    prepare.add_argument("--text-field", default="text")
    prepare.add_argument("--shard-tokens", type=int, default=1 << 20)
    prepare.add_argument("--source-descriptor", type=Path, action="append", help="JSON object, one per --train/--validation input; records source_id, revision, selection, terms, and evidence_state")

    train = commands.add_parser("train", help="token-budgeted training")
    train.add_argument("--data", type=Path)
    train.add_argument("--recipe", choices=RECIPE_NAMES, default=None)
    train.add_argument("--model", choices=MODEL_ARCHITECTURES, default=None)
    train.add_argument("--output", type=Path)
    train.add_argument("--tokens", type=int)
    train.add_argument("--microbatch-size", type=int)
    train.add_argument("--no-repeat-data", action="store_true")
    train.add_argument("--resume", type=Path)
    train.add_argument("--config", type=Path, help="strict flat JSON override file")
    train.add_argument("--max-steps", type=int)
    train.add_argument("--policy", type=Path, help="adopter policy JSON to evaluate before optimizer work")
    train.add_argument("--gpus", type=int, help="number of CUDA devices to split each update across (default: one)")

    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--split", choices=("train", "validation"), default="validation")
    evaluate.add_argument("--batch-size", type=int, default=1)
    evaluate.add_argument("--max-batches", type=int)
    evaluate.add_argument("--device", default="cpu")

    sample = commands.add_parser("sample", help="sample from a checkpoint")
    sample.add_argument("--checkpoint", type=Path, required=True)
    sample.add_argument("--prompt", default="")
    sample.add_argument("--max-new-tokens", type=int, default=32)
    sample.add_argument("--temperature", type=float, default=1.0)
    sample.add_argument("--top-k", type=int)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--device", default="cpu")

    export = commands.add_parser("export", help="export native Hugging Face model files")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--tokenizer")
    export.add_argument("--allow-download", action="store_true")

    show = commands.add_parser("show-config", help="print a resolved recipe")
    show.add_argument("--recipe", choices=RECIPE_NAMES, default="tiny")
    show.add_argument("--model", choices=MODEL_ARCHITECTURES, default=None)
    show.add_argument("--config", type=Path)

    provenance = commands.add_parser("provenance", help="inspect or verify an offline provenance bundle")
    provenance_commands = provenance.add_subparsers(dest="provenance_command", required=True)
    inspect = provenance_commands.add_parser("inspect", help="read provenance without loading model weights")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--json", action="store_true", help="emit stable JSON")
    verify = provenance_commands.add_parser("verify", help="verify payload hashes and evidence references offline")
    verify.add_argument("path", type=Path)
    verify.add_argument("--policy", type=Path, help="optional adopter policy JSON")
    verify.add_argument("--strict", action="store_true", help="fail incomplete or unevaluated optional evidence")
    verify.add_argument("--json", action="store_true", help="emit stable JSON")

    federate = commands.add_parser("federate", help="run the offline local-process federation prototype")
    federate_commands = federate.add_subparsers(dest="federate_command", required=True)
    federate_demo = federate_commands.add_parser("demo", help="generate synthetic participants and run locally")
    federate_demo.add_argument("--output", type=Path, required=True)
    federate_demo.add_argument("--compare-baselines", action="store_true")
    federate_run = federate_commands.add_parser("run", help="run or resume a federation from a JSON config")
    federate_run.add_argument("--config", type=Path)
    federate_run.add_argument("--output", type=Path)
    federate_run.add_argument("--resume", type=Path, help="resume this run directory; config is read from it unless --config is supplied")
    federate_export = federate_commands.add_parser("export", help="export the completed global model and public provenance")
    federate_export.add_argument("--run", type=Path, required=True)
    federate_export.add_argument("--output", type=Path, required=True)
    federate_evaluate = federate_commands.add_parser("evaluate", help="evaluate the completed global model in participant processes")
    federate_evaluate.add_argument("--run", type=Path, required=True)
    federate_evaluate.add_argument("--max-batches", type=int)

    bench = commands.add_parser("bench", help="benchmark checkpoints and baselines with error bars")
    bench_commands = bench.add_subparsers(dest="bench_command", required=True)
    bench_run = bench_commands.add_parser("run", help="score one model on a set of tasks")
    bench_run.add_argument("--model", required=True, help="checkpoint file, run folder (newest checkpoint), or hf:REPO_OR_FOLDER[@REVISION]")
    bench_run.add_argument("--tasks", default="quick", help="comma-separated tasks or suites (quick, standard, code, english); see `bench tasks`")
    bench_run.add_argument("--output", type=Path, required=True, help="result folder to write")
    bench_run.add_argument("--data", type=Path, help="prepared dataset folder, for heldout-bpb")
    bench_run.add_argument("--exclude-sources-from", type=Path, help="prepared dataset the model trained on: its train sources are dropped from heldout-bpb")
    bench_run.add_argument("--limit", type=int, help="items per task (per source/kind for heldout-bpb, code-pairs, blimp)")
    bench_run.add_argument("--device", default="cpu")
    bench_run.add_argument("--batch-size", type=int, default=32)
    bench_compare = bench_commands.add_parser("compare", help="paired comparison of two result folders (B minus A)")
    bench_compare.add_argument("a", type=Path)
    bench_compare.add_argument("b", type=Path)
    bench_compare.add_argument("--noise", type=Path, help="noise.json from `bench noise`; a difference must exceed "
                               "--noise-k times its seed SD to count")
    bench_compare.add_argument("--noise-k", type=float, default=NOISE_K,
                               help="multiple of the seed SD a difference must exceed [1.96 x sqrt(2) = 2.77: "
                                    "95%% for the difference of two single runs]")
    bench_compare.add_argument("--json", action="store_true")
    bench_noise = bench_commands.add_parser("noise", help="spread of each metric across results of one configuration")
    bench_noise.add_argument("results", type=Path, nargs="+")
    bench_noise.add_argument("--output", type=Path, help="write noise.json here")
    bench_noise.add_argument("--snr", type=Path, nargs="*", help="final results of different models, to report signal-to-noise")
    bench_table = bench_commands.add_parser("table", help="Markdown table of several result folders")
    bench_table.add_argument("results", type=Path, nargs="+")
    bench_table.add_argument("--all-metrics", action="store_true")
    bench_commands.add_parser("tasks", help="list tasks and suites")
    return parser


def _tokenizer_for(config: Any, explicit: str | None = None, *, allow_download: bool = False) -> Any:
    if explicit:
        return load_tokenizer(explicit, revision=config.data.tokenizer_revision, vocab_size=config.model.vocab_size, local_files_only=not allow_download)
    return load_tokenizer(config.data.tokenizer_name, revision=config.data.tokenizer_revision, vocab_size=config.model.vocab_size, local_files_only=True)


def _checkpoint_config(checkpoint: Path) -> Any:
    import torch
    from .checkpoint import _register_safe_checkpoint_globals
    from .config import config_from_dict

    _register_safe_checkpoint_globals()
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return config_from_dict(raw["config"])


def _latest_checkpoint(path: Path) -> Path:
    if path.is_dir():
        from .checkpoint import list_checkpoints

        checkpoints = list_checkpoints(path)
        if not checkpoints:
            raise FileNotFoundError(f"no checkpoints found in {path}")
        return checkpoints[-1]
    return path


def _with_model(config: Any, architecture: str) -> Any:
    if architecture not in MODEL_ARCHITECTURES:
        raise ValueError(f"unsupported model architecture {architecture!r}")
    if architecture == "gpt2" and config.recipe_name != "tiny":
        raise ValueError("gpt2 only supports the tiny recipe")
    return replace(config, model=replace(config.model, architecture=architecture))


def _checkpoint_model(checkpoint: Path) -> tuple[Any, Any, Any]:
    from .checkpoint import load_checkpoint
    from .model import build_model

    config = _checkpoint_config(checkpoint)
    model = build_model(config.model, seed=config.training.seed)
    payload = load_checkpoint(checkpoint, model=model, map_location="cpu")
    tokenizer = _tokenizer_from_checkpoint(payload, config)
    if tokenizer is None:
        try:
            tokenizer = _tokenizer_for(config)
        except RuntimeError:
            tokenizer = TinyWordLevelTokenizer()
    return config, model, tokenizer


def _tokenizer_from_checkpoint(payload: Any, config: Any) -> Any | None:
    """Rebuild a non-tiny tokenizer from the files embedded in a checkpoint.

    Training stores the prepared dataset's tokenizer directory in every
    checkpoint, so sampling and evaluation need neither the prepared directory
    nor a Hub cache.  Returns ``None`` when the checkpoint embeds no files (or
    is a tiny fixture), leaving the caller on the name-based lookup.
    """
    files = payload.get("tokenizer_files") if isinstance(payload, dict) else None
    if not files or config.model.vocab_size == 32:
        return None
    import tempfile

    with tempfile.TemporaryDirectory(prefix="trashpanda-tokenizer-") as temp:
        root = Path(temp)
        for name, content in files.items():
            relative = Path(str(name))
            if relative.is_absolute() or ".." in relative.parts or not isinstance(content, (bytes, bytearray)):
                raise ValueError("checkpoint tokenizer files are malformed")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(content))
        # The recorded snapshot hash covers the tokenizer's load path, so it
        # cannot be rechecked from a temporary directory.  The files travel in
        # the same payload as the weights and carry the same trust.
        return load_tokenizer(
            str(root),
            revision=config.data.tokenizer_revision,
            vocab_size=config.model.vocab_size,
            local_files_only=True,
        )


def _tokenizer_from_prepared(data: Path, config: Any) -> Any:
    snapshot = data / "tokenizer"
    if snapshot.is_dir() and config.model.vocab_size == 32:
        return TinyWordLevelTokenizer()
    if snapshot.is_dir():
        return load_tokenizer(str(snapshot), revision=config.data.tokenizer_revision, vocab_size=config.model.vocab_size, local_files_only=True)
    return _tokenizer_for(config)


def _reader(path: Path, split: str) -> SequenceReader:
    try:
        return SequenceReader(path, split=split)
    except KeyError:
        if split != "train":
            return SequenceReader(path, split="train")
        raise


def _bench(args: Any) -> int:
    from .bench import runner
    from .bench.tasks import SUITES, TASKS

    if args.bench_command == "tasks":
        for name, cls in TASKS.items():
            print(f"{name:14s} {cls.description}")
        print()
        for name, members in SUITES.items():
            print(f"suite {name:8s} {', '.join(members)}")
        return 0
    if args.bench_command == "run":
        apply_memory_fraction()
        options = {"data": args.data} if args.data else {}
        if args.exclude_sources_from:
            options["exclude_from"] = args.exclude_sources_from
        result = runner.run(args.model, args.tasks.split(","), args.output, device=args.device, limit=args.limit, batch_size=args.batch_size, options=options)
        print(runner.table([args.output]))
        print(f"\nwrote {args.output / 'result.json'} ({result['seconds']}s)")
        return 0 if all("error" not in t for t in result["tasks"].values()) else 1
    if args.bench_command == "compare":
        noise = None
        if args.noise:
            # Two single runs of one recipe differ by sqrt(2) x SD on average; a
            # 95% rule needs 1.96 x sqrt(2) x SD, not 1 SD.
            noise = {k: args.noise_k * v["sd"] for k, v in json.loads(args.noise.read_text()).items()
                     if v.get("sd") is not None}
        comparison = runner.compare(args.a, args.b, noise=noise)
        print(json.dumps(comparison, indent=2, sort_keys=True) if args.json else runner.comparison_table(comparison))
        if noise and not args.json:
            print(f"\nverdicts count a difference only beyond {args.noise_k:.2f} x the seed SD in {args.noise.name}")
        return 0
    if args.bench_command == "noise":
        table = runner.noise(args.results)
        if args.output:
            args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("| task/metric | mean | SD | relative SD |\n|---|---|---|---|")
        for key, row in table.items():
            sd = f"{row['sd']:.4f}" if row["sd"] is not None else "n/a"
            rel = f"{row['relative_sd']:.2%}" if row["relative_sd"] is not None else "n/a"
            print(f"| {key} | {row['mean']:.4f} | {sd} | {rel} |")
        if args.snr:
            print("\n| task/metric | signal | noise | SNR |\n|---|---|---|---|")
            for key, row in runner.snr(args.snr, table).items():
                print(f"| {key} | {row['signal']:.3f} | {row['noise']:.3f} | {row['snr']:.1f} |")
        return 0
    if args.bench_command == "table":
        print(runner.table(args.results, metric_choice="all" if args.all_metrics else "primary"))
        return 0
    raise AssertionError(args.bench_command)


MEMORY_FRACTION_ENV = "TRASHPANDA_CUDA_MEMORY_FRACTION"


def parse_memory_fraction(value: str | None) -> float | None:
    """Parse TRASHPANDA_CUDA_MEMORY_FRACTION: a share of each GPU's memory,
    0 < f <= 1, or unset/empty for no cap."""
    if value is None or value.strip() == "":
        return None
    try:
        fraction = float(value)
    except ValueError:
        raise ValueError(f"{MEMORY_FRACTION_ENV} must be a number in (0, 1], got {value!r}") from None
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"{MEMORY_FRACTION_ENV} must be in (0, 1], got {fraction}")
    return fraction


def apply_memory_fraction(environ: Any = None) -> float | None:
    """Cap this process's PyTorch allocations on every visible GPU, so a
    trainer sharing a card with an inference server (vLLM preallocates its
    share) fails with its own out-of-memory error instead of starving the
    server. Returns the fraction applied, or None."""
    import os

    fraction = parse_memory_fraction((environ if environ is not None else os.environ).get(MEMORY_FRACTION_ENV))
    if fraction is None:
        return None
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(fraction, index)
        print(f"trashpanda: capping GPU memory at {fraction:.0%} of each device ({MEMORY_FRACTION_ENV})", file=sys.stderr)
    return fraction


def _main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "cognition":
        from .cognition.cli import dispatch
        return dispatch(args)
    if args.command == "bench":
        return _bench(args)
    if args.command in {"train", "evaluate", "sample", "federate"}:
        apply_memory_fraction()
    if args.command == "federate":
        from .federation.config import FederationConfig
        from .federation.runner import make_demo_config, run_federation

        if args.federate_command == "demo":
            config, _fixture_config = make_demo_config(args.output / "fixture")
            summary = run_federation(config, args.output / "run")
            if args.compare_baselines:
                from .federation.runner import compare_baselines
                summary["baseline_comparison"] = compare_baselines(args.output / "run")
            print(json.dumps(summary, sort_keys=True, indent=2))
            return 0
        if args.federate_command == "export":
            from .federation.provenance import export_federation
            path = export_federation(args.run, args.output)
            print(json.dumps({"output": str(path)}, sort_keys=True))
            return 0
        if args.federate_command == "evaluate":
            from .federation.evaluate import evaluate_federation
            print(json.dumps(evaluate_federation(args.run, max_batches=args.max_batches), sort_keys=True, indent=2))
            return 0
        if args.resume is not None:
            output = args.output or args.resume
            config_path = args.config or (output / "config.json")
            config = FederationConfig.from_file(config_path)
        else:
            if args.config is None:
                raise SystemExit("federate run requires --config unless --resume is supplied")
            if args.output is None:
                raise SystemExit("federate run requires --output")
            output = args.output
            config = FederationConfig.from_file(args.config)
        summary = run_federation(config, output, resume=args.resume is not None)
        print(json.dumps(summary, sort_keys=True, indent=2))
        return 0
    if args.command == "provenance":
        if args.provenance_command == "inspect":
            result = inspect_bundle(args.path)
            if args.json:
                print(json.dumps(result, sort_keys=True, indent=2))
            else:
                print(f"artifact: {result.get('artifact_id')}")
                print(f"type: {result.get('artifact_type')}")
                print(f"records: {len(result.get('records', []))}")
                for record in result.get("records", []):
                    print(f"- {record.get('type')}: {record.get('id')}")
            return 0
        policy = load_policy(args.policy) if args.policy else None
        result = verify_bundle(args.path, policy=policy)
        output = result.to_dict()
        if args.json:
            print(json.dumps(output, sort_keys=True, indent=2))
        else:
            for name in ("schema", "integrity", "completeness", "signatures", "policy"):
                print(f"{name}: {output[name]['status']}")
                for reason in output[name].get("reasons", []):
                    print(f"  {reason.get('code', 'reason')}: {reason.get('message', reason)}")
        if not result.ok or args.strict and (result.completeness["status"] != "complete" or result.policy.get("decision", "not_evaluated") == "not_evaluated"):
            return 2
        return 0
    if args.command == "show-config":
        config = load_config(args.recipe, config_json=args.config)
        print(json.dumps(_with_model(config, args.model or config.model.architecture).to_dict(), sort_keys=True, indent=2))
        return 0

    if args.command == "prepare":
        config = model_recipe(args.recipe, args.model)
        tokenizer = _tokenizer_for(config, args.tokenizer)
        result = prepare_splits(
            args.output,
            train_path=args.train,
            validation_path=args.validation,
            tokenizer=tokenizer,
            context_length=config.model.context_length,
            vocab_size=config.model.vocab_size,
            text_field=args.text_field,
            shard_tokens=args.shard_tokens,
            source_descriptors=[json.loads(path.read_text(encoding="utf-8")) for path in args.source_descriptor] if args.source_descriptor else None,
        )
        print(json.dumps({split: info.to_dict() for split, info in result.items()}, sort_keys=True, indent=2))
        return 0

    if args.command == "train":
        if args.resume is None and (args.data is None or args.output is None):
            raise SystemExit("new train requires --data and --output")
        if args.resume is not None:
            saved_config = _checkpoint_config(_latest_checkpoint(args.resume))
            if args.model is not None and saved_config.model.architecture != args.model:
                raise ValueError(
                    f"resume checkpoint uses {saved_config.model.architecture}, but --model selects {args.model}"
                )
            if args.recipe is not None and saved_config.recipe_name != args.recipe:
                raise ValueError(
                    f"resume checkpoint uses recipe {saved_config.recipe_name!r}, but --recipe selects {args.recipe!r}"
                )
            config = saved_config
        else:
            config = load_config(args.recipe or "tiny", config_json=args.config)
            config = _with_model(config, args.model or config.model.architecture)
        config = resolve_training_config(
            config,
            token_budget=args.tokens,
            microbatch_size=args.microbatch_size,
            repeat_data=False if args.no_repeat_data else None,
        )
        data_path = args.data
        if data_path is None and args.resume is not None:
            data_path = Path(config.data.train_path) if config.data.train_path else None
        if data_path is None:
            raise SystemExit("resume requires --data unless the resolved config records data.train_path")
        dataset = SequenceReader(data_path, split="train")
        tokenizer = _tokenizer_from_prepared(data_path, config)
        from .parallel import resolve_devices
        from .train import train as run_training

        result = run_training(config, dataset, tokenizer=tokenizer, resume=args.resume, checkpoint_dir=args.output or args.resume, max_steps=args.max_steps, policy=load_policy(args.policy) if args.policy else None, devices=resolve_devices(config.training, args.gpus))
        print(json.dumps({"state": result.state.to_dict(), "checkpoint": str(result.checkpoint), "device": result.device}, sort_keys=True))
        return 0

    if args.command == "evaluate":
        _config, model, _tokenizer = _checkpoint_model(args.checkpoint)
        from .evaluate import evaluate as run_evaluation

        result = run_evaluation(model, _reader(args.data, args.split), batch_size=args.batch_size, max_batches=args.max_batches, device=args.device)
        print(json.dumps(result.__dict__, sort_keys=True))
        return 0

    if args.command == "sample":
        _config, model, tokenizer = _checkpoint_model(args.checkpoint)
        from .evaluate import sample_text

        print(sample_text(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed, device=args.device))
        return 0

    if args.command == "export":
        from .export import export_checkpoint

        config = _checkpoint_config(args.checkpoint)
        tokenizer = _tokenizer_for(config, args.tokenizer, allow_download=args.allow_download) if args.tokenizer else None
        export_checkpoint(args.checkpoint, args.output, tokenizer=tokenizer, local_files_only=not args.allow_download)
        print(json.dumps({"output": str(args.output)}, sort_keys=True))
        return 0

    raise AssertionError(f"unhandled command {args.command}")


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except SystemExit:
        raise
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"trashpanda: error: {exc}", file=sys.stderr)
        return 2


__all__ = ["apply_memory_fraction", "build_parser", "main", "parse_memory_fraction"]
