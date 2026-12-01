import importlib.util
import json
import math
import random

import pytest

from trashpanda.bench import code_pairs, stats


# ------------------------------------------------------------------ statistics (no torch needed)

def test_mean_estimate_matches_textbook_formula():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    est = stats.mean_estimate(values)
    sd = math.sqrt(sum((v - 0.75) ** 2 for v in values) / 7)
    assert est.value == pytest.approx(0.75)
    assert est.se == pytest.approx(sd / math.sqrt(8))
    assert est.ci[0] < 0.75 < est.ci[1]


def test_clustered_errors_are_wider_when_items_move_together():
    rng = random.Random(0)
    values, clusters = [], []
    for g in range(20):  # 20 passages, 10 questions each, scores shared within a passage
        base = rng.random() < 0.5
        for _ in range(10):
            values.append(float(base if rng.random() < 0.9 else not base))
            clusters.append(g)
    plain = stats.mean_estimate(values)
    clustered = stats.mean_estimate(values, clusters)
    assert clustered.se > 2 * plain.se
    assert clustered.clusters == 20


def test_wilson_interval_stays_inside_zero_one():
    est = stats.proportion_estimate(0, 20)
    assert est.ci[0] == 0.0 and 0 < est.ci[1] < 0.2


def test_bootstrap_is_reproducible_and_covers_ratio():
    bits = [10.0, 12.0, 9.0, 11.0, 30.0, 28.0]
    nbytes = [10.0, 10.0, 10.0, 10.0, 20.0, 20.0]
    a = stats.ratio_estimate(bits, nbytes, resamples=500, seed=3)
    b = stats.ratio_estimate(bits, nbytes, resamples=500, seed=3)
    assert a == b
    assert a.value == pytest.approx(100 / 80)
    assert a.ci[0] <= a.value <= a.ci[1]


def test_paired_difference_verdicts_respect_noise_floor():
    a = [0.0] * 100 + [1.0] * 100
    b = [0.0] * 60 + [1.0] * 140   # B fixes 40 items
    better = stats.paired_difference(a, b)
    assert better.verdict == "better" and better.difference.value == pytest.approx(0.2)
    floored = stats.paired_difference(a, b, min_effect=0.25)
    assert floored.verdict == "within noise"
    worse = stats.paired_difference(b, a)
    assert worse.verdict == "worse"
    lower_better = stats.paired_difference(a, b, higher_is_better=False)
    assert lower_better.verdict == "worse"


def test_power_analysis_round_trips():
    n = stats.items_needed(0.03, 0.5, 0.5, rho=0.5)
    mde = stats.min_detectable_effect(n, 0.5, 0.5, rho=0.5)
    assert mde == pytest.approx(0.03, rel=0.02)


def test_pass_at_k_and_pass_hat_k():
    assert stats.pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert stats.pass_at_k(5, 4, 2) == pytest.approx(1.0)
    assert stats.pass_hat_k(5, 2, 2) == pytest.approx(0.1)
    assert stats.pass_hat_k(5, 5, 3) == pytest.approx(1.0)


def test_kappa_and_ppi():
    assert stats.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert stats.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    # A judge that is always 0.1 too generous: PPI removes the bias.
    rng = random.Random(1)
    truth = [float(rng.random() < 0.3) for _ in range(2000)]
    judge = [t + 0.1 for t in truth]
    est = stats.ppi_mean(truth[:200], judge[:200], judge[200:])
    assert abs(est.value - sum(truth[200:]) / 1800) < 0.03
    assert est.ci[0] < 0.3 < est.ci[1]


def test_signal_to_noise():
    out = stats.signal_to_noise([0.40, 0.50], [[0.39, 0.41, 0.40], [0.49, 0.51, 0.50]])
    assert out["signal"] == pytest.approx(0.1 / 0.45)
    assert out["snr"] > 5


# ------------------------------------------------------------------ code pairs

def test_code_pairs_are_deterministic_distinct_and_minimal():
    first = code_pairs.generate(20)
    second = code_pairs.generate(20)
    assert [p.good for p in first] == [p.good for p in second]
    assert len({p.id for p in first}) == len(first) == 20 * len(code_pairs.GENERATORS)
    for pair in first:
        assert pair.good != pair.bad
        changed = sum(a != b for a, b in zip(pair.good.splitlines(), pair.bad.splitlines()))
        assert changed <= 2, pair
    assert code_pairs.generate(5, seed=1)[0].good != code_pairs.generate(5, seed=2)[0].good


# ------------------------------------------------------------------ scoring and the runner (tiny model, CPU)

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="PyTorch/transformers are not installed",
)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    from trashpanda.checkpoint import list_checkpoints
    from trashpanda.config import model_recipe
    from trashpanda.data import SequenceReader
    from trashpanda.export import export_checkpoint
    from trashpanda.prepare import prepare_splits
    from trashpanda.tokenizer import TinyWordLevelTokenizer
    from trashpanda.train import train

    root = tmp_path_factory.mktemp("bench")
    train_files, val_files = [], []
    for name, offset in (("alpha", 0), ("beta", 7), ("gamma", 13), ("delta", 3), ("eps", 11)):
        t = root / f"{name}-train.jsonl"
        t.write_text(json.dumps({"text": " ".join(f"w{(i + offset) % 29}" for i in range(160))}) + "\n")
        v = root / f"{name}-val.jsonl"
        v.write_text(json.dumps({"text": " ".join(f"w{(i * 3 + offset) % 29}" for i in range(96))}) + "\n")
        train_files.append(t)
        val_files.append(v)
    result = prepare_splits(root / "prepared", train_path=train_files, validation_path=val_files, tokenizer=TinyWordLevelTokenizer(), context_length=32)
    data = result["train"].directory
    train(model_recipe("tiny", "llama"), SequenceReader(data, split="train"), tokenizer=TinyWordLevelTokenizer(), checkpoint_dir=root / "run")
    checkpoint = list_checkpoints(root / "run")[-1]
    export = export_checkpoint(checkpoint, root / "export", tokenizer=TinyWordLevelTokenizer())
    return root, data, checkpoint, export


@needs_torch
def test_checkpoint_and_export_score_identically(tiny_run):
    from trashpanda.bench.scoring import load_scorer

    _root, _data, checkpoint, export = tiny_run
    native = load_scorer(str(checkpoint))
    exported = load_scorer(f"hf:{export}")
    assert native.prefix_token == exported.prefix_token == 2
    requests = [("w1 w2 w3", " w4"), ("", "w5 w6 w7"), ("w0", " w1 w2")]
    for a, b in zip(native.loglikelihood(requests), exported.loglikelihood(requests)):
        assert a.logprob == pytest.approx(b.logprob, abs=1e-4)
        assert a.tokens == b.tokens and a.greedy == b.greedy
    text = " ".join(f"w{i % 29}" for i in range(100))  # longer than the 32-token window
    (nll_a, n_a), = native.text_nll([text])
    (nll_b, n_b), = exported.text_nll([text])
    assert n_a == n_b == 100
    assert nll_a == pytest.approx(nll_b, rel=1e-5)


@needs_torch
def test_batched_scoring_matches_one_at_a_time(tiny_run):
    from trashpanda.bench.scoring import load_scorer

    _root, _data, checkpoint, _export = tiny_run
    scorer = load_scorer(str(checkpoint), batch_size=8)
    requests = [("w1 " * k, " w2 w3" * (1 + k % 3)) for k in range(1, 12)]
    batched = scorer.loglikelihood(requests)
    scorer.batch_size = 1
    single = scorer.loglikelihood(requests)
    for a, b in zip(batched, single):
        assert a.logprob == pytest.approx(b.logprob, abs=1e-4)


@needs_torch
def test_multiple_choice_task_records(tiny_run):
    from trashpanda.bench.runner import aggregate
    from trashpanda.bench.scoring import load_scorer
    from trashpanda.bench.tasks import MultipleChoice

    class Toy(MultipleChoice):
        name = "toy"

        def examples(self):
            return [(f"toy-{i}", "w1 w2 w3", [" w4", " w9 w9", " w17"], i % 3, f"g{i % 6}") for i in range(30)]

    _root, _data, checkpoint, _export = tiny_run
    task = Toy()
    records = task.run(load_scorer(str(checkpoint)))
    assert len(records) == 30
    assert {"acc", "acc_norm", "acc_centered", "bits_correct", "bytes_correct", "margin"} <= set(records[0])
    metrics = aggregate(task, records)
    assert 0 <= metrics["acc"]["value"] <= 1 and metrics["bpb_correct"]["value"] > 0
    assert metrics["acc"]["clusters"] == 6


@needs_torch
def test_run_compare_noise_and_table(tiny_run):
    from trashpanda.bench import runner

    root, data, checkpoint, export = tiny_run
    a = runner.run(str(checkpoint), ["quick", "heldout-bpb"], root / "res-a", limit=24, options={"data": data})
    runner.run(f"hf:{export}", ["quick", "heldout-bpb"], root / "res-b", limit=24, options={"data": data})
    assert a["tasks"]["heldout-bpb"]["source"]["sources"] == 5
    assert len(a["tasks"]["heldout-bpb"]["by_cluster"]) == 5
    assert a["tasks"]["code-pairs"]["items"] == 24
    assert (root / "res-a" / "items" / "code-pairs.jsonl").is_file()
    comparison = runner.compare(root / "res-a", root / "res-b")
    for task in comparison["tasks"].values():
        for row in task["metrics"].values():
            assert row["difference"]["value"] == pytest.approx(0.0, abs=1e-4)
            assert row["verdict"] == "within noise"
    table = runner.noise([root / "res-a", root / "res-b"])
    assert table["heldout-bpb/bpb"]["sd"] == pytest.approx(0.0, abs=1e-4)
    md = runner.table([root / "res-a", root / "res-b"])
    assert "| heldout-bpb | bpb ↓ |" in md
    assert "B − A" in runner.comparison_table(comparison)


@needs_torch
def test_cli_bench_run(tiny_run, tmp_path):
    from trashpanda.cli import main

    _root, data, checkpoint, _export = tiny_run
    code = main(["bench", "run", "--model", str(checkpoint.parent), "--tasks", "code-pairs,heldout-bpb", "--data", str(data), "--limit", "12", "--output", str(tmp_path / "out")])
    assert code == 0
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["schema"] == "trashpanda.bench.result/1"
    assert result["model"]["kind"] == "trashpanda-checkpoint" and len(result["model"]["sha256"]) == 64


FAKE_ROWS = {
    "Rowan/hellaswag": [{"ind": 4, "activity_label": "Removing ice", "ctx_a": "w1 w2 w3.", "ctx_b": "then", "endings": ["w4 w5", "w6 [title] w7", "w8", "w9 w10"], "label": "3"}],
    "allenai/ai2_arc": [{"id": "Mercury_1", "question": "w1 w2?", "choices": {"text": ["w3", "w4", "w5", "w6"], "label": ["A", "B", "C", "D"]}, "answerKey": "B"},
                        {"id": "NYSEDREGENTS_2", "question": "w7?", "choices": {"text": ["w8", "w9", "w10"], "label": ["1", "2", "3"]}, "answerKey": "3"}],
    "allenai/sciq": [{"question": "w1?", "distractor1": "w2", "distractor2": "w3", "distractor3": "w4", "correct_answer": "w5", "support": "w6 w7."}],
    "allenai/openbookqa": [{"id": "7-980", "question_stem": "w1 w2", "choices": {"text": ["w3", "w4", "w5", "w6"], "label": ["A", "B", "C", "D"]}, "answerKey": "D"}],
    "EleutherAI/lambada_openai": [{"text": "w1 w2 w3 w4 w5"}, {"text": "w6 w7 w8"}],
    "nyu-mll/blimp": [{"sentence_good": "w1 w2 w3.", "sentence_bad": "w1 w3 w2.", "pair_id": 0}, {"sentence_good": "w4 w5.", "sentence_bad": "w5 w4.", "pair_id": 1}],
}


@needs_torch
def test_public_dataset_tasks_parse_real_row_shapes(tiny_run, monkeypatch):
    from trashpanda.bench import tasks
    from trashpanda.bench.runner import aggregate
    from trashpanda.bench.scoring import load_scorer

    def fake_load(repo, config, split, *, limit, record):
        record.update({"dataset": repo, "config": config, "split": split, "revision": "fake", "rows": len(FAKE_ROWS[repo])})
        return FAKE_ROWS[repo]

    monkeypatch.setattr(tasks, "load_hf", fake_load)
    monkeypatch.setattr(tasks, "BLIMP_CONFIGS", ["adjunct_island", "wh_island"])
    import datasets
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda *_a, **_k: (_ for _ in ()).throw(OSError("offline")))
    _root, _data, checkpoint, _export = tiny_run
    scorer = load_scorer(str(checkpoint))
    expected = {"hellaswag": 1, "arc-easy": 2, "arc-challenge": 2, "sciq": 1, "openbookqa": 1, "lambada": 2, "blimp": 4}
    for name, count in expected.items():
        task = tasks.TASKS[name]()
        records = task.run(scorer)
        assert len(records) == count, name
        metrics = aggregate(task, records)
        assert task.primary in metrics, name
        assert task.source["revision"], name
    hs = tasks.HellaSwag().examples()[0]
    assert hs[3] == 3 and "[title]" not in hs[2][1] and hs[1].startswith("Removing ice: w1 w2 w3. Then")
    arc = tasks.ArcEasy().examples()
    assert [a[3] for a in arc] == [1, 2]


@needs_torch
def test_heldout_drops_sources_the_model_trained_on(tiny_run, tmp_path):
    from trashpanda.bench.scoring import load_scorer
    from trashpanda.bench.tasks import HeldoutBpb

    _root, data, checkpoint, _export = tiny_run
    from pathlib import Path

    manifest = json.loads((Path(data) / "manifest.json").read_text())
    held_out = sorted(manifest["splits"]["validation"]["source_target_counts"])
    fake_train = tmp_path / "trained"
    fake_train.mkdir()
    # A model whose training set held the first validation source.
    seen = held_out[0]
    (fake_train / "manifest.json").write_text(json.dumps({"splits": {"train": {"source_target_counts": {seen: 10}}}}))
    task = HeldoutBpb(limit=8, data=data, exclude_from=fake_train)
    records = task.run(load_scorer(str(checkpoint)))
    assert task.source["excluded_seen_in_training"] == [held_out[0]]
    assert held_out[0] not in {r["cluster"] for r in records}
    assert len({r["cluster"] for r in records}) == len(held_out) - 1


def test_seen_source_matching_keeps_dataset_selections_apart():
    from trashpanda.bench.tasks import _base

    assert _base("github:apache/kafka@abc") == _base("github:apache/kafka@def")
    assert _base("hf:HuggingFaceFW/fineweb-edu/sample-10BT@rev:train") != _base("hf:HuggingFaceFW/fineweb-edu/sample-10BT@rev:validation")


def test_code_pairs_cover_24_kinds_and_python_bugs_are_real():
    import ast
    pairs = code_pairs.generate(30)
    assert len({p.kind for p in pairs}) == len(code_pairs.GENERATORS) == 24
    for p in pairs:
        if p.language == "python":
            ast.parse(p.good)                      # every correct snippet is valid Python
    for kind in ("python_missing_colon", "python_assign_in_condition"):
        for p in (q for q in pairs if q.kind == kind):
            with pytest.raises(SyntaxError):
                ast.parse(p.bad)                   # and these bugs really don't parse
    # The first 12 kinds are unchanged, so earlier results stay comparable item by item.
    old = code_pairs.generate(5, kinds=["java_loop_bound", "python_range_bound"])
    assert old[0].id == "java_loop_bound-0001" and old[-1].kind == "python_range_bound"


def test_noise_threshold_is_for_two_single_runs():
    from trashpanda import cli
    assert abs(cli.NOISE_K - 2.7719) < 1e-3
    args = cli.build_parser().parse_args(["bench", "compare", "a", "b", "--noise", "n.json"])
    assert args.noise_k == cli.NOISE_K
    assert cli.build_parser().parse_args(["bench", "compare", "a", "b", "--noise-k", "2"]).noise_k == 2.0
