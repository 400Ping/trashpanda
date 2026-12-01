"""Benchmark tasks. Each task turns a dataset into per-item records.

A record is one scored item: ``{"id", "cluster", ...metric values...}``. The
runner aggregates records into estimates with intervals, and comparisons pair
records by ``id`` across two result folders. Keeping every item makes paired
comparisons possible later without re-running anything.

Task families (see docs/bench.md for why each is here):

* heldout-bpb  bits per byte on our own held-out data, per source (Paloma style)
* code-pairs   correct vs buggy code minimal pairs (generated, never seen)
* blimp        English grammar minimal pairs (Warstadt et al. 2020)
* hellaswag, arc-easy, arc-challenge, sciq, openbookqa
               multiple choice, cloze form (OLMES), with continuous metrics
* lambada      last-word prediction
* probes       a few generations graded by pattern (the bug-fix prompts)
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Any, Iterable

from .scoring import LN2, Scorer
from . import code_pairs


class Task:
    name: str = ""
    description: str = ""
    primary: str = ""            # the metric to look at first
    higher_is_better: dict[str, bool] = {}
    ratio_metrics: dict[str, tuple[str, str]] = {}  # metric -> (numerator field, denominator field)

    def __init__(self, limit: int | None = None, **options: Any):
        self.limit = limit
        self.options = options
        self.source: dict[str, Any] = {}

    def run(self, scorer: Scorer) -> list[dict]:
        raise NotImplementedError

    def mean_metrics(self) -> list[str]:
        return [m for m in self.higher_is_better if m not in self.ratio_metrics]


# --------------------------------------------------------------------- datasets

def load_hf(repo: str, config: str | None, split: str, *, limit: int | None, record: dict) -> list[dict]:
    """Load a Hugging Face dataset pinned to the commit it resolves to now, and
    record that commit so the result says exactly what was scored."""
    import datasets

    revision = None
    try:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(repo).sha
    except Exception:
        revision = None  # offline: use whatever is cached
    ds = datasets.load_dataset(repo, config, split=split, revision=revision)
    record.update({"dataset": repo, "config": config, "split": split, "revision": revision or "cached", "rows": len(ds)})
    rows = list(ds)
    if limit is not None:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------- multiple choice

class MultipleChoice(Task):
    """Cloze formulation: score each answer as a continuation of the question.

    Metrics per item:
      acc          argmax of summed log-probability
      acc_norm     argmax of log-probability per byte of the answer (OLMES "char")
      bpb_correct  bits per byte of the correct answer: continuous, and the
                   metric that predicts larger-scale results best at small scale
                   (DataDecide; Heineman et al. 2025)
      margin       log-prob per byte of the correct answer minus the best wrong one
    """

    primary = "bpb_correct"
    higher_is_better = {"acc": True, "acc_norm": True, "acc_centered": True, "bpb_correct": False, "margin": True}
    ratio_metrics = {"bpb_correct": ("bits_correct", "bytes_correct")}

    def examples(self) -> list[tuple[str, str, list[str], int, str]]:
        """(id, context, choices, gold index, cluster)."""
        raise NotImplementedError

    def run(self, scorer: Scorer) -> list[dict]:
        examples = self.examples()
        requests, index = [], []
        for ex_id, context, choices, _gold, _cluster in examples:
            for choice in choices:
                requests.append((context, choice))
                index.append(ex_id)
        scores = scorer.loglikelihood(requests)
        by_example: dict[str, list] = defaultdict(list)
        for ex_id, score in zip(index, scores):
            by_example[ex_id].append(score)
        records = []
        for ex_id, _context, choices, gold, cluster in examples:
            got = by_example[ex_id]
            raw = [s.logprob for s in got]
            per_byte = [s.logprob / max(1, len(ch.encode("utf-8"))) for s, ch in zip(got, choices)]
            chance = 1.0 / len(choices)
            acc = float(max(range(len(raw)), key=raw.__getitem__) == gold)
            bytes_correct = len(choices[gold].encode("utf-8"))
            bits_correct = -raw[gold] / LN2
            wrong = [v for i, v in enumerate(per_byte) if i != gold]
            records.append({
                "id": ex_id, "cluster": cluster,
                "acc": acc,
                "acc_norm": float(max(range(len(per_byte)), key=per_byte.__getitem__) == gold),
                "acc_centered": (acc - chance) / (1 - chance),
                "bits_correct": bits_correct, "bytes_correct": bytes_correct,
                "margin": per_byte[gold] - max(wrong) if wrong else 0.0,
            })
        return records


def _hellaswag_clean(text: str) -> str:
    # Same preprocessing as lm-evaluation-harness, so numbers are comparable.
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


class HellaSwag(MultipleChoice):
    name = "hellaswag"
    description = "commonsense sentence completion, 4 endings (validation, 10,042 items)"

    def examples(self):
        rows = load_hf("Rowan/hellaswag", None, "validation", limit=self.limit, record=self.source)
        out = []
        for i, row in enumerate(rows):
            context = _hellaswag_clean(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            choices = [" " + _hellaswag_clean(e) for e in row["endings"]]
            out.append((f"hellaswag-{row.get('ind', i)}", context, choices, int(row["label"]), row["activity_label"]))
        return out


class Arc(MultipleChoice):
    config = "ARC-Easy"

    def examples(self):
        rows = load_hf("allenai/ai2_arc", self.config, "test", limit=self.limit, record=self.source)
        out = []
        for row in rows:
            labels = list(row["choices"]["label"])
            if row["answerKey"] not in labels:
                continue
            choices = [" " + t for t in row["choices"]["text"]]
            out.append((row["id"], f"Question: {row['question']}\nAnswer:", choices, labels.index(row["answerKey"]), row["id"].split("_")[0]))
        return out


class ArcEasy(Arc):
    name = "arc-easy"
    description = "grade-school science, easy set (test, 2,376 items)"
    config = "ARC-Easy"


class ArcChallenge(Arc):
    name = "arc-challenge"
    description = "grade-school science, challenge set (test, 1,172 items)"
    config = "ARC-Challenge"


class SciQ(MultipleChoice):
    name = "sciq"
    description = "science questions with a support passage (test, 1,000 items)"

    def examples(self):
        rows = load_hf("allenai/sciq", None, "test", limit=self.limit, record=self.source)
        out = []
        for i, row in enumerate(rows):
            choices = [" " + row["distractor1"], " " + row["distractor2"], " " + row["distractor3"], " " + row["correct_answer"]]
            context = f"{row['support'].strip()}\nQuestion: {row['question']}\nAnswer:".lstrip()
            out.append((f"sciq-{i}", context, choices, 3, f"sciq-{i}"))
        return out


class OpenBookQA(MultipleChoice):
    name = "openbookqa"
    description = "elementary science facts (test, 500 items)"

    def examples(self):
        rows = load_hf("allenai/openbookqa", "main", "test", limit=self.limit, record=self.source)
        out = []
        for row in rows:
            labels = list(row["choices"]["label"])
            choices = [" " + t for t in row["choices"]["text"]]
            out.append((row["id"], row["question_stem"], choices, labels.index(row["answerKey"]), row["id"]))
        return out


# --------------------------------------------------------------------- minimal pairs

class MinimalPairs(Task):
    """The model passes an item when it prefers the good text to the bad one.

    acc     share of pairs where log P(good) > log P(bad)
    margin  mean of log P(good) - log P(bad), in nats: moves smoothly with
            training even while accuracy is flat
    """

    primary = "acc"
    higher_is_better = {"acc": True, "margin": True}

    def pairs(self) -> list[tuple[str, str, str, str]]:
        """(id, cluster, good, bad)."""
        raise NotImplementedError

    def run(self, scorer: Scorer) -> list[dict]:
        pairs = self.pairs()
        requests = []
        for _id, _cluster, good, bad in pairs:
            requests.extend([("", good), ("", bad)])
        scores = scorer.loglikelihood(requests)
        records = []
        for k, (pair_id, cluster, _good, _bad) in enumerate(pairs):
            lp_good, lp_bad = scores[2 * k].logprob, scores[2 * k + 1].logprob
            records.append({"id": pair_id, "cluster": cluster, "acc": float(lp_good > lp_bad), "margin": lp_good - lp_bad})
        return records


class CodePairs(MinimalPairs):
    name = "code-pairs"
    description = "correct vs one-bug code, 24 bug kinds in Java and Python (generated, 200 per kind)"

    def pairs(self):
        per_kind = self.options.get("per_kind") or (max(1, self.limit // len(code_pairs.GENERATORS)) if self.limit else 200)
        generated = code_pairs.generate(per_kind, seed=int(self.options.get("seed", 2026)))
        self.source.update({"dataset": "trashpanda code minimal pairs", "generator_seed": int(self.options.get("seed", 2026)), "per_kind": per_kind, "kinds": sorted(code_pairs.GENERATORS), "rows": len(generated)})
        return [(p.id, p.kind, p.good, p.bad) for p in generated]


BLIMP_CONFIGS = [
    "adjunct_island", "anaphor_gender_agreement", "anaphor_number_agreement", "animate_subject_passive", "animate_subject_trans",
    "causative", "complex_NP_island", "coordinate_structure_constraint_complex_left_branch", "coordinate_structure_constraint_object_extraction",
    "determiner_noun_agreement_1", "determiner_noun_agreement_2", "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
    "determiner_noun_agreement_with_adj_2", "determiner_noun_agreement_with_adj_irregular_1", "determiner_noun_agreement_with_adj_irregular_2",
    "determiner_noun_agreement_with_adjective_1", "distractor_agreement_relational_noun", "distractor_agreement_relative_clause", "drop_argument",
    "ellipsis_n_bar_1", "ellipsis_n_bar_2", "existential_there_object_raising", "existential_there_quantifiers_1", "existential_there_quantifiers_2",
    "existential_there_subject_raising", "expletive_it_object_raising", "inchoative", "intransitive", "irregular_past_participle_adjectives",
    "irregular_past_participle_verbs", "irregular_plural_subject_verb_agreement_1", "irregular_plural_subject_verb_agreement_2",
    "left_branch_island_echo_question", "left_branch_island_simple_question", "matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2",
    "only_npi_licensor_present", "only_npi_scope", "passive_1", "passive_2", "principle_A_c_command", "principle_A_case_1", "principle_A_case_2",
    "principle_A_domain_1", "principle_A_domain_2", "principle_A_domain_3", "principle_A_reconstruction", "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2", "sentential_negation_npi_licensor_present", "sentential_negation_npi_scope", "sentential_subject_island",
    "superlative_quantifiers_1", "superlative_quantifiers_2", "tough_vs_raising_1", "tough_vs_raising_2", "transitive", "wh_island",
    "wh_questions_object_gap", "wh_questions_subject_gap", "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap",
    "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap", "wh_vs_that_with_gap_long_distance",
]


class Blimp(MinimalPairs):
    name = "blimp"
    description = "English grammar minimal pairs, 67 phenomena (up to 1,000 each)"

    def pairs(self):
        per_config = self.options.get("per_kind") or (max(1, self.limit // len(BLIMP_CONFIGS)) if self.limit else None)
        try:
            import datasets

            configs = sorted(datasets.get_dataset_config_names("nyu-mll/blimp"))
        except Exception:
            configs = BLIMP_CONFIGS
        out, revisions, missing = [], set(), []
        for config in configs:
            record: dict = {}
            try:
                rows = load_hf("nyu-mll/blimp", config, "train", limit=per_config, record=record)
            except Exception:
                missing.append(config)
                continue
            revisions.add(record.get("revision"))
            for i, row in enumerate(rows):
                out.append((f"blimp-{config}-{row.get('pair_id', i)}", config, row["sentence_good"], row["sentence_bad"]))
        if not out:
            raise RuntimeError("no BLiMP configs could be loaded")
        self.source.update({"dataset": "nyu-mll/blimp", "split": "train", "revision": sorted(r for r in revisions if r)[:1] or None,
                            "configs": len(configs) - len(missing), "missing_configs": missing, "rows": len(out)})
        return out


# --------------------------------------------------------------------- lambada

class Lambada(Task):
    name = "lambada"
    description = "predict the last word of a passage (OpenAI version, test, 5,153 items)"
    primary = "acc"
    higher_is_better = {"acc": True, "bpb_target": False}
    ratio_metrics = {"bpb_target": ("bits_target", "bytes_target")}

    def run(self, scorer: Scorer) -> list[dict]:
        rows = load_hf("EleutherAI/lambada_openai", "default", "test", limit=self.limit, record=self.source)
        requests, ids = [], []
        for i, row in enumerate(rows):
            context, word = row["text"].rsplit(" ", 1)
            requests.append((context, " " + word))
            ids.append(i)
        scores = scorer.loglikelihood(requests)
        return [{"id": f"lambada-{i}", "cluster": f"lambada-{i}", "acc": float(s.greedy),
                 "bits_target": -s.logprob / LN2, "bytes_target": len(req[1].encode("utf-8"))}
                for i, s, req in zip(ids, scores, requests)]


# --------------------------------------------------------------------- held-out bits per byte

class HeldoutBpb(Task):
    """Bits per byte on a prepared dataset's validation split, per source.

    The dataset manifest records which source (an Apache repo at a commit, or
    a FineWeb sample) every token came from, so we can report fit per source
    and a macro average over sources (Paloma style). Sequences are decoded to
    text and re-scored by each model's own tokenizer, so models with different
    tokenizers are compared in bits per UTF-8 byte.
    """

    name = "heldout-bpb"
    description = "bits per byte on held-out sequences of a prepared dataset, per source"
    primary = "bpb"
    higher_is_better = {"bpb": False}
    ratio_metrics = {"bpb": ("bits", "bytes")}

    def run(self, scorer: Scorer) -> list[dict]:
        from ..data import SequenceReader

        data = self.options.get("data")
        if not data:
            raise ValueError("heldout-bpb needs --data (a prepared dataset folder)")
        reader = SequenceReader(Path(data), split=self.options.get("split", "validation"))
        tokenizer = _dataset_tokenizer(Path(data), reader)
        per_seq = int(reader.attribution.get("sequence_target_count", reader.training_tokens_per_sequence))
        ranges = reader.attribution.get("ranges", [])
        per_source = int(self.options.get("per_source") or (self.limit or 200))
        trained = _trained_sources(self.options.get("exclude_from"))
        chosen: dict[str, list[int]] = defaultdict(list)
        excluded: set[str] = set()
        for index in range(len(reader)):
            source = _majority_source(ranges, index * per_seq, (index + 1) * per_seq) or "unattributed"
            if _base(source) in trained:
                excluded.add(source)
                continue
            if len(chosen[source]) < per_source:
                chosen[source].append(index)
        if not chosen:
            raise ValueError("every held-out source was in the model's training data")
        items = [(source, idx) for source, idxs in sorted(chosen.items()) for idx in idxs]
        eos = getattr(tokenizer, "eos_token_id", 2)
        # A sequence can span documents. Split at EOS and score each piece from
        # a document start, so no tokenizer ever sees a literal "</s>".
        pieces, owners = [], []
        for k, (_source, idx) in enumerate(items):
            for segment in _split_ids([int(t) for t in reader.tokens(idx)], eos):
                text = tokenizer.decode(segment)
                if text.strip():
                    pieces.append(text)
                    owners.append(k)
        self.source.update({"dataset": str(Path(data).resolve()), "split": reader.split, "sources": len(chosen), "rows": len(items),
                            "excluded_seen_in_training": sorted(excluded),
                            "shard_sha256": [shard.get("sha256") for shard in reader.split_info["shards"]]})
        nlls = scorer.text_nll(pieces)
        bits = [0.0] * len(items)
        nbytes = [0] * len(items)
        for owner, text, (nll, _n) in zip(owners, pieces, nlls):
            bits[owner] += nll / LN2
            nbytes[owner] += len(text.encode("utf-8"))
        return [{"id": f"{source}#{idx}", "cluster": source, "bits": bits[k], "bytes": nbytes[k]}
                for k, (source, idx) in enumerate(items) if nbytes[k]]


def _split_ids(ids: list[int], eos: int) -> list[list[int]]:
    out, current = [], []
    for token in ids:
        if token == eos:
            if current:
                out.append(current)
            current = []
        else:
            current.append(token)
    if current:
        out.append(current)
    return out


def _base(source_id: str) -> str:
    """A repository counts as seen at any commit: github:apache/kafka@abc -> github:apache/kafka.
    Dataset samples keep their full id, which names the selection (train vs
    validation records), so FineWeb validation stays held out."""
    if source_id.startswith("github:"):
        return source_id.split("@", 1)[0]
    return source_id


def _trained_sources(dataset: Any) -> set[str]:
    """Sources in a prepared dataset's TRAIN split: the model trained on these,
    so they are not held out for it, whatever commit they were taken at."""
    if not dataset:
        return set()
    import json

    manifest = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
    counts = manifest.get("splits", {}).get("train", {}).get("source_target_counts", {})
    return {_base(source) for source in counts}


def _majority_source(ranges: list[dict], start: int, end: int) -> str | None:
    best, best_overlap = None, 0
    for item in ranges:
        overlap = min(end, int(item["end"])) - max(start, int(item["start"]))
        if overlap > best_overlap:
            best, best_overlap = str(item["source_id"]), overlap
    return best


def _dataset_tokenizer(path: Path, reader: Any) -> Any:
    from ..tokenizer import TinyWordLevelTokenizer, load_tokenizer

    if reader.vocab_size == 32:
        return TinyWordLevelTokenizer()
    return load_tokenizer(str(path / "tokenizer"), revision=reader.manifest.get("tokenizer", {}).get("revision", "project"), vocab_size=reader.vocab_size, local_files_only=True)


# --------------------------------------------------------------------- probes

PROBES = [
    {
        "id": "bugfix-rewrite",
        "prompt": "/**\n * Returns the sum of all elements in the array.\n */\npublic static int sum(int[] values) {\n    int total = 0;\n    for (int i = 0; i <= values.length; i++) {\n        total += values[i];\n    }\n    return total;\n}\n\n// The loop above reads past the end of the array. Corrected version:\npublic static int sum(int[] values) {\n    int total = 0;\n    for (int i = 0; i",
        "pass": r"^\s*<\s*values\.length\s*;",
    },
    {
        "id": "bugfix-hinted",
        "prompt": "/**\n * Returns the sum of all elements in the array.\n *\n * Note: an earlier version used i <= values.length, which threw\n * ArrayIndexOutOfBoundsException on the last iteration.\n */\npublic static int sum(int[] values) {\n    int total = 0;\n    for (int i = 0; i",
        "pass": r"^\s*<\s*values\.length\s*;",
    },
    {
        "id": "copy-identifier",
        "prompt": "public int countActive(List<Session> sessions) {\n    int activeCount = 0;\n    for (Session session : sessions) {\n        if (session.isActive()) {\n            activeCount++;\n        }\n    }\n    return",
        "pass": r"^\s*activeCount\s*;",
    },
    {
        "id": "python-return-name",
        "prompt": "def unique_names(people):\n    seen = set()\n    for person in people:\n        seen.add(person.name)\n    return",
        "pass": r"^\s*(sorted\()?seen\b",
    },
    {
        "id": "english-capital",
        "prompt": "The capital of France is",
        "pass": r"^\s*Paris\b",
    },
]


class Probes(Task):
    """A few greedy generations, each graded by a regular expression. Tiny n:
    read these as examples that pass or fail, not as a score."""

    name = "probes"
    description = "greedy completions graded by pattern (bug fixes, copying names)"
    primary = "pass"
    higher_is_better = {"pass": True}

    def run(self, scorer: Scorer) -> list[dict]:
        records = []
        self.source.update({"dataset": "trashpanda probes", "rows": len(PROBES)})
        for probe in PROBES:
            ids = [scorer.prefix_token] + scorer.encode(probe["prompt"])
            out = _greedy(scorer, ids, int(self.options.get("max_new_tokens", 24)))
            text = scorer.tokenizer.decode(out)
            records.append({"id": probe["id"], "cluster": probe["id"], "pass": float(bool(re.search(probe["pass"], text))), "completion": text})
        return records


def _greedy(scorer: Scorer, ids: list[int], max_new_tokens: int) -> list[int]:
    import torch

    generated = list(ids)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = torch.tensor([generated[-scorer.max_length:]], device=scorer.device)
            logits = scorer.model(input_ids=context).logits[0, -1]
            generated.append(int(logits.argmax().item()))
    return generated[len(ids):]


# --------------------------------------------------------------------- registry

TASKS: dict[str, type[Task]] = {cls.name: cls for cls in (HeldoutBpb, CodePairs, Blimp, HellaSwag, ArcEasy, ArcChallenge, SciQ, OpenBookQA, Lambada, Probes)}

# Suites: "quick" runs offline in minutes; "standard" downloads public sets.
SUITES = {
    "quick": ["code-pairs", "probes"],
    "standard": ["heldout-bpb", "code-pairs", "blimp", "hellaswag", "arc-easy", "arc-challenge", "sciq", "lambada", "probes"],
    "code": ["heldout-bpb", "code-pairs", "probes"],
    "english": ["blimp", "hellaswag", "arc-easy", "arc-challenge", "sciq", "openbookqa", "lambada"],
}


def resolve(names: Iterable[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        for task in SUITES.get(name, [name]):
            if task not in TASKS:
                raise ValueError(f"unknown task {task!r}; tasks: {', '.join(TASKS)}; suites: {', '.join(SUITES)}")
            if task not in out:
                out.append(task)
    return out
