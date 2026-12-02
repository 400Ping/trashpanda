"""The model card that scripts/publish_export.py builds (no network, no upload)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _publish():
    spec = importlib.util.spec_from_file_location("publish_export", ROOT / "scripts" / "publish_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export(tmp_path: Path) -> Path:
    export = tmp_path / "export"
    export.mkdir()
    (export / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 2,
        "hidden_size": 8, "num_attention_heads": 2, "max_position_embeddings": 64, "vocab_size": 16}))
    save_file({"w": torch.zeros(4, 8), "b": torch.zeros(8)}, str(export / "model.safetensors"))
    return export


def _bench(folder: Path, name: str, acc: float, bpb: float) -> Path:
    folder.mkdir(parents=True)
    result = {"model": {"kind": "huggingface", "name": name}, "tasks": {
        "code-pairs": {"metrics": {"acc": {"value": acc, "ci": [acc - 0.01, acc + 0.01]}}},
        "heldout-bpb": {"metrics": {"bpb": {"value": bpb}}}}}
    (folder / "result.json").write_text(json.dumps(result))
    return folder


def test_default_card_is_unchanged_in_shape(tmp_path):
    card = _publish().model_card(_export(tmp_path), "org/tiny", "apache-2.0", [], None, None)
    assert card.startswith("---\nlicense: apache-2.0\n")
    assert '"The water cycle"' in card
    assert "| Parameters | 40 |" in card
    assert "## Benchmarks" not in card


def test_card_with_about_prompt_tags_and_bench(tmp_path):
    publish = _publish()
    mine = _bench(tmp_path / "bench" / "mine", "mine", 0.9, 0.7)
    other = _bench(tmp_path / "bench" / "other", "other", 0.8, 0.9)
    bench = publish.bench_section([mine, other], tasks=["code-pairs"])
    card = publish.model_card(_export(tmp_path), "org/code", "apache-2.0", [], None, None,
                              about="Trained on Java.\n", prompt="/** Returns the number of", bench=bench, tags=["code"])
    assert "- base-model\n- code\n---" in card
    assert "Trained on Java.\n\n| | |" in card
    assert 'tok("/** Returns the number of"' in card
    assert "| task | metric | mine | other |" in card
    assert "| code-pairs | acc ↑ | 0.900 ± 0.010 | 0.800 ± 0.010 |" in card
    assert "heldout-bpb" not in card  # filtered out by tasks
