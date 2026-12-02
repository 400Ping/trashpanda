"""Run tasks, aggregate with intervals, compare, and report.

A result is a folder:

    OUT/result.json         model identity, settings, per-task metrics with intervals
    OUT/items/<task>.jsonl  every scored item (so comparisons can be paired later)

Comparisons read two result folders and pair items by id. Noise reads several
folders of the same configuration (different seeds or the last checkpoints of
one run) and reports how much each metric wobbles: the floor below which a
difference between two models is not a result.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Sequence

from . import stats
from .tasks import TASKS, resolve

SCHEMA = "trashpanda.bench.result/1"


MIN_CLUSTERS = 5  # fewer clusters than this: resample items, not clusters


def _clusters(records: list[dict]) -> list | None:
    """Cluster ids when items come in related groups (Miller 2024); None when
    every item is its own cluster or there are too few clusters to resample."""
    clusters = [r["cluster"] for r in records]
    distinct = len(set(clusters))
    if distinct == len(clusters) or distinct < MIN_CLUSTERS:
        return None
    return clusters


def _bounded(metric: dict, values: list[float]) -> dict:
    if metric.get("ci") and values and all(v in (0.0, 1.0) for v in values):
        metric["ci"] = [max(0.0, metric["ci"][0]), min(1.0, metric["ci"][1])]
    return metric


def aggregate(task: Any, records: list[dict]) -> dict[str, dict]:
    metrics: dict[str, dict] = {}
    clusters = _clusters(records)
    for metric, (num, den) in task.ratio_metrics.items():
        est = stats.ratio_estimate([r[num] for r in records], [r[den] for r in records], clusters)
        metrics[metric] = {**est.to_dict(), "higher_is_better": task.higher_is_better[metric]}
    for metric in task.mean_metrics():
        values = [r[metric] for r in records if metric in r]
        if not values:
            continue
        est = stats.mean_estimate(values, clusters)
        metrics[metric] = _bounded({**est.to_dict(), "higher_is_better": task.higher_is_better[metric]}, values)
    return metrics


def breakdown(task: Any, records: list[dict], metric: str | None = None) -> dict[str, dict]:
    """Primary metric per cluster (per source, per bug kind, per phenomenon)."""
    metric = metric or task.primary
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(str(r["cluster"]), []).append(r)
    if len(groups) > 200 or len(groups) == len(records):
        return {}
    out = {}
    for name, rows in sorted(groups.items()):
        if metric in task.ratio_metrics:
            num, den = task.ratio_metrics[metric]
            est = stats.ratio_estimate([r[num] for r in rows], [r[den] for r in rows], resamples=300)
        else:
            est = stats.mean_estimate([r[metric] for r in rows])
        out[name] = est.to_dict()
    return out


def run(model_spec: str, task_names: Sequence[str], output: Path, *, device: str = "cpu", limit: int | None = None,
        batch_size: int = 32, options: dict | None = None) -> dict:
    from .scoring import load_scorer

    output.mkdir(parents=True, exist_ok=True)
    (output / "items").mkdir(exist_ok=True)
    started = time.time()
    scorer = load_scorer(model_spec, device=device, batch_size=batch_size)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model": scorer.identity,
        "settings": {"device": device, "limit": limit, "batch_size": batch_size, "options": {k: str(v) for k, v in (options or {}).items()}},
        "software": _software(),
        "tasks": {},
    }
    for name in resolve(task_names):
        task = TASKS[name](limit=limit, **(options or {}))
        t0 = time.time()
        try:
            records = task.run(scorer)
        except Exception as exc:  # one broken download should not sink the run
            print(f"  {name}: skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
            result["tasks"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        with (output / "items" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        metrics = aggregate(task, records)
        result["tasks"][name] = {
            "description": task.description,
            "primary": task.primary,
            "source": task.source,
            "items": len(records),
            "seconds": round(time.time() - t0, 1),
            "metrics": metrics,
            "by_cluster": breakdown(task, records),
        }
        print(f"  {name:14s} {_fmt(metrics.get(task.primary))}  ({len(records)} items, {time.time() - t0:.0f}s)", file=sys.stderr)
    result["seconds"] = round(time.time() - started, 1)
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _software() -> dict:
    out = {"python": platform.python_version()}
    for module in ("torch", "transformers", "datasets"):
        try:
            out[module] = __import__(module).__version__
        except Exception:
            pass
    try:
        from .. import __version__

        out["trashpanda"] = __version__
    except Exception:
        pass
    return out


def _fmt(metric: dict | None) -> str:
    if not metric:
        return "n/a"
    value, ci = metric["value"], metric.get("ci")
    if ci:
        return f"{value:.4f} ({ci[0]:.4f}–{ci[1]:.4f})"
    return f"{value:.4f}"


def load_result(path: Path) -> dict:
    return json.loads((Path(path) / "result.json").read_text(encoding="utf-8"))


def load_items(path: Path, task: str) -> dict[str, dict]:
    items = {}
    file = Path(path) / "items" / f"{task}.jsonl"
    if not file.is_file():
        return items
    for line in file.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        items[record["id"]] = record
    return items


def compare(a_path: Path, b_path: Path, *, noise: dict | None = None) -> dict:
    """B versus A on the items both scored. ``noise`` maps "task/metric" to a
    noise-floor SD (from :func:`noise`); differences smaller than that are
    reported as within noise even when the interval excludes zero."""
    a, b = load_result(a_path), load_result(b_path)
    out = {"a": a["model"], "b": b["model"], "tasks": {}}
    for name in sorted(set(a["tasks"]) & set(b["tasks"])):
        if "error" in a["tasks"][name] or "error" in b["tasks"][name]:
            continue
        task = TASKS[name]()
        items_a, items_b = load_items(a_path, name), load_items(b_path, name)
        shared = sorted(set(items_a) & set(items_b))
        if not shared:
            continue
        clusters = _clusters([items_a[i] for i in shared])
        rows = {}
        for metric, (num, den) in task.ratio_metrics.items():
            floor = (noise or {}).get(f"{name}/{metric}", 0.0)
            c = stats.paired_ratio_difference([items_a[i][num] for i in shared], [items_a[i][den] for i in shared],
                                              [items_b[i][num] for i in shared], [items_b[i][den] for i in shared],
                                              clusters=clusters, metric=metric,
                                              higher_is_better=task.higher_is_better[metric], min_effect=floor)
            rows[metric] = c.to_dict()
        for metric in task.mean_metrics():
            if metric not in items_a[shared[0]]:
                continue
            floor = (noise or {}).get(f"{name}/{metric}", 0.0)
            c = stats.paired_difference([items_a[i][metric] for i in shared], [items_b[i][metric] for i in shared],
                                        clusters=clusters, metric=metric,
                                        higher_is_better=task.higher_is_better[metric], min_effect=floor)
            rows[metric] = c.to_dict()
        out["tasks"][name] = {"items": len(shared), "primary": task.primary, "metrics": rows}
    return out


def noise(paths: Sequence[Path]) -> dict:
    """Spread of each metric across results of ONE configuration: different
    training seeds (the real noise floor) or the last few checkpoints of one
    run (Heineman et al. 2025's checkpoint noise)."""
    results = [load_result(p) for p in paths]
    out: dict[str, dict] = {}
    names = set.intersection(*(set(r["tasks"]) for r in results))
    for name in sorted(names):
        for metric in sorted(set.intersection(*(set(r["tasks"][name].get("metrics", {})) for r in results))):
            values = [r["tasks"][name]["metrics"][metric]["value"] for r in results]
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
            out[f"{name}/{metric}"] = {"values": values, "mean": mean, "sd": sd, "relative_sd": sd / abs(mean) if sd is not None and mean else None}
    return out


def snr(final_paths: Sequence[Path], noise_table: dict) -> dict:
    """Signal-to-noise per metric: spread across different models' final
    results divided by the checkpoint/seed noise of one model."""
    finals = [load_result(p) for p in final_paths]
    out = {}
    for key, n in noise_table.items():
        task, metric = key.split("/", 1)
        values = [r["tasks"].get(task, {}).get("metrics", {}).get(metric, {}).get("value") for r in finals]
        values = [v for v in values if v is not None]
        if len(values) < 2 or not n.get("relative_sd"):
            continue
        mean = sum(values) / len(values)
        signal = (max(values) - min(values)) / abs(mean) if mean else None
        out[key] = {"signal": signal, "noise": n["relative_sd"], "snr": signal / n["relative_sd"] if signal is not None else None}
    return out


def table(paths: Sequence[Path], *, metric_choice: str = "primary", tasks: Sequence[str] | None = None) -> str:
    """Markdown table: one row per task/metric, one column per result (optionally only `tasks`)."""
    results = [load_result(p) for p in paths]
    labels = [_label(r["model"], p) for r, p in zip(results, paths)]
    lines = ["| task | metric | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    names = []
    for r in results:
        for name in r["tasks"]:
            if name not in names and (tasks is None or name in tasks):
                names.append(name)
    for name in names:
        task = TASKS[name]()
        metrics = [task.primary] if metric_choice == "primary" else list(task.higher_is_better)
        for metric in metrics:
            cells = []
            for r in results:
                m = r["tasks"].get(name, {}).get("metrics", {}).get(metric)
                cells.append(_cell(m) if m else ("error" if "error" in r["tasks"].get(name, {}) else ""))
            arrow = "↑" if task.higher_is_better.get(metric, True) else "↓"
            lines.append(f"| {name} | {metric} {arrow} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_table(comparison: dict) -> str:
    lines = ["| task | metric | A | B | B − A (95% CI) | verdict |", "|---|---|---|---|---|---|"]
    for name, task in comparison["tasks"].items():
        for metric, row in task["metrics"].items():
            d = row["difference"]
            ci = f"{d['value']:+.4f} ({d['ci'][0]:+.4f} to {d['ci'][1]:+.4f})" if d.get("ci") else f"{d['value']:+.4f}"
            mark = "**" if metric == task["primary"] else ""
            lines.append(f"| {name} | {mark}{metric}{mark} | {row['a']:.4f} | {row['b']:.4f} | {ci} | {row['verdict']} |")
    return "\n".join(lines)


def _cell(metric: dict) -> str:
    if metric.get("ci"):
        half = (metric["ci"][1] - metric["ci"][0]) / 2
        return f"{metric['value']:.3f} ± {half:.3f}"
    return f"{metric['value']:.3f}"


def _label(model: dict, path: Path) -> str:
    if model.get("kind") == "huggingface":
        return str(model.get("name"))
    step = model.get("update_step")
    return f"{Path(path).name}" + (f" @{step}" if step else "")
