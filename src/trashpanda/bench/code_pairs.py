"""Code minimal pairs: does the model prefer correct code over a one-token bug?

Like BLiMP for grammar (Warstadt et al. 2020), each item is two snippets that
differ in one small place; the model "passes" when it gives the correct one a
higher probability. Small models that cannot yet write a fix can still show
whether they have learned what correct code looks like, and the score moves
smoothly as training goes on.

Snippets are generated from templates with randomly drawn identifiers and
constants (seeded), so they are not in any training set verbatim. Each pair
keeps the two versions close in length so the comparison is not just "shorter
is likelier".
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable

NOUNS = ["value", "item", "count", "total", "index", "record", "entry", "node", "token", "price", "weight", "score",
         "buffer", "offset", "limit", "size", "width", "height", "name", "key", "line", "row", "column", "port", "host",
         "user", "order", "event", "file", "path", "task", "result", "message", "request", "response", "session"]
VERBS = ["compute", "find", "count", "collect", "parse", "load", "build", "check", "update", "merge", "filter", "resolve"]
CLASSES = ["Order", "Invoice", "Session", "Request", "Record", "Node", "Account", "Message", "Ticket", "Shipment", "Sensor", "Report"]


@dataclass(frozen=True)
class Pair:
    id: str
    kind: str
    language: str
    good: str
    bad: str


def _camel(words: list[str]) -> str:
    return words[0] + "".join(w.capitalize() for w in words[1:])


def _ident(rng: random.Random, n: int = 2) -> str:
    return _camel(rng.sample(NOUNS, n))


def _distinct(rng: random.Random, k: int) -> list[str]:
    seen: list[str] = []
    while len(seen) < k:
        name = _ident(rng, rng.choice([1, 2]))
        if name not in seen:
            seen.append(name)
    return seen


# Each generator returns (good, bad). The bug is one realistic slip.

def java_loop_bound(rng):
    arr, acc, i = _distinct(rng, 2) + ["i"]
    method = _camel([rng.choice(VERBS), rng.choice(NOUNS)])
    body = "int {acc} = 0;\n        for (int {i} = 0; {i} {op} {arr}.length; {i}++) {{\n            {acc} += {arr}[{i}];\n        }}\n        return {acc};"
    head = f"    public static int {method}(int[] {arr}) {{\n        "
    good = head + body.format(acc=acc, i=i, arr=arr, op="<") + "\n    }\n"
    bad = head + body.format(acc=acc, i=i, arr=arr, op="<=") + "\n    }\n"
    return good, bad


def java_undeclared_variable(rng):
    declared, other, param = _distinct(rng, 3)
    method = _camel([rng.choice(VERBS), rng.choice(NOUNS)])
    template = "    public int {m}(int {p}) {{\n        int {d} = {p} * {k};\n        if ({d} > {lim}) {{\n            {d} = {lim};\n        }}\n        return {r};\n    }}\n"
    k, lim = rng.randint(2, 9), rng.choice([10, 100, 255, 1000])
    good = template.format(m=method, p=param, d=declared, k=k, lim=lim, r=declared)
    bad = template.format(m=method, p=param, d=declared, k=k, lim=lim, r=other)
    return good, bad


def java_type_mismatch(rng):
    name = _ident(rng)
    text = rng.choice(["ready", "pending", "closed", "unknown", "default"])
    template = "        {t} {n} = \"{v}\";\n        System.out.println({n});\n"
    return template.format(t="String", n=name, v=text), template.format(t="int", n=name, v=text)


def java_array_vs_list_length(rng):
    name = _ident(rng)
    cls = rng.choice(CLASSES)
    template = "        List<{c}> {n} = new ArrayList<>();\n        load({n});\n        int count = {n}.{acc};\n"
    return template.format(c=cls, n=name, acc="size()"), template.format(c=cls, n=name, acc="length")


def java_missing_return(rng):
    flag = _ident(rng)
    method = _camel(["is", rng.choice(NOUNS).capitalize()])
    good = f"    public boolean {method}() {{\n        return this.{flag} != null;\n    }}\n"
    bad = f"    public boolean {method}() {{\n        this.{flag} != null;\n    }}\n"
    return good, bad


def java_string_equals(rng):
    a, b = _distinct(rng, 2)
    template = "        if ({a}{op}) {{\n            return true;\n        }}\n"
    return template.format(a=a, op=f".equals({b})"), template.format(a=a, op=f" == {b}")


def java_null_check_order(rng):
    obj = _ident(rng)
    field = rng.choice(NOUNS)
    good = f"        if ({obj} != null && {obj}.{field} > 0) {{\n            process({obj});\n        }}\n"
    bad = f"        if ({obj}.{field} > 0 && {obj} != null) {{\n            process({obj});\n        }}\n"
    return good, bad


def java_increment_direction(rng):
    arr, acc = _distinct(rng, 2)
    body = "        for (int i = {arr}.length - 1; i >= 0; i{step}) {{\n            {acc}.add({arr}[i]);\n        }}\n"
    return body.format(arr=arr, acc=acc, step="--"), body.format(arr=arr, acc=acc, step="++")


def python_range_bound(rng):
    xs, total = _distinct(rng, 2)
    fn = "_".join([rng.choice(VERBS), rng.choice(NOUNS)])
    template = "def {f}({xs}):\n    {t} = 0\n    for i in range({rng}):\n        {t} += {xs}[i]\n    return {t}\n"
    return template.format(f=fn, xs=xs, t=total, rng=f"len({xs})"), template.format(f=fn, xs=xs, t=total, rng=f"len({xs}) + 1")


def python_undefined_name(rng):
    a, b, c = _distinct(rng, 3)
    fn = "_".join([rng.choice(VERBS), rng.choice(NOUNS)])
    template = "def {f}({a}):\n    {b} = [x for x in {a} if x]\n    return {r}\n"
    return template.format(f=fn, a=a, b=b, r=b), template.format(f=fn, a=a, b=b, r=c)


def python_mutable_default(rng):
    fn = "_".join([rng.choice(VERBS), rng.choice(NOUNS)])
    arg = _ident(rng)
    good = f"def {fn}({arg}, seen=None):\n    if seen is None:\n        seen = []\n    seen.append({arg})\n    return seen\n"
    bad = f"def {fn}({arg}, seen=[]):\n    if seen is None:\n        seen = []\n    seen.append({arg})\n    return seen\n"
    return good, bad


def python_missing_self(rng):
    field = rng.choice(NOUNS)
    cls = rng.choice(CLASSES)
    template = "class {c}:\n    def __init__(self, {f}):\n        self.{f} = {f}\n\n    def get_{f}({arg}):\n        return self.{f}\n"
    return template.format(c=cls, f=field, arg="self"), template.format(c=cls, f=field, arg="")


GENERATORS: dict[str, tuple[str, Callable]] = {
    "java_loop_bound": ("java", java_loop_bound),
    "java_undeclared_variable": ("java", java_undeclared_variable),
    "java_type_mismatch": ("java", java_type_mismatch),
    "java_list_size": ("java", java_array_vs_list_length),
    "java_missing_return": ("java", java_missing_return),
    "java_string_equals": ("java", java_string_equals),
    "java_null_check_order": ("java", java_null_check_order),
    "java_loop_direction": ("java", java_increment_direction),
    "python_range_bound": ("python", python_range_bound),
    "python_undefined_name": ("python", python_undefined_name),
    "python_mutable_default": ("python", python_mutable_default),
    "python_missing_self": ("python", python_missing_self),
}


def generate(per_kind: int = 200, *, seed: int = 2026, kinds: list[str] | None = None) -> list[Pair]:
    """Deterministic: the same seed always yields the same pairs and ids."""
    pairs: list[Pair] = []
    for kind in kinds or list(GENERATORS):
        language, fn = GENERATORS[kind]
        rng = random.Random(f"{seed}:{kind}")
        seen: set[str] = set()
        attempts = 0
        while len([p for p in pairs if p.kind == kind]) < per_kind and attempts < per_kind * 20:
            attempts += 1
            good, bad = fn(rng)
            if good == bad or good in seen:
                continue
            seen.add(good)
            pairs.append(Pair(f"{kind}-{len(seen):04d}", kind, language, good, bad))
    return pairs
