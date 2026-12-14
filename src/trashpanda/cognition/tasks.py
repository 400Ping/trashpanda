"""Executable synthetic tasks and controlled English/Spanish grammar."""
from __future__ import annotations

import re

ENTITIES = tuple(f'e{i}' for i in range(8))
VALUES = tuple(f'v{i}' for i in range(8))
LABELS = tuple(f'l{i}' for i in range(8))
ANSWERS = ENTITIES + VALUES + ('unknown', 'stored')
FIELDS = ('pad', 'edge', 'set', 'copy', 'get', 'observe') + ENTITIES + VALUES + LABELS
FEATURES = len(FIELDS)

# Each task carries only requested operations and operands, never a resolved trace.
def execute(task: dict, lookup=None) -> tuple[str, list[str]]:
    family = task['family']
    if family == 'graph':
        node, states = task['start'], []
        for label in task['labels']:
            targets = [dst for src, edge, dst in task['edges'] if (src, edge) == (node, label)]
            if len(targets) != 1:
                raise ValueError('Graph path is not unique')
            node, = targets
            states.append(node)
        return node, states
    if family == 'variables':
        state, trace = {}, []
        for op, lhs, rhs in task['instructions']:
            state[lhs] = rhs if op == 'set' else state.get(rhs, 'unknown')
            trace.append(state[lhs])
        return state.get(task['target'], 'unknown'), trace
    if family == 'memory':
        if task['op'] == 'observe':
            return 'stored', []
        return (lookup(task['key']) if lookup else None) or 'unknown', []
    raise ValueError(f'Unknown task family: {family}')


def structured_rows(task: dict, capacity: int) -> list[tuple[int, ...]]:
    """Positional fields: op, left, operand, edge label, start/target, path label."""
    family = task['family']
    if family == 'graph':
        edges, labels = task['edges'], task['labels']
        if not labels or len(labels) > len(edges):
            raise ValueError('Invalid graph path length')
        rows = [('edge', src, dst, label, task['start'], labels[i] if i < len(labels) else 'pad')
                for i, (src, label, dst) in enumerate(edges)]
    elif family == 'variables':
        rows = [(op, lhs, rhs, 'pad', task['target'], 'pad') for op, lhs, rhs in task['instructions']]
    elif family == 'memory':
        rows = [(task['op'], task['key'], task.get('value', 'pad'), 'pad', 'pad', 'pad')]
    else:
        raise ValueError('Unknown task family')
    if not rows or len(rows) > capacity:
        raise ValueError('Task exceeds slot capacity')
    return [tuple(FIELDS.index(field) for field in row) for row in rows]


TEMPLATES = {
    'en': (('graph from {start} follow {path} edges {edges}', 'variables find {target} after {steps}',
            'recall key {key}', 'observe key {key} value {value}'),
           ('edges {edges} from {start} follow {path}', 'after {steps} find {target}',
            'key {key} recall', 'value {value} observe key {key}')),
    'es': (('grafo desde {start} sigue {path} arcos {edges}', 'variables busca {target} tras {steps}',
            'recuerda clave {key}', 'observa clave {key} valor {value}'),
           ('arcos {edges} desde {start} sigue {path}', 'tras {steps} busca {target}',
            'clave {key} recuerda', 'valor {value} observa clave {key}')),
}


def render(task: dict, language: str, variant: int) -> str:
    forms = TEMPLATES[language][variant]
    if task['family'] == 'graph':
        return forms[0].format(start=task['start'], path=' '.join(task['labels']),
                               edges=' ; '.join(' '.join(edge) for edge in task['edges']))
    if task['family'] == 'variables':
        verbs = {'set': 'set', 'copy': 'copy'} if language == 'en' else {'set': 'pon', 'copy': 'copia'}
        return forms[1].format(target=task['target'], steps=' ; '.join(
            f'{verbs[op]} {lhs} {rhs}' for op, lhs, rhs in task['instructions']))
    return forms[3 if task['op'] == 'observe' else 2].format(**task)


def parse(text: str, language: str) -> dict:
    """Invert the controlled grammar; only identifiers and known operation words are legal."""
    body = {'start': r'e[0-7]', 'target': r'e[0-7]', 'key': r'e[0-7]', 'value': r'v[0-7]',
            'path': r'l[0-7](?: l[0-7])*', 'edges': r'e[0-7] l[0-7] e[0-7](?: ; e[0-7] l[0-7] e[0-7])*',
            'steps': (r'(?:(?:set|pon) e[0-7] v[0-7]|(?:copy|copia) e[0-7] e[0-7])'
                      r'(?: ; (?:(?:set|pon) e[0-7] v[0-7]|(?:copy|copia) e[0-7] e[0-7]))*')}
    for forms in TEMPLATES[language]:
        for kind, template in enumerate(forms):
            if kind == 1:
                body['steps'] = body['steps'].replace('set|pon', 'set' if language == 'en' else 'pon').replace(
                    'copy|copia', 'copy' if language == 'en' else 'copia')
            pattern = re.sub(r'\{(\w+)\}', lambda m: f'(?P<{m[1]}>{body[m[1]]})', template)
            match = re.fullmatch(pattern, text)
            if not match:
                continue
            data = match.groupdict()
            if kind == 0:
                return dict(family='graph', start=data['start'], labels=data['path'].split(),
                            edges=[part.split() for part in data['edges'].split(' ; ')])
            if kind == 1:
                verbs = {'set': 'set', 'pon': 'set', 'copy': 'copy', 'copia': 'copy'}
                return dict(family='variables', target=data['target'], instructions=[
                    [verbs[op], lhs, rhs] for op, lhs, rhs in (part.split() for part in data['steps'].split(' ; '))])
            return dict(family='memory', op='get' if kind == 2 else 'observe', **data)
    raise ValueError('Text is outside the controlled language grammar')


def render_answer(answer: str, language: str) -> str:
    if answer not in ANSWERS:
        raise ValueError('Unsupported answer')
    return {'unknown': 'desconocido', 'stored': 'guardado'}.get(answer, answer) if language == 'es' else answer


def check_answer(text: str, answer: str, language: str) -> bool:
    return text.strip().casefold() == render_answer(answer, language)
