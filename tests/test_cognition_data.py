from dataclasses import replace

import pytest

from trashpanda.cognition.config import Config
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.tasks import execute, parse, structured_rows

pytestmark = pytest.mark.unit


def test_worlds_are_reproducible_isolated_and_bilingual(tmp_path):
    config = Config()
    a, b, c = (tmp_path / name for name in 'abc')
    assert prepare(a, config) == prepare(b, config)
    assert all(p.read_bytes() == (b / p.name).read_bytes() for p in a.iterdir())
    assert prepare(c, replace(config, seed=1)) != load(a)[0]
    manifest, vocabulary, splits = load(a)
    assert manifest['counts']['train'] == {'graph': 40, 'variables': 40, 'memory': 80}
    seen = set()
    for split, rows in splits.items():
        worlds = {r['world'] for r in rows}
        assert not seen & worlds
        seen |= worlds
        for row in rows:
            assert row['split'] == split
            for lang, text in row['text'].items():
                assert parse(text, lang) == row['structured']
                assert set(text.split()) <= set(vocabulary[lang])
            task = row['structured']
            assert not {'answer', 'states', 'expected_reads'} & task.keys()
            visible = [record['value'] for record in row['records'] if task.get('key') == record['key']
                       and record['session'] in (None, row['session']) and record['time'] <= row['as_of']
                       and (record['until'] is None or record['until'] > row['as_of'])]
            observed = row['observation']
            if observed and observed['key'] == task.get('key'):
                visible.append(observed['value'])
            assert execute(task, lambda _: next(iter(visible), None)) == (row['answer'], row['states'])
            assert structured_rows(task, 8) == [tuple(fields) for fields in row['fields']]
    assert max(r['depth'] for r in splits['train']) == 4
    assert max(r['depth'] for r in splits['test']) == 8
    with pytest.raises(ValueError, match='capacity'):
        structured_rows(next(r['structured'] for r in splits['test'] if r['depth'] == 8), 7)
    (a / 'test.jsonl').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        load(a)
