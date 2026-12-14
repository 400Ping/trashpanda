import json
import socket
import time

import pytest

from trashpanda.cli import main
from trashpanda.cognition.config import STAGES
from trashpanda.provenance import verify_bundle


@pytest.mark.acceptance
def test_offline_cli_lifecycle(tmp_path, monkeypatch):
    start = time.monotonic()
    def no_network(*args, **kwargs):
        raise AssertionError('unexpected networking')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    recipe = 'latent-core-tiny'
    data, run, bundle, report = (tmp_path / name for name in ('data', 'run', 'bundle', 'report'))
    def cli(*args, expected=0):
        assert main(['cognition', *map(str, args)]) == expected
    cli('show-config', '--recipe', recipe)
    cli('prepare', '--recipe', recipe, '--output', data)
    cli('train', '--recipe', recipe, '--data', data, '--output', run, '--max-updates', 2)
    middle = run / 'boundary-00-00002'
    cli('train', '--resume', middle, '--recipe', recipe, expected=2)
    cli('train', '--resume', middle)
    complete = run / f'boundary-{len(STAGES):02d}-00000'
    cli('evaluate', '--checkpoint', complete, '--data', data, '--output', report, '--split', 'test')
    assert json.loads((report / 'report.json').read_bytes())['evidence'] == 'execution_only'
    cli('export', '--checkpoint', complete, '--output', bundle, '--include-synthetic-memory')
    bundle = bundle.rename(tmp_path / 'relocated')
    assert main(['provenance', 'verify', str(bundle)]) == 0
    digest = verify_bundle(bundle).artifact_id
    request = tmp_path / 'episodes.jsonl'
    output = tmp_path / 'answers.jsonl'
    memory = tmp_path / 'memory'
    common = dict(session_id='session', input_language='en', output_language='en')
    rows = [dict(common, episode_id='observe', as_of=1, text='observe key e0 value v2'),
            dict(common, episode_id='later', as_of=2, text='recall key e0')]
    def write(rows):
        request.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write(rows)
    base = ['run', '--bundle', bundle, '--input', request, '--output', output, '--depth', 2]
    cli(*base, '--memory', memory)
    first = output.read_bytes()
    assert [json.loads(line)['iterations'] for line in first.splitlines()] == [2, 2]
    cli(*base, '--memory', memory)
    assert output.read_bytes() == first
    committed = memory / 'committed.json'
    journal = committed.read_bytes()
    # Neither explicit nor symlinked output aliases may overwrite session state.
    for destination in (committed, memory / 'snapshot.json'):
        cli('run', '--bundle', bundle, '--input', request, '--output', destination,
            '--memory', memory, '--depth', 2, expected=2)
        assert committed.read_bytes() == journal
    alias = tmp_path / 'memory-alias'
    alias.symlink_to(memory, target_is_directory=True)
    cli('run', '--bundle', bundle, '--input', request, '--output', alias / 'committed.json',
        '--memory', memory, '--depth', 2, expected=2)
    assert committed.read_bytes() == journal
    # A relocated bundle retains execution identity and can replay its journal.
    bundle = bundle.rename(tmp_path / 'relocated-again')
    base = ['run', '--bundle', bundle, '--input', request, '--output', output, '--depth', 2]
    cli(*base, '--memory', memory)
    assert output.read_bytes() == first
    from trashpanda.cognition import artifacts
    load_bundle = artifacts.load_bundle
    for change in ('weights', 'config'):
        def changed_bundle(path):
            system, meta, snapshot = load_bundle(path)
            if change == 'weights':
                meta['modules']['core']['weights'] = 'different-trained-core'
            else:
                meta['config']['halt_threshold'] = .75
            return system, meta, snapshot
        with monkeypatch.context() as patch:
            patch.setattr(artifacts, 'load_bundle', changed_bundle)
            cli(*base, '--memory', memory, expected=2)
        assert committed.read_bytes() == journal
        assert output.read_bytes() == first
    # Legacy journals lack evidence tying cached answers to execution assets.
    legacy = json.loads(journal)
    del legacy['execution']
    committed.write_text(json.dumps(legacy))
    before = committed.read_bytes()
    cli(*base, '--memory', memory, expected=2)
    assert committed.read_bytes() == before
    assert output.read_bytes() == first
    committed.write_bytes(journal)
    cli(*base, '--swap', 'core')
    assert verify_bundle(bundle).artifact_id == digest
    write([dict(rows[1], input_language='es', text='recuerda clave e0')])
    cli(*base, '--swap', 'encoder', expected=2)
    write([dict(rows[1], answer='v2')])
    cli(*base, expected=2)
    assert time.monotonic() - start < 300
