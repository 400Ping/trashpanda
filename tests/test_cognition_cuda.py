"""Hardware-gated CUDA integration checks; not quality evidence."""
from dataclasses import replace

import pytest
import torch

from trashpanda.cognition import artifacts
from trashpanda.cognition.config import Config, STAGES
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.evaluate import evaluate
from trashpanda.cognition.training import Trainer

pytestmark = [pytest.mark.unit, pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')]


def test_cuda_stages_checkpoint_resume_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    cfg = replace(Config(), device='cuda')
    data_path = tmp_path / 'data'
    prepare(data_path, cfg)
    manifest, vocab, data = load(data_path)
    trainer = Trainer(cfg, vocab, data)
    for index, stage in enumerate(STAGES):
        assert trainer.stage == stage
        trainer.step()
        trainer.validate()
        checkpoint = tmp_path / f'checkpoint-{index}'
        with trainer.system.memory(synthetic=True) as store:
            snapshot = store.snapshot()
        artifacts.save_checkpoint(checkpoint, trainer, data_path, manifest, snapshot=snapshot)
        resumed, _, _, _, restored, _ = artifacts.resume(checkpoint)
        assert restored == snapshot
        trainer.step()
        resumed.step()
        for key, value in trainer.system.state_dict().items():
            torch.testing.assert_close(value, resumed.system.state_dict()[key], rtol=1e-5, atol=1e-6)
        assert torch.equal(trainer.rng.get_state(), resumed.rng.get_state())
        for parameter, state in resumed.optimizer.state.items():
            assert state['exp_avg'].device == parameter.device
            assert state['exp_avg_sq'].device == parameter.device
        trainer.advance()
    complete = tmp_path / 'complete'
    artifacts.save_checkpoint(complete, trainer, data_path, manifest, snapshot=snapshot)
    bundle = tmp_path / 'bundle'
    artifacts.export(complete, bundle, include_synthetic_memory=True)
    system, _, _ = artifacts.load_bundle(bundle)
    result = evaluate(system, data, 'validation')
    assert result['evidence'] == 'execution_only'
    assert trainer.counters.peak_memory_bytes > 0
