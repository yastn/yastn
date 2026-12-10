"""Fusion OOM diagnostics without allocating GPU memory or retrying the operation."""
import logging
from types import SimpleNamespace

import pytest

from yastn.tensor import _nonabelian as na


@pytest.mark.parametrize('failure_stage', ['scale', 'merge'])
@pytest.mark.parametrize('backend_id', ['torch', 'torch_cutensor'])
def test_cuda_fusion_oom_hint(failure_stage, backend_id, monkeypatch):
    torch = pytest.importorskip('torch')
    error = torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 37.29 GiB.')
    calls = []

    def scale(*args):
        calls.append('scale')
        if failure_stage == 'scale':
            raise error
        return args[1]

    def merge(*args):
        calls.append('merge')
        raise error

    def forbidden(*args):
        raise AssertionError('The diagnostic must not retry or enable scaled merge')

    backend = SimpleNamespace(BACKEND_ID=backend_id, transpose_and_merge=merge,
                              transpose_and_merge_scaled=forbidden)
    config = SimpleNamespace(sym=SimpleNamespace(IS_ABELIAN=False), backend=backend)
    monkeypatch.setenv('YASTN_SCALED_MERGE', '0')
    monkeypatch.setattr(na, 'fusion_scale', scale)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        na.fusion_transpose_and_merge(config, SimpleNamespace(is_cuda=True), None, None, (), (), (), 0)
    assert caught.value is error
    assert str(error) == 'CUDA out of memory. Tried to allocate 37.29 GiB.'
    assert calls == (['scale'] if failure_stage == 'scale' else ['scale', 'merge'])
    if hasattr(error, 'add_note'):
        assert len(error.__notes__) == 1
        assert 'export YASTN_SCALED_MERGE=1' in error.__notes__[0]


@pytest.mark.parametrize('case', ['enabled', 'unsupported', 'cpu', 'other_error', 'abelian'])
def test_no_misleading_hint(case, monkeypatch, caplog):
    error = RuntimeError('invalid shape' if case == 'other_error' else 'CUDA out of memory')

    def fail(*args):
        raise error

    backend = SimpleNamespace(transpose_and_merge=fail)
    if case != 'unsupported':
        backend.transpose_and_merge_scaled = fail
    config = SimpleNamespace(sym=SimpleNamespace(IS_ABELIAN=case == 'abelian'), backend=backend)
    monkeypatch.setenv('YASTN_SCALED_MERGE', '1' if case == 'enabled' else '0')
    monkeypatch.setattr(na, 'fusion_scale', fail)
    monkeypatch.setattr(na, 'fusion_weights', lambda *args: ((), ()))
    with pytest.raises(RuntimeError) as caught:
        na.fusion_transpose_and_merge(config, SimpleNamespace(is_cuda=case != 'cpu'),
                                     None, None, (), (), (), 0)
    assert caught.value is error
    assert not getattr(error, '__notes__', ())
    assert 'YASTN_SCALED_MERGE' not in caplog.text


def test_python310_logging_fallback(monkeypatch, caplog):
    class LegacyError(RuntimeError):
        def __getattribute__(self, name):
            if name == 'add_note':
                raise AttributeError(name)
            return super().__getattribute__(name)

    error = LegacyError('CUDA out of memory')

    def fail(*args):
        raise error

    backend = SimpleNamespace(transpose_and_merge=fail, transpose_and_merge_scaled=fail)
    config = SimpleNamespace(sym=SimpleNamespace(IS_ABELIAN=False), backend=backend)
    monkeypatch.delenv('YASTN_SCALED_MERGE', raising=False)
    monkeypatch.setattr(na, 'fusion_scale', fail)
    with caplog.at_level(logging.WARNING), pytest.raises(LegacyError) as caught:
        na.fusion_transpose_and_merge(config, SimpleNamespace(is_cuda=True), None, None, (), (), (), 0)
    assert caught.value is error
    assert 'export YASTN_SCALED_MERGE=1' in caplog.text
