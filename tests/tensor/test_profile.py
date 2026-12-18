"""Check contraction NVTX ranges without requiring CUDA."""
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_contraction_nvtx_ranges(enabled):
    pytest.importorskip("torch")
    script = dedent('''
        import os
        import torch

        stack, ranges = [], []
        def push(name):
            ranges.append(tuple(stack + [name]))
            stack.append(name)
        def pop():
            stack.pop()
        torch.cuda.nvtx.range_push = push
        torch.cuda.nvtx.range_pop = pop

        import yastn
        for policy in ('fuse_to_matrix', 'fuse_contracted', 'no_fusion'):
            ranges.clear()
            config = yastn.make_config(backend='torch', sym='none', tensordot_policy=policy)
            a = yastn.ones(config=config, s=(1, -1), D=(2, 3))
            b = yastn.ones(config=config, s=(1, -1), D=(3, 4))
            c = a @ b
            assert torch.equal(c.to_dense(), torch.full((2, 4), 3.0, dtype=torch.float64))
            assert not stack
            if os.environ['YASTN_PROFILE'] == '1':
                backend = 'backend_torch.transpose_dot_sum' if policy == 'no_fusion' else 'backend_torch.dot'
                assert any(r[0] == 'tensordot' and r[-1] == backend for r in ranges), ranges
                try:
                    a @ a
                except yastn.YastnError:
                    pass
                else:
                    raise AssertionError('Expected incompatible contraction to fail')
                assert not stack
            else:
                assert not ranges
    ''')
    subprocess.run([sys.executable, "-c", script], check=True,
                   cwd=Path(__file__).resolve().parents[2],
                   env=dict(os.environ, YASTN_PROFILE=enabled))
