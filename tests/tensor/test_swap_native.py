"""Compare uncached C++ and Python metadata, including candidate order."""
import pytest

from yastn.sym import sym_SU2, sym_SU2xU1
from yastn.tensor import _merging as merging
from yastn.tensor._auxiliary import _struct, get_blocks
from yastn.tensor._legbasic import LegBasic

native = pytest.importorskip("yastn.tensor._swap_native")


def compare(monkeypatch, struct, position):
    # Do not let a plan from one implementation satisfy the other via the LRU.
    plan = merging._meta_swap_adjacent_fusion_leaves.__wrapped__
    monkeypatch.setattr(merging, "_SWAP_THREADS", 0)
    expected = plan(sym_SU2xU1, struct, position)
    observed = []
    original = native.plan

    def counted(*args):
        observed.append(args[2].shape[0])
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(native, "plan", counted)
        for threads in (1, 4):
            patch.setattr(merging, "_SWAP_THREADS", threads)
            actual = plan(sym_SU2xU1, struct, position)
            assert actual == expected
    assert len(observed) == 2
    return observed[0], expected


@pytest.mark.parametrize("kind", ["full", "masked", "filtered", "empty"])
def test_swap_channels(monkeypatch, kind):
    sectors = ((0, -1), (0, 1), (1, -1), (1, 1), (2, 1))
    legs = tuple(LegBasic(s=s, t=sectors, D=(1, 3, 2, i+1, 1))
                 for i, s in enumerate((1, -1, -1, 1, -1)))
    struct = _struct(legs=legs, n=(1, -1))
    blocks = get_blocks(sym_SU2xU1, struct)
    if kind == "filtered":
        struct = struct.replace(channels=tuple(dict.fromkeys(blocks.channels))[::3])
    elif kind in ("masked", "empty"):
        keep = list(range(1, blocks.nblocks, 3)) if kind == "masked" else []
        struct = struct.mask_from_ind(blocks.nblocks, keep)
    for position in range(len(legs)-1):
        _, (_, _, meta, size) = compare(monkeypatch, struct, position)
        assert bool(meta) == bool(size) == (kind != "empty")


@pytest.mark.parametrize("sign", [1, -1])
def test_swap_rank_two(monkeypatch, sign):
    sectors = tuple((1, q) for q in range(-20, 21))
    a = LegBasic(s=1, t=sectors, D=(2,) * len(sectors))
    b = a if sign == 1 else a.conj()
    _, (_, _, meta, _) = compare(monkeypatch, _struct(legs=(a, b), n=(0, 0)), 0)
    assert len(meta) == len(sectors)
    assert all(term[-1] == -sign for term in meta)


def test_swap_parallel_range(monkeypatch):
    leg = LegBasic(s=1, t=((0, 0), (1, 0), (2, 0), (3, 0)), D=(1, 2, 1, 2))
    n, (_, _, meta, _) = compare(monkeypatch, _struct(legs=(leg,)*6, n=(0, 0)), 3)
    assert n >= 4096 and len(meta) > n


def test_other_symmetry_stays_in_python(monkeypatch):
    def unexpected(*args):
        pytest.fail("Native planner used for a different symmetry")

    monkeypatch.setattr(native, "plan", unexpected)
    monkeypatch.setattr(merging, "_SWAP_THREADS", 4)
    leg = LegBasic(s=1, t=((0,), (1,), (2,), (3,)), D=(1, 2, 1, 2))
    struct = _struct(legs=(leg,)*4, n=(0,))
    plan = merging._meta_swap_adjacent_fusion_leaves.__wrapped__
    assert len(plan(sym_SU2, struct, 1)[2]) >= 32


def test_asymmetric_legs_and_nonzero_total(monkeypatch):
    # Distinct signs, charges, dimensions and leg lengths catch indexing
    # mistakes that identical copies of the same leg cannot expose.
    sectors = ((0, -2), (0, 0), (1, -1), (1, 1), (2, 0), (3, 1))
    legs = tuple(LegBasic(s=sign, t=sectors[:n], D=tuple(range(1, n+1)))
                 for sign, n in ((-1, 4), (1, 5), (1, 3), (-1, 6), (1, 4)))
    struct = _struct(legs=legs, n=(1, 1))
    size = get_blocks(sym_SU2xU1, struct).nblocks
    assert size > 32
    masked = struct.mask_from_ind(size, list(range(2, size, 4)))
    for position in range(len(legs)-1):
        _, (output, _, meta, _) = compare(monkeypatch, masked, position)
        assert meta and output.mask.array is not None


def test_native_rejects_bad_channel_lengths():
    leg = LegBasic(s=1, t=((0, 0),), D=(1,))
    table = get_blocks(sym_SU2xU1, _struct(legs=(leg,)*3, n=(0, 0)))
    with pytest.raises(ValueError, match="Invalid SU2xU1 channel"):
        native.plan(table.t, ((),), table.t, table.channels, table.slc, table.D,
                    table.slc, 1, 0, False, merging._swap_spin_coefficient, 1)
