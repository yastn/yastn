# Copyright 2026 The YASTN Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Fusion rules for the direct product :math:`SU(2) \times U(1)`."""
from __future__ import annotations

from numbers import Integral
from functools import lru_cache
from .._cache_registry import register_cache
import numpy as np

from .sym_nonabelian import sym_nonabelian
from .sym_SU2 import sym_SU2


class sym_SU2xU1(sym_nonabelian):
    """Irreps labelled by ``(2*j, q)`` with additive integer ``q``."""

    SYM_ID = 'SU2xU1'
    NSYM = 2

    @classmethod
    def zero(cls):
        return (0, 0)

    @classmethod
    def canonical_charge(cls, charge):
        if (type(charge) is tuple and len(charge) == 2
                and type(charge[0]) is int and type(charge[1]) is int and charge[0] >= 0):
            return charge
        if (not isinstance(charge, (tuple, list, np.ndarray))
                or (isinstance(charge, np.ndarray) and charge.ndim != 1) or len(charge) != 2):
            raise ValueError("An SU2xU1 charge must be a (2*j, q) pair.")
        two_j, q = charge
        if (isinstance(two_j, bool)
                or not (isinstance(two_j, (int, np.integer)) or isinstance(two_j, Integral)) or two_j < 0):
            raise ValueError(f"The SU2 label must be a non-negative integer 2*j; got {charge}.")
        if isinstance(q, bool) or not (isinstance(q, (int, np.integer)) or isinstance(q, Integral)):
            raise ValueError("The U1 charge must be an integer.")
        return int(two_j), int(q)

    @classmethod
    def conj_charge(cls, charge):
        # Fast path mirrors canonical_charge: heavy internal callers pass exact
        # (int, int) tuples, and this avoids the extra canonicalization call.
        if (type(charge) is tuple and len(charge) == 2
                and type(charge[0]) is int and type(charge[1]) is int and charge[0] >= 0):
            return charge[0], -charge[1]
        two_j, q = cls.canonical_charge(charge)
        return two_j, -q

    @classmethod
    def fusion_outcomes(cls, *charges):
        if not charges:
            return (cls.zero(),)
        two_j, q = cls.canonical_charge(charges[0])
        outcomes = [(two_j, q)]
        for charge in charges[1:]:
            right_j, right_q = cls.canonical_charge(charge)
            outcomes = [(total_j, left_q + right_q)
                        for left_j, left_q in outcomes
                        for total_j in range(abs(left_j - right_j), left_j + right_j + 1, 2)]
        return tuple(outcomes)

    @classmethod
    def fusion_paths(cls, charges, target):
        """SU(2) intermediate labels with the additive U(1) charge attached."""
        spins, prefix = [], []
        q = 0
        for charge in charges:
            two_j, delta = cls.canonical_charge(charge)
            spins.append(two_j)
            q += delta
            prefix.append(q)
        target_j, target_q = cls.canonical_charge(target)
        if q != target_q:
            return ()

        # An n-leg left-associated tree stores only the intermediate charges
        # after legs 2 through n-1. Every spin path has the same U(1) sums.
        paths = cls._fusion_paths_cached(tuple(spins), target_j)
        if not paths or len(spins) <= 2:
            return paths
        intermediate = prefix[1:-1]
        return tuple(tuple(zip(path, intermediate)) for path in paths)

    @classmethod
    @register_cache(key='su2xu1_fusion_paths')
    @lru_cache(maxsize=1 << 15)
    def _fusion_paths_cached(cls, spins, target_j):
        """Share spin paths across U(1) sectors, preserving SU(2) path order."""
        if 3 <= len(spins) <= 32:
            from ..tensor import _merging
            if (_merging.get_num_threads_cpp() and target_j < 1 << 63 and max(spins) < 1 << 63
                    and hasattr(native := _merging._load_swap_native(), 'spin_paths')):
                paths = native.spin_paths(spins, target_j)
                if paths is not None:
                    return paths
        return sym_SU2.fusion_paths(spins, target_j)

    @classmethod
    def irrep_dimension(cls, charge):
        two_j, _ = cls.canonical_charge(charge)
        return two_j + 1

    @classmethod
    def fusion_isometry(cls, left, right, target=None):
        """CG isometry; U(1) contributes only its charge-selection delta."""
        j1, q1 = cls.canonical_charge(left)
        j2, q2 = cls.canonical_charge(right)
        if target is None:
            return {out: sym_SU2.fusion_isometry(j1, j2, out[0])
                    for out in cls.fusion_outcomes(left, right)}
        J, q = cls.canonical_charge(target)
        if q != q1 + q2:
            raise ValueError("Target U1 charge is inconsistent with fusion inputs.")
        return sym_SU2.fusion_isometry(j1, j2, J)

    @classmethod
    def f_symbol(cls, left1, left2, left3, total, channel12, channel23):
        charges = tuple(cls.canonical_charge(x) for x in
                        (left1, left2, left3, total, channel12, channel23))
        left1, left2, left3, total, channel12, channel23 = charges
        if (channel12[1] != left1[1] + left2[1]
                or channel23[1] != left2[1] + left3[1]
                or total[1] != left1[1] + left2[1] + left3[1]):
            return 0.0
        j1, j2, j3, J, j12, j23 = (x[0] for x in charges)
        return sym_SU2.f_symbol(j1, j2, j3, J, j12, j23)

    @classmethod
    def braiding_phase(cls, left, right, total):
        """CG exchange phase; the U(1) factor has trivial braiding."""
        left, right, total = (cls.canonical_charge(x) for x in (left, right, total))
        if total[1] != left[1] + right[1]:
            return 0.0
        return sym_SU2.braiding_phase(left[0], right[0], total[0])
