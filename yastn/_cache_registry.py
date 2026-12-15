# Copyright 2026 The YASTN Authors. All Rights Reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ==============================================================================
"""
Registry of ``lru_cache``-d functions that live in optional backend modules, and the
default size of every yastn metadata cache.

Every metadata cache is built with ``maxsize=DEFAULT_CACHE_SIZE``, read once at import from
the environment variable ``YASTN_DEFAULT_CACHE_SIZE`` (``1024`` if unset). This module is a
leaf -- it imports nothing from yastn -- so every module defining a cache can import it.

:mod:`yastn.tensor._control_lru` drives the cache-control API from an explicit list of
the pure-Python tensor modules, which are always importable. Backend modules are not.
Instead, they register their own caches when *they* are imported, which is exactly when
that backend is in use. ``_control_lru`` then drives the registry without knowing which
backends exist.

Entries hold ``(module_name, attr)`` strings rather than function objects, because
:func:`set_registered_maxsize` rebinds the module attribute to a fresh wrapper.
"""
from __future__ import annotations

import os
import sys
import warnings
from functools import lru_cache

__all__ = ['register_cache', 'DEFAULT_CACHE_SIZE']


def _default_cache_size():
    r"""
    Read env ``YASTN_DEFAULT_CACHE_SIZE``, the ``maxsize`` every yastn metadata cache is built with:
    unset -> ``1024``; ``none`` (any case) -> ``None``, i.e., unbounded; a non-negative int -> that
    size, where ``0`` switches caching off. Invalid values warn and fall back to ``1024``.
    """
    env = os.environ.get('YASTN_DEFAULT_CACHE_SIZE')
    if env in [None, ""]:
        return 1024
    if env.strip().lower() == 'none':
        return None
    try:
        val = int(env)
    except ValueError:
        val = -1
    if val < 0:
        warnings.warn(f"Ignoring YASTN_DEFAULT_CACHE_SIZE={env!r}: expected a non-negative integer or 'none'.")
        return 1024
    return val


#: ``maxsize`` every yastn metadata cache is built with, and what a bare
#: :func:`yastn.set_cache_maxsize` restores.
DEFAULT_CACHE_SIZE = _default_cache_size()

#: Registered caches as ``(module_name, attr, info_key)``.
_REGISTRY: list[tuple[str, str, str]] = []

#: ``maxsize`` in force: :data:`DEFAULT_CACHE_SIZE` until ``set_cache_maxsize`` is called.
#: Applied to backends that register later, so a backend loaded *after* ``set_cache_maxsize``
#: still gets the requested size -- ``None`` (unbounded) included.
_MAXSIZE = DEFAULT_CACHE_SIZE


def register_cache(func=None, *, key=None):
    """
    Mark an ``lru_cache``-d backend function for the yastn cache-control API
    (:func:`yastn.set_cache_maxsize`, :func:`yastn.clear_cache`, :func:`yastn.get_cache_info`).

    Apply outermost, above ``@lru_cache``::

        @register_cache
        @lru_cache(maxsize=DEFAULT_CACHE_SIZE)
        def my_backend_meta(...):
            ...

    ``key`` names the entry in :func:`yastn.get_cache_info`, defaulting to the function name.
    """
    def _register(f):
        _REGISTRY.append((f.__module__, f.__name__, key if key is not None else f.__name__))
        if f.cache_info().maxsize != _MAXSIZE:
            # Built at a size other than the one in force, e.g. ``set_cache_maxsize`` ran
            # before this backend was imported. Registration runs before the ``def`` binds
            # the name, so we cannot rebind the module attribute here -- return the correctly
            # sized wrapper and let the ``def`` bind that instead.
            f = lru_cache(_MAXSIZE)(f.__wrapped__)
        return f
    return _register(func) if func is not None else _register


def _loaded():
    """Yield ``(module, attr, info_key)`` for registered caches whose module is still loaded."""
    for mod_name, attr, info_key in _REGISTRY:
        mod = sys.modules.get(mod_name)  # absent if the module body raised after registering
        if mod is not None:
            yield mod, attr, info_key


def set_registered_maxsize(maxsize):
    """Rebind every registered cache with a fresh ``lru_cache(maxsize)``."""
    global _MAXSIZE
    _MAXSIZE = maxsize
    for mod, attr, _ in _loaded():
        setattr(mod, attr, lru_cache(maxsize)(getattr(mod, attr).__wrapped__))


def clear_registered():
    """Clear every registered cache."""
    for mod, attr, _ in _loaded():
        getattr(mod, attr).cache_clear()


def registered_info():
    """``{info_key: CacheInfo}`` for registered caches; only backends actually loaded appear."""
    return {info_key: getattr(mod, attr).cache_info() for mod, attr, info_key in _loaded()}
