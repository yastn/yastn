# Copyright 2025 The YASTN Authors. All Rights Reserved.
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
"""[PROTOTYPE] AD-aware distributed CTM step.

``_env_ctm_dist_mp.py`` parallelizes the *forward* CTM step but detaches
tensors at the worker boundary -- backward through it is broken. This module
uses two dispatched stages: fused halves + projectors (Stage 12), followed by
the environment update (Stage 3). It preserves differentiation across worker
boundaries with custom ``torch.autograd.Function`` nodes in the main process
and saved graphs in the workers.

Pattern (same for both dispatched stages)
-----------------------------------------
1. The main process serializes inputs and dispatches a forward task. With
   gradients enabled, the worker computes the outputs and retains its live
   input-to-output graph.
2. The main process returns the precomputed outputs through a custom
   ``torch.autograd.Function``. Its backward sends cotangents to the same
   worker, which applies ``torch.autograd.grad`` to the saved graph.
3. Cross-site projector flow (Stage 12 outputs feed Stage 3 inputs at
   neighboring sites) is handled by main-process autograd: the same
   yastn Tensor object is consumed by multiple Stage 3 calls, so
   gradients accumulate naturally on its ``_data`` and route back to
   the producing Stage 12 call.

Worker stays alive across CTM calls (and across the Neumann loop in
``FixedPoint.backward``), so spawn cost is paid once per optimization.

Workers on other nodes
----------------------
A device ``'host:port/cuda:k'`` names a worker on another node, hosted by
:func:`serve_workers` running there. It runs the same ``_worker_main``;
only the channel differs (an authenticated ``multiprocessing.connection``
instead of ``mp.Queue``, tensors as numpy bytes instead of CUDA IPC).
The main process still holds the environment, so every stage input and
output crosses the network once per move.

A worker is limited by its CPU thread launching many small block-sparse
kernels, not by its GPU; ``'cuda:0*3'`` (also ``'host:port/cuda:0*3'``)
starts three workers on one GPU, which pays off only with CUDA MPS running
on that node (``nvidia-cuda-mps-control -d``).

Slices inside a worker
----------------------
A worker applies ``halves_slices`` / ``absorb_slices`` as the serial path
does: it spreads the slices of its halves and new edges over a slice worker
pool of its own on ``slice_devices`` (spawned by the worker, see
``_oe_blocksparse_mp``). Device names in ``slice_devices`` and
``opts_svd['svd_devices']`` are local to the worker's node, so one setting
serves workers on several nodes (e.g. one site worker per node on that
node's first GPU, its slice pool on the node's other GPUs).

Scope
-----
- Fused Stage 12 and environment-update Stage 3 are implemented in workers
  and bridged by main-side autograd Functions.
- ``update_core_AD_`` orchestrates one CTM move via those two stages.
- ``update_AD_`` runs a multi-move sweep (one CTM step in
  ``fixed_point_iter`` is one sweep with the standard 'hv' moves).
- ``fp_update_`` is the drop-in for ``env_in.update_(...)`` inside
  ``fixed_point_iter`` and selects serial or distributed execution from its
  resolved device list.
- DoublePepsTensor handling: serialized as bra+ket pair (op currently
  unsupported -- raises if encountered).
"""
from __future__ import annotations

import atexit
import collections
import logging
import queue
import socket
import threading
import time

from ._ctm_opts import CTMOpts, make_ctm_opts
from ....tensor import YastnError


log = logging.getLogger(__name__)

_pool = None  # singleton, keyed on (tuple(devices), tuple(sorted(config_desc)))


# ===========================================================================
# Pool
# ===========================================================================

def _config_descriptor(config):
    return {
        'backend': config.backend.BACKEND_ID,
        'sym': config.sym.SYM_ID,
        'default_device': config.default_device,
        'default_dtype': config.default_dtype,
        'fermionic': config.fermionic,
        'default_fusion': config.default_fusion,
        'force_fusion': config.force_fusion,
        'tensordot_policy': config.tensordot_policy,
    }


class _DistCTMPool:
    """Persistent worker pool, one worker per device.

    A device is either local (``'cuda:1'``, ``'cpu'``) -- a spawned process
    on this node, see :class:`_LocalLink` -- or remote
    (``'host:port/cuda:1'``) -- a worker started on ``host`` by
    :func:`serve_workers`, see :class:`_RemoteLink`. Both run
    ``_worker_main``; their replies are collected in one inbox.
    """

    # inbox poll interval (seconds): how often wait() wakes up to probe
    # worker liveness. Short enough that a dead worker is detected within
    # a few seconds, long enough that a healthy wait pays negligible CPU.
    _POLL_INTERVAL = 5.0

    def __init__(self, devices, config_desc):
        import sys
        import torch.multiprocessing as _mp
        from ...._mp_logging import (
            start_parent_log_listener, parent_log_level, snapshot_logger_levels)

        mctx = _mp.get_context('spawn')
        self.devices = list(devices)
        self.inbox = queue.Queue()
        self._next_txn = 0
        self._results = {}
        self._lock = threading.Lock()
        # (rank, graph ids) queued by _SavedGraphHandle.drop, sent before the next command.
        self.pending_drops = collections.deque()

        # Multiprocess-safe logging: parent owns the only real handler via a
        # QueueListener; workers push records onto self.log_queue. See
        # yastn._mp_logging.
        self.log_queue, self.log_listener = start_parent_log_listener(mctx)
        worker_args = (config_desc, list(sys.path), self.log_queue,
                       parent_log_level(), snapshot_logger_levels())
        self.links = []
        try:
            for rank, dev in enumerate(self.devices):
                address, local_dev = _parse_device(dev)
                share = self.devices.count(dev)  # workers on this GPU ('cuda:k*W' gives W equal entries)
                if address is None:
                    link = _LocalLink(mctx, rank, local_dev, worker_args + (share,), self.inbox)
                else:
                    link = _RemoteLink(address, rank, local_dev, worker_args + (share,), self.inbox)
                self.links.append(link)
        except BaseException:  # do not orphan the workers already started (non-daemon: they block exit)
            self.shutdown()
            raise
        self.n_workers = len(self.devices)

    def submit(self, rank, payload):
        from ....tensor._oe_blocksparse_mp import _flush_pending_drops
        _flush_pending_drops(self)
        with self._lock:
            self._next_txn += 1
            txn = self._next_txn
        self.links[rank].put((txn, *payload))
        return txn

    def drop_graphs(self, rank, graph_ids):
        """Fire-and-forget: tell a worker to release its saved_graphs
        entries. Worker does NOT reply (would otherwise leak
        stranded entries we never wait on). Safe at interpreter shutdown
        -- swallow any exception from a closed queue.
        """
        try:
            self.links[rank].put((0, 'drop_graphs', list(graph_ids)))
        except Exception:
            pass

    def wait(self, txn, total_timeout=None):
        """Block until worker returns ``txn``.

        Polls the inbox with a finite timeout so we can probe worker
        liveness in between -- a dead worker won't ever produce a
        result, so without this we'd hang forever. Out-of-order results
        are stashed for later wait() calls. Optional ``total_timeout``
        bounds wall time per call (None = wait until worker dies or
        result arrives).
        """
        with self._lock:
            if txn in self._results:
                return self._results.pop(txn)
        deadline = (None if total_timeout is None
                    else time.monotonic() + total_timeout)
        while True:
            try:
                msg = self.inbox.get(timeout=self._POLL_INTERVAL)
            except queue.Empty:
                dead = [r for r, link in enumerate(self.links)
                        if not link.alive()]
                if dead:
                    raise RuntimeError(
                        f"dist_ctm_AD worker(s) died: ranks={dead} "
                        f"devices={[self.devices[r] for r in dead]} "
                        f"exitcodes={[getattr(getattr(self.links[r], 'proc', None), 'exitcode', None) for r in dead]}; "
                        f"check stderr for trace")
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(
                        f"dist_ctm_AD wait txn={txn} timed out after "
                        f"{total_timeout}s")
                continue
            r_txn = msg[0]
            if r_txn is None:  # a reader thread failed, see _start_reader
                self.inbox.put(msg)  # sticky: the lost reply would leave any later wait hanging
                raise RuntimeError(f"dist_ctm_AD reply channel failed:\n{msg[1]}")
            if r_txn == txn:
                return msg[1:]
            with self._lock:
                self._results[r_txn] = msg[1:]

    def empty_cache(self, total_timeout=120.0, host=False):
        """Tell every worker to return its cached-but-unused GPU blocks to the
        driver; block until all acknowledge. A worker's own slice pools release
        their kept graphs and GPU cache too; with ``host``, the workers and their
        slice pools also drop their host-side caches (yastn lru caches,
        cuTENSOR plans).

        Call when the pool is idle (e.g. after a FP backward's stage work and
        its ``drop_graphs`` -- which the worker, processing its cmd_q in FIFO
        order, will have applied before this command). Errors per worker are
        swallowed so a slow/dead worker can't break the optimization loop.
        """
        txns = [self.submit(rank, ('empty_cache', host))
                for rank in range(self.n_workers)]
        for txn in txns:
            try:
                self.wait(txn, total_timeout=total_timeout)
            except Exception:
                pass

    def shutdown(self):
        for link in self.links:
            try:
                link.put((0, 'shutdown'))
            except Exception:
                pass
        for link in self.links:
            link.close()
        # Stop the listener only after workers are joined, so any record they
        # emitted has been enqueued before the listener drains and stops.
        from ...._mp_logging import stop_parent_log_listener
        stop_parent_log_listener(self.log_listener)


# ===========================================================================
# Worker links: how the pool reaches one worker
# ===========================================================================

def _parse_device(device):
    """``'host:port/cuda:1'`` -> ``(('host', port), 'cuda:1')``;
    a local device -> ``(None, device)``."""
    if '/' not in device:
        return None, device
    address, local = device.split('/', 1)
    host, port = address.rsplit(':', 1)
    return (host, int(port)), local


def _authkey():
    """Shared secret of the pool and :func:`serve_workers` (connections
    carry pickles, so they must be authenticated)."""
    import os
    key = os.environ.get('YASTN_DIST_CTM_AUTHKEY')
    if not key:
        raise YastnError("Remote CTM workers need the same secret in "
                         "YASTN_DIST_CTM_AUTHKEY on all nodes.")
    return key.encode()


def _start_reader(get, inbox, log_queue):
    """Daemon thread moving one worker's replies into the pool inbox, and
    its log records to the log listener. Ends when the channel closes or
    on a ``None`` message (see ``_LocalLink.close``)."""
    def loop():
        while True:
            try:
                msg = get()
            except (EOFError, OSError):
                return
            except Exception:  # e.g. a CUDA IPC rebuild error: the reply is lost, so fail the waiter
                import traceback
                inbox.put((None, traceback.format_exc()))
                return
            if msg is None:
                return
            if isinstance(msg, logging.LogRecord):
                if log_queue is not None:
                    log_queue.put(msg)
            else:
                inbox.put(msg)
            del msg  # The inbox owns the reply while we wait for the next one.
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


class _LocalLink:
    """Worker spawned on this node; tensors cross through mp.Queues by CUDA
    IPC (``_send_payload``)."""

    def __init__(self, mctx, rank, device, worker_args, inbox):
        config_desc, sys_path, log_queue, log_level, logger_levels, gpu_share = worker_args
        self.cmd_q, res_q = mctx.Queue(), mctx.Queue()
        self.proc = mctx.Process(
            target=_worker_entry,
            args=(rank, device, config_desc, self.cmd_q, res_q,
                  sys_path, log_queue, log_level, logger_levels, gpu_share),
            daemon=False)
        self.proc.start()
        self.res_q = res_q
        self.reader = _start_reader(res_q.get, inbox, None)
        self.put = self.cmd_q.put

    def alive(self):
        # a reader that ended on a broken channel loses every later reply
        return self.proc.is_alive() and self.reader.is_alive()

    def close(self):
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()
            # A terminated non-daemon child must still be reaped. Leaving
            # it unjoined makes multiprocessing's interpreter-exit hook
            # wait on the worker after our own shutdown has returned.
            self.proc.join(timeout=10)
        try:
            self.res_q.put(None)  # ends the reader thread
        except Exception:
            pass
        self.reader.join(timeout=10)


class _RemoteLink:
    """Worker on another node, started by :func:`serve_workers` there; one
    authenticated connection carries commands, replies and log records."""

    def __init__(self, address, rank, device, worker_args, inbox):
        from multiprocessing.connection import Client
        config_desc, sys_path, log_queue, log_level, logger_levels, gpu_share = worker_args
        for _ in range(60):  # serve_workers may still be starting
            try:
                conn = Client(address, authkey=_authkey())
                break
            except ConnectionRefusedError:
                time.sleep(1)
        else:
            raise YastnError(f"No CTM worker server at {address}.")
        _keepalive(conn)
        self.q = _ConnQueue(conn)
        self.q.put((rank, device, config_desc, sys_path,
                    log_queue is not None, log_level, logger_levels, gpu_share))
        self.reader = _start_reader(self.q.get, inbox, log_queue)
        self.put = self.q.put

    def alive(self):
        return self.reader.is_alive()

    def close(self):
        # The worker closes its end after 'shutdown'; the reader then ends.
        self.reader.join(timeout=10)
        self.q.close()
        if self.reader.is_alive():
            self.reader.join(timeout=10)


class _ConnQueue:
    """Queue interface (``put``/``get``) over a ``Connection`` to another
    node. Like ``mp.Queue``, ``put`` returns at once and a feeder thread
    pickles and sends. Tensors are pickled as numpy arrays: CUDA IPC
    handles are meaningless on another node. A message is a list of frame
    sizes followed by the frames (see :func:`_dumps_portable`), received
    into preallocated buffers, so tensor bytes are never copied by pickle."""

    def __init__(self, conn):
        self.conn = conn
        self._out = queue.Queue()
        self.sender = threading.Thread(target=self._feed, daemon=True)
        self.sender.start()

    _STOP = object()

    def close(self):
        if self.conn.closed:
            return
        # Let queued replies drain, then interrupt any blocked send or read.
        self._out.put(self._STOP)
        self.sender.join(timeout=1)
        _shutdown_socket(self.conn)
        self.sender.join(timeout=1)
        self.conn.close()

    def put(self, obj):
        self._out.put(obj)

    put_nowait = put  # logging.handlers.QueueHandler

    def get(self):
        import pickle
        frames = [bytearray(n) for n in self.conn.recv()]
        for frame in frames:
            self.conn.recv_bytes_into(frame)
        return pickle.loads(frames[0], buffers=frames[1:])

    def _feed(self):
        try:
            while (obj := self._out.get()) is not self._STOP:
                self._send(obj)
                del obj  # release tensors before blocking for the next job
        except OSError:
            _shutdown_socket(self.conn)
        except Exception:
            # The message is lost: shut the socket down so both this side's
            # get() and the peer see EOF instead of waiting forever.
            import traceback
            traceback.print_exc()
            _shutdown_socket(self.conn)

    def _send(self, obj):
        frames = _dumps_portable(obj)
        self.conn.send([frame.nbytes for frame in frames])
        for frame in frames:
            self.conn.send_bytes(frame)


def _shutdown_socket(conn):
    """Wake blocked connection I/O, including reads of partial frames."""
    try:
        with _socket_of(conn) as s:
            s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already disconnected


def _socket_of(conn):
    """A ``socket.socket`` on a duplicate of the descriptor of ``conn``
    (options and shutdown act on the shared connection)."""
    import os
    return socket.socket(fileno=os.dup(conn.fileno()))


def _keepalive(conn):
    """TCP keepalive on a connection to another node, so that a peer that
    disappears without closing the connection ends the blocked reader
    (and the pool reports the worker as dead) instead of hanging."""
    with _socket_of(conn) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for opt, val in (('TCP_KEEPIDLE', 60), ('TCP_KEEPINTVL', 10), ('TCP_KEEPCNT', 6)):
            if hasattr(socket, opt):
                s.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)


def _dumps_portable(obj):
    """Pickle ``obj`` with every torch.Tensor stored as a numpy array whose
    bytes stay out of band (pickle protocol 5). Returns the frames: the
    pickle stream, then one buffer per array."""
    import copyreg
    import io
    import pickle
    import torch
    buf, buffers = io.BytesIO(), []
    pickler = pickle.Pickler(buf, protocol=5, buffer_callback=buffers.append)
    pickler.dispatch_table = copyreg.dispatch_table.copy()
    pickler.dispatch_table[torch.Tensor] = lambda t: (
        torch.from_numpy, (_send_payload(t.cpu()),))
    pickler.dump(obj)
    return [buf.getbuffer(), *(b.raw() for b in buffers)]


def serve_workers(port, host='0.0.0.0', *, auth_timeout=30.0):
    """Host remote CTM workers on this node, until killed.

    Each pool connection (device ``'<this host>:<port>/cuda:k'``) gets its
    own spawned ``_worker_main``. Run one per node, e.g. in a Slurm job::

        srun -N 1 --relative=1 python -c "from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD \\
            import serve_workers; serve_workers(29517)" &

    with the same ``YASTN_DIST_CTM_AUTHKEY`` as the main process. ``host`` is
    the address to listen on. A connection is authenticated with that key
    when it opens; afterwards it carries plain pickles, so run this on a
    trusted network only. A connection that fails or stalls the
    authentication is dropped without affecting the others. The entire
    handshake has a deadline of ``auth_timeout`` seconds (default 30).
    """
    import torch.multiprocessing as _mp
    from multiprocessing.connection import (
        AuthenticationError, Listener, answer_challenge, deliver_challenge)
    mctx = _mp.get_context('spawn')
    key = _authkey()

    def start(conn):  # in its own thread: a stalled handshake blocks only this connection
        # A poll before recv cannot bound a partially delivered challenge.
        with conn:
            timer = threading.Timer(auth_timeout, _shutdown_socket, args=(conn,))
            timer.start()
            try:
                deliver_challenge(conn, key)
                answer_challenge(conn, key)
            except (AuthenticationError, EOFError, OSError) as e:
                log.warning("serve_workers: authentication failed or timed out (%r)", e)
                return
            finally:
                timer.cancel()
                timer.join()  # never let a timer touch a handed-off connection
            _keepalive(conn)
            mctx.Process(target=_remote_worker_main, args=(conn,), daemon=False).start()

    with Listener((host, port)) as listener:  # authenticated in start(), same protocol as authkey=
        while True:
            try:
                conn = listener.accept()
            except OSError:
                continue
            threading.Thread(target=start, args=(conn,), daemon=True).start()


def _remote_worker_main(conn):
    """Entry of a worker spawned by :func:`serve_workers`."""
    q = _ConnQueue(conn)
    try:
        (rank, device, config_desc, sys_path, forward_logs, log_level,
         logger_levels, gpu_share) = q.get()
        _worker_entry(rank, device, config_desc, q, q, sys_path,
                      q if forward_logs else None, log_level, logger_levels, gpu_share)
    finally:
        q.close()


def get_or_create_pool(devices, config):
    """Return the (cached) singleton pool. Re-create when devices OR
    config (dtype/sym/backend/etc.) differs from the cached pool --
    workers were spawned with a snapshot of config and silently
    serving the wrong dtype is far worse than the spawn cost.
    """
    global _pool
    desc = _config_descriptor(config)
    key = (tuple(str(d) for d in devices),
           tuple(sorted(desc.items())))
    if _pool is not None and getattr(_pool, '_key', None) != key:
        log.warning(
            "dist_ctm_AD pool: devices or config changed, re-creating workers")
        _pool.shutdown()
        _pool = None
    if _pool is None:
        _pool = _DistCTMPool(list(devices), desc)
        _pool._key = key
    return _pool


def release_pool_cache(host=False):
    """Return the CTM worker pool's cached-but-unused GPU blocks to the CUDA
    driver. No-op when the pool was never created (single-device serial path).
    Covers the workers' own slice pools; ``host=True`` also drops their
    host-side caches, e.g. to hand host memory to another process pool.

    PyTorch's caching allocator is per-process and never returns freed blocks
    to the driver on its own, so a FP backward's peak stays reserved in each
    worker and squats across optimization steps -- OOMing the next step's
    forward (which runs in other processes sharing the GPU). Call this when the
    workers are idle, e.g. at the end of ``FixedPoint.backward``.
    """
    if _pool is not None:
        try:
            _pool.empty_cache(host=host)
        except Exception:
            pass


@atexit.register
def _shutdown_pool_on_exit():
    global _pool
    if _pool is not None:
        _pool.shutdown()
        _pool = None


# ===========================================================================
# Tensor (de)serialization helpers
# ===========================================================================

_META_CACHE = {}              # key -> level=1 meta dict (no 'data')
_CACHE_LIMIT = 8192


def _shape_key(t):
    """Hashable identifier for a yastn.Tensor's structural meta. On leg_first
    the block layout (slices) is fully determined by ``struct`` (the legs);
    together with config/trans/hfs/mfs this fixes the level=1 meta dict (modulo
    the data field). Configuration is essential: identical leg layouts can
    describe different symmetries or fermionic statistics."""
    return (t.config, t.struct, t.trans, t.hfs, t.mfs)


def _split_tensor(t):
    """yastn.Tensor -> (data, meta_l1_without_data).

    The level=1 meta is identical for all Tensors with the same struct
    structure, so we cache it per shape key. The dict produced by
    ``to_dict`` is treated as immutable (workers receive a fresh copy
    via pickle, and downstream uses don't mutate). This skips a
    significant amount of dict construction at chi=72.
    """
    key = _shape_key(t)
    cached = _META_CACHE.get(key)
    if cached is not None:
        return t._data, cached
    d = t.to_dict(level=1)
    data = d.pop('data')
    if len(_META_CACHE) < _CACHE_LIMIT:
        _META_CACHE[key] = d
    return data, d


def _split_dpt(dpt):
    """DoublePepsTensor -> (bra_data, bra_meta, ket_data, ket_meta, extra).

    Uses the same per-shape meta cache as ``_split_tensor`` -- in
    typical PEPS, bra and ket are the same Tensor (or share shape), so
    one cache lookup covers both legs.
    """
    if dpt.op is not None:
        raise NotImplementedError(
            "AD-aware distributed CTM does not yet support DoublePepsTensor.op")
    bra_data, bra_meta = _split_tensor(dpt.bra)
    ket_data, ket_meta = _split_tensor(dpt.ket)
    extra = {'transpose': dpt.trans, 'swaps': dict(dpt.swaps)}
    return bra_data, bra_meta, ket_data, ket_meta, extra


def _serialize_args(args):
    """Walk a list of args (tensors / DPTs / Sites / None), build
    a 'skeleton' describing types and positions plus a flat list of
    differentiable data tensors and matching metas.

    Skeleton is a list with one entry per arg position; entries are
    one of:
        ('None',)
        ('Site', site_obj)
        ('Tensor', meta) -- consumes 1 data tensor
        ('DPT', extra, bra_meta, ket_meta) -- consumes 2 (bra, ket)
    """
    from ....tensor import Tensor
    from .._doublePepsTensor import DoublePepsTensor
    from .. import Site

    skeleton = []
    flat_data = []
    for a in args:
        if a is None:
            skeleton.append(('None',))
        elif isinstance(a, Tensor):
            data, meta = _split_tensor(a)
            skeleton.append(('Tensor', meta))
            flat_data.append(data)
        elif isinstance(a, DoublePepsTensor):
            bra_data, bra_meta, ket_data, ket_meta, extra = _split_dpt(a)
            skeleton.append(('DPT', extra, bra_meta, ket_meta))
            flat_data.append(bra_data)
            flat_data.append(ket_data)
        elif isinstance(a, Site):
            skeleton.append(('Site', a))
        else:
            raise TypeError(
                f"_serialize_args: unrecognized arg type {type(a)}: {a!r}")
    return skeleton, flat_data


def _deserialize_args(skeleton, flat_data, cfg):
    """Rebuild args from skeleton + flat data tensors (on worker side)."""
    from ....tensor import Tensor
    from .._doublePepsTensor import DoublePepsTensor

    args = []
    di = 0
    for slot in skeleton:
        kind = slot[0]
        if kind == 'None':
            args.append(None)
        elif kind == 'Site':
            args.append(slot[1])
        elif kind == 'Tensor':
            meta = slot[1]
            d = dict(meta)
            d['data'] = flat_data[di]
            di += 1
            args.append(Tensor.from_dict(d, config=cfg))
        elif kind == 'DPT':
            _, extra, bra_meta, ket_meta = slot
            bra_d = dict(bra_meta)
            bra_d['data'] = flat_data[di]
            di += 1
            ket_d = dict(ket_meta)
            ket_d['data'] = flat_data[di]
            di += 1
            bra = Tensor.from_dict(bra_d, config=cfg)
            ket = Tensor.from_dict(ket_d, config=cfg)
            args.append(DoublePepsTensor(bra=bra, ket=ket,
                                          trans=extra['transpose'],
                                          swaps=extra['swaps']))
        else:
            raise RuntimeError(f"unknown skeleton kind: {kind}")
    if di != len(flat_data):
        raise RuntimeError(
            f"skeleton/flat_data mismatch: consumed {di}, have {len(flat_data)}")
    return args


def _send_payload(t):
    """Prepare a tensor for the mp.Queue.

    CUDA: kept as torch.Tensor; mp's reducer ships it via CUDA IPC.
    CPU:  routed through numpy (torch's CPU reducer uses shared memory
          which aliases sender/receiver storage; the caching allocator
          can recycle the sender's tensor mid-flight and corrupt the
          receiver's view).

    ``resolve_lazy`` materialises lazy conjugate and negative views:
    sharing rebuilds a tensor from its storage, size, stride and offset
    only, so those flags would be dropped.

    Producer-stream ordering is handled by torch.multiprocessing's
    CUDA reducer: when the tensor is pickled
    for the queue, the reducer records an event on the producer's
    current stream and ships the IPC event handle alongside the
    storage handle.  The receiver's first access stream-waits on that
    event before reading.  No host-side ``cuda.synchronize`` is
    required.
    """
    from ....backend.backend_torch import resolve_lazy
    t = resolve_lazy(t.detach())
    if t.is_cuda:
        return t.contiguous()
    return t.cpu().numpy()


def _send_payload_tuple(ts):
    return tuple(_send_payload(t) for t in ts)


def _recv_payload(p, device=None):
    """Receive a payload and return a contiguous, independently-owned tensor.

    For the CUDA-IPC path, ``clone()`` is critical so the receiver owns
    its storage (otherwise the producer's caching allocator could
    recycle the bytes underneath us once the IPC view is dropped).
    The clone is launched on the receiver's current stream and is
    automatically stream-ordered after the producer's IPC event
    (inserted by torch.multiprocessing's CUDA reducer at storage
    rebuild time).  Downstream user kernels on the same stream see
    the clone without any host-side ``cuda.synchronize`` -- the GPU
    enforces the ordering through stream events.

    Cross-device moves use blocking ``.to(device)`` (non_blocking H2D
    to unpinned CPU memory has been observed to return before the
    copy completes in some PyTorch builds).
    """
    import torch
    if isinstance(p, torch.Tensor):
        out = p.contiguous().clone()
    else:
        out = torch.from_numpy(p.copy()).contiguous()
    if device is not None:
        out = out.to(device)
    return out


# ===========================================================================
# Worker entrypoint
# ===========================================================================

def _mps_thread_limit(device, gpu_share, environ):
    """CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for a worker that shares its GPU with
    ``gpu_share - 1`` others ('cuda:k*W'), or None (no sharing, not a GPU, or set
    by the user): an equal share of the GPU's threads for each worker under CUDA MPS."""
    if gpu_share > 1 and str(device).startswith('cuda') and 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' not in environ:
        return str(100 // gpu_share)
    return None


def _worker_entry(*args):
    """Process entry of a worker: :func:`_worker_main`, then the shutdown of the
    slice pools it started (``CTMOpts.halves_slices`` / ``absorb_slices``). A
    spawned process joins its non-daemon children before its atexit hooks run,
    so without this the pools' own atexit hook never runs and the worker never
    exits."""
    from ....tensor._oe_blocksparse_mp import _install_parent_death_signal, _shutdown_all_pools
    _install_parent_death_signal()  # SIGTERM if the parent dies; the slice workers follow through theirs
    try:
        _worker_main(*args)
    finally:
        _shutdown_all_pools()


def _worker_main(rank, device, config_desc, cmd_q, res_q, parent_sys_path,
                 log_queue=None, log_level=logging.INFO, logger_levels=None,
                 gpu_share=1):
    import os
    limit = _mps_thread_limit(device, gpu_share, os.environ)
    if limit is not None:  # before CUDA is initialised in this process
        os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = limit
    import sys, torch

    for p in reversed(parent_sys_path):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    # Route this worker's logging through the parent's QueueListener. Spawn-mode
    # children inherit no logging config, so without this every log.info call
    # in a worker is silently dropped.
    from ...._mp_logging import install_worker_log_handler
    install_worker_log_handler(log_queue, log_level,
                               tag=f"dist_ctm_AD rank {rank} dev {device}",
                               logger_levels=logger_levels)

    if str(device).startswith('cuda'):
        gpu_idx = int(str(device).split(':')[1])
        torch.cuda.set_device(gpu_idx)

    from ....tensor._initialize import make_config
    cfg = make_config(**{**config_desc, 'default_device': str(device)})

    log.info("worker ready")

    # Holds activations for in-flight forwards until their matching
    # backward runs. graph_id (= forward txn) -> (input_leaves, outputs).
    saved_graphs = {}

    while True:
        # Release the previous command and result before blocking. The sender
        # and saved graphs retain whatever they still need.
        msg = args = res = None
        try:
            msg = cmd_q.get()
        except (EOFError, KeyboardInterrupt):
            break
        txn, cmd, *args = msg
        if cmd == 'shutdown':
            break
        if cmd == 'drop_graphs':
            # Fire-and-forget cleanup: main never waits on this, so we
            # deliberately do not put on res_q.
            for gid in args[0]:
                saved_graphs.pop(gid, None)
            continue
        if cmd == 'empty_cache':
            # True allocator high-water mark for THIS process. Issued once per
            # step at the one moment the worker is idle and its peak is final,
            # so it costs nothing and cannot be confused with a mid-stage
            # reading. Nothing else sees this number: the energy_mp probe is a
            # DIFFERENT process with its own allocator, and the FixedPoint
            # backward's large tensors live here, not there. Logged BEFORE
            # empty_cache, which would otherwise wipe the reserve figure.
            if os.environ.get('YASTN_MEM_PROBE') and str(device).startswith('cuda'):
                try:
                    log.warning(
                        "MEMPROBE ctm rank %d dev %s alloc_peak_MiB %.1f reserved_MiB %.1f",
                        rank, device,
                        torch.cuda.max_memory_allocated(device) / 2**20,
                        torch.cuda.max_memory_reserved(device) / 2**20)
                    torch.cuda.reset_peak_memory_stats(device)
                except Exception:
                    pass
            # Return this worker's cached-but-unused GPU blocks to the driver.
            # Issued when the worker is idle (after the FP backward's stage
            # work + drop_graphs), so the next step's forward -- which runs in
            # other processes sharing this GPU -- does not OOM against this
            # backward's still-reserved peak. Main waits on the ack.
            # The worker's own slice pools release too; with ``host`` (args[0])
            # they and this worker also drop their host-side caches.
            try:
                host = bool(args and args[0])
                from ....tensor._oe_blocksparse_mp import release_slice_pool_cache, _release_host_caches
                release_slice_pool_cache(host)
                if host:
                    _release_host_caches()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                log.warning("empty_cache handler failed", exc_info=True)
            res_q.put((txn, 'empty_cache_done'))
            continue
        try:
            if cmd.endswith('_fwd'):
                stage = cmd[:-len('_fwd')]
                compute_fn = _STAGE_COMPUTE[stage]
                res = _stage_fwd_worker_impl(
                    cfg, device, args, compute_fn, txn, saved_graphs)
                res_q.put((txn, cmd + '_done', *res))
            elif cmd.endswith('_bwd'):
                res = _stage_bwd_via_saved(args, saved_graphs, device)
                res_q.put((txn, cmd + '_done', res))
            else:
                res_q.put((txn, 'err', f'unknown cmd: {cmd}'))
        except Exception:
            import traceback
            res_q.put((txn, 'err', traceback.format_exc()))


# ===========================================================================
# Per-stage worker forward implementations
# ===========================================================================

def _stage12_compute(args, extra):
    """Per-site fused halves -> projectors compute.

    args = the 16 env tensors for one site's 2x2 patch, followed by
    recycled X/Y bases per pair when SI is enabled.
    extra = {'move': str, 'pairs': tuple[str, ...],
             'opts_svd': dict, 'kwargs': dict}.

    Returns a flat tuple ``(p1_pair0, p2_pair0, p1_pair1, p2_pair1, ...)``
    with two projectors per pair, in the order given by ``pairs``.
    With SI, each pair returns ``(p0, p1, X, Y)`` and writes its updated
    diagnostics to ``extra['si_states_out']`` for the non-tensor reply.

    Fusing halves and projectors into one worker call keeps a single
    autograd graph rooted at the 16 env leaves (halves are intermediate
    saved tensors).  This avoids the previous design's two-graph state
    -- one per stage, both alive in worker memory -- and the IPC
    round-trip that shipped halves between the stages.
    """
    from ._env_contractions import (
        halves_4x4_lhr, halves_4x4_tvb,
    )
    from ._env_ctm_dist_mp import (
        projectors_move_rh, projectors_move_lh,
        projectors_move_tv, projectors_move_bv,
    )
    from ._env_ctm_SI_projectors import _si_projector_pair
    from ....tensor import qr

    opts_si = extra.get('opts_si')
    kwargs = extra.get('kwargs', {})
    implicit = opts_si is not None and not kwargs['use_qr']
    move = extra['move']
    hkw = extra.get('halves', {})
    if any(x in move for x in 'lrh'):
        h1, h2 = halves_4x4_lhr(args[:16], implicit=implicit, **hkw)
    else:
        h1, h2 = halves_4x4_tvb(args[:16], implicit=implicit, **hkw)

    PROJ = {
        'rh': projectors_move_rh, 'lh': projectors_move_lh,
        'tv': projectors_move_tv, 'bv': projectors_move_bv,
    }
    opts_svd = extra['opts_svd']

    def oriented(half, transpose):
        if implicit:
            return (half[1].T, half[0].T) if transpose else half
        return qr(half, axes=(1, 0) if transpose else (0, 1))[1]

    outs = []
    states = []
    k_blocks = extra.get('k_blocks')
    kcap = [] if extra.get('count_k_capped') and opts_si is None else None
    n_fallback = 0
    for k, pair in enumerate(extra['pairs']):
        osvd = opts_svd if k_blocks is None else {**opts_svd, 'k_block': k_blocks[k]}
        if opts_si is None:
            if kcap is None:
                outs.extend(PROJ[pair](h1, h2, osvd, **kwargs))
                continue
            kc = []
            res = PROJ[pair](h1, h2, {**osvd, 'kcap_out': kc}, **kwargs)
            if k_blocks is not None and isinstance(k_blocks[k], dict) and sum(kc):
                # the predicted k cut a sector short: redo this pair at the fixed k
                # (a pair without previous projectors already ran at the fixed k)
                n_fallback += 1
                kc = []
                res = PROJ[pair](h1, h2, {**_fallback_svd(opts_svd), 'kcap_out': kc}, **kwargs)
            kcap.extend(kc)
            outs.extend(res)
            continue
        reverse = pair in ('lh', 'bv')
        r0, r1 = oriented(h1, reverse), oriented(h2, not reverse)
        p0, p1, X, Y, state = _si_projector_pair(
            r0, r1, osvd, opts_si, extra['si_states'][k],
            args[16 + 2 * k], args[17 + 2 * k], kwargs['cutoff'])
        outs.extend((p0, p1, X, Y))
        states.append(state)
    extra['si_states_out'] = states if opts_si is not None else None
    extra['kcap_out'] = None if kcap is None else sum(kcap)
    extra['kfallback_out'] = n_fallback
    return tuple(outs)


def _fallback_svd(opts_svd):
    """opts_svd for a pair whose predicted k_block was capped: the fixed
    ``k_block`` (svd reads ``D_block`` when it is absent), else a full SVD."""
    fixed = [opts_svd.get(key) for key in ('k_block', 'D_block')]
    if any(k not in (None, float('inf')) for k in fixed):
        return opts_svd
    return {**opts_svd, 'policy': 'fullrank'}


def _stage3_compute(args, extra):
    """args = the 12 mixed args from update_env_fetch_args (with
    None/Site preserved); extra = {'move': str}.

    Returns whatever update_env_dir returns (a tuple of yastn Tensors,
    possibly with None entries for boundary cases).

    With ``extra['absorb'] == 'einsum'`` (``CTMOpts.absorb``), the new edge is contracted
    as on the serial path (``absorb_edge_einsum``, in ``extra['absorb_slices']`` slices spread over
    ``extra['slice_devices']``, each slice / worker share checkpointed with
    ``absorb_checkpoint``); the corners as without slices.
    """
    from ._env_contractions import update_env_dir, absorb_edge_einsum, _einsum_ok
    import torch
    import torch.utils.checkpoint
    move = extra['move']
    if extra.get('absorb') == 'einsum' and _einsum_ok(args[0]):
        A, T, P0, P1 = args[:4]  # update_env_fetch_args order; serial: edge(move, T, A, P0, P1)
        edge = absorb_edge_einsum(move, T, A, P0, P1, checkpoint=bool(extra.get('absorb_checkpoint')),
                                  slices=extra.get('absorb_slices', 0), devices=extra.get('slice_devices'))
        corners = update_env_dir(move, None, None, None, None, *args[4:])[1:]
        return (edge / edge.norm(p='inf'), *corners)
    if extra.get('absorb_checkpoint') and torch.is_grad_enabled():
        # keep only the inputs; the absorption is re-contracted in the backward
        return torch.utils.checkpoint.checkpoint(update_env_dir, move, *args, use_reentrant=False)
    return update_env_dir(move, *args)


_STAGE_COMPUTE = {
    'stage12': _stage12_compute,
    'stage3': _stage3_compute,
}


def _serialize_outputs(outs):
    """Tuple of yastn Tensors / None -> (output_data, output_metas).

    None entries are preserved as (None, None). Each non-None output
    is split into a torch.Tensor data payload (via _send_payload, which
    routes CPU through numpy to avoid shared-memory aliasing) and a
    level=1 meta dict.
    """
    output_data, output_metas = [], []
    for o in outs:
        if o is None:
            output_data.append(None)
            output_metas.append(None)
            continue
        d = o.to_dict(level=1)
        data = d.pop('data')
        output_data.append(_send_payload(data))
        output_metas.append(d)
    return output_data, output_metas


def _stage_fwd_worker_impl(cfg, device, args, compute_fn, graph_id,
                           saved_graphs):
    """Worker forward.

    When ``autograd`` is True, runs ``compute_fn`` under
    ``enable_grad()`` and stashes the live graph keyed by ``graph_id``
    so the matching backward (``_stage_bwd_via_saved``) can call
    ``torch.autograd.grad`` against the saved leaves and outputs --
    no re-forward needed.  The output ``resolve_lazy(_data)`` view is
    also saved because main-side cotangents arrive conj/neg-resolved
    (forced by ``_send_payload``); yastn ops sometimes leave the bits
    set, which would cause a sign mismatch in ``autograd.grad``.

    ``grad_mask`` (one bool per input, from ``requires_grad`` in main) selects
    the inputs marked ``requires_grad``: an input held constant in main (e.g.
    the site tensors of an env-only linearisation) is recorded as a constant,
    so neither this graph nor a nested slice pool computes its gradient.

    When ``autograd`` is False, runs ``compute_fn`` under
    ``no_grad`` -- inputs are not marked ``requires_grad`` and no
    saved-for-backward graph is built.  Used during CTMRG convergence
    sweeps where main is also in ``torch.no_grad()`` and no backward
    will fire.
    """
    import torch
    from ....backend.backend_torch import resolve_lazy

    autograd, extra, skeleton, flat_data_payload, grad_mask = args

    if autograd:
        flat_data = [_recv_payload(p, device).requires_grad_(m)
                     for p, m in zip(flat_data_payload, grad_mask)]
        yargs = _deserialize_args(skeleton, flat_data, cfg)
        with torch.enable_grad():
            outs = compute_fn(yargs, extra)
            out_data_resolved = [None if o is None else resolve_lazy(o._data)
                                 for o in outs]
        saved_graphs[graph_id] = (flat_data, outs, out_data_resolved)
        if (extra.get('slice_devices') or extra.get('halves', {}).get('devices')) and torch.cuda.is_available():
            # the transients of the pairs / SVDs stay cached on the slice-pool GPUs otherwise,
            # where this worker's slice workers need the memory in the backward
            torch.cuda.empty_cache()
    else:
        flat_data = [_recv_payload(p, device) for p in flat_data_payload]
        yargs = _deserialize_args(skeleton, flat_data, cfg)
        with torch.no_grad():
            outs = compute_fn(yargs, extra)
    return (*_serialize_outputs(outs), extra.get('si_states_out'), extra.get('kcap_out'),
            extra.get('kfallback_out'))


# ===========================================================================
# Worker backward: autograd.grad against the saved graph
# ===========================================================================

def _stage_bwd_via_saved(args, saved_graphs, device):
    """args = (graph_id, cot_payload).

    Looks up the graph saved by the matching forward dispatch and runs
    ``torch.autograd.grad`` directly -- no re-forward.
    ``retain_graph=True`` so that subsequent backward calls (the
    Neumann loop) on the same graph keep working.
    """
    import torch

    graph_id, cot_payload = args
    if graph_id not in saved_graphs:
        raise RuntimeError(
            f"saved graph for graph_id={graph_id} not found "
            f"(expected from prior forward dispatch)")
    flat_data, outs, out_data_resolved = saved_graphs[graph_id]

    out_data_pairs = []
    cot_data = []
    # main sends cotangents for the live (not None) outputs only
    live = [(o, r) for o, r in zip(outs, out_data_resolved) if o is not None]
    for (out, out_resolved), (cot_p, out_meta) in zip(live, cot_payload):
        if out_meta is None or not out_resolved.requires_grad:
            continue
        out_data_pairs.append(out_resolved)
        cot_data.append(_recv_payload(cot_p, device))

    # None = no gradient for that input (main skips it); inputs recorded as constants get none
    want = [i for i, t in enumerate(flat_data) if t.requires_grad]
    if not out_data_pairs or not want:
        return [None] * len(flat_data)

    grads = torch.autograd.grad(
        outputs=out_data_pairs,
        inputs=[flat_data[i] for i in want],
        grad_outputs=cot_data,
        retain_graph=True,
        allow_unused=True,
    )
    res = [None] * len(flat_data)
    for i, g in zip(want, grads):
        res[i] = None if g is None else _send_payload(g)
    return res


# ===========================================================================
# Main-side: per-site stage applies
# ===========================================================================

def _find_ref_config(args):
    from ....tensor import Tensor
    from .._doublePepsTensor import DoublePepsTensor
    for a in args:
        if isinstance(a, Tensor):
            return a.config
        if isinstance(a, DoublePepsTensor):
            return a.bra.config
    raise RuntimeError("no tensor in args to source config from")


def _make_batched_stage_fn(pool, stage):
    """Build a torch.autograd.Function that handles a whole stage's
    batch of per-site dispatches in one pair of (forward, backward).

    Why one Function per batch (not per site): autograd's engine
    traverses Function nodes serially. If each per-site call were its
    own Function, only one worker is busy at a time during backward.
    Bundling all per-site calls of a stage into one Function lets that
    Function's backward submit ALL per-site backward tasks to workers
    concurrently, exactly as the forward already does. This unlocks
    backward parallelism that autograd cannot give us on its own.
    """
    import torch

    class _BatchedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, batch_meta, output_data, *all_input_data):
            ctx.batch_meta = batch_meta
            ctx.n_inputs = len(all_input_data)
            ctx.out_dev = (all_input_data[0].device if all_input_data
                           else output_data[0].device)

            # Workers retain (input_leaves, outputs) under sm['graph_id']
            # for the life of this ctx; backward sends only cotangents.
            # Attach a cleanup handle so when ctx is GC'd (autograd graph
            # freed), workers drop their saved activations.
            rank_to_gids = {}
            for sm in batch_meta:
                gid = sm.get('graph_id')
                if gid is not None:
                    rank_to_gids.setdefault(sm['rank'], []).append(gid)
            if rank_to_gids:
                from ....tensor._oe_blocksparse_mp import _SavedGraphHandle
                ctx._cleanup_handle = _SavedGraphHandle(pool, rank_to_gids)

            return tuple(t.to(ctx.out_dev) for t in output_data)

        @staticmethod
        def backward(ctx, *cotangents):
            n_inputs = ctx.n_inputs
            out_dev = ctx.out_dev
            flat_grads = [None] * n_inputs  # per-input grad accumulator

            # Phase 1: submit all per-site backward tasks concurrently.
            # Send only (graph_id, cotangents) -- workers' saved graphs
            # hold the input leaves.
            txns = []
            for sm in ctx.batch_meta:
                site_cotangents = tuple(cotangents[g] for g in
                                         sm['output_global_indices'])
                cot_payload = [
                    (_send_payload(c), m)
                    for c, m in zip(site_cotangents, sm['output_metas'])
                ]
                payload = (stage + '_bwd', sm['graph_id'], cot_payload)
                txns.append(pool.submit(sm['rank'], payload))

            # Phase 2: collect and accumulate per-input grads. Inputs are
            # deduplicated, so a tensor shared by several jobs gets ONE buffer
            # that each job's contribution is added into as it arrives.
            for sm, txn in zip(ctx.batch_meta, txns):
                msg = pool.wait(txn)
                if msg[0] != stage + '_bwd_done':
                    raise RuntimeError(f"{stage} bwd failed: {msg}")
                grads_payload = msg[1]
                for local_i, gi in enumerate(sm['input_index']):
                    if grads_payload[local_i] is None:
                        continue
                    g = _recv_payload(grads_payload[local_i], out_dev)
                    if flat_grads[gi] is None:
                        flat_grads[gi] = g   # a fresh copy owned here: safe to add into
                    else:
                        flat_grads[gi].add_(g)

            return (None, None) + tuple(flat_grads)

    return _BatchedFn


def _stage_apply_batched(pool, stage, jobs, *, return_info=False):
    """Dispatch many per-site stage tasks concurrently and finalize.

    ``jobs``: list of (rank, extra, args) tuples. Returns a list of
    yastn-output lists (one per job, preserving order).
    With ``return_info=True``, also returns per-job SI diagnostics and
    per-job k-capped sector counts (None when not counted).

    Forward phase: submit all per-site fwd tasks concurrently, wait
    for all results. Backward parallelism is unlocked by bundling all
    per-site calls into one ``_BatchedStageFn`` so that the Function's
    backward can fan out to workers in parallel (autograd alone would
    walk Function nodes serially).

    The grad-enabled state at dispatch time is threaded through to
    workers: when main is in ``torch.no_grad()`` (CTMRG convergence
    sweeps), workers also run under ``no_grad``, skip
    ``requires_grad_(True)`` on inputs, and don't stash a graph -- and
    main skips the ``_BatchedFn.apply`` wrap entirely. Under autograd, only
    the inputs that require grad in main are differentiable in the workers
    (``grad_mask``); the others get no gradient in the backward.
    """
    import torch

    autograd_enabled = torch.is_grad_enabled()
    submitted = []
    pending = set()
    try:
        for rank, extra, args in jobs:
            skeleton, flat_data = _serialize_args(args)
            payload = (stage + '_fwd', autograd_enabled, extra, skeleton,
                       _send_payload_tuple(flat_data),
                       tuple(autograd_enabled and t.requires_grad for t in flat_data))
            txn = pool.submit(rank, payload)
            submitted.append((rank, extra, args, skeleton, flat_data, txn))
            pending.add(txn)
        return _finish_stage_batch(pool, stage, submitted, pending, autograd_enabled, return_info)
    except BaseException:
        # Every submitted job can have saved a graph, including jobs whose
        # replies we haven't read. FIFO orders drops after their forwards.
        # Dropping a missing ID (or one already owned by a handle) is safe.
        if autograd_enabled:
            _drop_batch_graphs(pool, submitted)
        # Bound cleanup across the whole batch if a worker stops responding.
        deadline = time.monotonic() + 120.0
        for txn in pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                pool.wait(txn, total_timeout=remaining)
            except Exception:
                # A dead worker or broken channel must not mask the original error.
                break
        raise


def _drop_batch_graphs(pool, submitted):
    by_rank = {}
    for rank, *_, txn in submitted:
        by_rank.setdefault(rank, []).append(txn)
    for rank, ids in by_rank.items():
        pool.drop_graphs(rank, ids)


def _finish_stage_batch(pool, stage, submitted, pending, autograd_enabled, return_info):
    from ....tensor import Tensor

    # ---- Forward wait phase: collect per-job results into batch arrays
    # and build the index maps the batched Function's backward needs.
    all_input_data = []          # flat list of input tensors across jobs
    all_output_data_live = []    # flat list of output tensors (no Nones)
    batch_meta = []              # one dict per job
    job_output_metas_full = []   # per-job, with None entries for boundaries
    job_live_global_idx = []     # per-job: live-output-position -> global idx (or None)
    job_args = []
    job_info = []
    job_kcap = []

    input_slot = {}   # id(data tensor) -> index in all_input_data; inputs stay alive in `submitted`
    for rank, extra, args, skeleton, flat_data, txn in submitted:
        msg = pool.wait(txn)
        pending.remove(txn)
        if msg[0] != stage + '_fwd_done':
            raise RuntimeError(f"{stage} fwd failed: {msg}")
        output_payload = msg[1]
        output_metas = msg[2]
        job_info.append(msg[3])
        job_kcap.append((msg[4], msg[5]))
        output_data = [None if a is None else _recv_payload(a)
                       for a in output_payload]

        # Register this job's inputs in the global flat list, each distinct
        # tensor once (neighbouring jobs share env and site tensors).
        input_index = []
        for t in flat_data:
            if id(t) not in input_slot:
                input_slot[id(t)] = len(all_input_data)
                all_input_data.append(t)
            input_index.append(input_slot[id(t)])

        # Register live outputs globally; remember positions.
        live_global = []          # one per output position; None for boundary
        live_metas_only = []      # for backward: order of live outputs
        live_global_indices = []  # only the non-None entries from above
        for od, om in zip(output_data, output_metas):
            if om is None:
                live_global.append(None)
            else:
                gidx = len(all_output_data_live)
                all_output_data_live.append(od)
                live_global.append(gidx)
                live_metas_only.append(om)
                live_global_indices.append(gidx)

        batch_meta.append({
            'rank': rank,
            'input_index': input_index,   # job input position -> index in all_input_data
            'output_metas': live_metas_only,
            'output_global_indices': live_global_indices,
            # graph_id == forward dispatch's txn. Worker saved its
            # autograd graph under this key; backward looks it up.
            'graph_id': txn,
        })
        job_output_metas_full.append(output_metas)
        job_live_global_idx.append(live_global)
        job_args.append(args)

    # ---- Wrap the whole batch in one autograd Function (or short-
    #      circuit under no_grad, in which case workers built no graphs
    #      and there is nothing for backward to consume).
    n_live = len(all_output_data_live)
    if n_live > 0:
        if autograd_enabled:
            Fn = _make_batched_stage_fn(pool, stage)
            out_tensors_flat = Fn.apply(
                batch_meta, tuple(all_output_data_live), *all_input_data)
            if not isinstance(out_tensors_flat, tuple):
                out_tensors_flat = (out_tensors_flat,)
        else:
            out_dev = (all_input_data[0].device if all_input_data
                       else all_output_data_live[0].device)
            out_tensors_flat = tuple(t.to(out_dev)
                                     for t in all_output_data_live)
    else:
        out_tensors_flat = ()
        if autograd_enabled:  # no autograd context to own the cleanup handle
            _drop_batch_graphs(pool, submitted)

    # ---- Reconstruct per-job yastn Tensor lists.
    out_lists = []
    for j, output_metas in enumerate(job_output_metas_full):
        out_yastn = []
        live_global = job_live_global_idx[j]
        ref_config = _find_ref_config(job_args[j])
        for i, m in enumerate(output_metas):
            if m is None:
                out_yastn.append(None)
                continue
            data_t = out_tensors_flat[live_global[i]]
            d = dict(m)
            d['data'] = data_t
            out_yastn.append(Tensor.from_dict(d, config=ref_config))
        out_lists.append(out_yastn)

    return (out_lists, job_info, job_kcap) if return_info else out_lists


# ===========================================================================
# Top-level orchestration
# ===========================================================================

def _projector_pair_sites(env, site, pair):
    """Projector destinations; the first also anchors the recycled SI state."""
    tl, tr, bl, br = (env.nn_site(site, d=d)
                      for d in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return {'rh': (tr, 'hrb', br, 'hrt'),
            'lh': (tl, 'hlb', bl, 'hlt'),
            'tv': (tl, 'vtr', tr, 'vtl'),
            'bv': (bl, 'vbr', br, 'vbl')}[pair]


def _si_state_slot(env, site, name):
    """Respect uncommitted device patches just as the serial path does."""
    if site in env._si_age_patch:
        return env._si_age_patch[site], name
    return env._si_age, (env.site2index(site), name)


def _assign_jobs(n_sites, n_ranks, parallelism):
    """Deterministic job-to-worker assignment for one CTM move.

    A Stage-12 job of a site computes its fused halves and both projector
    pairs. Splitting it into one job per pair spreads the work over more
    workers but computes the halves twice, so a pair job costs well over half
    of a site job. Stage-3 jobs, two per site,
    are independent and of equal cost.

    ``'sites'``
        no split; every job of site ``i`` on rank ``i % n_ranks``.
    ``'intra_site'``
        every site split; jobs dealt round-robin.
    ``'auto'``
        jobs dealt round-robin; only the ``n_sites % n_ranks`` leftover
        sites are split, and only when their pair jobs fit one per rank.
        The busiest worker then runs ``q`` site jobs and one pair job
        instead of ``q + 1`` site jobs. When they do not fit, no split
        can shorten the busiest worker, so none is made.

    Returns ``(stage12, stage3)``: ``stage12`` lists ``(site, pair, rank)``
    with ``pair`` None for a whole-site job, else the index (0 or 1) of the
    pair a split job computes; ``stage3`` gives the rank of each
    ``(site, sub-move)`` job, site-major.
    """
    if parallelism == 'sites' or n_ranks == 1:
        return ([(i, None, i % n_ranks) for i in range(n_sites)],
                [i // 2 % n_ranks for i in range(2 * n_sites)])
    leftover = n_sites % n_ranks
    n_split = (n_sites if parallelism == 'intra_site' else
               leftover if 2 * leftover <= n_ranks else 0)
    jobs = ([(i, None) for i in range(n_sites - n_split)] +
            [(i, p) for i in range(n_sites - n_split, n_sites) for p in (0, 1)])
    return ([(i, p, k % n_ranks) for k, (i, p) in enumerate(jobs)],
            [k % n_ranks for k in range(2 * n_sites)])


def update_core_AD_(env, opts, move, devices):
    """One CTM move, AD-aware distributed.

    Mirrors ``_env_ctm_dist_mp.py::_update_core_D_`` but builds an
    autograd graph in main. Mutates ``env`` in place; the new tensors
    have ``_data`` carrying autograd tracking, so backward through
    ``env``'s output env tensors flows to the original input tensors.

    Jobs are placed on workers by :func:`_assign_jobs` (``opts.parallelism``).
    """
    from ._env_contractions import (
        update_env_fetch_args,
    )

    if move not in 'hv':
        raise NotImplementedError(
            f"AD-aware distributed CTM prototype: "
            f"only moves 'h' and 'v' are supported; got '{move}'")

    pool = get_or_create_pool(devices, env.config)

    # 'h'/'v' moves use one site group containing all sites.
    sites_proj = list(env.sites())
    stage12_ranks, stage3_ranks = _assign_jobs(
        len(sites_proj), pool.n_workers, opts.parallelism)

    # What the worker-side projector path reads. opts_svd carries the full
    # truncation contract of svd_with_truncation (policy, svds_thresh,
    # fix_signs, verbosity, ...); use_qr and cutoff are CTM-level.
    opts_svd = opts.svd_kwargs()
    predict = opts.predict_k_block and opts.partial_svd
    kw_proj = {'use_qr': opts.use_qr, 'cutoff': opts.cutoff,
               'profiling_mode': opts.profiling_mode}

    # ----- Fused halves + projectors: one job per site, or per projector
    # pair for a split site. 'h' move -> pairs (rh, lh); 'v' move -> (tv, bv).
    pairs = ('rh', 'lh') if move == 'h' else ('tv', 'bv')
    stage12_jobs = []
    stage12_meta = []
    for i, p, rank in stage12_ranks:
        site = sites_proj[i]
        job_pairs = pairs if p is None else (pairs[p],)
        tl, tr, bl, br = (env.nn_site(site, d=d)
                          for d in ((0, 0), (0, 1), (1, 0), (1, 1)))
        args = [
            env[tl].l, env[tl].tl, env[tl].t, env.psi[tl],
            env[bl].b, env[bl].bl, env[bl].l, env.psi[bl],
            env[tr].t, env[tr].tr, env[tr].r, env.psi[tr],
            env[br].r, env[br].br, env[br].b, env.psi[br],
        ]
        extra = {'move': move, 'pairs': job_pairs,
                 'opts_svd': opts_svd, 'kwargs': kw_proj}
        extra['halves'] = {'einsum': opts.halves == 'einsum', 'checkpoint': opts.halves_checkpoint}
        if opts.halves_slices:  # sliced as on the serial path, over this worker's slice pool
            extra['halves'].update(slices=opts.halves_slices, devices=opts.slice_devices)
        if opts.partial_svd:
            extra['count_k_capped'] = True
        if predict:
            # previous projectors live in main; same rule and fallback as the serial path
            extra['k_blocks'] = [env._predict_pair_k_block(*_projector_pair_sites(env, site, pair), opts)
                                 for pair in job_pairs]
        if opts.si_enabled:
            from ._env_ctm_SI_projectors import SI_state
            extra['opts_si'] = opts.opts_si
            extra['si_states'] = []
            for pair in job_pairs:
                s0, name0, _, _ = _projector_pair_sites(env, site, pair)
                states, key = _si_state_slot(env, s0, name0)
                extra['si_states'].append(states.get(key, SI_state()))
                args.extend((getattr(env.si_X[s0], name0),
                             getattr(env.si_Y[s0], name0)))
        stage12_jobs.append((rank, extra, args))
        stage12_meta.append((site, job_pairs))
    stage12_results, stage12_info, stage12_kcap = _stage_apply_batched(
        pool, 'stage12', stage12_jobs, return_info=True)
    if opts.partial_svd:
        env.k_capped = getattr(env, 'k_capped', 0) + sum(c or 0 for c, _ in stage12_kcap)
        env.k_fallback = getattr(env, 'k_fallback', 0) + sum(f or 0 for _, f in stage12_kcap)

    for (site, job_pairs), outs, info in zip(
            stage12_meta, stage12_results, stage12_info):
        stride = 4 if opts.si_enabled else 2
        for k, pair in enumerate(job_pairs):
            s0, name0, s1, name1 = _projector_pair_sites(env, site, pair)
            offset = stride * k
            setattr(env.proj[s0], name0, outs[offset])
            setattr(env.proj[s1], name1, outs[offset + 1])
            if opts.si_enabled:
                X, Y = outs[offset + 2:offset + 4]
                if not opts.opts_si.recycle_grad:
                    X, Y = X.detach(), Y.detach()
                setattr(env.si_X[s0], name0, X)
                setattr(env.si_Y[s0], name0, Y)
                states, key = _si_state_slot(env, s0, name0)
                states[key] = info[k]

    env._trivial_projectors_(move, sites_proj)

    # ----- Stage 3: per-site env update. Dispatch runs on a snapshot of
    # env tensors, and writes only happen in the assignment loop after
    # all dispatches have returned -- so reads/writes don't race.
    sub_moves = 'lr' if move == 'h' else 'tb'
    stage3_meta = [(site, mv) for site in sites_proj for mv in sub_moves]
    stage3_jobs = [(rank, {'move': mv, 'absorb_checkpoint': opts.absorb_checkpoint, 'absorb': opts.absorb,
                           'absorb_slices': opts.absorb_slices, 'slice_devices': opts.slice_devices},
                    list(update_env_fetch_args(site, env, mv)))
                   for (site, mv), rank in zip(stage3_meta, stage3_ranks)]
    stage3_results = _stage_apply_batched(pool, 'stage3', stage3_jobs)
    for (site, mv), outs in zip(stage3_meta, stage3_results):
        _assign_stage3_outs(env, site, mv, outs)

    return env


def _assign_stage3_outs(env, site, mv, outs):
    """Place Stage 3 outputs back into env.

    Mirrors the assignment in _env_ctm_dist_mp.py::_update_core_D_.
    """
    res_main, res_corner_a, res_corner_b = outs + [None] * (3 - len(outs))
    if mv == 'l':
        if res_main is not None:
            env[site].l = res_main
        if res_corner_a is not None:
            env[site].tl = res_corner_a
        if res_corner_b is not None:
            env[site].bl = res_corner_b
    elif mv == 'r':
        if res_main is not None:
            env[site].r = res_main
        if res_corner_a is not None:
            env[site].tr = res_corner_a
        if res_corner_b is not None:
            env[site].br = res_corner_b
    elif mv == 't':
        if res_main is not None:
            env[site].t = res_main
        if res_corner_a is not None:
            env[site].tl = res_corner_a
        if res_corner_b is not None:
            env[site].tr = res_corner_b
    elif mv == 'b':
        if res_main is not None:
            env[site].b = res_main
        if res_corner_a is not None:
            env[site].bl = res_corner_a
        if res_corner_b is not None:
            env[site].br = res_corner_b


def _validate_ad_opts(opts, caller):
    """Validate the subset implemented by the AD worker path."""
    bad_moves = sorted(set(opts.moves) - set('hv'))
    if bad_moves:
        raise YastnError(
            f"{caller} supports only simultaneous 'h' and 'v' moves; "
            f"got moves={opts.moves!r}.")
    if '2x2' not in opts.method:
        raise YastnError(
            f"{caller} supports only a 2x2 projector method; "
            f"got method={opts.method!r}.")
    if opts.checkpoint_move is not False:
        raise YastnError(
            f"{caller} does not support checkpoint_move; "
            f"got checkpoint_move={opts.checkpoint_move!r}.")


def update_AD_(env, opts_svd=None, moves=None, method=None, devices=None,
               *, opts=None, **kwargs):
    """One distributed, AD-aware CTM sweep using 2x2 ``h``/``v`` moves.

    Unsupported serial-path features are rejected before a worker pool is
    created, rather than being silently ignored.
    """
    opts = make_ctm_opts(opts if opts is not None else env.default_opts,
                         opts_svd=opts_svd, moves=moves, method=method,
                         devices=devices, **kwargs)
    _validate_ad_opts(opts, 'update_AD_')
    devices = list(opts.devices) if opts.devices else None
    if devices is None:
        raise YastnError("update_AD_ requires a non-empty devices list.")
    env.k_capped = 0  # partial-SVD sectors cut at the solver's k this sweep, see linalg._count_k_capped
    env.k_fallback = 0  # pairs redone at the fixed k because the predicted k was capped
    for mv in opts.moves:
        update_core_AD_(env, opts, mv, devices)
    if opts.partial_svd and not opts.si_enabled:
        log.info("CTM k-capped sectors %d", env.k_capped)
        if opts.predict_k_block:
            log.info("CTM k_block fallback pairs %d", env.k_fallback)
    return env


def iterate_AD_(env, opts_svd=None, moves=None, method=None, max_sweeps=None,
                devices=None, *, opts=None, **kwargs):
    """Generator: forward CTMRG convergence loop, AD-aware distributed.

    Drop-in replacement for ``_env_ctm_dist_mp.iterate_D_`` at the
    multi-device call site in ``FixedPoint.get_converged_env``. Yields
    a ``CTMRG_out`` after each sweep so the outer loop can check
    convergence the same way it does for ``iterate_D_``.

    Wins over ``iterate_D_``:
      - Persistent worker pool (one spawn cost across the whole run,
        not per ``fp_ctmrg`` call).
      - Per-rank command queues (no shared-task-queue contention).
      - Batched per-stage dispatch.

    Runs each sweep under ``torch.no_grad()`` because this is the forward
    CTMRG convergence loop. Workers therefore skip differentiable leaves and
    saved graphs, and the main process skips the custom autograd wrapper.
    """
    import torch
    from ._env_ctm import CTMRG_out

    opts = make_ctm_opts(opts if opts is not None else env.default_opts,
                         opts_svd=opts_svd, moves=moves, method=method,
                         max_sweeps=max_sweeps, devices=devices, **kwargs)
    _validate_ad_opts(opts, 'iterate_AD_')
    if not opts.devices:
        raise YastnError("iterate_AD_ requires a non-empty devices list.")

    # Convergence is checked by the outer fixed-point loop; this generator only
    # performs and reports the requested CTM sweeps.
    for sweep in range(1, opts.max_sweeps + 1):
        with torch.no_grad():
            update_AD_(env, opts=opts)
        yield CTMRG_out(sweeps=sweep, max_dsv=None,
                        max_D=env.max_D(), converged=False)


# ===========================================================================
# Drop-in replacement for env.update_(...) inside fixed_point_iter
# ===========================================================================

def fp_update_(env_in, ctm_opts_fp, devices=None):
    """The gauge-fixing CTM step, serial or distributed-AD.

    ``devices`` selects between the two. Zero or one device uses the serial
    environment update; two or more use the AD worker path. A plain options
    dict is accepted and normalized to :class:`CTMOpts` here.
    """
    if isinstance(ctm_opts_fp, CTMOpts):
        opts = ctm_opts_fp
        devices = devices or (list(opts.devices) if opts.devices else None)
    else:
        opts = make_ctm_opts(**ctm_opts_fp)
        devices = devices or (list(opts.devices) if opts.devices else None)

    if not devices or len(devices) <= 1:
        return env_in.update_(opts=opts)
    return update_AD_(env_in, opts=opts, devices=devices)
