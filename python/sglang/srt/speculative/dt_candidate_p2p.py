"""Target-owned direct-GPU candidate return for Draft-Target serving.

The Target allocates one bounded CUDA arena and one notification row per
candidate slot. A Draft maps the advertised allocations, copies candidate
tokens directly into the reserved Target row, writes authenticated metadata,
and publishes the slot generation last. After the Draft transport reports its
stream completion, the Target enqueues one tiny metadata D2H and observes a
CUDA event without blocking the scheduler thread.

With DT_GPU_READY_RECORD=1 the Target also shares a same-host /dev/shm file
of per-slot READY records.  The Draft queues the candidate copy, metadata words
and then the record (generation last) on its push stream, so the Target CPU
observes READY from host memory without waiting for a Draft-side completion
poll or the direct notice.  The notice stays as the retirement/fallback path.

With DT_PUSH_COMPLETION_RECORD=1 the Draft also queues a per-slot
completion record into a second shared file for every local row of the
wave — payload words first, the reservation's authorization nonce (the seq
word) published last, all with cuStreamWriteValue32 memops on the push
stream.  For a negotiated Target the record carries a superset of the
READY record words, so the legacy READY record writes and the ZMQ
completion notice are both skipped: the Target observes READY only by
scanning the completion records from host memory.  The native record
observer (one thread per arena) performs that scan plus the full per-record
validation (nonce, generation, transfer hash, producer tag) and marks each
match READY in a per-slot native table the moment the record lands, so the
scheduler thread's poll() only snapshots the table and applies the slot
state machine; batch selection, freeze, and launch stay on the scheduler
loop (issue #225).  No custom CUDA library
is built on either setting: the publication is stream memops end to end
(issue #208 round 3: the batched publication kernel this replaces cost
~6% TPOT p90 on 3T2D in the CI A/B and in the interleaved reproduction,
so the kernel path was retired again).

Request, assignment, timeout, and retirement policy remain in the existing DT
controller/router.  This module owns only allocation-relative CUDA transport
and the local slot lifecycle.
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import logging
import mmap
import os
import secrets
import subprocess
import time
import uuid
import zlib
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from threading import Lock

import msgspec
import numpy as np
import torch
import zmq

from sglang.srt.speculative.dt_cuda_ipc import (
    CopySegment,
    CudaIpcMappingCache,
    CudaIpcRuntime,
    register_buffers,
)
from sglang.srt.speculative.dt_driver_stats import DRIVER_CALL_STATS

# Issue #303 (Q8): with tracing on, time the scheduler thread's CUDA event
# queries for the driver-call histogram; with it off there is no extra work.
_PROFILE_DRIVER_CALLS = bool(os.environ.get("DT_PROFILE_DIR"))

METADATA_WORDS = 5
GENERATION_WORD = 0
NONCE_LOW_WORD = 1
NONCE_HIGH_WORD = 2
VALID_LENGTH_WORD = 3
ROOT_TOKEN_WORD = 4
COMPLETION_RETRY_NS = 100_000_000
COMPLETION_MAX_ATTEMPTS = 100
# Queue bursts instead of silently dropping them: at the measured standalone
# rate (~3k notices/s per Target with retries) a multi-second Target prefill
# stall alone overflows a 4096-deep ROUTER queue.
COMPLETION_SOCKET_HWM = 65536
# One poll call must be able to empty a full queue; the time cap keeps a
# pathological flood from taxing the scheduler thread beyond a few ms.
COMPLETION_POLL_MAX_MESSAGES = COMPLETION_SOCKET_HWM
COMPLETION_POLL_MAX_NS = 4_000_000
# Stop burn-retrying into a full pipe after this many consecutive EAGAINs
# per Target socket; the next progress call tries again.
COMPLETION_RETRY_EAGAIN_LIMIT = 16
# Bounded, deduplicated deferred-ACK queue (one queued ACK per transfer).
COMPLETION_PENDING_ACK_LIMIT = 4096
RETIRED_TRANSFER_LIMIT = 65536
RING_DEBUG = os.environ.get("DT_RING_DEBUG", "0") == "1"
METADATA_READBACK = os.environ.get("DT_CANDIDATE_METADATA_READBACK", "0") == "1"
GPU_READY_RECORD = os.environ.get("DT_GPU_READY_RECORD", "1") == "1"
# One 32-byte host READY record per slot: the metadata words plus the
# producer tag.  The generation word is written last.
READY_RECORD_WORDS = 8
READY_RECORD_BYTES = READY_RECORD_WORDS * 4
PRODUCER_TAG_WORD = 5
PUSH_COMPLETION_RECORD = os.environ.get("DT_PUSH_COMPLETION_RECORD", "1") == "1"
# Issue #244: issue each push's stream work (copies, publish words, the
# cross-host post, the completion record) from a native worker thread
# instead of the Draft scheduler thread.  On by default (owner Q17);
# DT_PUBLISH_WORKER=0 issues them inline on the scheduler thread.
PUBLISH_WORKER = os.environ.get("DT_PUBLISH_WORKER", "1") == "1"
# Publication selectors for one pushed row: which host record the row's
# memop sequence writes after the five reservation metadata words.
_RECORD_KIND_COMPLETION = 1
_RECORD_KIND_READY = 2
# One 64-byte host completion record per slot: eight u64 words, the seq word
# published last.
COMPLETION_RECORD_WORDS = 8
COMPLETION_RECORD_BYTES = COMPLETION_RECORD_WORDS * 8
COMPLETION_SEQ_WORD = 0
COMPLETION_META_WORD = 1  # generation (low u32), valid length (high u32)
COMPLETION_HASH_WORD = 2  # transfer id hash
COMPLETION_TOKEN_WORD = 3  # root token (low u32), producer tag (high u32)
COMPLETION_PRODUCED_WORD = 4  # %globaltimer publication timestamp (0: memops)
COMPLETION_OFFSET_WORD = 5  # producer's globaltimer->realtime offset (0 = none)

logger = logging.getLogger(__name__)


def producer_tag(draft_session_id: str) -> int:
    """Nonzero 31-bit tag binding a host READY record to its Draft session."""

    return (zlib.crc32(draft_session_id.encode()) & 0x7FFFFFFF) or 1


def transfer_id_hash(transfer_id: str) -> int:
    """64-bit hash binding a host completion record to one transfer id."""

    return int.from_bytes(
        hashlib.blake2b(transfer_id.encode(), digest_size=8).digest(), "little"
    )


def completion_record_words(
    *,
    nonce: int,
    generation: int,
    valid_length: int,
    transfer_hash: int,
    root_token: int,
    producer_tag_value: int,
) -> list[int]:
    """The eight u64 words of one completion record as a cross-host push
    writes them (the same words the same-host memop publication writes;
    produced/offset stay 0: no globaltimer stamp)."""

    words = [0] * COMPLETION_RECORD_WORDS
    words[COMPLETION_SEQ_WORD] = nonce
    words[COMPLETION_META_WORD] = (generation & 0xFFFFFFFF) | (valid_length << 32)
    words[COMPLETION_HASH_WORD] = transfer_hash
    words[COMPLETION_TOKEN_WORD] = (root_token & 0xFFFFFFFF) | (producer_tag_value << 32)
    return words


class _ReadyRecordFile:
    """A /dev/shm mapping of per-slot records shared by Target and Draft."""

    def __init__(
        self,
        path: str,
        *,
        record_bytes: int = READY_RECORD_BYTES,
        slot_count: int = 0,
        create: bool,
    ) -> None:
        if create and slot_count <= 0:
            raise ValueError("record file needs a positive slot count")
        page = mmap.PAGESIZE
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                nbytes = -(-slot_count * record_bytes // page) * page
                os.ftruncate(fd, nbytes)
            else:
                nbytes = os.fstat(fd).st_size
            if nbytes <= 0 or nbytes % record_bytes:
                raise CandidateTransportError("record file has an invalid size")
            self._mm = mmap.mmap(fd, nbytes)
        finally:
            os.close(fd)
        self.path = path
        self.nbytes = nbytes
        self.slot_capacity = nbytes // record_bytes
        self.words = np.frombuffer(self._mm, dtype=np.uint32).reshape(
            self.slot_capacity, record_bytes // 4
        )
        self.host_address = int(self.words.ctypes.data)

    def close(self, *, unlink: bool) -> None:
        self.words = None
        try:
            self._mm.close()
        except BufferError:
            # A caller still holds a view; the mapping dies with the process.
            pass
        if unlink:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass


def _build_record_observer_library() -> Path:
    from sglang.srt.speculative.dt_direct_ring import _build_native_library

    source = Path(__file__).with_name("csrc") / "dt_record_observer.cpp"
    return _build_native_library(
        "dt_record_observer",
        source,
        [
            os.environ.get("CXX", "g++"),
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-ldl",
            "-lpthread",
        ],
        ["--version"],
        "DT_RECORD_OBSERVER_BUILD_DIR",
    )


class _PublishWorker:
    """ctypes owner of the native candidate publish worker (issue #244).

    csrc/dt_publish_worker.cpp: one thread with its own CUDA stream issues
    each push's precomputed job (event wait, copies, publish words, host
    post, event re-record) in FIFO order.  The scheduler thread is its only
    producer; every decision is made before the handoff.

    Under DT_DRAFT_SEND_LOOP (D8) the same thread is also the send/completion
    loop: ``enable_batches`` gives it the scheduler's wake word and the
    ingress landing-release queue, and ``submit_batch`` hands it one
    descriptor per compute batch, whose GPU done it turns into a DONE record
    (``drain_done``) plus the batch's landing releases.  D9: the descriptor
    also carries the batch's late and cross-host push rows, which the loop
    issues at the GPU done, and every push job's completion comes back as a
    PUSH_DONE record (``drain_push_done``).
    """

    # One DONE record: {seq, gpu_done_ns, materialize_ns, proposal_ns, error}.
    DONE_WORDS = 5
    DONE_BATCH = 64
    # One PUSH_DONE record: {kind, id, row, outcome, issued_ns, done_ns}
    # (csrc PushDoneKind / PushOutcome).
    PUSH_DONE_WORDS = 6
    PUSH_DONE_BATCH = 512
    PUSH_DONE_JOB, PUSH_DONE_ROW = 1, 2
    PUSHED, CANCELLED, EXPIRED, FAILED = 0, 1, 2, 3
    # Descriptor push rows (csrc kPushRowWords, PushClass).
    PUSH_ROW_WORDS = 15
    PUSH_LATE_LOCAL, PUSH_CROSS_HOST = 1, 2
    # batch_stats() fields, in the csrc order.
    STATS = (
        "done_seq", "outstanding", "polls", "poll_ns", "cpu_ns", "held_now",
        "held_max", "held_total", "held_pushed", "held_cancelled", "held_expired",
        "late_rows", "cross_rows", "pushes_outstanding",
    )

    @staticmethod
    def library() -> ctypes.CDLL:
        """The built csrc/dt_publish_worker.cpp (no CUDA until create)."""

        from sglang.srt.speculative.dt_direct_ring import _build_native_library

        source = Path(__file__).with_name("csrc") / "dt_publish_worker.cpp"
        return ctypes.CDLL(
            str(
                _build_native_library(
                    "dt_publish_worker",
                    source,
                    [
                        os.environ.get("CXX", "g++"),
                        "-O2",
                        "-std=c++17",
                        "-shared",
                        "-fPIC",
                        "-ldl",
                        "-lpthread",
                    ],
                    ["--version"],
                    "DT_PUSH_COMPLETION_BUILD_DIR",
                )
            )
        )

    def __init__(self, *, device_index: int, priority: int) -> None:
        from sglang.srt.speculative.dt_direct_ring import native_probe

        lib = self.library()
        u64, vp = ctypes.c_uint64, ctypes.c_void_p
        lib.dt_publish_worker_create.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.dt_publish_worker_create.restype = vp
        lib.dt_publish_worker_submit.argtypes = [vp, vp, u64]
        lib.dt_publish_worker_submit.restype = u64
        lib.dt_publish_worker_status.argtypes = [vp, u64]
        lib.dt_publish_worker_status.restype = ctypes.c_int
        lib.dt_publish_worker_drain.argtypes = [vp]
        lib.dt_publish_worker_drain.restype = ctypes.c_int
        lib.dt_publish_worker_destroy.argtypes = [vp]
        lib.dt_publish_worker_destroy.restype = ctypes.c_int
        lib.dt_publish_worker_set_probe.argtypes = [vp, vp]
        lib.dt_publish_worker_set_probe.restype = ctypes.c_int
        lib.dt_publish_worker_enable_batches.argtypes = [
            vp, vp, vp, ctypes.c_uint32, vp, vp, vp, ctypes.c_int
        ]
        lib.dt_publish_worker_enable_batches.restype = ctypes.c_int
        lib.dt_publish_worker_submit_batch.argtypes = [vp, vp, u64]
        lib.dt_publish_worker_submit_batch.restype = u64
        lib.dt_publish_worker_done_drain.argtypes = [vp, vp, u64]
        lib.dt_publish_worker_done_drain.restype = u64
        lib.dt_publish_worker_batch_stats.argtypes = [vp, vp]
        lib.dt_publish_worker_batch_stats.restype = None
        lib.dt_publish_worker_done_seq.argtypes = [vp]
        lib.dt_publish_worker_done_seq.restype = u64
        lib.dt_publish_worker_push_done_drain.argtypes = [vp, vp, u64]
        lib.dt_publish_worker_push_done_drain.restype = u64
        lib.dt_publish_worker_expire_held.argtypes = [vp]
        lib.dt_publish_worker_expire_held.restype = None
        self._priority = priority
        self.batches_enabled = False
        handle = lib.dt_publish_worker_create(device_index, priority)
        if not handle:
            raise CandidateTransportError("candidate publish worker failed to start")
        self._lib = lib
        self._handle = ctypes.c_void_p(handle)
        self.probe = native_probe(lib, "publish_worker")
        if self.probe is not None:
            lib.dt_publish_worker_set_probe(self._handle, self.probe.handle)
        self.status = functools.partial(lib.dt_publish_worker_status, self._handle)

    def submit(self, job: array) -> int:
        """Queue one job (u64 words, see the .cpp layout); returns its ticket."""

        address, count = job.buffer_info()
        ticket = self._lib.dt_publish_worker_submit(self._handle, address, count)
        if not ticket:
            raise CandidateTransportError("candidate publish worker is broken")
        return ticket

    def enable_batches(self, wake, ring_worker, producer_tag_value: int) -> None:
        """Turn the send/completion loop on (D8): the DONE wake bit and the
        ingress landing-release queue this thread will push to.  D9: the
        destination-region and arena layout its late pushes read (csrc
        PushConst order)."""

        import numpy as np

        from sglang.srt.speculative.dt_direct_ring import (
            V2_DEST_DATA_OFFSET,
            V2_DEST_ENTRY_BYTES,
            V2_DEST_META_OFFSET,
            V2_DEST_SEQ_OFFSET,
        )
        from sglang.srt.speculative.dt_wake import WAKE_DONE

        wake_set, wake_handle = wake.native_setter()
        release, ring_handle = ring_worker.landing_release_setter()
        constants = np.array(
            (
                V2_DEST_SEQ_OFFSET, V2_DEST_DATA_OFFSET, V2_DEST_META_OFFSET,
                V2_DEST_ENTRY_BYTES, METADATA_WORDS, COMPLETION_RECORD_BYTES,
                producer_tag_value,
            ),
            dtype=np.uint64,
        )
        if self._lib.dt_publish_worker_enable_batches(
            self._handle, wake_set, wake_handle, WAKE_DONE, release, ring_handle,
            constants.ctypes.data, self._priority,
        ):
            raise CandidateTransportError("send/completion loop could not be enabled")
        self._done = np.empty(self.DONE_BATCH * self.DONE_WORDS, dtype=np.uint64)
        self._push_done = np.empty(
            self.PUSH_DONE_BATCH * self.PUSH_DONE_WORDS, dtype=np.uint64
        )
        self._stats = np.zeros(len(self.STATS), dtype=np.uint64)
        self.batches_enabled = True

    def submit_batch(self, descriptor: array) -> None:
        """Hand one batch descriptor (see the .cpp layout) to the loop."""

        address, count = descriptor.buffer_info()
        if not self._lib.dt_publish_worker_submit_batch(self._handle, address, count):
            raise CandidateTransportError("send/completion loop rejected a descriptor")

    def drain_done(self):
        """The DONE records published since the last drain, one row each."""

        n = self._lib.dt_publish_worker_done_drain(
            self._handle, self._done.ctypes.data, self.DONE_BATCH
        )
        return self._done[: n * self.DONE_WORDS].reshape(-1, self.DONE_WORDS)

    def drain_push_done(self):
        """The PUSH_DONE records published since the last drain, one row each."""

        n = self._lib.dt_publish_worker_push_done_drain(
            self._handle, self._push_done.ctypes.data, self.PUSH_DONE_BATCH
        )
        return self._push_done[: n * self.PUSH_DONE_WORDS].reshape(-1, self.PUSH_DONE_WORDS)

    def expire_held(self) -> None:
        """Shutdown: the loop gives up every held late row at its next pass."""

        self._lib.dt_publish_worker_expire_held(self._handle)

    def done_seq(self) -> int:
        """The last batch seq whose GPU work the loop has seen done."""

        return self._lib.dt_publish_worker_done_seq(self._handle)

    def batch_stats(self):
        """The STATS counters (done_seq and outstanding descriptors first)."""

        self._lib.dt_publish_worker_batch_stats(self._handle, self._stats.ctypes.data)
        return self._stats

    def close(self) -> None:
        rc = self._lib.dt_publish_worker_destroy(self._handle)
        if self.probe is not None:
            self.probe.close()
        if rc:
            raise CandidateTransportError(f"candidate publish worker drain failed ({rc})")


class _RecordObserver:
    """ctypes owner of the native completion-record observer thread.

    The thread validates each armed completion record against the arena's
    expectations (reservation nonce, generation, transfer hash, producer
    tag), classifies it (ready row, authenticated tombstone, authentication
    failure), and publishes it into a per-slot native READY table at the
    moment it lands; the scheduler thread only snapshots the table in
    poll() and applies the slot state machine under the arena lock.  The
    legacy READY-record kind still arrives through an SPSC ring drained by
    poll_ready_records.  This object pins the numpy arrays and mappings the
    thread reads so they outlive it (destroy before unmapping).
    """

    KIND_COMPLETION = 1
    KIND_READY = 2
    _ENTRY_WORDS = 4
    # One snapshot buffer row per C++ READY-table entry: slot, seq,
    # observed_ns, meta, token, produced, offset, kind.
    _READY_ENTRY_WORDS = 8
    # Values mirrored from the ReadyKind enum in dt_record_observer.cpp.
    READY_ROW = 0
    READY_TOMBSTONE = 1
    READY_AUTH_FAILED = 2
    READY_BAD_LENGTH = 3

    def __init__(
        self,
        *,
        slot_count: int,
        completion_words: np.ndarray,
        ready_words: np.ndarray | None,
        record_seq_expected: np.ndarray,
        record_generation: np.ndarray,
        record_hash_expected: np.ndarray,
        record_tag: np.ndarray,
        row_width: int,
    ) -> None:
        lib = ctypes.CDLL(str(_build_record_observer_library()))
        u64, u32, vp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p
        lib.dt_record_observer_create.argtypes = [
            u32,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        ]
        lib.dt_record_observer_create.restype = vp
        lib.dt_record_observer_start.argtypes = [vp]
        lib.dt_record_observer_start.restype = ctypes.c_int
        lib.dt_record_observer_kick.argtypes = [vp]
        lib.dt_record_observer_kick.restype = ctypes.c_int
        lib.dt_record_observer_ready_snapshot.argtypes = [vp, vp, u64]
        lib.dt_record_observer_ready_snapshot.restype = u64
        lib.dt_record_observer_ready_pending.argtypes = [vp]
        lib.dt_record_observer_ready_pending.restype = u64
        lib.dt_record_observer_drain.argtypes = [vp, u64, vp, u64]
        lib.dt_record_observer_drain.restype = u64
        lib.dt_record_observer_dropped.argtypes = [vp]
        lib.dt_record_observer_dropped.restype = u64
        lib.dt_record_observer_enable_flush.argtypes = [
            vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.dt_record_observer_enable_flush.restype = ctypes.c_int
        lib.dt_record_observer_flush_failures.argtypes = [vp]
        lib.dt_record_observer_flush_failures.restype = u64
        lib.dt_record_observer_destroy.argtypes = [vp]
        lib.dt_record_observer_destroy.restype = ctypes.c_int
        self._lib = lib
        self._slot_count = int(slot_count)
        # Drain/snapshot buffer size; the C++ ring is sized independently
        # (kRingCapacityFactor in dt_record_observer.cpp), and a smaller
        # buffer only means arrivals survive across more drains.  The READY
        # table is per-slot, so it can never hold more than slot_count new
        # entries between two snapshots.
        self._capacity = 4 * self._slot_count
        self._completion_words = completion_words
        self._ready_words = ready_words
        self._record_seq_expected = record_seq_expected
        self._record_generation = record_generation
        self._record_hash_expected = record_hash_expected
        self._record_tag = record_tag
        ready_base = int(ready_words.ctypes.data) if ready_words is not None else 0
        ready_stride = int(ready_words.strides[0]) if ready_words is not None else 0
        self._handle = lib.dt_record_observer_create(
            self._slot_count,
            int(completion_words.ctypes.data),
            int(completion_words.strides[0]),
            ready_base,
            ready_stride,
            int(record_seq_expected.ctypes.data),
            int(record_generation.ctypes.data),
            int(record_hash_expected.ctypes.data),
            int(record_tag.ctypes.data),
            int(row_width),
            # Record-layout word indices stay single-sourced here; the C++
            # observer receives them rather than mirroring the constants.
            COMPLETION_SEQ_WORD,
            COMPLETION_META_WORD,
            GENERATION_WORD,
            COMPLETION_HASH_WORD,
            COMPLETION_TOKEN_WORD,
            COMPLETION_PRODUCED_WORD,
            COMPLETION_OFFSET_WORD,
        )
        if not self._handle:
            raise CandidateTransportError("native record observer could not be created")
        if lib.dt_record_observer_start(self._handle) != 0:
            lib.dt_record_observer_destroy(self._handle)
            self._handle = None
            raise CandidateTransportError("native record observer did not start")
        self._drain_buffer = np.zeros(
            (self._capacity, self._ENTRY_WORDS), dtype=np.uint64
        )
        self._ready_buffer = np.zeros(
            (self._capacity, self._READY_ENTRY_WORDS), dtype=np.uint64
        )

    def snapshot_ready(self) -> list[tuple[int, int, int, int, int, int, int, int]]:
        """Pop the slots that became READY since the last snapshot.

        Each row is (slot, seq, observed_ns, meta, token, produced, offset,
        kind); the record payload words were validated natively at
        observation time, so the caller applies only the slot state machine.
        """

        if not self._handle:
            return []
        count = self._lib.dt_record_observer_ready_snapshot(
            self._handle, self._ready_buffer.ctypes.data, self._capacity
        )
        rows = self._ready_buffer[:count]
        return [tuple(int(v) for v in row) for row in rows]

    def kick(self) -> None:
        """Wake the scan early after authorize() armed the expectations."""

        if self._handle:
            self._lib.dt_record_observer_kick(self._handle)

    @property
    def ready_pending(self) -> int:
        """Published READY-table rows no snapshot has returned yet (issue #303)."""

        if not self._handle:
            return 0
        return int(self._lib.dt_record_observer_ready_pending(self._handle))

    def drain(self, kind: int) -> list[tuple[int, int, int, int]]:
        """Pop up to ``_capacity`` legacy READY-record arrivals."""

        if not self._handle:
            return []
        count = self._lib.dt_record_observer_drain(
            self._handle, kind, self._drain_buffer.ctypes.data, self._capacity
        )
        rows = self._drain_buffer[:count]
        return [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in rows]

    @property
    def dropped(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dt_record_observer_dropped(self._handle))

    def enable_flush(self, device_index: int, target: int, scope: int) -> None:
        """Arm one cuFlushGPUDirectRDMAWrites(target, scope) per scan pass
        that matched a completion record, before its arrivals are published
        (cross-host producers GPUDirect-WRITE their rows, issue #223)."""

        if (
            not self._handle
            or self._lib.dt_record_observer_enable_flush(
                self._handle, device_index, target, scope
            )
            != 0
        ):
            raise CandidateTransportError("record observer cannot flush GPUDirect writes")

    @property
    def flush_failures(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dt_record_observer_flush_failures(self._handle))

    def destroy(self) -> None:
        if not self._handle:
            return
        self._lib.dt_record_observer_destroy(self._handle)
        self._handle = None
        # The thread is joined; release the pins so a later record-file
        # close() finds no live numpy view of the mapping.
        self._completion_words = None
        self._ready_words = None
        self._record_seq_expected = None
        self._record_generation = None
        self._record_hash_expected = None
        self._record_tag = None


class CandidateTransportError(RuntimeError):
    pass


class _RingDebugLog:
    """Rate-limited DT_RING_DEBUG=1 counters for the completion channel."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.total: dict[str, int] = {}
        self.window: dict[str, int] = {}
        self.last_emit_ns = time.monotonic_ns()
        self.last_call_ns = 0
        self.max_gap_ns = 0

    def note_call(self, now_ns: int) -> None:
        if self.last_call_ns:
            gap = now_ns - self.last_call_ns
            if gap > self.max_gap_ns:
                self.max_gap_ns = gap
        self.last_call_ns = now_ns

    def bump(self, key: str, count: int = 1) -> None:
        self.total[key] = self.total.get(key, 0) + count
        self.window[key] = self.window.get(key, 0) + count

    def maybe_emit(self, now_ns: int, *, force: bool = False, extra: str = "") -> None:
        if not force and now_ns - self.last_emit_ns < 1_000_000_000:
            return
        self.last_emit_ns = now_ns
        gap_ms = self.max_gap_ns / 1e6
        self.max_gap_ns = 0
        window, self.window = self.window, {}
        logger.info(
            "DT_RING_DEBUG %s: window=%s total=%s max_call_gap_ms=%.1f%s",
            self.label,
            dict(sorted(window.items())),
            dict(sorted(self.total.items())),
            gap_ms,
            extra,
        )


class CandidateSlotState(StrEnum):
    FREE = "free"
    ARMED = "armed"
    READY = "ready"
    READING = "reading"
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class CandidateCompletion:
    transfer_id: str
    slot_id: int
    generation: int
    authorization_nonce: int
    valid_length: int
    root_token: int
    draft_instance_id: str
    draft_session_id: str
    observed_ns: int
    notice_queued_ns: int = 0
    notice_received_ns: int = 0
    metadata_submitted_ns: int = 0
    metadata_gpu_ns: int = 0
    ready_source: str = "notice"
    # %globaltimer stamp written by the producer's completion kernel and the
    # publication->discovery latency derived from it using the record's
    # producer-stamped globaltimer offset; both 0 on paths that have no
    # GPU-stamped record (notice, READY record) or an uncalibrated producer.
    producer_globaltimer_ns: int = 0
    delivery_ns: int = 0


@dataclass(slots=True)
class _CandidateSlot:
    generation: int = 0
    state: CandidateSlotState = CandidateSlotState.FREE
    transfer_id: str = ""
    authorization_nonce: int = 0
    wait_stream: torch.cuda.Stream | None = None
    completion_event: torch.cuda.Event | None = None
    metadata_start_event: torch.cuda.Event | None = None
    metadata_host: torch.Tensor | None = None
    draft_instance_id: str = ""
    draft_session_id: str = ""
    completion_draft_instance_id: str = ""
    completion_draft_session_id: str = ""
    completion: CandidateCompletion | None = None
    read_event: torch.cuda.Event | None = None
    cancel_pending: bool = False
    notice_queued_ns: int = 0
    notice_received_ns: int = 0
    metadata_submitted_ns: int = 0


@dataclass(slots=True)
class _PendingCompletionNotice:
    notice: object
    socket: zmq.Socket
    encoded: bytes
    attempts: int = 0
    next_retry_ns: int = 0
    # Sends that failed with EAGAIN (peer queue full).  Tracked separately so
    # the retry budget measures Target silence, not local pipe pressure.
    send_failures: int = 0


class TargetCandidateArena:
    """Bounded fixed-address rows with transport host completion."""

    def __init__(
        self,
        *,
        target_instance_id: str,
        target_session_id: str,
        device: torch.device,
        slot_count: int,
        row_width: int,
        profile_timing: bool = False,
        host_addr: str = "",
        data_port: int = 0,
    ) -> None:
        if not target_instance_id or not target_session_id:
            raise ValueError("Target candidate identity must not be empty")
        if slot_count <= 0 or row_width <= 0:
            raise ValueError("candidate arena dimensions must be positive")
        requested = torch.device(device)
        if requested.type != "cuda":
            raise ValueError("candidate arena requires CUDA")
        self.device_index = (
            torch.cuda.current_device()
            if requested.index is None
            else int(requested.index)
        )
        self.device = torch.device("cuda", self.device_index)
        torch.cuda.set_device(self.device)
        self.target_instance_id = target_instance_id
        self.target_session_id = target_session_id
        self.host_addr = host_addr
        self.data_port = int(data_port)
        self.pool_generation = uuid.uuid4().hex
        self.transport_session = uuid.uuid4().hex
        self.slot_count = int(slot_count)
        self.row_width = int(row_width)
        # Set whenever a completion parks in READY or an assignment lands;
        # poll()'s parked-completion pickup scan runs only while this is set,
        # because nothing else can newly expose a parked completion.
        self._ready_pickup_pending = False
        self._profile_timing = bool(profile_timing)
        self._row_nbytes = self.row_width * 4
        self._metadata_row_nbytes = METADATA_WORDS * 4
        self._runtime = CudaIpcRuntime()
        self.storage = torch.empty(
            (self.slot_count, self.row_width),
            dtype=torch.int32,
            device=self.device,
        )
        self._metadata = torch.zeros(
            (self.slot_count, METADATA_WORDS),
            dtype=torch.int32,
            device=self.device,
        )
        self._allocations, buffers = register_buffers(
            self._runtime,
            (
                (self.storage.data_ptr(), self.storage.nbytes, self._row_nbytes),
                (
                    self._metadata.data_ptr(),
                    self._metadata.nbytes,
                    self._metadata_row_nbytes,
                ),
            ),
        )
        if len(buffers) != 2:
            raise CandidateTransportError("candidate arena registration is incomplete")
        self._data_buffer, self._metadata_buffer = buffers
        self._slots = [_CandidateSlot() for _ in range(self.slot_count)]
        self._active: dict[str, int] = {}
        self._poll_cursor = 0
        # Scanned-state epoch: bumped whenever a slot enters a state that
        # poll_releases / poll_cancelled scan for (READING, or QUARANTINED
        # with cancel_pending; CANCELLED is never assigned).  The scans skip
        # the O(slot_count) sweep entirely while no such slot can exist.
        self._scanned_slot_epoch = 0
        self._release_scan: tuple[int, bool] = (-1, True)
        self._cancel_scan: tuple[int, bool] = (-1, True)
        self._retired_transfers: OrderedDict[str, None] = OrderedDict()
        # Completion events are released here at slot free and reused by the
        # next reservation, instead of creating/destroying one CUDA event per
        # task.  An event is only ever owned by one slot at a time; a freed
        # slot's callers never query it again without a generation check.
        self._event_pool: list[torch.cuda.Event] = []
        self._lock = Lock()
        self._closed = False
        # Cross-host producer sessions (issue #223, accept_remote_producer)
        # and the Target's listener for their authenticated records, which
        # prove a retired-unaccepted round's source read quiescent.
        self._remote_producers: set[str] = set()
        self.remote_record_listener = None
        self.device_uuid = str(torch.cuda.get_device_properties(self.device).uuid)
        self._zmq_context = zmq.Context.instance()
        self._completion_socket = self._zmq_context.socket(zmq.ROUTER)
        self._completion_socket.setsockopt(zmq.LINGER, 0)
        self._completion_socket.setsockopt(zmq.RCVHWM, COMPLETION_SOCKET_HWM)
        self._completion_socket.setsockopt(zmq.SNDHWM, COMPLETION_SOCKET_HWM)
        # Without ROUTER_MANDATORY a ROUTER send to a backlogged or departed
        # peer silently succeeds while dropping the message, which hides ACK
        # loss from every counter.  Mandatory turns the two failure modes
        # into explicit errors: EAGAIN for a full peer queue (retryable),
        # EHOSTUNREACH for a departed peer (droppable).
        self._completion_socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self._completion_socket.bind("tcp://127.0.0.1:*")
        self.completion_endpoint = self._completion_socket.getsockopt_string(
            zmq.LAST_ENDPOINT
        )
        self._notice_decoder = msgspec.msgpack.Decoder()
        self._ack_encoder = msgspec.msgpack.Encoder()
        self._recent_notice_keys: deque[tuple[object, ...]] = deque()
        self._recent_notice_set: set[tuple[object, ...]] = set()
        self._recent_notice_limit = max(16, self.slot_count * 4)
        # ACKs whose send failed are retried on later polls instead of being
        # dropped: a backlogged Draft must not force notice retries.  The
        # queue is bounded and holds at most one ACK per transfer; a revoked
        # producer's entries are purged in revoke_producer.
        self._pending_acks: deque[tuple[bytes, str, bytes]] = deque()
        self._pending_ack_keys: set[tuple[bytes, str]] = set()
        self._ring_debug: _RingDebugLog | None = (
            _RingDebugLog(f"target-arena:{target_instance_id}")
            if RING_DEBUG
            else None
        )
        self._ready_records: _ReadyRecordFile | None = None
        self.ready_record_path = ""
        self._completion_records: _ReadyRecordFile | None = None
        self.completion_record_path = ""
        self._observer: _RecordObserver | None = None
        self._observer_dropped_seen = 0
        if GPU_READY_RECORD or PUSH_COMPLETION_RECORD:
            # Generation/tag a slot's record must carry to become READY; 0 means
            # the slot is not waiting for a record (unassigned, done, cancelled).
            self._record_generation = np.zeros(self.slot_count, dtype=np.uint32)
            self._record_tag = np.zeros(self.slot_count, dtype=np.uint32)
        if GPU_READY_RECORD:
            self._ready_records = _ReadyRecordFile(
                f"/dev/shm/dt-ready-{self.transport_session}",
                slot_count=self.slot_count,
                create=True,
            )
            self.ready_record_path = self._ready_records.path
        if PUSH_COMPLETION_RECORD:
            self._completion_records = _ReadyRecordFile(
                f"/dev/shm/dt-completion-{self.transport_session}",
                record_bytes=COMPLETION_RECORD_BYTES,
                slot_count=self.slot_count,
                create=True,
            )
            self.completion_record_path = self._completion_records.path
            try:
                # The Draft kernel writes through its own registration of the
                # same pages; pin this mapping for the symmetric lifecycle.
                self._runtime.host_register(
                    self._completion_records.host_address,
                    self._completion_records.nbytes,
                )
            except Exception:
                self._completion_words = None
                self.completion_record_path = ""
                self._completion_records.close(unlink=True)
                self._completion_records = None
                raise
            self._completion_words = self._completion_records.words.view(
                np.uint64
            ).reshape(
                self._completion_records.slot_capacity, COMPLETION_RECORD_WORDS
            )
            # Reservation nonce a slot's completion record must carry; 0 means
            # the slot is not waiting for a record (unassigned, done,
            # cancelled).
            self._record_seq_expected = np.zeros(self.slot_count, dtype=np.uint64)
            # Transfer id hash a slot's completion record must carry; armed
            # when the reservation binds its transfer and cleared at free,
            # like the other per-slot expectations.
            self._record_hash_expected = np.zeros(self.slot_count, dtype=np.uint64)
            # The native observer validates each record against these
            # expectations and publishes validated matches into its READY
            # table, so the scheduler thread snapshots the table in poll()
            # instead of draining arrivals and validating them itself.  It is
            # destroyed in close() before the mappings and arrays go away.
            self._observer = _RecordObserver(
                slot_count=self.slot_count,
                completion_words=self._completion_words,
                ready_words=(
                    self._ready_records.words
                    if self._ready_records is not None
                    else None
                ),
                record_seq_expected=self._record_seq_expected,
                record_generation=self._record_generation,
                record_hash_expected=self._record_hash_expected,
                record_tag=self._record_tag,
                row_width=self.row_width,
            )

    @property
    def free_slot_count(self) -> int:
        self.poll_releases()
        with self._lock:
            return sum(slot.state is CandidateSlotState.FREE for slot in self._slots)

    @property
    def quarantined_slot_count(self) -> int:
        with self._lock:
            return sum(
                slot.state is CandidateSlotState.QUARANTINED for slot in self._slots
            )

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def registration(self):
        """Return the incarnation-scoped allocation material sent once."""

        from dt_protocol import (
            TRANSPORT_API_VERSION,
            TRANSPORT_BACKEND_CUDA_IPC,
            TRANSPORT_BACKENDS,
            CandidateArenaRegistration,
            RegionRegistration,
            TransportEndpoint,
        )

        backend = TRANSPORT_BACKENDS[TRANSPORT_BACKEND_CUDA_IPC]
        data_allocation = self._allocations[self._data_buffer.allocation_index]
        metadata_allocation = self._allocations[
            self._metadata_buffer.allocation_index
        ]
        return CandidateArenaRegistration(
            target_instance_id=self.target_instance_id,
            target_session_id=self.target_session_id,
            pool_generation=self.pool_generation,
            transport_session=self.transport_session,
            target_device_id=self.device_index,
            device_uuid=self.device_uuid,
            row_width=self.row_width,
            data_allocation_length=data_allocation.length,
            data_ipc_handle=data_allocation.ipc_handle,
            metadata_allocation_length=metadata_allocation.length,
            metadata_ipc_handle=metadata_allocation.ipc_handle,
            completion_endpoint=self.completion_endpoint,
            ready_record_path=self.ready_record_path,
            completion_record_path=self.completion_record_path,
            host_addr=self.host_addr,
            data_port=self.data_port,
            # The transport-neutral view of the same CUDA-IPC material above;
            # both stay filled so a legacy peer keeps working (#22 step 1).
            transport_api_version=TRANSPORT_API_VERSION,
            capabilities=backend.capabilities,
            transport_endpoint=TransportEndpoint(
                backend=backend.name,
                api_version=backend.api_version,
                endpoint_id=self.transport_session,
                instance_session_id=self.target_session_id,
                uri=self.completion_endpoint,
            ),
            regions=(
                RegionRegistration(
                    region_id=f"{self.transport_session}:data",
                    region_generation=self.pool_generation,
                    length=data_allocation.length,
                    memory_kind="cuda",
                    access=("write",),
                    opaque_handle=data_allocation.ipc_handle,
                ),
                RegionRegistration(
                    region_id=f"{self.transport_session}:metadata",
                    region_generation=self.pool_generation,
                    length=metadata_allocation.length,
                    memory_kind="cuda",
                    access=("write",),
                    opaque_handle=metadata_allocation.ipc_handle,
                ),
            ),
        )

    def _acquire_completion_event(self) -> torch.cuda.Event:
        """Reuse a pooled CUDA event instead of creating one per completion.

        Pool events carry the arena's timing flag; a timing arena therefore
        hands out timed events for both the completion record and the
        optional metadata start record.
        """

        if self._event_pool:
            return self._event_pool.pop()
        return torch.cuda.Event(enable_timing=self._profile_timing)

    def _release_completion_event(self, event: torch.cuda.Event | None) -> None:
        if event is not None:
            self._event_pool.append(event)

    def reserve(self, transfer_id: str):
        """Reserve and arm one entry, returning a protocol descriptor."""

        from dt_protocol import CandidateDestinationRef

        if not transfer_id:
            raise ValueError("candidate transfer id must not be empty")
        with self._lock:
            if self._closed:
                raise CandidateTransportError("candidate arena is closed")
            if transfer_id in self._active:
                raise CandidateTransportError("candidate transfer is already reserved")
            slot_id = next(
                (
                    index
                    for index, slot in enumerate(self._slots)
                    if slot.state is CandidateSlotState.FREE
                ),
                None,
            )
            if slot_id is None:
                raise CandidateTransportError("all candidate arena slots are active")
            slot = self._slots[slot_id]
            generation = slot.generation + 1
            if generation > 0x7FFFFFFF:
                raise CandidateTransportError("candidate slot generation exhausted")
            nonce = secrets.randbits(63) or 1
            # The per-slot readback stream and pinned metadata buffer are
            # retained across generations (_free_locked carries them over):
            # consecutive uses of one slot are serialized by the stream's
            # in-order execution and fenced by the per-arm completion event,
            # so recreating them per reservation only spends CUDA driver
            # calls on the hot path.
            wait_stream = slot.wait_stream
            if wait_stream is None:
                wait_stream = torch.cuda.Stream(device=self.device)
            metadata_host = slot.metadata_host
            if metadata_host is None:
                metadata_host = torch.empty(
                    (METADATA_WORDS,), dtype=torch.int32, device="cpu", pin_memory=True
                )
            slot.generation = generation
            slot.state = CandidateSlotState.ARMED
            slot.transfer_id = transfer_id
            slot.authorization_nonce = nonce
            slot.wait_stream = wait_stream
            slot.completion_event = None
            slot.metadata_start_event = None
            slot.metadata_host = metadata_host
            slot.draft_instance_id = ""
            slot.draft_session_id = ""
            slot.completion = None
            slot.read_event = None
            slot.cancel_pending = False
            slot.notice_queued_ns = 0
            slot.notice_received_ns = 0
            slot.metadata_submitted_ns = 0
            self._active[transfer_id] = slot_id
            if getattr(self, "_record_generation", None) is not None:
                self._record_generation[slot_id] = 0
            if getattr(self, "_record_seq_expected", None) is not None:
                self._record_seq_expected[slot_id] = 0
            if getattr(self, "_record_hash_expected", None) is not None:
                self._record_hash_expected[slot_id] = transfer_id_hash(transfer_id)

        data_allocation = self._allocations[self._data_buffer.allocation_index]
        metadata_allocation = self._allocations[
            self._metadata_buffer.allocation_index
        ]
        return CandidateDestinationRef(
            target_instance_id=self.target_instance_id,
            target_session_id=self.target_session_id,
            pool_generation=self.pool_generation,
            transport_session=self.transport_session,
            transfer_id=transfer_id,
            target_device_id=self.device_index,
            device_uuid=self.device_uuid,
            slot_id=slot_id,
            generation=generation,
            authorization_nonce=nonce,
            dtype="int32",
            row_width=self.row_width,
            nbytes=self._row_nbytes,
            data_allocation_length=data_allocation.length,
            data_allocation_offset=(
                self._data_buffer.allocation_offset + slot_id * self._row_nbytes
            ),
            data_ipc_handle=b"",
            metadata_allocation_length=metadata_allocation.length,
            metadata_allocation_offset=(
                self._metadata_buffer.allocation_offset
                + slot_id * self._metadata_row_nbytes
            ),
            metadata_ipc_handle=b"",
            notification_backend="transport-host-completion",
        )

    def authorize(self, assignment) -> None:
        """Bind an armed descriptor to the Coordinator-selected Draft session."""

        with self._lock:
            slot_id = self._active.get(assignment.transfer_id)
            if slot_id is None:
                if assignment.transfer_id in getattr(self, "_retired_transfers", ()):
                    return
                raise CandidateTransportError("assignment names no active destination")
            slot = self._slots[slot_id]
            if slot.draft_instance_id and (
                slot.draft_instance_id,
                slot.draft_session_id,
            ) == (assignment.draft_instance_id, assignment.draft_session_id):
                if assignment.authorization_nonce != slot.authorization_nonce:
                    raise CandidateTransportError("candidate assignment nonce mismatch")
                # Already authorized for this producer (owner lease at ring
                # write); the slot may have moved on to READING or cancel.
                return
            assignable_cancel = (
                slot.state is CandidateSlotState.QUARANTINED
                and slot.cancel_pending
            )
            if slot.state not in {
                CandidateSlotState.ARMED,
                CandidateSlotState.READY,
            } and not assignable_cancel:
                raise CandidateTransportError("candidate destination is not assignable")
            if assignment.authorization_nonce != slot.authorization_nonce:
                raise CandidateTransportError("candidate assignment nonce mismatch")
            if not assignment.draft_instance_id or not assignment.draft_session_id:
                raise CandidateTransportError("candidate assignment identity is incomplete")
            if slot.draft_instance_id and (
                slot.draft_instance_id,
                slot.draft_session_id,
            ) != (assignment.draft_instance_id, assignment.draft_session_id):
                raise CandidateTransportError("candidate producer assignment changed")
            if slot.completion_draft_instance_id and (
                slot.completion_draft_instance_id,
                slot.completion_draft_session_id,
            ) != (assignment.draft_instance_id, assignment.draft_session_id):
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate host completion producer does not match assignment"
                )
            slot.draft_instance_id = assignment.draft_instance_id
            slot.draft_session_id = assignment.draft_session_id
            self._ready_pickup_pending = True
            if (
                getattr(self, "_record_generation", None) is not None
                and (
                    (slot.state is CandidateSlotState.ARMED and not slot.cancel_pending)
                    or (PUSH_COMPLETION_RECORD and assignable_cancel)
                )
                and not slot.completion_draft_instance_id
            ):
                # A record is accepted only from the assigned producer, so the
                # READY identity is the assignment's, as on the notice path.
                # A cancel-pending slot keeps the expectation so the cancelled
                # push's completion record can authenticate and retire it.
                self._record_tag[slot_id] = producer_tag(assignment.draft_session_id)
                self._record_generation[slot_id] = slot.generation
                if getattr(self, "_record_seq_expected", None) is not None:
                    self._record_seq_expected[slot_id] = slot.authorization_nonce
                # The record may have landed before this assignment armed
                # the expectations; wake the observer so it re-checks this
                # slot within one wake slice instead of after the idle
                # backoff (no wait for the next poll).
                observer = getattr(self, "_observer", None)
                if observer is not None:
                    observer.kick()

    def accept_remote_producer(
        self, draft_session_id: str, *, flush_target: int, flush_scope: int
    ) -> None:
        """Admit one cross-host Draft session as a GPUDirect producer (#223).

        Its rows land in ``storage`` and its completion records in the
        record mapping by RDMA WRITE over one RC queue pair, payload first,
        the seq (nonce) word last.  From here on the native observer issues
        one cuFlushGPUDirectRDMAWrites per scan pass that matched a record,
        before publishing it, so a record seen proves its row visible to the
        arena's GPU readers; the observer's validation and READY table then
        consume it like a same-host GPU-published record.  Decided once per
        producer session at its push-leg connect, never per record.
        """

        observer = self._observer
        if observer is None or self._completion_words is None:
            raise CandidateTransportError(
                "candidate arena has no completion-record observer"
            )
        observer.enable_flush(self.device_index, flush_target, flush_scope)
        with self._lock:
            self._remote_producers.add(draft_session_id)

    def notify_host_completion(
        self,
        transfer_id: str,
        *,
        draft_instance_id: str,
        draft_session_id: str,
        notice_queued_ns: int = 0,
        notice_received_ns: int = 0,
        valid_length: int = 0,
        root_token: int = 0,
    ) -> None:
        """Arm the tiny metadata read after transport reports remote completion.

        A successful completion whose notice carries the published metadata is
        made READY directly: the producer sends the notice only after its push
        event completed, so the payload is already in this arena and the
        readback would only re-read words the authenticated notice states.
        Cancellation tombstones keep the readback, which proves remote
        quiescence before a slot is reused.
        """

        if not draft_instance_id or not draft_session_id:
            raise ValueError("candidate host completion identity is incomplete")
        with self._lock:
            slot_id = self._active.get(transfer_id)
            if slot_id is None:
                return
            slot = self._slots[slot_id]
            identity = (draft_instance_id, draft_session_id)
            observed = (
                slot.completion_draft_instance_id,
                slot.completion_draft_session_id,
            )
            if observed != ("", ""):
                if observed != identity:
                    slot.state = CandidateSlotState.QUARANTINED
                    raise CandidateTransportError(
                        "candidate host completion producer changed"
                    )
                return
            if slot.state not in {
                CandidateSlotState.ARMED,
                CandidateSlotState.QUARANTINED,
            }:
                return
            if slot.draft_instance_id and (
                slot.draft_instance_id,
                slot.draft_session_id,
            ) != identity:
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate host completion producer is unauthorized"
                )
            wait_stream = slot.wait_stream
            metadata_host = slot.metadata_host
            generation = slot.generation
            if wait_stream is None or metadata_host is None:
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate host completion resources are unavailable"
                )
            slot.completion_draft_instance_id = draft_instance_id
            slot.completion_draft_session_id = draft_session_id
            slot.notice_queued_ns = notice_queued_ns
            slot.notice_received_ns = notice_received_ns
            if (
                not METADATA_READBACK
                and valid_length == self.row_width
                and slot.state is CandidateSlotState.ARMED
                and not slot.cancel_pending
            ):
                observed_ns = time.monotonic_ns()
                slot.completion = CandidateCompletion(
                    transfer_id=slot.transfer_id,
                    slot_id=slot_id,
                    generation=slot.generation,
                    authorization_nonce=slot.authorization_nonce,
                    valid_length=valid_length,
                    root_token=root_token,
                    draft_instance_id=draft_instance_id,
                    draft_session_id=draft_session_id,
                    observed_ns=observed_ns,
                    notice_queued_ns=notice_queued_ns,
                    notice_received_ns=notice_received_ns,
                    # No readback is issued; record it as instantaneous so
                    # traces keep one monotonic receive->observe chain.
                    metadata_submitted_ns=observed_ns,
                )
                # Same parked-before-ACK semantics as the readback path: poll()
                # exposes it only once the assignment identity matches.
                slot.state = CandidateSlotState.READY
                self._ready_pickup_pending = True
                return

        timing_enabled = bool(getattr(self, "_profile_timing", False))
        with self._lock:
            event = self._acquire_completion_event()
            start_event = (
                self._acquire_completion_event() if timing_enabled else None
            )
        metadata_submitted_ns = time.monotonic_ns()
        try:
            with torch.cuda.stream(wait_stream):
                if start_event is not None:
                    start_event.record(wait_stream)
                metadata_host.copy_(self._metadata[slot_id], non_blocking=True)
                event.record(wait_stream)
        except Exception:
            with self._lock:
                current_id = self._active.get(transfer_id)
                if current_id == slot_id:
                    self._slots[slot_id].state = CandidateSlotState.QUARANTINED
            raise
        with self._lock:
            if self._active.get(transfer_id) != slot_id:
                return
            slot = self._slots[slot_id]
            if slot.generation != generation:
                raise CandidateTransportError("candidate slot changed while arming")
            slot.completion_event = event
            slot.metadata_start_event = start_event
            slot.metadata_submitted_ns = metadata_submitted_ns

    @staticmethod
    def _notice_key(notice) -> tuple[object, ...]:
        return (
            notice.transfer_id,
            notice.slot_id,
            notice.generation,
            notice.authorization_nonce,
            notice.draft_instance_id,
            notice.draft_session_id,
        )

    def _remember_notice(self, key: tuple[object, ...]) -> None:
        if key in self._recent_notice_set:
            return
        self._recent_notice_keys.append(key)
        self._recent_notice_set.add(key)
        while len(self._recent_notice_keys) > self._recent_notice_limit:
            self._recent_notice_set.discard(self._recent_notice_keys.popleft())

    def _accept_completion_notice(
        self, notice, routing_id: bytes, *, received_ns: int
    ) -> bool:
        """Validate and arm one direct notice; return whether it is ACKable."""

        from dt_protocol import PROTOCOL_VERSION

        dbg = self._ring_debug
        key = self._notice_key(notice)
        if key in self._recent_notice_set:
            if dbg is not None:
                dbg.bump("accept_duplicate")
            return True
        if (
            notice.protocol_version != PROTOCOL_VERSION
            or notice.target_instance_id != self.target_instance_id
            or notice.target_session_id != self.target_session_id
            or notice.pool_generation != self.pool_generation
            or notice.transport_session != self.transport_session
            or not notice.draft_instance_id
            or not notice.draft_session_id
            or routing_id != notice.draft_session_id.encode()
        ):
            if dbg is not None:
                dbg.bump("reject_identity")
                if routing_id != notice.draft_session_id.encode():
                    dbg.bump("reject_identity_routing")
                elif notice.target_session_id != self.target_session_id:
                    dbg.bump("reject_identity_session")
                elif notice.transport_session != self.transport_session:
                    dbg.bump("reject_identity_transport")
                elif notice.pool_generation != self.pool_generation:
                    dbg.bump("reject_identity_pool_generation")
            return False
        with self._lock:
            slot_id = self._active.get(notice.transfer_id)
            if slot_id is None:
                # A notice for a transfer this arena already retired (READY
                # from its host record, read, and freed) is a late duplicate;
                # ACK it so the producer stops retrying.
                retired = notice.transfer_id in self._retired_transfers
                if dbg is not None:
                    dbg.bump(
                        "accept_retired" if retired else "reject_unknown_transfer"
                    )
                    if not retired:
                        dbg.maybe_emit(
                            time.monotonic_ns(),
                            force=True,
                            extra=f" unknown_transfer={notice.transfer_id}",
                        )
                return retired
            if slot_id != notice.slot_id:
                if dbg is not None:
                    dbg.bump("reject_slot_mismatch")
                    dbg.maybe_emit(
                        time.monotonic_ns(),
                        force=True,
                        extra=(
                            f" slot_mismatch transfer={notice.transfer_id}"
                            f" active_slot={slot_id} notice_slot={notice.slot_id}"
                        ),
                    )
                return False
            slot = self._slots[slot_id]
            if (
                slot.generation != notice.generation
                or slot.authorization_nonce != notice.authorization_nonce
            ):
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate direct completion generation/authentication mismatch"
                )
        self.notify_host_completion(
            notice.transfer_id,
            draft_instance_id=notice.draft_instance_id,
            draft_session_id=notice.draft_session_id,
            notice_queued_ns=notice.sent_ns,
            notice_received_ns=received_ns,
            valid_length=0 if notice.cancelled else notice.valid_length,
            root_token=notice.root_token,
        )
        self._remember_notice(key)
        if dbg is not None:
            dbg.bump("accept_new")
        return True

    def revoke_producer(self, draft_session_id: str, *, quiescent: bool) -> int:
        """Retire unfinished slots authorized to a revoked Draft session.

        ``quiescent`` means the producer process is proven gone (it can no
        longer write this arena), so its ARMED or cancel-pending slots free
        now; otherwise they stay quarantined.  READY/READING slots already hold
        a complete payload and follow the normal read lifecycle.
        """

        retired = 0
        with self._lock:
            if quiescent:
                # The producer can no longer write: later cancels of slots it
                # was (or is) assigned need no tombstone.
                revoked = getattr(self, "_revoked_producers", None)
                if revoked is None:
                    revoked = self._revoked_producers = set()
                revoked.add(draft_session_id)
            for slot_id, slot in enumerate(self._slots):
                if slot.draft_session_id != draft_session_id or slot.state not in {
                    CandidateSlotState.ARMED,
                    CandidateSlotState.QUARANTINED,
                }:
                    continue
                if quiescent:
                    self._free_locked(slot_id)
                else:
                    slot.state = CandidateSlotState.QUARANTINED
                retired += 1
        self._drop_peer_pending_acks(draft_session_id.encode())
        return retired

    def has_active(self, transfer_id: str) -> bool:
        with self._lock:
            return transfer_id in self._active

    def _drop_peer_pending_acks(self, routing_id: bytes) -> None:
        """Forget deferred ACKs for a peer that can no longer receive them."""

        if not self._pending_acks:
            return
        self._pending_acks = deque(
            entry for entry in self._pending_acks if entry[0] != routing_id
        )
        self._pending_ack_keys = {
            key for key in self._pending_ack_keys if key[0] != routing_id
        }

    def _defer_ack(self, routing_id: bytes, transfer_id: str, encoded: bytes) -> None:
        """Queue one ACK for a later resend, bounded and deduplicated.

        A full queue drops the newest ACK: the Draft's idempotent notice
        retry regenerates one within COMPLETION_RETRY_NS, so no ACK loss is
        permanent while the producer lives.
        """

        key = (routing_id, transfer_id)
        if key in self._pending_ack_keys:
            return
        if len(self._pending_acks) >= COMPLETION_PENDING_ACK_LIMIT:
            if self._ring_debug is not None:
                self._ring_debug.bump("ack_defer_queue_full")
            return
        self._pending_acks.append((routing_id, transfer_id, encoded))
        self._pending_ack_keys.add(key)
        if self._ring_debug is not None:
            self._ring_debug.bump("ack_deferred_eagain")

    def _flush_pending_acks(self, deadline_ns: int) -> None:
        """Best-effort resend of deferred ACKs within the poll's deadline."""

        dbg = self._ring_debug
        flushed = 0
        while self._pending_acks:
            if flushed and time.monotonic_ns() >= deadline_ns:
                if dbg is not None:
                    dbg.bump("ack_flush_deadline")
                break
            routing_id, transfer_id, encoded = self._pending_acks[0]
            try:
                self._completion_socket.send_multipart(
                    (routing_id, encoded), flags=zmq.NOBLOCK
                )
            except zmq.Again:
                # Peer queue still full; keep the entry for the next poll.
                break
            except zmq.ZMQError as exc:
                if exc.errno != zmq.EHOSTUNREACH:
                    raise
                # Peer is gone: drop its whole queue, the producer revoke
                # path retires its slots separately.
                if dbg is not None:
                    dbg.bump("ack_dropped_peer_gone")
                self._drop_peer_pending_acks(routing_id)
                continue
            self._pending_acks.popleft()
            self._pending_ack_keys.discard((routing_id, transfer_id))
            flushed += 1
            if dbg is not None:
                dbg.bump("ack_sent")
        if dbg is not None and flushed:
            dbg.bump("ack_resent", flushed)

    def poll_completion_notices(
        self,
        *,
        max_messages: int = COMPLETION_POLL_MAX_MESSAGES,
        max_ns: int = COMPLETION_POLL_MAX_NS,
    ) -> int:
        """Drain bounded payload-free Draft completions from the direct endpoint.

        The count cap lets one call empty a full socket queue; the time cap
        bounds how long a flood can hold the scheduler thread.  Both caps only
        engage while a backlog exists — steady-state drains return on the
        first empty read.
        """

        from dt_protocol import (
            PROTOCOL_VERSION,
            CandidateCompletionAck,
            CandidateCompletionNotice,
        )

        if max_messages <= 0:
            raise ValueError("max_messages must be positive")
        if max_ns <= 0:
            raise ValueError("max_ns must be positive")
        dbg = self._ring_debug
        started_ns = time.monotonic_ns()
        if dbg is not None:
            dbg.note_call(started_ns)
        self._flush_pending_acks(started_ns + max_ns)
        accepted = 0
        drained = 0
        timed_out = False
        for _ in range(max_messages):
            if (
                drained % 64 == 0
                and drained > 0
                and time.monotonic_ns() - started_ns >= max_ns
            ):
                timed_out = True
                break
            try:
                parts = self._completion_socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            drained += 1
            if len(parts) != 2:
                if dbg is not None:
                    dbg.bump("malformed_parts")
                continue
            routing_id, payload = parts
            try:
                notice = msgspec.msgpack.decode(payload, type=CandidateCompletionNotice)
            except (msgspec.DecodeError, msgspec.ValidationError):
                if dbg is not None:
                    dbg.bump("malformed_decode")
                continue
            received_ns = time.monotonic_ns()
            if not self._accept_completion_notice(
                notice, routing_id, received_ns=received_ns
            ):
                continue
            ack = CandidateCompletionAck(
                protocol_version=PROTOCOL_VERSION,
                target_instance_id=self.target_instance_id,
                target_session_id=self.target_session_id,
                transport_session=self.transport_session,
                transfer_id=notice.transfer_id,
                generation=notice.generation,
                authorization_nonce=notice.authorization_nonce,
                draft_instance_id=notice.draft_instance_id,
                draft_session_id=notice.draft_session_id,
                accepted_ns=time.monotonic_ns(),
            )
            encoded = self._ack_encoder.encode(ack)
            try:
                self._completion_socket.send_multipart(
                    (routing_id, encoded), flags=zmq.NOBLOCK
                )
                if dbg is not None:
                    dbg.bump("ack_sent")
            except zmq.Again:
                # Do not block Target; resend on a later poll instead of
                # dropping the ACK and depending on the Draft's notice retry.
                self._defer_ack(routing_id, notice.transfer_id, encoded)
            except zmq.ZMQError as exc:
                if exc.errno != zmq.EHOSTUNREACH:
                    raise
                # The Draft is gone; its producer revoke retires its slots.
                if dbg is not None:
                    dbg.bump("ack_dropped_peer_gone")
            accepted += 1
        if dbg is not None:
            if drained:
                dbg.bump("notices_drained", drained)
            if drained == max_messages or timed_out:
                dbg.bump("drain_cap_reached")
                dbg.maybe_emit(
                    time.monotonic_ns(),
                    force=True,
                    extra=(
                        f" drain cap reached drained={drained}"
                        f" timed_out={timed_out}"
                    ),
                )
            dbg.maybe_emit(time.monotonic_ns())
        return accepted

    def poll(self, *, max_queries: int = 64) -> tuple[CandidateCompletion, ...]:
        """Observe ready events with bounded round-robin scanning.

        An authenticated readback whose valid length is 0 is the producer's
        tombstone for a task cancelled before its push; it retires the slot
        instead of completing it (issue #178).
        """

        if max_queries <= 0:
            raise ValueError("max_queries must be positive")
        self.poll_ready_records()
        self.poll_completion_records()
        completed: list[CandidateCompletion] = []
        completed_ids: set[int] = set()
        queries = min(max_queries, self.slot_count)
        for offset in range(queries):
            slot_id = (self._poll_cursor + offset) % self.slot_count
            with self._lock:
                slot = self._slots[slot_id]
                if slot.state is not CandidateSlotState.ARMED:
                    continue
                event = slot.completion_event
            if event is None:
                continue
            try:
                if _PROFILE_DRIVER_CALLS:
                    query_started_ns = time.monotonic_ns()
                    ready = bool(event.query())
                    DRIVER_CALL_STATS.record(
                        "cuda_event_query", time.monotonic_ns() - query_started_ns
                    )
                else:
                    ready = bool(event.query())
            except Exception as exc:
                with self._lock:
                    slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate completion event query failed"
                ) from exc
            if not ready:
                continue
            with self._lock:
                if slot.state is not CandidateSlotState.ARMED:
                    continue
                values = [int(value) & 0xFFFFFFFF for value in slot.metadata_host]
                nonce = values[NONCE_LOW_WORD] | (values[NONCE_HIGH_WORD] << 32)
                if (
                    values[GENERATION_WORD] != slot.generation
                    or nonce != slot.authorization_nonce
                ):
                    slot.state = CandidateSlotState.QUARANTINED
                    raise CandidateTransportError(
                        "candidate notification metadata failed generation/authentication"
                    )
                if values[VALID_LENGTH_WORD] == 0:
                    # Authenticated producer tombstone on a slot this side
                    # had not cancelled yet: the cancelled notice won the
                    # race against this Target's own cancel (issue #178),
                    # and the producer proved on its stream that no
                    # candidate will land. Retire the slot, exactly like
                    # the completion-record tombstone and poll_cancelled
                    # paths, instead of failing the arena.
                    self._free_locked(slot_id)
                    continue
                if values[VALID_LENGTH_WORD] != self.row_width:
                    slot.state = CandidateSlotState.QUARANTINED
                    raise CandidateTransportError(
                        "candidate notification metadata failed generation/authentication"
                    )
                root = values[ROOT_TOKEN_WORD]
                if root & 0x80000000:
                    root -= 1 << 32
                slot.completion = CandidateCompletion(
                    transfer_id=slot.transfer_id,
                    slot_id=slot_id,
                    generation=slot.generation,
                    authorization_nonce=slot.authorization_nonce,
                    valid_length=values[VALID_LENGTH_WORD],
                    root_token=root,
                    draft_instance_id=slot.completion_draft_instance_id,
                    draft_session_id=slot.completion_draft_session_id,
                    observed_ns=time.monotonic_ns(),
                    notice_queued_ns=slot.notice_queued_ns,
                    notice_received_ns=slot.notice_received_ns,
                    metadata_submitted_ns=slot.metadata_submitted_ns,
                    metadata_gpu_ns=(
                        int(
                            slot.metadata_start_event.elapsed_time(event)
                            * 1_000_000
                        )
                        if slot.metadata_start_event is not None
                        else 0
                    ),
                )
                # Completion may beat the assignment ACK.  Retain it in READY
                # but do not expose it to the scheduler until both identities match.
                slot.state = CandidateSlotState.READY
                self._ready_pickup_pending = True
                if (
                    slot.draft_instance_id
                    and (
                        slot.draft_instance_id,
                        slot.draft_session_id,
                    )
                    == (
                        slot.completion_draft_instance_id,
                        slot.completion_draft_session_id,
                    )
                ):
                    completed.append(slot.completion)
                    completed_ids.add(id(slot.completion))
        self._poll_cursor = (self._poll_cursor + queries) % self.slot_count
        # Pick up completions that were parked before their assignment arrived.
        # Only an authorize() or a fresh READY entry (both flagged above, under
        # this same lock) can newly expose a parked completion, so an idle flag
        # makes the full-slot scan provably fruitless.  Membership is by object
        # identity: one completion object exists per slot generation, so
        # identity dedups exactly like dataclass equality would, at O(1).
        with self._lock:
            if not self._ready_pickup_pending:
                return tuple(completed)
            self._ready_pickup_pending = False
            for slot in self._slots:
                if (
                    slot.state is CandidateSlotState.READY
                    and slot.completion is not None
                    and slot.draft_instance_id
                    and (
                        slot.draft_instance_id,
                        slot.draft_session_id,
                    )
                    == (
                        slot.completion_draft_instance_id,
                        slot.completion_draft_session_id,
                    )
                    and id(slot.completion) not in completed_ids
                ):
                    completed.append(slot.completion)
                    completed_ids.add(id(slot.completion))
        return tuple(completed)

    def holds(self, completion: CandidateCompletion) -> bool:
        """Whether ``completion``, returned by an earlier poll(), is still its
        slot's READY completion: the slot was not read, freed, cancelled or
        reused since."""

        with self._lock:
            slot = self._slots[completion.slot_id]
            return slot.state is CandidateSlotState.READY and slot.completion is completion

    def poll_ready_records(self) -> int:
        """Mark assigned ARMED slots READY from GPU-written host records.

        The Draft push stream writes payload, metadata, and record words in
        order, generation last, so a matching generation proves the payload is
        in this arena.  The identity is the assignment's; the producer tag and
        nonce reject records from any other writer.  With the native observer
        running, arrivals were prefiltered there (armed generation word) and
        this only drains them; without it (no observer, e.g. bare test
        arenas) the full-slot scan runs here.
        """

        records = getattr(self, "_ready_records", None)
        if records is None:
            return 0
        observer = getattr(self, "_observer", None)
        if observer is None:
            return self._scan_ready_records()
        accepted = 0
        for _, slot_id, generation, observed_ns in observer.drain(
            _RecordObserver.KIND_READY
        ):
            accepted += self._consume_ready_record(slot_id, generation, observed_ns)
        if self._observer_overflowed(observer):
            accepted += self._scan_ready_records()
        return accepted

    def _scan_ready_records(self) -> int:
        records = self._ready_records
        expected = self._record_generation
        hits = np.flatnonzero(
            (expected != 0) & (records.words[: self.slot_count, 0] == expected)
        )
        if hits.size == 0:
            return 0
        observed_ns = time.monotonic_ns()
        accepted = 0
        for slot_id in hits.tolist():
            accepted += self._consume_ready_record(
                slot_id, int(expected[slot_id]), observed_ns
            )
        return accepted

    def _consume_ready_record(
        self, slot_id: int, generation: int, observed_ns: int
    ) -> int:
        values = [int(value) for value in self._ready_records.words[slot_id]]
        with self._lock:
            expected = self._record_generation
            # The generation matched when the hit was recorded; the slot may
            # have been consumed, disarmed, or rearmed since (generations are
            # monotonic per slot, so a stale hit can never match fresh state).
            if int(expected[slot_id]) != generation:
                return 0
            slot = self._slots[slot_id]
            if (
                slot.cancel_pending
                and getattr(self, "_completion_records", None) is not None
            ):
                # The cancelled push's completion record retires this
                # slot; keep the expectation for poll_completion_records.
                return 0
            expected[slot_id] = 0
            if (
                slot.generation != generation
                or slot.state is not CandidateSlotState.ARMED
                or slot.cancel_pending
                or slot.completion_draft_instance_id
                or not slot.draft_instance_id
            ):
                return 0
            nonce = values[NONCE_LOW_WORD] | (values[NONCE_HIGH_WORD] << 32)
            if (
                nonce != slot.authorization_nonce
                or values[PRODUCER_TAG_WORD] != int(self._record_tag[slot_id])
                or values[VALID_LENGTH_WORD] != self.row_width
            ):
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate READY record failed generation/authentication"
                )
            root = values[ROOT_TOKEN_WORD]
            if root & 0x80000000:
                root -= 1 << 32
            slot.completion_draft_instance_id = slot.draft_instance_id
            slot.completion_draft_session_id = slot.draft_session_id
            slot.completion = CandidateCompletion(
                transfer_id=slot.transfer_id,
                slot_id=slot_id,
                generation=slot.generation,
                authorization_nonce=slot.authorization_nonce,
                valid_length=values[VALID_LENGTH_WORD],
                root_token=root,
                draft_instance_id=slot.draft_instance_id,
                draft_session_id=slot.draft_session_id,
                observed_ns=observed_ns,
                # No notice or readback precedes a record; keep one
                # monotonic chain for traces.
                notice_queued_ns=observed_ns,
                notice_received_ns=observed_ns,
                metadata_submitted_ns=observed_ns,
                ready_source="gpu_record",
            )
            slot.state = CandidateSlotState.READY
            self._ready_pickup_pending = True
            key = (
                slot.transfer_id,
                slot_id,
                slot.generation,
                slot.authorization_nonce,
                slot.draft_instance_id,
                slot.draft_session_id,
            )
        # The direct notice still follows; ACK it as a duplicate.
        self._remember_notice(key)
        return 1

    def poll_completion_records(self) -> int:
        """Apply slots the native observer marked READY since the last poll.

        The Draft push stream queues the candidate copy and then a one-block
        kernel that writes the record payload words, fences system-wide, and
        releases the reservation's authorization nonce (the seq word) last,
        so an observed matching nonce proves every payload word is visible in
        this arena.  The native observer validates each first match against
        the armed expectations (nonce, generation, transfer hash, producer
        tag) at the moment it lands and publishes the classified result
        (ready row, authenticated tombstone, authentication failure) into a
        per-slot native READY table; this method only snapshots the table
        (one native call) and runs the slot state machine under the lock, so
        the scheduler thread never re-reads or re-validates record words.
        A record that beat its assignment ACK is picked up as soon as
        authorize() arms the expectations and kicks the observer, not at the
        next poll's scan.  Quarantine and tombstone semantics are identical
        to the legacy scan path below.  The nonce is unique per reservation,
        so a stale record from a prior reservation or producer can never
        match and slot reuse needs no shared-counter reset.  The identity is
        the assignment's; the generation, transfer id hash and producer tag
        reject records from any other writer.  For a cancel-pending slot the
        authenticated record is the cancelled push's quiescence proof — its
        kernel still publishes the original nonce — and retires the slot
        directly, replacing the suppressed notice's tombstone readback.  An
        authenticated record with valid length 0 is the producer's tombstone
        for a task cancelled before its push (remote tombstones land here)
        and retires the slot the same way, whether or not this side already
        cancelled it.  Accepted completions also carry the record's
        %globaltimer stamp and, when the producer stamped a nonzero
        globaltimer offset, the publication-to-discovery delivery_ns derived
        from both; the monotonic observed-chain fields are unaffected.

        Without the native observer (bare test arenas) the full-slot legacy
        scan with in-Python validation runs instead.
        """

        records = getattr(self, "_completion_records", None)
        if records is None:
            return 0
        observer = getattr(self, "_observer", None)
        if observer is None:
            return self._scan_completion_records()
        if observer.flush_failures:
            raise CandidateTransportError(
                "GPUDirect flush failed; cross-host candidate rows are unproven"
            )
        accepted = 0
        for (
            slot_id,
            seq,
            observed_ns,
            meta,
            token,
            produced,
            offset,
            kind,
        ) in observer.snapshot_ready():
            proof: list[str] = []
            accepted += self._apply_completion_mark(
                slot_id, seq, kind, meta, token, produced, offset, observed_ns, proof
            )
            listener = getattr(self, "remote_record_listener", None)
            if proof and listener is not None:
                # An authenticated record of a cross-host producer -- a
                # tombstone or a successful row -- proves its round's source
                # read complete or never started (issue #223).
                try:
                    listener(proof[0])
                except Exception:  # noqa: BLE001 - the lease stays fenced
                    logger.exception("remote record listener failed for %s", proof[0])
        return accepted

    def ready_pending_count(self) -> int:
        """Rows the observer marked READY that no snapshot has returned yet.

        Issue #303's missed-freeze gauge: a wave frozen now cannot include
        them even though their completion records already landed.  Called
        only from profiled freeze stamps, so the untraced path never pays
        for the native call.
        """

        observer = getattr(self, "_observer", None)
        return observer.ready_pending if observer is not None else 0

    def _observer_overflowed(self, observer: _RecordObserver) -> bool:
        """Report once whether the observer ring overflowed since last drain.

        Overflow is not reachable while the per-slot dedup bounds pending
        arrivals; if it ever happens the matching record is still in its
        mapping, so one legacy full scan recovers it.
        """

        dropped = observer.dropped
        if dropped == self._observer_dropped_seen:
            return False
        self._observer_dropped_seen = dropped
        return True

    def _scan_completion_records(self) -> int:
        expected = self._record_generation
        expected_seq = self._record_seq_expected
        words = self._completion_words
        hits = np.flatnonzero(
            (expected_seq != 0)
            & (words[: self.slot_count, COMPLETION_SEQ_WORD] == expected_seq)
            & (
                (words[: self.slot_count, COMPLETION_META_WORD] & 0xFFFFFFFF)
                == expected
            )
        )
        if hits.size == 0:
            return 0
        observed_ns = time.monotonic_ns()
        accepted = 0
        for slot_id in hits.tolist():
            accepted += self._consume_completion_record(
                slot_id, int(words[slot_id, COMPLETION_SEQ_WORD]), observed_ns
            )
        return accepted

    def _consume_completion_record(
        self, slot_id: int, seq: int, observed_ns: int
    ) -> int:
        words = self._completion_words
        # The nonce was released last; the payload words cannot be
        # reordered before it on this CPU, and the GPU released them
        # beforehand.  A record can only be overwritten after the slot is
        # freed and rearmed, which the seq recheck under the lock detects.
        meta = int(words[slot_id, COMPLETION_META_WORD])
        record_hash = int(words[slot_id, COMPLETION_HASH_WORD])
        token = int(words[slot_id, COMPLETION_TOKEN_WORD])
        produced = int(words[slot_id, COMPLETION_PRODUCED_WORD])
        record_offset = int(words[slot_id, COMPLETION_OFFSET_WORD])
        with self._lock:
            # The seq matched the armed expectation when the hit was
            # recorded; the slot may have been consumed, disarmed, or
            # rearmed since (nonces are unique per reservation, so a stale
            # hit can never match a fresh expectation).
            expected_seq = self._record_seq_expected
            if int(expected_seq[slot_id]) != seq:
                return 0
            # A record is consumable exactly once: a failed authentication
            # must not re-raise on every poll.
            expected_seq[slot_id] = 0
            expected = self._record_generation
            generation = int(expected[slot_id])
            slot = self._slots[slot_id]
            if slot.generation != generation:
                return 0
            if (
                meta & 0xFFFFFFFF != generation
                or record_hash != transfer_id_hash(slot.transfer_id)
                or token >> 32 != int(self._record_tag[slot_id])
            ):
                if slot.cancel_pending:
                    slot.cancel_pending = False
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate completion record failed generation/authentication"
                )
            if meta >> 32 == 0:
                # Authenticated producer tombstone for a task cancelled
                # before its push (a remote tombstone's record lands here):
                # the record is the producer's quiescence proof, so retire
                # the slot whether or not this side already cancelled it
                # (issue #178).
                if slot.state is CandidateSlotState.ARMED or (
                    slot.state is CandidateSlotState.QUARANTINED
                    and slot.cancel_pending
                ):
                    self._free_locked(slot_id)
                    return 1
                return 0
            if meta >> 32 != self.row_width:
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate completion record failed generation/authentication"
                )
            if slot.state is CandidateSlotState.QUARANTINED and slot.cancel_pending:
                # Stream-ordered after the candidate copy, the record is
                # the cancelled push's quiescence proof; no tombstone
                # readback is needed.
                self._free_locked(slot_id)
                return 1
            if (
                slot.state is not CandidateSlotState.ARMED
                or slot.cancel_pending
                or slot.completion_draft_instance_id
                or not slot.draft_instance_id
            ):
                return 0
            root = token & 0xFFFFFFFF
            if root & 0x80000000:
                root -= 1 << 32
            slot.completion_draft_instance_id = slot.draft_instance_id
            slot.completion_draft_session_id = slot.draft_session_id
            slot.completion = CandidateCompletion(
                transfer_id=slot.transfer_id,
                slot_id=slot_id,
                generation=slot.generation,
                authorization_nonce=slot.authorization_nonce,
                valid_length=meta >> 32,
                root_token=root,
                draft_instance_id=slot.draft_instance_id,
                draft_session_id=slot.draft_session_id,
                observed_ns=observed_ns,
                # No notice or readback precedes a record; keep one
                # monotonic chain for traces.
                notice_queued_ns=observed_ns,
                notice_received_ns=observed_ns,
                metadata_submitted_ns=observed_ns,
                ready_source="completion_record",
                producer_globaltimer_ns=produced,
                delivery_ns=(
                    time.time_ns() - (produced + record_offset)
                    if record_offset
                    else 0
                ),
            )
            expected[slot_id] = 0
            slot.state = CandidateSlotState.READY
            self._ready_pickup_pending = True
            key = (
                slot.transfer_id,
                slot_id,
                slot.generation,
                slot.authorization_nonce,
                slot.draft_instance_id,
                slot.draft_session_id,
            )
        # A straggler notice from a mixed-mode producer ACKs as a duplicate.
        self._remember_notice(key)
        return 1

    def _apply_completion_mark(
        self,
        slot_id: int,
        seq: int,
        kind: int,
        meta: int,
        token: int,
        produced: int,
        offset: int,
        observed_ns: int,
        proof: list[str],
    ) -> int:
        """Apply one native READY-table snapshot entry to the slot machine.

        The observer already validated the record (nonce, generation,
        transfer hash, producer tag) and classified it into ``kind`` when it
        landed; this method performs exactly the lock-section of
        ``_consume_completion_record`` -- consume-once disarm, quarantine on
        authentication failure, tombstone and cancel-quiescence retirement,
        and the READY transition -- reading the record fields from the table
        entry instead of re-reading and re-validating the record words.
        An authenticated row or tombstone of a cross-host producer appends
        its transfer id to ``proof``.
        """

        with self._lock:
            # The mark matched the armed expectation when it was recorded;
            # the slot may have been consumed, disarmed, or rearmed since
            # (nonces are unique per reservation, so a stale mark can never
            # match a fresh expectation).
            expected_seq = self._record_seq_expected
            if int(expected_seq[slot_id]) != seq:
                return 0
            # A record is consumable exactly once: a failed authentication
            # must not re-raise on every poll.
            expected_seq[slot_id] = 0
            expected = self._record_generation
            generation = int(expected[slot_id])
            slot = self._slots[slot_id]
            if slot.generation != generation:
                return 0
            if kind == _RecordObserver.READY_AUTH_FAILED:
                if slot.cancel_pending:
                    slot.cancel_pending = False
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate completion record failed generation/authentication"
                )
            if (
                kind != _RecordObserver.READY_BAD_LENGTH
                and slot.draft_session_id in getattr(self, "_remote_producers", ())
            ):
                proof.append(slot.transfer_id)
            if kind == _RecordObserver.READY_TOMBSTONE:
                # Authenticated producer tombstone for a task cancelled
                # before its push (a remote tombstone's record lands here):
                # the record is the producer's quiescence proof, so retire
                # the slot whether or not this side already cancelled it
                # (issue #178).
                if slot.state is CandidateSlotState.ARMED or (
                    slot.state is CandidateSlotState.QUARANTINED
                    and slot.cancel_pending
                ):
                    self._free_locked(slot_id)
                    return 1
                return 0
            if kind == _RecordObserver.READY_BAD_LENGTH:
                slot.state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError(
                    "candidate completion record failed generation/authentication"
                )
            if slot.state is CandidateSlotState.QUARANTINED and slot.cancel_pending:
                # Stream-ordered after the candidate copy, the record is
                # the cancelled push's quiescence proof; no tombstone
                # readback is needed.
                self._free_locked(slot_id)
                return 1
            if (
                slot.state is not CandidateSlotState.ARMED
                or slot.cancel_pending
                or slot.completion_draft_instance_id
                or not slot.draft_instance_id
            ):
                return 0
            root = token & 0xFFFFFFFF
            if root & 0x80000000:
                root -= 1 << 32
            slot.completion_draft_instance_id = slot.draft_instance_id
            slot.completion_draft_session_id = slot.draft_session_id
            slot.completion = CandidateCompletion(
                transfer_id=slot.transfer_id,
                slot_id=slot_id,
                generation=slot.generation,
                authorization_nonce=slot.authorization_nonce,
                valid_length=meta >> 32,
                root_token=root,
                draft_instance_id=slot.draft_instance_id,
                draft_session_id=slot.draft_session_id,
                observed_ns=observed_ns,
                # No notice or readback precedes a record; keep one
                # monotonic chain for traces.
                notice_queued_ns=observed_ns,
                notice_received_ns=observed_ns,
                metadata_submitted_ns=observed_ns,
                ready_source="completion_record",
                producer_globaltimer_ns=produced,
                delivery_ns=(
                    time.time_ns() - (produced + offset) if offset else 0
                ),
            )
            expected[slot_id] = 0
            slot.state = CandidateSlotState.READY
            self._ready_pickup_pending = True
            key = (
                slot.transfer_id,
                slot_id,
                slot.generation,
                slot.authorization_nonce,
                slot.draft_instance_id,
                slot.draft_session_id,
            )
        # A straggler notice from a mixed-mode producer ACKs as a duplicate.
        self._remember_notice(key)
        return 1

    def begin_read(self, completions: list[CandidateCompletion]) -> torch.Tensor:
        """Gather selected rows, fence their last read, and return device tokens."""

        if not completions:
            raise ValueError("candidate gather requires at least one completion")
        slot_ids = []
        with self._lock:
            for completion in completions:
                slot_id = self._active.get(completion.transfer_id)
                if slot_id != completion.slot_id:
                    raise CandidateTransportError("candidate completion slot changed")
                slot = self._slots[slot_id]
                if (
                    slot.state is not CandidateSlotState.READY
                    or slot.generation != completion.generation
                    or slot.completion != completion
                ):
                    raise CandidateTransportError("candidate completion is stale")
                slot.state = CandidateSlotState.READING
                self._scanned_slot_epoch += 1
                slot_ids.append(slot_id)
        # A pageable list upload would block the scheduler until the verify
        # already queued on this stream finishes; stage it in pinned memory.
        indices_cpu = torch.tensor(
            slot_ids, dtype=torch.int64, pin_memory=torch.cuda.is_available()
        )
        indices = indices_cpu.to(self.device, non_blocking=indices_cpu.is_pinned())
        rows = self.storage.index_select(0, indices)
        return rows

    def finish_read(self, completions: list[CandidateCompletion]) -> None:
        """Fence the final gather/broadcast consumer before slot reuse."""

        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        with self._lock:
            for completion in completions:
                slot_id = self._active.get(completion.transfer_id)
                if slot_id != completion.slot_id:
                    raise CandidateTransportError("candidate read slot changed")
                slot = self._slots[slot_id]
                if slot.state is not CandidateSlotState.READING:
                    raise CandidateTransportError("candidate slot is not being read")
                slot.read_event = event

    def poll_releases(self) -> int:
        released = 0
        epoch = self._scanned_slot_epoch
        last_epoch, had_candidates = self._release_scan
        if not had_candidates and last_epoch == epoch:
            return 0
        with self._lock:
            candidates = [
                (index, slot.generation, slot.read_event)
                for index, slot in enumerate(self._slots)
                if slot.state is CandidateSlotState.READING
            ]
        self._release_scan = (epoch, bool(candidates))
        for slot_id, generation, event in candidates:
            if event is None:
                continue
            try:
                if _PROFILE_DRIVER_CALLS:
                    query_started_ns = time.monotonic_ns()
                    ready = bool(event.query())
                    DRIVER_CALL_STATS.record(
                        "cuda_event_query", time.monotonic_ns() - query_started_ns
                    )
                else:
                    ready = bool(event.query())
            except Exception as exc:
                with self._lock:
                    self._slots[slot_id].state = CandidateSlotState.QUARANTINED
                raise CandidateTransportError("candidate read fence query failed") from exc
            if not ready:
                continue
            with self._lock:
                slot = self._slots[slot_id]
                if (
                    slot.state is CandidateSlotState.READING
                    and slot.generation == generation
                ):
                    self._free_locked(slot_id)
                    released += 1
        return released

    def cancel(self, transfer_id: str, *, remote_quiescent: bool = False) -> bool:
        """Cancel safely; uncertain assigned producers quarantine their slot."""

        with self._lock:
            slot_id = self._active.get(transfer_id)
            if slot_id is None:
                return False
            slot = self._slots[slot_id]
            if slot.state is CandidateSlotState.READY:
                self._free_locked(slot_id)
                return True
            if slot.state is CandidateSlotState.READING:
                return False
            if slot.draft_session_id and slot.draft_session_id in getattr(
                self, "_revoked_producers", ()
            ) and slot.state in {CandidateSlotState.ARMED, CandidateSlotState.QUARANTINED}:
                # Its producer was revoked as gone: nothing can still write it.
                self._free_locked(slot_id)
                return True
            if slot.state is CandidateSlotState.QUARANTINED:
                return False
            if not remote_quiescent:
                # Submission can win the Coordinator assignment while its ACK
                # is still in flight.  An unbound slot is therefore not proof
                # that no Draft can write it.  Retain the generation so a late
                # assignment can authenticate the producer and its tombstone.
                slot.state = CandidateSlotState.QUARANTINED
                slot.cancel_pending = True
                self._scanned_slot_epoch += 1
                return False
            self._free_locked(slot_id)
            return True

    def poll_cancelled(self) -> int:
        released = 0
        epoch = self._scanned_slot_epoch
        last_epoch, had_candidates = self._cancel_scan
        if not had_candidates and last_epoch == epoch:
            return 0
        with self._lock:
            candidates = [
                (index, slot.generation, slot.completion_event, slot.cancel_pending)
                for index, slot in enumerate(self._slots)
                if slot.state is CandidateSlotState.CANCELLED
                or (
                    slot.state is CandidateSlotState.QUARANTINED
                    and slot.cancel_pending
                )
            ]
        self._cancel_scan = (epoch, bool(candidates))
        for slot_id, generation, event, needs_remote_proof in candidates:
            if event is None:
                continue
            try:
                ready = bool(event.query())
            except Exception as exc:
                with self._lock:
                    slot = self._slots[slot_id]
                    if slot.generation == generation:
                        slot.state = CandidateSlotState.QUARANTINED
                        slot.cancel_pending = False
                raise CandidateTransportError(
                    "cancelled candidate completion event query failed"
                ) from exc
            if ready:
                with self._lock:
                    slot = self._slots[slot_id]
                    if needs_remote_proof:
                        values = [
                            int(value) & 0xFFFFFFFF for value in slot.metadata_host
                        ]
                        nonce = values[NONCE_LOW_WORD] | (
                            values[NONCE_HIGH_WORD] << 32
                        )
                        if (
                            values[GENERATION_WORD] != generation
                            or nonce != slot.authorization_nonce
                            or values[VALID_LENGTH_WORD] not in {0, self.row_width}
                        ):
                            slot.cancel_pending = False
                            raise CandidateTransportError(
                                "cancelled candidate completion failed authentication"
                            )
                    if (
                        slot.state
                        in {
                            CandidateSlotState.CANCELLED,
                            CandidateSlotState.QUARANTINED,
                        }
                        and slot.generation == generation
                    ):
                        self._free_locked(slot_id)
                        released += 1
        return released

    def close(self) -> tuple[int, int]:
        with self._lock:
            self._closed = True
        self.poll_releases()
        self.poll_cancelled()
        self._completion_socket.close(linger=0)
        if getattr(self, "_observer", None) is not None:
            # Stop and join the observer before the record mappings it
            # polls and the expectation arrays it reads are released.
            self._observer.destroy()
            self._observer = None
        if getattr(self, "_ready_records", None) is not None:
            # Draft mappings keep the inode alive; only the name goes away.
            self._ready_records.close(unlink=True)
            self._ready_records = None
        if getattr(self, "_completion_records", None) is not None:
            self._runtime.host_unregister(self._completion_records.host_address)
            # Release the numpy view first: a live view fails the mmap close
            # with BufferError and leaks the mapping.
            self._completion_words = None
            self.completion_record_path = ""
            # Draft mappings keep the inode alive; only the name goes away.
            self._completion_records.close(unlink=True)
            self._completion_records = None
        return self.active_count, self.quarantined_slot_count

    def _free_locked(self, slot_id: int) -> None:
        slot = self._slots[slot_id]
        self._active.pop(slot.transfer_id, None)
        if slot.transfer_id:
            # A freed slot had a proven completion or a proven-quiescent
            # cancellation; a later assignment for it is stale, not an error.
            retired = self._retired_transfers
            retired[slot.transfer_id] = None
            if len(retired) > RETIRED_TRANSFER_LIMIT:
                retired.popitem(last=False)
        generation = slot.generation
        self._release_completion_event(slot.completion_event)
        self._release_completion_event(slot.metadata_start_event)
        self._slots[slot_id] = _CandidateSlot(
            generation=generation,
            wait_stream=slot.wait_stream,
            metadata_host=slot.metadata_host,
        )
        if getattr(self, "_record_generation", None) is not None:
            self._record_generation[slot_id] = 0
        if getattr(self, "_record_seq_expected", None) is not None:
            self._record_seq_expected[slot_id] = 0
        if getattr(self, "_record_hash_expected", None) is not None:
            self._record_hash_expected[slot_id] = 0


@dataclass(frozen=True, slots=True)
class CandidatePush:
    event: torch.cuda.Event
    transfer_ids: tuple[str, ...]
    submitted_ns: int
    candidate_bytes: int
    cold_mapping_count: int
    start_event: torch.cuda.Event | None = None
    # Publish-worker ticket (0: issued inline); joins the worker's probe stamps.
    ticket: int = 0


class _RemotePushEvent(torch.cuda.Event):
    """Completion event of a push with cross-host rows (issue #223).

    Recorded on the submitting stream after the rows' mirror copies and the
    host functions that post their WRITEs, it is complete only once that
    stream work ran and the Target NIC acknowledged every group's last WRITE
    (the record).  A failed post or completion raises from ``query()`` /
    ``synchronize()``, so the engine's quarantine paths treat a failed RDMA
    push like a failed GPU push.
    """

    def __new__(cls, *, enable_timing: bool = False):
        return super().__new__(cls, enable_timing=enable_timing)

    def __init__(self, *, enable_timing: bool = False) -> None:
        # torch.cuda.Event consumes its kwargs in __new__.
        self._groups: list = []

    def watch(self, groups: list) -> None:
        self._groups = groups

    def _remote_done(self) -> bool:
        pending = [group for group in self._groups if not group.poll()]
        self._groups = pending
        return not pending

    def query(self) -> bool:
        return self._remote_done() and super().query()

    def synchronize(self) -> None:
        super().synchronize()
        from sglang.srt.speculative.dt_rdma import RDMA_OP_TIMEOUT_S

        deadline = time.monotonic() + RDMA_OP_TIMEOUT_S
        while not self._remote_done():
            if time.monotonic() >= deadline:
                raise CandidateTransportError("cross-host candidate push did not complete")
            for group in self._groups:
                group.pusher.reap(1_000_000)


class _WorkerPushEvent(_RemotePushEvent):
    """Completion event of a push the publish worker issues (issue #244).

    The scheduler thread records it on the submitting stream; the worker
    waits on that record, issues the push, and re-records it.  The first
    record may already be complete, so query() stays False until the worker
    reports the re-record issued (the recorded gate of #222), and a failed
    job raises, like a failed RDMA group.
    """

    def gate(self, worker: _PublishWorker, ticket: int) -> None:
        self._worker = worker
        self._ticket = ticket

    def _issued(self) -> bool:
        status = self._worker.status(self._ticket)
        if status < 0:
            raise CandidateTransportError(
                f"candidate publish worker failed (CUDA error {-status})"
            )
        return status == 1

    def query(self) -> bool:
        return self._issued() and super().query()

    def synchronize(self) -> None:
        while not self._issued():
            time.sleep(0)
        super().synchronize()


class _FailedGroup:
    """A cross-host group that can never complete: its push leg is missing."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def poll(self) -> bool:
        raise self.error


class DraftCandidatePushTransport:
    """Map Target destinations and enqueue candidate copy+publication in place."""

    def __init__(
        self,
        *,
        draft_instance_id: str,
        draft_session_id: str,
        device: torch.device,
        profile_timing: bool = False,
        host_addr: str = "",
    ) -> None:
        if not draft_instance_id or not draft_session_id:
            raise ValueError("Draft candidate identity must not be empty")
        requested = torch.device(device)
        if requested.type != "cuda":
            raise ValueError("candidate push requires CUDA")
        self.device_index = (
            torch.cuda.current_device()
            if requested.index is None
            else int(requested.index)
        )
        self.device = torch.device("cuda", self.device_index)
        torch.cuda.set_device(self.device)
        self.draft_instance_id = draft_instance_id
        self.draft_session_id = draft_session_id
        self._profile_timing = bool(profile_timing)
        # This Draft's own host address (--dt-host-addr); a registration whose
        # host_addr differs is cross-host and served over RDMA instead of
        # CUDA IPC (issues #164, #165).
        self._host_addr = host_addr
        # target_instance_id -> (host_addr, data_port) for remote arenas.
        self._remote: dict[str, tuple[str, int]] = {}
        self._runtime = CudaIpcRuntime()
        self._mapping_cache = CudaIpcMappingCache(self._runtime)
        self._registered = {}
        self._completion_sockets: dict[tuple[str, str, str, str], zmq.Socket] = {}
        self._pending_notices: dict[str, _PendingCompletionNotice] = {}
        self._acknowledgements: deque[dict[str, int | str]] | None = (
            deque() if self._profile_timing else None
        )
        self._zmq_context = zmq.Context.instance()
        self._notice_encoder = msgspec.msgpack.Encoder()
        # Target READY record mappings: key -> (file, device base address).
        self._ready_records: dict[tuple[str, str, str, str], tuple[_ReadyRecordFile, int]] = {}
        self._producer_tag = producer_tag(draft_session_id)
        # Target completion record mappings: key -> (file, device base
        # address).
        self._completion_records: dict[tuple[str, str, str, str], tuple[_ReadyRecordFile, int]] = {}
        # Completed candidates are pushed here rather than on the compute
        # stream, where they would queue behind the next Draft batch.
        self.push_stream = torch.cuda.Stream(device=self.device)
        self._publish_worker = (
            _PublishWorker(
                device_index=self.device_index, priority=self.push_stream.priority
            )
            if PUBLISH_WORKER
            else None
        )
        # Cross-host pushes (issue #223): one GPUDirect push leg per remote
        # Target, connected at its first push; a failed connect fails that
        # Target's pushes for good, like a failed leg.
        self._remote_pushers: dict[str, object] = {}
        self._remote_registrations: dict[str, object] = {}
        self._remote_errors: dict[str, BaseException] = {}
        self._closed = False
        # Cumulative scheduler-thread wall time in submit() per push lane
        # (issue #222); the Draft's throttled stats line samples these.
        # cross_host is the GPUDirect return's submit cost (issue #223): the
        # remote rows' leg lookup, mirror-row segment and record words, then
        # their WRITE descriptor groups, the host-function post launch and
        # the push event; same_host is the rest of submit(), including the
        # one batched copy that also carries the remote rows' mirror copies.
        self.submit_lane_ns = {"same_host": 0, "cross_host": 0}
        self._ring_debug: _RingDebugLog | None = (
            _RingDebugLog(f"draft-push:{draft_instance_id}") if RING_DEBUG else None
        )

    @staticmethod
    def _registration_key(value) -> tuple[str, str, str, str]:
        return (
            value.target_instance_id,
            value.target_session_id,
            value.pool_generation,
            value.transport_session,
        )

    def register(self, registration) -> None:
        """Cache one Target arena mapping for later logical descriptors."""

        if self._closed:
            raise CandidateTransportError("candidate push transport is closed")
        if (
            not registration.target_instance_id
            or not registration.target_session_id
            or not registration.pool_generation
            or not registration.transport_session
            or registration.row_width <= 0
            or registration.metadata_words != METADATA_WORDS
            or not registration.data_ipc_handle
            or not registration.metadata_ipc_handle
            or not registration.completion_endpoint
        ):
            raise ValueError("candidate arena registration is incomplete")
        key = self._registration_key(registration)
        if any(
            registered_key[0] == registration.target_instance_id
            and registered_key != key
            for registered_key in self._registered
        ):
            # Replacing an IPC allocation while an old transfer might still
            # write it requires a process-level quiescence proof. Transparent
            # recovery is out of scope, so fail closed instead of invalidating
            # a mapping that may still be referenced by queued CUDA work.
            raise CandidateTransportError(
                "candidate Target incarnation changed; Draft restart is required"
            )
        remote_addr = getattr(registration, "host_addr", "") or ""
        if remote_addr and remote_addr != self._host_addr:
            # Cross-host arena (issue #164): its IPC handles and /dev/shm
            # record files are meaningless from this process.  Remember the
            # data endpoint and skip the mapping, the record files, and the
            # completion DEALER entirely; pushes GPUDirect-WRITE the row and
            # its completion record over RDMA (issue #223).
            self._remote[registration.target_instance_id] = (
                remote_addr,
                int(getattr(registration, "data_port", 0) or 0),
            )
            self._remote_registrations[registration.target_instance_id] = registration
            return
        data_base, _ = self._mapping_cache.map(
            peer_instance_id=registration.target_instance_id,
            peer_session_id=registration.target_session_id,
            pool_generation=registration.pool_generation,
            ipc_handle=registration.data_ipc_handle,
        )
        metadata_base, _ = self._mapping_cache.map(
            peer_instance_id=registration.target_instance_id,
            peer_session_id=registration.target_session_id,
            pool_generation=registration.pool_generation,
            ipc_handle=registration.metadata_ipc_handle,
        )
        previous = self._registered.get(key)
        socket = self._completion_sockets.get(key)
        if socket is None:
            socket = self._zmq_context.socket(zmq.DEALER)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.setsockopt(zmq.SNDHWM, COMPLETION_SOCKET_HWM)
            socket.setsockopt(zmq.RCVHWM, COMPLETION_SOCKET_HWM)
            socket.setsockopt(zmq.IDENTITY, self.draft_session_id.encode())
            socket.connect(registration.completion_endpoint)
            self._completion_sockets[key] = socket
        mapped = (registration, data_base, metadata_base, socket)
        if previous is not None and previous != mapped:
            raise CandidateTransportError("candidate arena registration changed")
        self._registered[key] = mapped
        if (
            GPU_READY_RECORD
            and getattr(registration, "ready_record_path", "")
            and key not in getattr(self, "_ready_records", {})
        ):
            try:
                records = _ReadyRecordFile(registration.ready_record_path, create=False)
            except (OSError, CandidateTransportError):
                # Not the same host or the file is gone: notice-only completion.
                logger.warning(
                    "Target READY record file unavailable, using notices: %s",
                    registration.ready_record_path,
                    exc_info=True,
                )
            else:
                try:
                    device_base = self._runtime.host_register(
                        records.host_address, records.nbytes
                    )
                except Exception:
                    records.close(unlink=False)
                    raise
                self._ready_records[key] = (records, device_base)
        if (
            PUSH_COMPLETION_RECORD
            and getattr(registration, "completion_record_path", "")
            and key not in getattr(self, "_completion_records", {})
        ):
            try:
                records = _ReadyRecordFile(
                    registration.completion_record_path,
                    record_bytes=COMPLETION_RECORD_BYTES,
                    create=False,
                )
            except (OSError, CandidateTransportError):
                # Not the same host or the file is gone: notice-only completion.
                logger.warning(
                    "Target completion record file unavailable, using notices: %s",
                    registration.completion_record_path,
                    exc_info=True,
                )
            else:
                device_base = 0
                try:
                    device_base = self._runtime.host_register(
                        records.host_address, records.nbytes
                    )
                except Exception:
                    if device_base:
                        self._runtime.host_unregister(records.host_address)
                    records.close(unlink=False)
                    raise
                self._completion_records[key] = (records, device_base)

    def has_ready_records(self, tasks: list[object]) -> bool:
        """Whether every task's Target arena accepts GPU-written READY records."""

        records = getattr(self, "_ready_records", None)
        return bool(tasks and records) and all(
            self._registration_key(task.candidate_destination) in records
            for task in tasks
        )

    def has_completion_records(self, tasks: list[object]) -> bool:
        """Whether every task's Target arena accepts GPU-written completion records."""

        records = getattr(self, "_completion_records", None)
        return bool(tasks and records) and all(
            self._registration_key(task.candidate_destination) in records
            for task in tasks
        )

    def _publication_words(self, publications) -> list[int]:
        """One batch's publish edges as flat (address, value) pairs, in issue order.

        The write sets and word order are the publish edges the Target's
        scans acquire on: the reservation metadata generation last, then the
        record's payload words and its own release word last.  They are
        issued as cuStreamWriteValue32 memops, stream-ordered after the
        candidate copy; memops need no SMs, so the publication never competes
        with the proposal kernels (issue #208 round 3).
        """
        words: list[int] = []
        for task, destination, metadata_address, record_address, kind in (
            publications
        ):
            nonce = int(destination.authorization_nonce)
            meta = (
                (NONCE_LOW_WORD, nonce & 0xFFFFFFFF),
                (NONCE_HIGH_WORD, (nonce >> 32) & 0xFFFFFFFF),
                (VALID_LENGTH_WORD, destination.row_width),
                (ROOT_TOKEN_WORD, int(task.next_token_id) & 0xFFFFFFFF),
                # Publish generation last: the Target wait is the acquire edge.
                (GENERATION_WORD, destination.generation),
            )
            for word, value in meta:
                words += (metadata_address + word * 4, value)
            if kind == _RECORD_KIND_READY:
                for word, value in (
                    *meta[:-1],
                    (PRODUCER_TAG_WORD, self._producer_tag),
                    meta[-1],
                ):
                    words += (record_address + word * 4, value)
            if kind == _RECORD_KIND_COMPLETION:
                # 64-byte completion record: payload words first, produced
                # and offset zeroed (a memop cannot sample %globaltimer, so
                # the Target leaves delivery_ns at 0), and the seq word
                # published last, high half before low.  Memops to the same
                # host mapping arrive in issue order — the same edge the
                # READY-record sequence above relies on; a torn seq read
                # mismatches the nonce and is retried, and every payload
                # word is already final when either seq half lands.
                record_hash = transfer_id_hash(task.transfer_id)
                for byte_offset, value in (
                    (8, int(destination.generation)),
                    (12, int(destination.row_width)),
                    (16, record_hash & 0xFFFFFFFF),
                    (20, (record_hash >> 32) & 0xFFFFFFFF),
                    (24, int(task.next_token_id) & 0xFFFFFFFF),
                    (28, self._producer_tag),
                    (32, 0),
                    (36, 0),
                    (40, 0),
                    (44, 0),
                    (4, (nonce >> 32) & 0xFFFFFFFF),
                    (0, nonce & 0xFFFFFFFF),
                ):
                    words += (record_address + byte_offset, value)
        return words

    def _publish_batch_memops(self, publications, stream) -> None:
        """Issue one batch's publish words from this thread, in order."""
        write_value32 = self._runtime._stream_write_value32
        if write_value32 is None:
            raise CandidateTransportError("cuStreamWriteValue32 is unavailable")
        check_driver = self._runtime._check_driver
        c_stream = ctypes.c_void_p(stream.cuda_stream)
        c_uint64 = ctypes.c_uint64
        c_uint32 = ctypes.c_uint32
        c_zero = ctypes.c_uint(0)
        words = iter(self._publication_words(publications))
        for address, value in zip(words, words):
            rc = write_value32(c_stream, c_uint64(address), c_uint32(value), c_zero)
            if rc:
                check_driver(rc, "cuStreamWriteValue32")

    def _mapping(self, destination):
        mapped = self._registered.get(self._registration_key(destination))
        if mapped is None:
            raise CandidateTransportError(
                "candidate destination references an unregistered arena"
            )
        registration, data_base, metadata_base, _socket = mapped
        if (
            registration.target_device_id != destination.target_device_id
            or registration.device_uuid != destination.device_uuid
            or registration.row_width != destination.row_width
            or registration.data_allocation_length
            != destination.data_allocation_length
            or registration.metadata_allocation_length
            != destination.metadata_allocation_length
        ):
            raise CandidateTransportError(
                "candidate destination conflicts with its arena registration"
            )
        return data_base, metadata_base

    def publish_completion(self, tasks: list[object], *, cancelled: bool) -> None:
        """Queue authenticated direct READY notices after producer CUDA completion."""

        from dt_protocol import PROTOCOL_VERSION, CandidateCompletionNotice

        if self._closed:
            raise CandidateTransportError("candidate push transport is closed")
        now_ns = time.monotonic_ns()
        for task in tasks:
            destination = task.candidate_destination
            if destination.target_instance_id in self._remote:
                # The push wrote the completion record over RDMA; no direct
                # notice exists cross-host.
                continue
            mapped = self._registered.get(self._registration_key(destination))
            if mapped is None:
                raise CandidateTransportError(
                    "candidate completion references an unregistered arena"
                )
            registration, _data_base, _metadata_base, socket = mapped
            if (
                not cancelled
                and self._registration_key(destination)
                in getattr(self, "_completion_records", {})
            ):
                # The push stream already published the completion record
                # after the candidate copy; the Target polls it from host
                # memory, so no notice is queued or retried.
                continue
            notice = CandidateCompletionNotice(
                protocol_version=PROTOCOL_VERSION,
                target_instance_id=destination.target_instance_id,
                target_session_id=destination.target_session_id,
                pool_generation=destination.pool_generation,
                transport_session=destination.transport_session,
                transfer_id=task.transfer_id,
                slot_id=destination.slot_id,
                generation=destination.generation,
                authorization_nonce=destination.authorization_nonce,
                draft_instance_id=self.draft_instance_id,
                draft_session_id=self.draft_session_id,
                cancelled=cancelled,
                sent_ns=now_ns,
                valid_length=0 if cancelled else int(destination.row_width),
                root_token=int(task.next_token_id),
            )
            pending = self._pending_notices.get(task.transfer_id)
            if pending is not None:
                if pending.notice != notice:
                    raise CandidateTransportError(
                        "candidate completion transfer identity was reused"
                    )
                continue
            if registration.completion_endpoint == "":
                raise CandidateTransportError("candidate completion endpoint is empty")
            self._pending_notices[task.transfer_id] = _PendingCompletionNotice(
                notice=notice,
                socket=socket,
                encoded=self._notice_encoder.encode(notice),
                next_retry_ns=now_ns,
            )
            if self._ring_debug is not None:
                self._ring_debug.bump(
                    f"notice_queued:{destination.target_instance_id}"
                )
        self.progress_completions(now_ns=now_ns)

    @property
    def pending_completion_count(self) -> int:
        return len(self._pending_notices)

    def progress_completions(
        self, *, max_messages: int = 64, now_ns: int | None = None
    ) -> int:
        """ACK and retry bounded direct notices without blocking Draft."""

        from dt_protocol import PROTOCOL_VERSION, CandidateCompletionAck

        if self._closed:
            return 0
        if max_messages <= 0:
            raise ValueError("max_messages must be positive")
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        dbg = self._ring_debug
        if dbg is not None:
            dbg.note_call(now_ns)
        acknowledged = 0
        # Each Target socket gets its own budget: a busy peer must not starve
        # the ACK stream of the others.
        for key, socket in self._completion_sockets.items():
            budget = max_messages
            socket_received = 0
            while budget:
                try:
                    parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                budget -= 1
                socket_received += 1
                payload = parts[-1]
                try:
                    ack = msgspec.msgpack.decode(payload, type=CandidateCompletionAck)
                except (msgspec.DecodeError, msgspec.ValidationError):
                    if dbg is not None:
                        dbg.bump("ack_malformed")
                    continue
                pending = self._pending_notices.get(ack.transfer_id)
                if pending is None:
                    if dbg is not None:
                        dbg.bump("ack_unknown_transfer")
                    continue
                notice = pending.notice
                if (
                    ack.protocol_version == PROTOCOL_VERSION
                    and ack.target_instance_id == notice.target_instance_id
                    and ack.target_session_id == notice.target_session_id
                    and ack.transport_session == notice.transport_session
                    and ack.generation == notice.generation
                    and ack.authorization_nonce == notice.authorization_nonce
                    and ack.draft_instance_id == self.draft_instance_id
                    and ack.draft_session_id == self.draft_session_id
                ):
                    acknowledgements = getattr(self, "_acknowledgements", None)
                    if acknowledgements is not None:
                        acknowledgements.append(
                            {
                                "transfer_id": ack.transfer_id,
                                "notice_queued_ns": notice.sent_ns,
                                "target_accepted_ns": ack.accepted_ns,
                                "ack_observed_ns": time.monotonic_ns(),
                            }
                        )
                    del self._pending_notices[ack.transfer_id]
                    acknowledged += 1
                elif dbg is not None:
                    dbg.bump("ack_rejected")
            if dbg is not None and socket_received:
                dbg.bump(f"ack_recv:{key[0]}", socket_received)
            if dbg is not None and not budget:
                dbg.bump("ack_budget_exhausted")
        if dbg is not None:
            if acknowledged:
                dbg.bump("ack_accepted", acknowledged)
            dbg.bump("pending_max", 0)  # ensure key exists
            pending_now = len(self._pending_notices)
            if pending_now > dbg.total.get("pending_max", 0):
                dbg.total["pending_max"] = pending_now
        # Backpressure is per Target socket: a full pipe to one Target must
        # not suppress retries owed to healthy Targets in the same call.
        eagain_streaks: dict[int, int] = {}
        for transfer_id, pending in tuple(self._pending_notices.items()):
            if pending.next_retry_ns > now_ns:
                continue
            if (
                pending.attempts >= COMPLETION_MAX_ATTEMPTS
                or pending.send_failures >= COMPLETION_MAX_ATTEMPTS
            ):
                if dbg is not None:
                    dbg.maybe_emit(
                        now_ns,
                        force=True,
                        extra=(
                            f" EXHAUSTED transfer={transfer_id}"
                            f" attempts={pending.attempts}"
                            f" send_failures={pending.send_failures}"
                            f" age_ms={(now_ns - pending.notice.sent_ns) / 1e6:.0f}"
                            f" pending={len(self._pending_notices)}"
                        ),
                    )
                raise CandidateTransportError(
                    "direct candidate completion retry budget exhausted for "
                    f"{transfer_id}"
                )
            socket_key = id(pending.socket)
            if eagain_streaks.get(socket_key, 0) >= COMPLETION_RETRY_EAGAIN_LIMIT:
                # This Target's pipe is full; further sends to it this call
                # are futile and burn CPU that the ACK drain above needs.
                if dbg is not None:
                    dbg.bump("retry_deferred_pipe_full")
                continue
            try:
                pending.socket.send(pending.encoded, flags=zmq.NOBLOCK)
            except zmq.Again:
                eagain_streaks[socket_key] = eagain_streaks.get(socket_key, 0) + 1
                pending.send_failures += 1
                # No attempt is burned: the notice never left this process, so
                # the budget keeps measuring Target silence, not pipe pressure.
                pending.next_retry_ns = now_ns + COMPLETION_RETRY_NS
                if dbg is not None:
                    dbg.bump("retry_send_eagain")
                continue
            eagain_streaks[socket_key] = 0
            if dbg is not None:
                dbg.bump("retry_sent")
            pending.attempts += 1
            pending.next_retry_ns = now_ns + COMPLETION_RETRY_NS
        if dbg is not None:
            dbg.maybe_emit(now_ns)
        return acknowledged

    def pop_acknowledgements(self) -> tuple[dict[str, int | str], ...]:
        queue = getattr(self, "_acknowledgements", None)
        if queue is None:
            return ()
        acknowledgements = tuple(queue)
        queue.clear()
        return acknowledgements

    def submit(self, *, tasks: list[object], candidates: torch.Tensor) -> CandidatePush:
        lane_started_ns = time.monotonic_ns()
        if self._closed:
            raise CandidateTransportError("candidate push transport is closed")
        if not tasks or tuple(candidates.shape) != (
            len(tasks),
            int(tasks[0].candidate_destination.row_width),
        ):
            raise ValueError("candidate batch shape does not match destinations")
        if (
            candidates.device != self.device
            or candidates.dtype is not torch.int32
            or not candidates.is_contiguous()
        ):
            raise ValueError("candidate source must be contiguous int32 CUDA")
        row_bytes = int(candidates.shape[1]) * 4
        for task in tasks:
            self._validate_destination(
                task, task.candidate_destination, row_bytes
            )
        # Cross-host rows (issue #223) copy into the push leg's registered
        # GPU mirror of their Target slot with the same batched copy as the
        # same-host rows; a host function after the copies posts their
        # WRITEs, so no thread waits for the GPU.
        local_tasks = []
        segments = []
        publications = []
        cold = 0
        remote_rows: dict[str, list] = {}
        candidates_ptr = candidates.data_ptr()
        cross_host_ns = 0
        for index, task in enumerate(tasks):
            destination = task.candidate_destination
            if destination.target_instance_id in self._remote:
                row_started_ns = time.monotonic_ns()
                pusher = self._remote_pusher(destination.target_instance_id)
                rows = remote_rows.setdefault(destination.target_instance_id, [])
                if pusher is None:
                    cross_host_ns += time.monotonic_ns() - row_started_ns
                    continue
                segments.append(
                    CopySegment(
                        source_address=candidates_ptr + index * row_bytes,
                        destination_address=pusher.mirror_row(destination.slot_id),
                        length=row_bytes,
                    )
                )
                rows.append((destination.slot_id, True, self._remote_record(task, destination.row_width)))
                cross_host_ns += time.monotonic_ns() - row_started_ns
                continue
            local_tasks.append(task)
            data_base, metadata_base = self._mapping(destination)
            segments.append(
                CopySegment(
                    source_address=candidates_ptr + index * row_bytes,
                    destination_address=(
                        data_base + destination.data_allocation_offset
                    ),
                    length=row_bytes,
                )
            )
            metadata_address = (
                metadata_base + destination.metadata_allocation_offset
            )
            registration_key = self._registration_key(destination)
            completion = self._completion_records.get(registration_key)
            if completion is not None:
                records, device_base = completion
                if destination.slot_id >= records.slot_capacity:
                    raise CandidateTransportError(
                        "completion record slot is out of range"
                    )
                record_address = (
                    device_base + destination.slot_id * COMPLETION_RECORD_BYTES
                )
                kind = _RECORD_KIND_COMPLETION
            else:
                # The completion record carries a superset of the READY record
                # words; only Targets without one take the READY record path.
                record = self._ready_records.get(registration_key)
                if record is None:
                    record_address = 0
                    kind = 0
                else:
                    records, device_base = record
                    if destination.slot_id >= records.slot_capacity:
                        raise CandidateTransportError(
                            "READY record slot is out of range"
                        )
                    record_address = (
                        device_base + destination.slot_id * READY_RECORD_BYTES
                    )
                    kind = _RECORD_KIND_READY
            publications.append(
                (task, destination, metadata_address, record_address, kind)
            )
        stream = torch.cuda.current_stream(self.device)
        start_event = (
            torch.cuda.Event(enable_timing=True)
            if getattr(self, "_profile_timing", False)
            else None
        )
        if start_event is not None:
            start_event.record(stream)
        if getattr(self, "_publish_worker", None) is not None:
            remote_started_ns = time.monotonic_ns()
            groups = self._remote_groups(remote_rows) if remote_rows else []
            cross_host_ns += time.monotonic_ns() - remote_started_ns
            event = self._submit_to_worker(
                stream, segments, self._publication_words(publications), groups,
                enable_timing=start_event is not None,
            )
        else:
            if segments:
                self._runtime.copy_batch_async(tuple(segments), stream.cuda_stream)
            if publications:
                self._publish_batch_memops(publications, stream)
            if remote_rows:
                from sglang.srt.speculative.dt_rdma import CandidatePost

                remote_started_ns = time.monotonic_ns()
                groups = self._remote_groups(remote_rows)
                CandidatePost(groups).launch(stream)
                event = _RemotePushEvent(enable_timing=start_event is not None)
                event.watch(groups)
                cross_host_ns += time.monotonic_ns() - remote_started_ns
            else:
                event = torch.cuda.Event(enable_timing=start_event is not None)
            event.record(stream)
        lane_done_ns = time.monotonic_ns()
        self.submit_lane_ns["cross_host"] += cross_host_ns
        self.submit_lane_ns["same_host"] += lane_done_ns - lane_started_ns - cross_host_ns
        return CandidatePush(
            event=event,
            transfer_ids=tuple(task.transfer_id for task in tasks),
            submitted_ns=time.monotonic_ns(),
            candidate_bytes=len(tasks) * row_bytes,
            cold_mapping_count=cold,
            start_event=start_event,
            ticket=getattr(event, "_ticket", 0),  # set by _WorkerPushEvent.gate
        )

    def _submit_to_worker(
        self, stream, segments, words, groups, *, enable_timing: bool
    ) -> _WorkerPushEvent:
        """Hand one push's stream work to the publish worker (issue #244).

        Everything is decided here; the worker only issues it.  The event
        recorded on ``stream`` orders the job after the work already queued
        there (the candidate rows), and the job lists the copies, the publish
        words and the cross-host post in the order the inline path issues
        them; the worker's re-record of the event is the push's completion.
        """
        from sglang.srt.speculative.dt_rdma import CandidatePost

        event = _WorkerPushEvent(enable_timing=enable_timing)
        event.watch(groups)
        event.record(stream)
        host_fn, host_arg = CandidatePost(groups).host_call()
        job = array(
            "Q", (event.cuda_event, len(segments), len(words) // 2, host_fn, host_arg)
        )
        for segment in segments:
            job.extend(
                (segment.destination_address, segment.source_address, segment.length)
            )
        job.extend(words)
        event.gate(self._publish_worker, self._publish_worker.submit(job))
        return event

    def _remote_pusher(self, target_instance_id: str):
        """The push leg to one cross-host Target, connected on first use;
        None once its connect failed (_remote_groups fails its rows)."""

        pusher = self._remote_pushers.get(target_instance_id)
        if pusher is not None or target_instance_id in self._remote_errors:
            return pusher
        from sglang.srt.speculative.dt_rdma import DraftRdmaPusher

        host, port = self._remote[target_instance_id]
        try:
            if not port:
                raise CandidateTransportError("remote candidate Target has no data port")
            pusher = DraftRdmaPusher(
                host=host,
                port=port,
                device=self.device,
                draft_instance_id=self.draft_instance_id,
                draft_session_id=self.draft_session_id,
            )
        except Exception as exc:  # noqa: BLE001 - fails this Target's pushes
            logger.exception("RDMA push leg to %s failed to connect", target_instance_id)
            self._remote_errors[target_instance_id] = exc
            return None
        self._remote_pushers[target_instance_id] = pusher
        return pusher

    def _remote_record(self, task, valid_length: int) -> list[int]:
        destination = task.candidate_destination
        return completion_record_words(
            nonce=int(destination.authorization_nonce),
            generation=int(destination.generation),
            valid_length=valid_length,
            transfer_hash=transfer_id_hash(task.transfer_id),
            root_token=int(task.next_token_id),
            producer_tag_value=self._producer_tag,
        )

    def _remote_groups(self, remote_rows: dict[str, list]) -> list:
        """One group per cross-host Target; a Target whose leg never
        connected gets a failed group, so its push event raises."""

        groups = []
        for target_instance_id, rows in remote_rows.items():
            pusher = self._remote_pushers.get(target_instance_id)
            if pusher is None:
                error = CandidateTransportError(
                    f"remote candidate push to {target_instance_id} has no leg"
                )
                error.__cause__ = self._remote_errors.get(target_instance_id)
                groups.append(_FailedGroup(error))
                continue
            groups.append(pusher.group(rows))
        return groups

    def publish_cancelled(self, tasks: list[object]) -> CandidatePush:
        """Publish authenticated quiescence for tasks cancelled before a push."""

        if self._closed:
            raise CandidateTransportError("candidate push transport is closed")
        if not tasks:
            raise ValueError("candidate cancellation publication is empty")
        stream = torch.cuda.current_stream(self.device)
        start_event = (
            torch.cuda.Event(enable_timing=True)
            if getattr(self, "_profile_timing", False)
            else None
        )
        if start_event is not None:
            start_event.record(stream)
        remote_rows: dict[str, list] = {}
        worker = getattr(self, "_publish_worker", None)
        # D9: under the send loop the same-host words go to the publish
        # worker, whose PUSH_DONE record is this push's completion.
        via_worker = worker is not None and worker.batches_enabled
        words: list[int] = []
        for task in tasks:
            destination = task.candidate_destination
            self._validate_destination(task, destination, destination.nbytes)
            if destination.target_instance_id in self._remote:
                # Cross-host tombstone (issue #164): the same record a push
                # writes, with valid length 0 and no row, over the Target's
                # push leg; it is the cancelled push's quiescence proof,
                # exactly as for the GPU-written record.  It depends on no
                # GPU work, so it is posted at once (issue #223).
                pusher = self._remote_pusher(destination.target_instance_id)
                rows = remote_rows.setdefault(destination.target_instance_id, [])
                if pusher is not None:
                    rows.append((destination.slot_id, False, self._remote_record(task, 0)))
                continue
            _data_base, metadata_base = self._mapping(destination)
            address = metadata_base + destination.metadata_allocation_offset
            nonce = int(destination.authorization_nonce)
            for word, value in (
                (NONCE_LOW_WORD, nonce & 0xFFFFFFFF),
                (NONCE_HIGH_WORD, (nonce >> 32) & 0xFFFFFFFF),
                (VALID_LENGTH_WORD, 0),
                (ROOT_TOKEN_WORD, int(task.next_token_id) & 0xFFFFFFFF),
                (GENERATION_WORD, destination.generation),
            ):
                if via_worker:
                    words += (address + word * 4, value)
                    continue
                self._runtime.stream_write_value32(
                    address=address + word * 4,
                    value=value,
                    stream=stream.cuda_stream,
                )
        groups = self._remote_groups(remote_rows)
        if groups:
            from sglang.srt.speculative.dt_rdma import CandidatePost

            CandidatePost(groups).post()
        if via_worker:
            event = self._submit_to_worker(
                stream, [], words, [], enable_timing=start_event is not None
            )
            event.watch(groups)
        elif remote_rows:
            event = _RemotePushEvent(enable_timing=start_event is not None)
            event.watch(groups)
        else:
            event = torch.cuda.Event(enable_timing=start_event is not None)
        if not via_worker:
            event.record(stream)
        return CandidatePush(
            event=event,
            transfer_ids=tuple(task.transfer_id for task in tasks),
            submitted_ns=time.monotonic_ns(),
            candidate_bytes=0,
            cold_mapping_count=0,
            start_event=start_event,
            ticket=getattr(event, "_ticket", 0),
        )

    def enable_send_loop(self, wake, ring_worker):
        """Draft redesign D8: make the publish worker the send/completion
        loop.  Returns its handle, or None when pushes run inline
        (DT_PUBLISH_WORKER=0), which has no loop to extend."""

        worker = getattr(self, "_publish_worker", None)
        if worker is None:
            return None
        worker.enable_batches(wake, ring_worker, self._producer_tag)
        return worker

    def registration(self, target_instance_id: str):
        """The arena registration of one Target, same-host or cross-host."""

        for registered in self._registered.values():
            if registered[0].target_instance_id == target_instance_id:
                return registered[0]
        return self._remote_registrations.get(target_instance_id)

    def late_push_row(self, task, source: int, row_bytes: int, region_entry: int,
                      position: int) -> list[int] | None:
        """D9: the LATE_LOCAL descriptor row of one same-host v2 row whose
        destination is not in the region yet (csrc kPushRowWords): the send
        loop reads the region at the GPU done and pushes natively.  None when
        the Target has no completion record (the row keeps the retire path)."""

        for key, (registration, data_base, metadata_base, _socket) in self._registered.items():
            if registration.target_instance_id == task.target_instance_id:
                break
        else:
            return None
        records = self._completion_records.get(key)
        if records is None:
            return None
        if registration.row_width * 4 != row_bytes:
            raise CandidateTransportError("candidate rows do not match the arena width")
        record_file, record_base = records
        return [
            _PublishWorker.PUSH_LATE_LOCAL, source, row_bytes, region_entry,
            task.direct_ring_seq, position,
            data_base, registration.data_allocation_length,
            metadata_base, registration.metadata_allocation_length,
            record_base, record_file.slot_capacity,
            transfer_id_hash(task.transfer_id), int(task.next_token_id) & 0xFFFFFFFF,
            task.deadline_ns,
        ]

    def cross_host_rows(self, rows):
        """D9: the CROSS_HOST descriptor rows of ``rows`` ((task, source
        address, row bytes) each), and the native post of their groups as
        (fn, arg, groups).  The send loop copies each row into its push leg's
        mirror at the GPU done and then posts the groups; the groups' CQ stays
        with this thread (``reap_remote``)."""

        from sglang.srt.speculative.dt_rdma import CandidatePost

        words: list[int] = []
        remote_rows: dict[str, list] = {}
        for task, source, row_bytes in rows:
            destination = task.candidate_destination
            self._validate_destination(task, destination, row_bytes)
            pusher = self._remote_pusher(destination.target_instance_id)
            if pusher is None:
                raise CandidateTransportError(
                    f"remote candidate push to {destination.target_instance_id} has no leg"
                ) from self._remote_errors.get(destination.target_instance_id)
            remote_rows.setdefault(destination.target_instance_id, []).append(
                (destination.slot_id, True, self._remote_record(task, destination.row_width))
            )
            words += (
                _PublishWorker.PUSH_CROSS_HOST, source, row_bytes,
                pusher.mirror_row(destination.slot_id),
                *(0,) * (_PublishWorker.PUSH_ROW_WORDS - 4),
            )
        groups = self._remote_groups(remote_rows)
        post_fn, post_arg = CandidatePost(groups).host_call()
        return words, post_fn, post_arg, groups

    def reap_remote(self) -> None:
        """Reap the cross-host push legs' completions (non-blocking); a failed
        WRITE raises, as the push event's query does on the legacy path."""

        for pusher in self._remote_pushers.values():
            if pusher._groups:
                pusher.reap()
            if pusher._broken is not None:
                raise CandidateTransportError("cross-host candidate push failed") from (
                    pusher._broken
                )

    def dump_native_probe(self) -> None:
        """Drain the publish worker's D0 stamps into the profile (issue #269)."""

        worker = getattr(self, "_publish_worker", None)
        if worker is not None and worker.probe is not None:
            worker.probe.dump()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        torch.cuda.current_stream(self.device).synchronize()
        records_by_key = getattr(self, "_ready_records", {})
        # Pushes run on push_stream; their sources and mappings must outlive them.
        self.push_stream.synchronize()
        if getattr(self, "_publish_worker", None) is not None:
            self._publish_worker.close()
        for records, _device_base in records_by_key.values():
            self._runtime.host_unregister(records.host_address)
            records.close(unlink=False)
        records_by_key.clear()
        completion_by_key = getattr(self, "_completion_records", {})
        for records, _device_base in completion_by_key.values():
            self._runtime.host_unregister(records.host_address)
            records.close(unlink=False)
        completion_by_key.clear()
        # The streams are drained: every host-function post already ran.
        for pusher in self._remote_pushers.values():
            pusher.close()
        self._remote_pushers.clear()
        self._mapping_cache.close()
        self._registered.clear()
        for socket in self._completion_sockets.values():
            socket.close(linger=0)
        self._completion_sockets.clear()

    @staticmethod
    def _validate_destination(task: object, destination, row_bytes: int) -> None:
        if destination is None:
            raise ValueError("direct candidate task has no destination")
        if (
            destination.transport_session == ""
            or destination.notification_backend != "transport-host-completion"
            or destination.transfer_id != task.transfer_id
            or destination.target_instance_id != task.target_instance_id
            or destination.dtype != "int32"
            or destination.row_width <= 0
            or destination.nbytes != row_bytes
            or destination.metadata_words != METADATA_WORDS
            or destination.slot_id < 0
            or not 0 < destination.generation <= 0x7FFFFFFF
            or not 0 < destination.authorization_nonce < (1 << 63)
            or destination.data_ipc_handle
            or destination.metadata_ipc_handle
        ):
            raise ValueError("candidate destination descriptor is incomplete")
        if (
            destination.data_allocation_offset < 0
            or destination.data_allocation_offset + destination.nbytes
            > destination.data_allocation_length
            or destination.metadata_allocation_offset < 0
            or destination.metadata_allocation_offset + METADATA_WORDS * 4
            > destination.metadata_allocation_length
        ):
            raise ValueError("candidate destination exceeds its CUDA allocation")
