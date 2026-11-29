"""Cross-host Target -> Draft push over NVSHMEM IBGDA (issue #376).

``DT_TARGET_REMOTE_IBGDA`` (default 1, issue #385; ``=0`` turns it off):
after a cross-host verify wave the Target's publish kernel
(``csrc/dt_ring_ibgda.cu``) puts the committed hidden rows and the
4096-byte v2 record straight into the owner Draft's memory from
the verify stream; the Draft's ring worker polls the record's seq word (the
NVSHMEM signal) like a same-host ring and returns a credit word after its
landing copy.  The CPU publisher hand-off, the slot-ready record, the RDMA
READ and the Draft's CQ pickup of today's verbs path (``dt_rdma``) are gone
for these waves.  A wave the IBGDA ring cannot take (ring or quota credit,
landing geometry, any launch ineligibility) takes today's path; the two
rings of a pair never carry the same wave, and each ring keeps one transport
for its whole life.

The path needs a team (below), which forms whole or not at all: every member
sees the same environment and method, and NVSHMEM's collective init needs
them all.  With no team a deployment starts on today's path and one log
line names why: no Target-Draft pair crosses hosts or the hosts cannot be
given equal PE counts (dt_launcher.topology.ibgda_team_env prints it);
``DT_RING_CONFIRMATION=1``, or a method other than DFlash (``join``); a
cross-host process outside ``DT_IBGDA_TEAM`` (``check_cross_host``).  The
heap placement needs neither ``/dev/gdrdrv`` (NVSHMEM's GDRCopy is off) nor
an InfiniBand device on a process without a cross-host pair (the HCA is
resolved only for a member).

Team (premise P1: fixed at launch, no dynamic join): every Draft and every
Target export rank that has a cross-host pair, plus idle "pad" Targets
(NVSHMEM requires the same PE count on every host), listed by the launcher
in ``DT_IBGDA_TEAM`` (``name:role,...``, PE order; dt_launcher.topology
``ibgda_team_env``).  Every member joins at startup, before it registers
with the Coordinator (the collective init blocks until all are there; no
heartbeat runs yet): PE 0 creates the UID bootstrap's unique id and
deposits it at the rendezvous Target ``DT_IBGDA_UID_AT`` over
``dt_host_tcp`` (``MSG_IBGDA_UID``); every other member fetches it there.
Joining never waits for traffic: a pair's IBGDA ring is set up when its
verbs ring leg opens, and the Target pushes into a pair only after that.

Memory: the symmetric heap is host memory (``NVSHMEM_HEAP_KIND=SYSMEM``; see
the .cu header for the measurements behind it).  Every PE allocates the same
region: a credit page (one u64 per PE, written by Drafts into a Target's
copy) followed by one block per team Target: a ring in the same-host layout
(``dt_direct_ring._layout``) and that Target's landing quota.  Only a
Draft's copy of the blocks is used.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
from dt_protocol import ring_confirmation_enabled

from sglang.srt.speculative.dt_direct_ring import (
    ENTRY_BYTES,
    H_CAPACITY,
    H_ENTRY_BYTES,
    H_MAGIC,
    H_MAX_ENTRY_BYTES,
    H_OWNER_PID,
    H_SOURCE_LENGTH_HI,
    H_SOURCE_LENGTH_LO,
    H_STATE,
    H_VERSION,
    POOL_GENERATION_OFFSET,
    RING_CAPACITY,
    RING_MAGIC,
    RING_VERSION,
    SOURCE_SESSION_OFFSET,
    STATE_CLOSED,
    STATE_REGISTERED,
    STATE_SERVING,
    V2_DEST_META_OFFSET,
    V2_DEST_STRIDE,
    DirectRingError,
    DraftRingEndpoint,
    RingGpuPublisher,
    TargetRingWriter,
    _build_native_library,
    _layout,
    _RingMapping,
)

logger = logging.getLogger(__name__)

REMOTE_IBGDA = os.environ.get("DT_TARGET_REMOTE_IBGDA", "1") == "1"
# Landing quota per (Target, Draft) pair, a FIFO byte ring of packed rows.
QUOTA_BYTES = 64 << 20
_CREDIT_PAGE = mmap.PAGESIZE
_RING_BYTES = _layout(RING_CAPACITY)[3]
_BLOCK_BYTES = _RING_BYTES + QUOTA_BYTES
# NVSHMEM's own symmetric allocations ride on the same heap.
_HEAP_SLACK = 64 << 20
# Every team member is up within the launcher's startup window.
_UID_TIMEOUT_S = 600.0


def _build_library() -> Path:
    from sglang.srt.speculative.dt_ring_publish_ext import _nvcc, _sm_arch

    import nvidia.nvshmem

    home = Path(nvidia.nvshmem.__path__[0])
    source = Path(__file__).with_name("csrc") / "dt_ring_ibgda.cu"
    nvcc = _nvcc()
    cuda_home = str(Path(nvcc).resolve().parent.parent)
    arch = _sm_arch()
    return _build_native_library(
        "dt_ring_ibgda",
        source,
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-shared",
            "-rdc=true",
            "-Xcompiler",
            "-fPIC",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            f"-I{home / 'include'}",
            f"-L{cuda_home}/lib64",
        ],
        ["--version"],
        "DT_RING_IBGDA_BUILD_DIR",
        link_after=(
            str(home / "lib" / "libnvshmem_device.a"),
            "-Xlinker",
            str(home / "lib" / "libnvshmem_host.so.3"),
            "-Xlinker",
            f"-rpath={home / 'lib'}",
            "-lcudart",
        ),
    )


def _team_spec() -> list[tuple[str, str]]:
    raw = os.environ.get("DT_IBGDA_TEAM", "")
    return [tuple(item.split(":", 1)) for item in raw.split(",") if item]


def is_member(instance_id: str) -> bool:
    """Whether the launcher lists this process in the team (flag on)."""

    return REMOTE_IBGDA and any(name == instance_id for name, _ in _team_spec())


_FELL_BACK = False


def _fall_back(instance_id: str, reason: str) -> None:
    """The one log line of a process whose cross-host pairs keep the verbs path."""

    global _FELL_BACK
    if not _FELL_BACK:
        _FELL_BACK = True
        logger.warning(
            "IBGDA off for %s, cross-host pairs take the verbs path: %s",
            instance_id, reason,
        )


def check_cross_host(instance_id: str) -> None:
    """A process with a cross-host pair: fall back when it is not a member."""

    if REMOTE_IBGDA and not is_member(instance_id):
        _fall_back(
            instance_id,
            "not in DT_IBGDA_TEAM (dt_launcher prints why it formed no team)",
        )


def _region_bytes() -> int:
    targets = sum(1 for _, role in _team_spec() if role == "target")
    return _CREDIT_PAGE + targets * _BLOCK_BYTES


_LIB = None


def _library(hca: str):
    """Load the extension with this process's NVSHMEM environment."""

    global _LIB
    if _LIB is not None:
        return _LIB
    os.environ.update(
        NVSHMEM_BOOTSTRAP="UID",
        NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=os.environ["NCCL_SOCKET_IFNAME"],
        NVSHMEM_IB_ENABLE_IBGDA="1",
        NVSHMEM_DISABLE_NCCL="1",
        NVSHMEM_HEAP_KIND="SYSMEM",
        # With /dev/gdrdrv present NVSHMEM's IBRC transport GDRCopy-pins the
        # heap at init, which fails for a SYSMEM heap (ibrc.cpp:554 "gdrcopy
        # pin_buffer failed") and aborts the team init (issue #382 probe).
        NVSHMEM_DISABLE_GDRCOPY="1",
        NVSHMEM_SYMMETRIC_SIZE=str(_region_bytes() + _HEAP_SLACK),
        NVSHMEM_HCA_LIST=f"{hca}:1",
    )
    lib = ctypes.CDLL(str(_build_library()))
    i64, i32, vp = ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p
    lib.ib_uid_bytes.argtypes = []
    lib.ib_uid_bytes.restype = i32
    lib.ib_uid.argtypes = [vp]
    lib.ib_uid.restype = i32
    lib.ib_init.argtypes = [i32, i32, i32, ctypes.c_char_p]
    lib.ib_init.restype = i32
    lib.ib_malloc.argtypes = [i64]
    lib.ib_malloc.restype = i64
    lib.ib_barrier.argtypes = []
    lib.ib_barrier.restype = None
    lib.ib_register.argtypes = [i64, i64]
    lib.ib_register.restype = i32
    lib.ib_push.argtypes = [i64] * 25
    lib.ib_push.restype = i32
    lib.ib_dest_put.argtypes = [i64] * 6
    lib.ib_dest_put.restype = i32
    lib.ib_device_alloc.argtypes = [i64]
    lib.ib_device_alloc.restype = i64
    lib.ib_dest_image_bytes.argtypes = []
    lib.ib_dest_image_bytes.restype = i32
    if lib.ib_dest_image_bytes() != V2_DEST_META_OFFSET + 8:
        raise DirectRingError("IBGDA destination image disagrees with the ring layout")
    _LIB = lib
    return lib


def _uid_request(payload: bytes = b"") -> bytes:
    from sglang.srt.speculative.dt_host_tcp import MSG_IBGDA_UID, HostTcpConnection

    host, port = os.environ["DT_IBGDA_UID_AT"].rsplit(":", 1)
    conn = HostTcpConnection(host, int(port), _UID_TIMEOUT_S)
    try:
        return bytes(conn.request(MSG_IBGDA_UID, {}, payload)[1])
    finally:
        conn.close()


def wait_uid(instance_id: str, hca: str) -> bytes:
    """The team's unique id: PE 0 creates it (starting the bootstrap root)
    and deposits it at the rendezvous; every member polls the rendezvous
    until it is up and holds the id."""

    from sglang.srt.speculative.dt_host_tcp import HostTcpError

    uid = b""
    if _team_spec()[0][0] == instance_id:
        lib = _library(hca)
        buffer = ctypes.create_string_buffer(lib.ib_uid_bytes())
        if lib.ib_uid(buffer):
            raise DirectRingError("NVSHMEM unique id creation failed")
        uid = buffer.raw
    deadline = time.monotonic() + _UID_TIMEOUT_S
    while True:
        try:
            held = _uid_request(uid)
            if held:
                return held
        except HostTcpError:
            pass  # the rendezvous Target is not serving yet
        if time.monotonic() > deadline:
            raise DirectRingError("IBGDA team: the unique-id rendezvous never answered")
        time.sleep(0.5)


def join(
    instance_id: str, device: int, hca: str | None = None, *, dflash: bool
) -> IbgdaTeam | None:
    """Join the team at startup when this process is a member (flag on).

    ``hca`` defaults to the verbs path's choice for ``device``; it is resolved
    only for a member, so a non-member never needs an InfiniBand NIC.
    """

    if not is_member(instance_id):
        return None
    if ring_confirmation_enabled():
        # push_k re-bases an IBGDA record's rows onto the Draft's landing
        # quota, so the Target-pool range a Coordinator confirmation names
        # can never match it (_ring_record_task_matches).
        _fall_back(instance_id, "DT_RING_CONFIRMATION=1")
        return None
    if not dflash:
        # The IBGDA ring carries kernel-published waves, which only DFlash
        # publishes (dt_target _stage_dflash_ring_publish*); a standalone
        # Target has no feature pool and would never join.
        _fall_back(instance_id, "only DFlash publishes kernel ring records")
        return None
    if hca is None:
        from sglang.srt.speculative.dt_rdma import closest_ib_device

        hca = closest_ib_device(device)
    return init_team(
        instance_id=instance_id, device=device, hca=hca, uid=wait_uid(instance_id, hca)
    )


class IbgdaTeam:
    """This process's NVSHMEM membership: init, the heap region, the kernels."""

    def __init__(self, *, instance_id: str, device: int, hca: str, uid: bytes) -> None:
        members = _team_spec()
        names = [name for name, _ in members]
        self.instance_id = instance_id
        self.pe = {name: index for index, name in enumerate(names)}
        self.targets = [name for name, role in members if role == "target"]
        self.rank = self.pe[instance_id]
        self._registered: set[tuple[int, int]] = set()
        region = _region_bytes()
        lib = self._lib = _library(hca)
        if len(uid) != lib.ib_uid_bytes():
            raise DirectRingError("NVSHMEM unique id has the wrong size")
        logger.info(
            "IBGDA team init: %s is PE %d of %d (hca %s)", instance_id, self.rank,
            len(names), hca,
        )
        rc = lib.ib_init(device, self.rank, len(names), uid)
        if rc:
            raise DirectRingError(f"NVSHMEM team init failed: rc={rc}")
        self.base = int(lib.ib_malloc(region))
        if not self.base:
            raise DirectRingError("NVSHMEM symmetric allocation failed")
        ctypes.memset(self.base, 0, region)
        # Every copy is zeroed before any member pushes into it.
        lib.ib_barrier()
        self.credits = np.ctypeslib.as_array(
            ctypes.cast(self.base, ctypes.POINTER(ctypes.c_uint64)),
            shape=(len(names),),
        )
        logger.info("IBGDA team ready: %d PEs, %d B region", len(names), region)

    @property
    def credit_function(self) -> int:
        return ctypes.cast(self._lib.ib_credit, ctypes.c_void_p).value

    def block(self, target_instance_id: str) -> int:
        """Address of one Target's ring block (identical on every PE)."""

        return self.base + _CREDIT_PAGE + self.targets.index(target_instance_id) * _BLOCK_BYTES

    def credit_word(self, draft_instance_id: str) -> int:
        return self.base + 8 * self.pe[draft_instance_id]

    def register(self, address: int, nbytes: int) -> None:
        """Register a put source once (NVSHMEM refuses a second registration;
        every publisher of this Target shares its feature pool)."""

        if (address, nbytes) in self._registered:
            return
        if self._lib.ib_register(address, nbytes):
            raise DirectRingError("NVSHMEM buffer registration failed")
        self._registered.add((address, nbytes))

    def device_buffer(self, nbytes: int) -> int:
        """A registered device buffer for put sources (lives until exit)."""

        address = int(self._lib.ib_device_alloc(nbytes))
        if not address:
            raise DirectRingError("IBGDA device buffer allocation failed")
        return address


_TEAM: IbgdaTeam | None = None


def team() -> IbgdaTeam | None:
    return _TEAM


def init_team(*, instance_id: str, device: int, hca: str, uid: bytes) -> IbgdaTeam:
    global _TEAM
    if _TEAM is None:
        _TEAM = IbgdaTeam(instance_id=instance_id, device=device, hca=hca, uid=uid)
    return _TEAM


class _HeapRingMapping(_RingMapping):
    """A same-host-layout ring over symmetric-heap memory (no file)."""

    def __init__(self, address: int, capacity: int) -> None:
        self.path = self.open_path = ""
        self.capacity = capacity
        self.entries_offset, self.ready_offset, self.dest_offset, total = _layout(capacity)
        self.total_bytes = total
        self.raw = np.ctypeslib.as_array(
            ctypes.cast(address, ctypes.POINTER(ctypes.c_uint8)), shape=(total,)
        )
        self.header = self.raw[: mmap.PAGESIZE].view(np.uint32)
        self.ready = self.raw[self.ready_offset : self.ready_offset + capacity * 4].view(
            np.uint32
        )
        self.host_address = address

    def close(self, *, unlink: bool) -> None:
        self.raw = self.header = self.ready = None


class IbgdaRingWriter(TargetRingWriter):
    """Target side of one IBGDA ring: a local mirror of the Draft's ring.

    The push kernel writes each record into the mirror exactly as the
    same-host kernel writes a same-host ring, so the Target's cleanup
    snapshots it unchanged.  ``read_proven`` and ``free_entries`` follow the
    Draft's credit word (posted after its landing copy); the landing quota
    is a FIFO byte ring released by the same credit.
    """

    def __init__(self, ibgda: IbgdaTeam, remote, *, pool) -> None:
        import torch

        path = f"/dev/shm/dt-ibgda-{os.getpid()}-{remote.draft_instance_id}"
        ring = _RingMapping(path, capacity=RING_CAPACITY, create=True)
        header = ring.header
        header[H_MAGIC] = RING_MAGIC
        header[H_VERSION] = RING_VERSION
        header[H_CAPACITY] = RING_CAPACITY
        header[H_ENTRY_BYTES] = ENTRY_BYTES
        # The Draft receives packed committed rows, not the block-strided
        # source window the Target's geometry checks bound with this field:
        # the packed bound is checked against the Draft landing buffer in
        # IbgdaRingPublisher.room_for.  No local owner process to probe.
        header[H_MAX_ENTRY_BYTES] = 0xFFFFFFFF
        header[H_OWNER_PID] = 0
        header[H_STATE] = STATE_SERVING
        ring.write_text(POOL_GENERATION_OFFSET, pool.pool_generation)
        ring.publish()
        super().__init__(path)
        ring.close(unlink=True)  # the writer's own mapping keeps the pages
        self._team = ibgda
        self._remote = remote  # the pair's verbs writer: its fate is ours
        self.draft_instance_id = remote.draft_instance_id
        self.landing_bytes = min(remote.max_entry_bytes, QUOTA_BYTES)
        self.draft_session_id = remote.draft_session_id
        self.pe = ibgda.pe[remote.draft_instance_id]
        block = ibgda.block(ibgda.instance_id)
        self.remote_entries = block + self._ring.entries_offset
        self.remote_dest = block + self._ring.dest_offset
        self.remote_quota = block + _RING_BYTES
        self._credit_index = self.pe
        # dest_k's put source, private to this writer's stream.
        self._dest_stream = torch.cuda.Stream()
        self._dest_scratch = ibgda.device_buffer(V2_DEST_META_OFFSET + 8)
        self._quota: deque = deque()  # (seq, start, end) of live ranges, FIFO
        self.shortfalls = {"ring": 0, "quota": 0}

    @property
    def state(self) -> int:
        return self._remote.state

    def _credited(self) -> int:
        return int(self._team.credits[self._credit_index])

    def read_proven(self, seq: int) -> bool:
        return self._credited() >= seq

    def free_entries(self) -> int:
        free = self.capacity - ((self.next_seq - 1) - self._credited())
        if free <= 0:
            self.shortfalls["ring"] += 1
        return free

    def _place(self, nbytes: int) -> int | None:
        """Start of a free contiguous quota range of ``nbytes``, or None.

        Live ranges run FIFO from the oldest one's start to the newest one's
        end, wrapping at QUOTA_BYTES; the credit frees them in seq order."""

        credited = self._credited()
        while self._quota and self._quota[0][0] <= credited:
            self._quota.popleft()
        if not self._quota:
            return 0 if nbytes <= QUOTA_BYTES else None
        oldest, head = self._quota[0][1], self._quota[-1][2]
        if head > oldest:  # not wrapped: [head, end) then [0, oldest)
            if head + nbytes <= QUOTA_BYTES:
                return head
            return 0 if nbytes <= oldest else None
        return head if head + nbytes <= oldest else None  # wrapped

    def reserve(self, nbytes: int) -> int | None:
        """Claim the next seq's packed-row range; None (counted) when full."""

        start = self._place(nbytes)
        if start is None:
            self.shortfalls["quota"] += 1
            return None
        self._quota.append((self.next_seq, start, start + nbytes))
        return start

    def write_destinations(self, seq, entries, *, data_buffer_offset=0, metadata_buffer_offset=0):
        super().write_destinations(
            seq,
            entries,
            data_buffer_offset=data_buffer_offset,
            metadata_buffer_offset=metadata_buffer_offset,
        )
        offset = self._ring.dest_offset + (seq % self.capacity) * V2_DEST_STRIDE
        rc = self._team._lib.ib_dest_put(
            int(self._dest_stream.cuda_stream),
            self._ring.host_address + offset,
            self._dest_scratch,
            self.remote_dest + (seq % self.capacity) * V2_DEST_STRIDE,
            seq,
            self.pe,
        )
        if rc:
            raise DirectRingError(f"IBGDA destination put failed: rc={rc}")

    def close(self, *, unlink: bool = False) -> None:
        logger.info(
            "IBGDA ring to %s closed at seq %d; credit shortfalls %s",
            self.draft_instance_id, self.next_seq - 1, self.shortfalls,
        )
        super().close(unlink=False)


class IbgdaRingPublisher(RingGpuPublisher):
    """``RingGpuPublisher`` whose kernel also pushes the wave to the Draft."""

    def __init__(self, writer: IbgdaRingWriter, *, pool, **kwargs) -> None:
        super().__init__(writer, runtime=pool._runtime, device=pool._storage.get_device(), **kwargs)
        ibgda = writer._team
        storage = pool._storage
        # Put sources: the pool rows and the per-entry remote record images.
        ibgda.register(storage.data_ptr(), storage.nbytes)
        self._images_dev = ibgda.device_buffer(writer.capacity * ENTRY_BYTES)
        # Record source offsets are relative to the pool's IPC allocation.
        self._source_base = storage.data_ptr() - pool.allocation_offset

    def room_for(self, token_totals: list[int]) -> bool:
        """Whether the landing quota takes these records, in order, now."""

        writer = self._writer
        claimed = []
        try:
            for total in token_totals:
                if total * self.row_bytes > writer.landing_bytes:
                    writer.shortfalls["quota"] += 1
                    return False
                if writer.reserve(total * self.row_bytes) is None:
                    return False
                claimed.append(total)
            return True
        finally:
            for _ in claimed:  # a probe only: publish() reserves for real
                writer._quota.pop()

    def _launch(self, *, seq, token_total, **args) -> None:
        writer = self._writer
        # Packed committed rows; token_total bounds them (exact at park, the
        # structural block bound at launch).
        quota_offset = writer.reserve(token_total * self.row_bytes)
        if quota_offset is None:
            raise DirectRingError("IBGDA landing quota is full")
        rc = writer._team._lib.ib_push(
            args["stream"], self._entries_dev, writer.capacity, seq,
            args["source_slot_id"], args["slot_generation"],
            args["source_byte_offset"], args["nbytes"], args["row_count"],
            self.row_bytes, args["request_count"], self.block_size,
            args["offset_stride"], self._staging_dev,
            args["staging_entries_offset"], args["staging_active_offset"],
            args["accept_dev"], args["bonus_dev"], args["seq_lens_dev"],
            self._source_base, self._images_dev, writer.remote_entries,
            writer.remote_quota, quota_offset, writer.pe,
        )
        if rc:
            raise DirectRingError(f"IBGDA push launch failed: rc={rc}")

    def close(self) -> None:
        # The writer is this publisher's own (the session's verbs writer is
        # the one in the Target's ring-writer table).
        try:
            super().close()
        finally:
            self._writer.close()


class DraftIbgdaRing(DraftRingEndpoint):
    """Draft side of one IBGDA ring: the same-host consumer over the heap.

    The Draft registers the ring itself (the Target cannot write this
    header): source = the pair's landing quota, unfenced (no slot
    geometry), the Target's pool generation and session from the verbs ring
    leg.  ``attach`` serves it as an IBGDA ring (no producer event, credit
    put behind the landing copy).
    """

    ibgda = True

    def __init__(self, ibgda: IbgdaTeam, *, worker, remote, ring_id: int) -> None:
        block = ibgda.block(remote.target_instance_id)
        self._ring = _HeapRingMapping(block, RING_CAPACITY)
        self.path = ""
        self.ring_id = ring_id
        self.target_session_id = remote.target_session_id
        self._init_mailbox(RING_CAPACITY)
        header = self._ring.header
        header[H_MAGIC] = RING_MAGIC
        header[H_VERSION] = RING_VERSION
        header[H_CAPACITY] = RING_CAPACITY
        header[H_ENTRY_BYTES] = ENTRY_BYTES
        header[H_MAX_ENTRY_BYTES] = worker.landing_bytes
        header[H_OWNER_PID] = os.getpid()
        header[H_SOURCE_LENGTH_LO] = QUOTA_BYTES & 0xFFFFFFFF
        header[H_SOURCE_LENGTH_HI] = QUOTA_BYTES >> 32
        self._ring.write_text(POOL_GENERATION_OFFSET, remote.pool_generation)
        self._ring.write_text(SOURCE_SESSION_OFFSET, remote.source_session_id)
        header[H_STATE] = STATE_REGISTERED
        self._runtime = None
        # The SYSMEM heap is CUDA-registered host memory (UVA).
        self.device_base = block
        self.ready_device = block + self._ring.ready_offset
        self.quota_device = block + _RING_BYTES
        self.attached = False
        self.pool_generation = ""
        self.source_session_id = ""
        worker.set_ibgda(
            ring_id,
            ibgda.credit_function,
            ibgda.credit_word(ibgda.instance_id),
            ibgda.pe[remote.target_instance_id],
        )

    def close(self) -> None:
        if self._ring is None:
            return
        self._ring.header[H_STATE] = STATE_CLOSED
        self._ring.close(unlink=False)
        self._ring = None
