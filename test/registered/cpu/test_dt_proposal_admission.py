"""CPU contract for proposal admission (issue #42, #274).

The cuda-ipc direct path carries no result-slot pool and no proposal-admission
credit: the batch bound (max_batch_size rows, feature_buffer_max_tokens) plus
the KV and req-row fit at ring admission are the only proposal admission
limits.  These tests pin both halves of that contract — the cuda-ipc admission
gates never block however much submitted work is outstanding, while the mmap
pool keeps gating on its raw emptiness.
"""

from collections import deque
from types import SimpleNamespace

from sglang.srt.speculative.dt_draft_engine import FlashMTPDraftEngine


def _task(transfer_id, *, requires_proposal=True):
    return SimpleNamespace(
        transfer_id=transfer_id,
        request_id=f"req-{transfer_id}",
        round_id=1,
        attempt=0,
        target_instance_id="target-0",
        requires_proposal=requires_proposal,
    )


def _engine(*, transport):
    engine = FlashMTPDraftEngine.__new__(FlashMTPDraftEngine)
    engine.instance_id = "draft-0"
    engine.candidate_transport = transport
    engine._is_feature_backed = True
    engine._persistent = True
    engine._free_result_slots = deque(range(2))
    engine._pending_feature_batches = deque()
    engine._input_ready_features = deque()
    engine._pending_flashmtp_completions = deque()
    engine._pending_dflash_completions = deque()
    engine._pending_eagle3_completions = deque()
    return engine


def test_cuda_ipc_proposal_admission_never_blocks():
    engine = _engine(transport="cuda-ipc")
    # Nothing is left to reserve against: pending proposal work cannot gate a
    # cuda-ipc wave, so a regression that re-adds a resource bound here (the
    # deleted credit, or the always-empty result pool) would fail both asserts.
    engine._input_ready_features.extend(
        SimpleNamespace(pending=SimpleNamespace(task=_task(f"t{i}")))
        for i in range(8)
    )
    engine._pending_dflash_completions.append(SimpleNamespace(proposal_tasks=()))
    engine._free_result_slots.clear()
    assert not engine._proposal_admission_blocked()
    assert not engine._proposal_wave_buffer_exhausted()


def test_mmap_wave_gates_on_the_raw_result_pool():
    engine = _engine(transport="mmap")
    # Raw pool emptiness, independent of the submitted-work reservations that
    # _available_dflash_result_slots subtracts.
    engine._input_ready_features.append(
        SimpleNamespace(pending=SimpleNamespace(task=_task("t1")))
    )
    assert engine._available_dflash_result_slots() == 1
    assert not engine._proposal_wave_buffer_exhausted()
    assert not engine._proposal_admission_blocked()
    engine._free_result_slots.clear()
    assert engine._proposal_wave_buffer_exhausted()
    assert engine._proposal_admission_blocked()
