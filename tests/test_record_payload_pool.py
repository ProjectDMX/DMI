"""Opt-in record payload pool (``RingConfig.record_pool_cap_bytes``).

* tests/native/test_record_payload_pool.cpp -- BufferPool's default settings
  are unchanged; the record settings round to 2 MiB, align to 2 MiB, pool
  only 1 MiB and larger, reuse returned blocks, honour the idle cap and throw
  on a failed allocation; RecordP2PThread pools payloads only when the cap is
  set, and delivers the source bytes either way; its stop() frees the idle
  blocks, and payloads released after stop are freed, not cached.
* The config field defaults to 0 (no pool) and reaches the record ring's P2P
  thread through the Python ``RingConfig`` (GPU end to end).
"""

from __future__ import annotations

import pytest
import torch

from tests._requirements import require_cuda, require_native_backend
from tests.test_native_ring_consumer_fixes import CSRC, ROOT, _build_with_aten, _run

MiB = 1 << 20


@pytest.mark.cpu
def test_record_payload_pool_native(tmp_path):
    _run(_build_with_aten(
        tmp_path, "test_record_payload_pool",
        ROOT / "tests" / "native" / "test_record_payload_pool.cpp",
        CSRC / "ring" / "p2p_thread.cpp",
        CSRC / "ring" / "record_consumer.cpp"))


@pytest.mark.native_backend
@require_native_backend()
def test_record_pool_cap_defaults_to_off():
    from dmi.api.v1 import RingConfig

    config = RingConfig()
    assert config.record_pool_cap_bytes == 0
    config.record_pool_cap_bytes = 64 * MiB
    assert config.record_pool_cap_bytes == 64 * MiB


class _PointerTarget:
    """Python target of the reference sink: keeps each payload's address and
    a copy of its bytes, never the payload itself."""

    def __init__(self):
        self.addresses = []
        self.copies = []

    def _attach(self):
        pass

    def _detach(self):
        pass

    def _submit_capture(self, metadata_json, payload):
        self.addresses.append(payload.data_ptr())
        self.copies.append(payload.clone())

    def _flush_capture(self, timeout_s):
        return True

    def _rethrow_capture(self):
        pass


class _HookRuntime:
    def __init__(self, runtime):
        self._runtime = runtime
        self.metadata = None

    def should_emit(self, hook):
        return True

    def prepare_output(self, *, hook, output_index, output_id, output_spec, output):
        from dmi.api.v1 import ProducerPlanBuilder

        entry = ProducerPlanBuilder().record_output(
            output_id=output_id, output_spec=output_spec, output=output)
        return self._runtime.emit_output(entry, self.metadata, output)


def _metadata(tensor, step):
    from dmi.storage.capture import CaptureMetadata

    return CaptureMetadata(
        capture_id=f"pooled-{step}", tenant_id="t", experiment_id="e",
        run_id="r", session_id="s", request_id=f"q-{step}", sequence_id="q",
        model_id="m", model_revision="v", adapter_revision=None,
        capture_policy_version="p", hook_name="pooled", layer_number=0,
        producer_rank=0, step_number=step, token_start=step,
        token_end=step + 1, batch_position=0,
        dtype=str(tensor.dtype).removeprefix("torch."),
        shape=tuple(tensor.shape), captured_at_ns=step)


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
def test_record_ring_payloads_come_from_the_pool():
    from dmi.api.v1 import (
        HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
    )
    from dmi.storage.capture import CaptureRecordFormat
    from dmi.transport import native

    config = RingConfig()
    config.task_ring_entries = 64
    config.payload_ring_bytes = 16 * MiB
    config.pinned_staging_bytes = 16 * MiB
    config.record_pool_cap_bytes = 64 * MiB
    record_format = CaptureRecordFormat()
    target = _PointerTarget()
    sink = native.ReferencePythonCaptureSink(target, record_format.LAYOUT_NAME)
    engine = MonitoringEngine(model_id="record-pool", ring_config=config)
    # 3 MiB each: staged through the ring, then pooled in a 4 MiB block.
    sources = [torch.arange(3 * MiB // 4, dtype=torch.float32) + i for i in range(3)]
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink)
        hook = HookPointV1(HookSpecV1("pooled", (TransportSpec("payload"),)))
        hook_runtime = _HookRuntime(runtime)
        runtime.bind_hook(hook, hook_runtime=hook_runtime)
        for step, source in enumerate(sources):
            hook_runtime.metadata = _metadata(source, step)
            hook(source.cuda())
            engine.flush_and_wait(30.0)
    finally:
        engine.close()

    assert len(target.copies) == len(sources)
    for got, want in zip(target.copies, sources):
        assert torch.equal(got, want)
    assert all(address % (2 * MiB) == 0 for address in target.addresses)
    # Each payload was dropped before the next arrived: its block was reused.
    assert len(set(target.addresses)) == 1
