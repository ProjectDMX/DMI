"""Recurring D2H windows through the public API on a real record ring.

* Off by default: a record ring built without windows reports them disabled
  and refuses the window calls.
* A legacy ring refuses an enabled configuration.
* Enabled through ``MonitoringEngine(ring_config=...)`` +
  ``create_record_runtime``: records emitted across window boundaries are
  all delivered, byte for byte.
* Ring-full waits count toward the batched fallback; oversized
  reservations do not.
* Pattern activation is logged only with ``debug_enabled``.
"""

from __future__ import annotations

import time

import pytest
import torch

from tests._requirements import require_cuda, require_native_backend

pytestmark = [pytest.mark.gpu, pytest.mark.native_backend, require_cuda(),
              require_native_backend()]

KiB = 1 << 10


class _CopyTarget:
    def __init__(self):
        self.copies = []

    def _attach(self):
        pass

    def _detach(self):
        pass

    def _submit_capture(self, metadata_json, payload):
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
        capture_id=f"w-{step}", tenant_id="t", experiment_id="e", run_id="r",
        session_id="s", request_id=f"q-{step}", sequence_id="q", model_id="m",
        model_revision="v", adapter_revision=None, capture_policy_version="p",
        hook_name="w", layer_number=0, producer_rank=0, step_number=step,
        token_start=step, token_end=step + 1, batch_position=0,
        dtype=str(tensor.dtype).removeprefix("torch."),
        shape=tuple(tensor.shape), captured_at_ns=step)


def _windows(threshold=3):
    from dmi.api.v1 import RecurringD2HWindowConfig

    windows = RecurringD2HWindowConfig()
    windows.enabled = True
    windows.minimum_record_probe_retry_interval_occurrences = 4
    windows.timing_revalidation_retry_interval_occurrences = 4
    windows.capacity_flush_fallback_threshold = threshold
    return windows


class _Run:
    """A record ring with a reference sink and one HookPointV1."""

    def __init__(self, *, payload_bytes, windows=None, model_id="w"):
        from dmi.api.v1 import (
            HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
        )
        from dmi.storage.capture import CaptureRecordFormat
        from dmi.transport import native

        config = RingConfig()
        config.task_ring_entries = 64
        config.payload_ring_bytes = payload_bytes
        config.pinned_staging_bytes = payload_bytes
        if windows is not None:
            config.recurring_d2h_windows = windows
        record_format = CaptureRecordFormat()
        self.target = _CopyTarget()
        sink = native.ReferencePythonCaptureSink(self.target, record_format.LAYOUT_NAME)
        self.engine = MonitoringEngine(model_id=model_id, ring_config=config)
        self.runtime = self.engine.create_record_runtime(record_format, record_sink=sink)
        self.hook = HookPointV1(HookSpecV1("w", (TransportSpec("w"),)))
        self.hook_runtime = _HookRuntime(self.runtime)
        self.runtime.bind_hook(self.hook, hook_runtime=self.hook_runtime)
        self.step = 0

    def emit(self, tensor):
        from dmi.hooks.record import HookOutput

        self.hook_runtime.metadata = _metadata(tensor, self.step)
        self.hook(HookOutput(tensor))
        self.step += 1

    def snapshot(self):
        return self.engine._ring_engine.d2h_window_runtime_snapshot()

    def activate(self, *, period, windows):
        """Define the pattern, publish one boundary, wait until it is active."""
        from dmi.transport import native

        assert self.runtime.define_d2h_window_pattern(period=period, windows=windows)
        self.runtime.advance_boundary()
        torch.cuda.synchronize()
        deadline = time.monotonic() + 10.0
        while self.snapshot().mode != native.D2HWindowMode.ENABLED_ACTIVE:
            assert time.monotonic() < deadline, self.snapshot().mode
            time.sleep(0.001)

    def close(self):
        self.engine.close()


def test_windows_are_off_by_default():
    from dmi.api.v1 import RingConfig
    from dmi.transport import native

    assert RingConfig().recurring_d2h_windows.enabled is False
    run = _Run(payload_bytes=1 << 20)
    try:
        assert run.engine._ring_engine._recurring_d2h_windows_enabled() is False
        assert run.snapshot().mode == native.D2HWindowMode.DISABLED
        with pytest.raises(RuntimeError, match="not enabled"):
            run.runtime.define_d2h_window_pattern(period=4, windows=[(0, 2)])
        with pytest.raises(RuntimeError, match="not enabled"):
            run.runtime.advance_boundary()
        source = torch.arange(4 * KiB, dtype=torch.float32).cuda()
        for _ in range(3):
            run.emit(source)
        run.engine.flush_and_wait(60.0)
        assert len(run.target.copies) == 3
    finally:
        run.close()


def test_a_legacy_ring_refuses_enabled_windows():
    from dmi.transport import native as ne

    cfg = ne.RingConfig()
    cfg.payload_ring_bytes = 1 << 20
    cfg.pinned_staging_bytes = 1 << 20
    cfg.recurring_d2h_windows = _windows()
    with pytest.raises(ValueError, match="record engine"):
        ne.RingEngine(cfg, lambda *args: None)


def test_records_across_window_boundaries_are_all_delivered():
    from dmi.transport import native

    run = _Run(payload_bytes=1 << 20, windows=_windows())
    try:
        assert run.snapshot().mode == native.D2HWindowMode.ENABLED_NO_PATTERN
        assert run.runtime.define_d2h_window_pattern(period=4, windows=[(0, 2)])
        sources = []
        for index in range(24):
            source = (torch.arange(2 * KiB, dtype=torch.float32) + index).cuda()
            sources.append(source.cpu())
            run.emit(source)
            run.runtime.advance_boundary()
        run.engine.flush_and_wait(60.0)
        assert run.snapshot().mode == native.D2HWindowMode.ENABLED_ACTIVE
        assert len(run.target.copies) == len(sources)
        for got, want in zip(run.target.copies, sources):
            assert torch.equal(got.reshape(-1).view(torch.uint8),
                               want.reshape(-1).view(torch.uint8))
    finally:
        run.close()


def test_ring_full_waits_count_toward_the_batched_fallback():
    from dmi.transport import native

    # 64 KiB ring, 16 KiB records, no further boundaries: the progress
    # stays outside the window, so the ring fills and each further
    # reservation forces a flush.
    run = _Run(payload_bytes=64 * KiB, windows=_windows(threshold=2))
    try:
        run.activate(period=4, windows=[(0, 1)])
        source = torch.arange(4 * KiB, dtype=torch.float32).cuda()
        for _ in range(16):
            run.emit(source)
        run.engine.flush_and_wait(60.0)
        snapshot = run.snapshot()
        assert snapshot.capacity_forced_flush_count >= 2
        assert snapshot.mode == native.D2HWindowMode.ENABLED_FALLBACK
        assert len(run.target.copies) == 16
    finally:
        run.close()


def test_flush_and_wait_does_not_count_toward_the_fallback():
    from dmi.transport import native

    run = _Run(payload_bytes=1 << 20, windows=_windows(threshold=1))
    try:
        run.activate(period=4, windows=[(0, 1)])
        source = torch.arange(4 * KiB, dtype=torch.float32).cuda()
        for _ in range(3):
            run.emit(source)
            run.engine.flush_and_wait(60.0)
        snapshot = run.snapshot()
        assert snapshot.capacity_forced_flush_count == 0
        assert snapshot.mode == native.D2HWindowMode.ENABLED_ACTIVE
        assert len(run.target.copies) == 3
    finally:
        run.close()


def test_an_oversized_reservation_does_not_count_toward_the_fallback():
    from dmi.transport import native

    # The second record (128 KiB) exceeds the 64 KiB ring: its flush moves
    # the first record but is not a ring-full wait.
    run = _Run(payload_bytes=64 * KiB, windows=_windows(threshold=1))
    try:
        run.activate(period=4, windows=[(0, 1)])
        small = torch.arange(1 * KiB, dtype=torch.float32).cuda()
        large = torch.arange(32 * KiB, dtype=torch.float32).cuda()
        run.emit(small)
        run.emit(large)
        run.engine.flush_and_wait(60.0)
        snapshot = run.snapshot()
        assert snapshot.capacity_forced_flush_count == 0
        assert snapshot.mode == native.D2HWindowMode.ENABLED_ACTIVE
        assert len(run.target.copies) == 2
        assert torch.equal(run.target.copies[1].reshape(-1).view(torch.uint8),
                           large.cpu().view(torch.uint8))
    finally:
        run.close()


@pytest.mark.parametrize("debug", [False, True])
def test_pattern_activation_is_logged_only_with_debug(capfd, debug):
    windows = _windows()
    windows.debug_enabled = debug
    run = _Run(payload_bytes=1 << 20, windows=windows)
    try:
        capfd.readouterr()
        run.activate(period=4, windows=[(0, 2)])
        err = capfd.readouterr().err
        assert err.count("[d2h_window] active version=") == (1 if debug else 0)
    finally:
        run.close()
