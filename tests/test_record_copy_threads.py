"""Record staging copy across threads (``RingConfig.record_p2p_copy_threads``,
``record_p2p_copy_parallel_min_bytes``).

* tests/native/test_record_copy_threads.cpp -- delivered bytes for every
  thread count, size and staging split; config > env > defaults; invalid
  environment values rejected; the effective settings printed once per
  record ring; stop() joins the copy workers while the record ring lives.
* The config fields default to 0 (not set) and reach the record ring's P2P
  thread through the Python ``RingConfig`` (GPU end to end).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests._requirements import require_cuda, require_native_backend
from tests.test_native_ring_consumer_fixes import CSRC, ROOT, _build_with_aten, _run

MiB = 1 << 20


@pytest.mark.cpu
def test_record_copy_threads_native(tmp_path):
    _run(_build_with_aten(
        tmp_path, "test_record_copy_threads",
        ROOT / "tests" / "native" / "test_record_copy_threads.cpp",
        CSRC / "ring" / "p2p_thread.cpp",
        CSRC / "ring" / "record_consumer.cpp"))


@pytest.mark.native_backend
@require_native_backend()
def test_record_copy_settings_default_to_not_set():
    from dmi.api.v1 import RingConfig

    config = RingConfig()
    assert config.record_p2p_copy_threads == 0
    assert config.record_p2p_copy_parallel_min_bytes == 0
    config.record_p2p_copy_threads = 4
    config.record_p2p_copy_parallel_min_bytes = MiB
    assert config.record_p2p_copy_threads == 4
    assert config.record_p2p_copy_parallel_min_bytes == MiB


class _CopyTarget:
    """Python target of the reference sink: keeps a copy of each payload."""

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
        capture_id=f"copy-{step}", tenant_id="t", experiment_id="e",
        run_id="r", session_id="s", request_id=f"q-{step}", sequence_id="q",
        model_id="m", model_revision="v", adapter_revision=None,
        capture_policy_version="p", hook_name="copied", layer_number=0,
        producer_rank=0, step_number=step, token_start=step,
        token_end=step + 1, batch_position=0,
        dtype=str(tensor.dtype).removeprefix("torch."),
        shape=tuple(tensor.shape), captured_at_ns=step)


def _run_copy_probe() -> None:
    from dmi.api.v1 import (
        HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
    )
    from dmi.storage.capture import CaptureRecordFormat
    from dmi.transport import native

    config = RingConfig()
    config.task_ring_entries = 64
    config.payload_ring_bytes = 16 * MiB
    config.pinned_staging_bytes = 16 * MiB
    config.record_p2p_copy_threads = 4
    config.record_p2p_copy_parallel_min_bytes = MiB
    record_format = CaptureRecordFormat()
    target = _CopyTarget()
    sink = native.ReferencePythonCaptureSink(target, record_format.LAYOUT_NAME)
    engine = MonitoringEngine(model_id="record-copy", ring_config=config)
    # 3 MiB each: staged through the ring, copied by 4 threads.
    sources = [torch.arange(3 * MiB // 4, dtype=torch.float32) + i for i in range(3)]
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink)
        hook = HookPointV1(HookSpecV1("copied", (TransportSpec("payload"),)))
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


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
def test_record_ring_copies_with_the_configured_threads():
    repo_root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("DMI_P2P_COPY_")}
    env["PYTHONPATH"] = os.pathsep.join((str(repo_root), str(repo_root / "src")))
    result = subprocess.run(
        [sys.executable, str(Path(__file__)), "--copy-probe"],
        cwd=repo_root, env=env, check=False, capture_output=True, text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stderr.count("DMI_EFFECTIVE_P2P_COPY_THREADS=4 (persistent workers)") == 1
    assert result.stderr.count(f"DMI_EFFECTIVE_P2P_COPY_PARALLEL_MIN_BYTES={MiB}") == 1


if __name__ == "__main__" and sys.argv[1:] == ["--copy-probe"]:
    _run_copy_probe()
