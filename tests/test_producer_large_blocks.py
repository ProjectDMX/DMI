"""Producer block count for copies above 32 MiB
(``RingConfig.producer_large_blocks`` / ``DMI_PRODUCER_LARGE_BLOCKS``).

The grid arithmetic is checked host-only in
tests/native/ring/test_producer_grid_geometry.cpp.  Here:
* the config field defaults to 0 (not set);
* invalid config and environment values fail engine construction;
* with the setting at several values, large copies through the record ring
  (static, prefix and chunked producers) and the legacy ring (static
  producer) deliver the source bytes;
* each engine prints its effective setting once, at its first copy above
  32 MiB, and config wins over the environment.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests._requirements import require_cuda, require_native_backend

MiB = 1 << 20
LARGE = 40 * MiB  # above the 32 MiB threshold


@pytest.mark.native_backend
@require_native_backend()
def test_producer_large_blocks_defaults_to_not_set():
    from dmi.api.v1 import RingConfig

    config = RingConfig()
    assert config.producer_large_blocks == 0
    config.producer_large_blocks = 7
    assert config.producer_large_blocks == 7


def _legacy_config():
    from dmi.transport import native as ne

    cfg = ne.RingConfig()
    cfg.payload_ring_bytes = 64 * MiB
    cfg.pinned_staging_bytes = 64 * MiB
    cfg.task_ring_entries = 64
    return cfg


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
@pytest.mark.parametrize("value", ["-1", "abc", "64k", "0", " 4", "+4", "2147483648"])
def test_invalid_environment_value_fails_engine_construction(monkeypatch, value):
    from dmi.transport import native as ne

    monkeypatch.setenv("DMI_PRODUCER_LARGE_BLOCKS", value)
    with pytest.raises(ValueError, match="DMI_PRODUCER_LARGE_BLOCKS"):
        ne.RingEngine(_legacy_config(), lambda *args: None)


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
def test_config_value_above_the_grid_limit_fails_engine_construction(monkeypatch):
    from dmi.transport import native as ne

    monkeypatch.delenv("DMI_PRODUCER_LARGE_BLOCKS", raising=False)
    cfg = _legacy_config()
    cfg.producer_large_blocks = 1 << 31
    with pytest.raises(ValueError, match="producer_large_blocks"):
        ne.RingEngine(cfg, lambda *args: None)
    cfg.producer_large_blocks = (1 << 31) - 1
    engine = ne.RingEngine(cfg, lambda *args: None)
    del engine
    monkeypatch.setenv("DMI_PRODUCER_LARGE_BLOCKS", str((1 << 31) - 1))
    engine = ne.RingEngine(_legacy_config(), lambda *args: None)
    del engine


# --------------------------------------------------------------- record ring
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
        capture_id=f"large-{step}", tenant_id="t", experiment_id="e",
        run_id="r", session_id="s", request_id=f"q-{step}", sequence_id="q",
        model_id="m", model_revision="v", adapter_revision=None,
        capture_policy_version="p", hook_name="large", layer_number=0,
        producer_rank=0, step_number=step, token_start=step,
        token_end=step + 1, batch_position=0,
        dtype=str(tensor.dtype).removeprefix("torch."),
        shape=tuple(tensor.shape), captured_at_ns=step)


def _record_copies(setting):
    """Static, prefix and chunked copies above 32 MiB through a record ring;
    returns (delivered, expected) byte tensors."""
    from dmi.api.v1 import (
        HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
    )
    from dmi.hooks.record import HookOutput, TransportType
    from dmi.storage.capture import CaptureRecordFormat
    from dmi.transport import native

    config = RingConfig()
    config.task_ring_entries = 64
    config.payload_ring_bytes = 64 * MiB
    config.pinned_staging_bytes = 64 * MiB
    config.producer_large_blocks = setting
    record_format = CaptureRecordFormat()
    target = _CopyTarget()
    sink = native.ReferencePythonCaptureSink(target, record_format.LAYOUT_NAME)
    engine = MonitoringEngine(model_id=f"large-{setting}", ring_config=config)
    rows, cols = 10, LARGE // (10 * 4)
    source = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    expected = []
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink)
        specs = {
            "static": TransportSpec("p_static"),
            "prefix": TransportSpec(
                "p_prefix", transport_type=TransportType.PREFIX_STRIP,
                row_bytes=cols * 4, output_shape=(-1, cols)),
            "chunked": TransportSpec(
                "p_chunked", transport_type=TransportType.CHUNKED,
                reservation_upper_bytes=LARGE, output_shape=(-1,)),
        }
        step = 0
        for kind, spec in specs.items():
            hook = HookPointV1(HookSpecV1(f"large_{kind}", (spec,)))
            hook_runtime = _HookRuntime(runtime)
            runtime.bind_hook(hook, hook_runtime=hook_runtime)
            device = source.cuda()
            if kind == "static":
                output = HookOutput(device)
                expected.append(source)
            elif kind == "prefix":
                keep = 9  # 36 MiB of 40
                output = HookOutput(device, (torch.tensor(keep, device="cuda"),))
                expected.append(source[:keep])
            else:
                # 5 chunks of 8 MiB; keep a different prefix of each.
                flat = source.reshape(-1)
                chunk = flat.numel() // 5
                keep = [chunk, chunk - 1024, chunk // 2, 0, 17]
                meta = torch.tensor([k * 4 for k in keep], dtype=torch.int64, device="cuda")
                output = HookOutput(device.reshape(-1), (meta,))
                expected.append(torch.cat(
                    [flat[i * chunk:i * chunk + k] for i, k in enumerate(keep)]))
            hook_runtime.metadata = _metadata(expected[-1], step)
            hook(output)
            engine.flush_and_wait(60.0)
            step += 1
    finally:
        engine.close()
    return target.copies, expected


# --------------------------------------------------------------- legacy ring
def _legacy_copy(setting):
    """One static copy above 32 MiB through a legacy ring; returns
    (delivered, source)."""
    from dmi.hooks.specs import HOOK_TYPE_RESID_PRE, HookSpec, ModelShapeConfig
    from dmi.transport import native as ne
    from dmi.transport import ring as rt

    qlen, hidden = 8, LARGE // (8 * 4)
    cfg = _legacy_config()
    cfg.producer_large_blocks = setting
    delivered = []
    engine = ne.RingEngine(cfg, lambda *args: delivered.append(args[-1].clone()))
    engine.init(0)
    engine.start()
    transport = rt.RingTransport(engine)
    rt.activate(transport)
    x = torch.arange(qlen * hidden, dtype=torch.float32).reshape(qlen, hidden)
    try:
        transport.set_model_cfg(ModelShapeConfig(
            hidden_dim=hidden, num_heads=2, num_kv_heads=2,
            head_dim=hidden // 2, dtype=torch.float32))
        transport._active_specs = [HookSpec(
            hook_type=HOOK_TYPE_RESID_PRE, module=None, layer_no=0)]
        transport.set_step_context(
            model_id="m", req_ids=["r"], token_ranges=[(0, qlen)],
            dim0_offsets=[0], flattened=True)
        assert engine.prepare_step(x.nbytes, 1) == 0
        transport.pre_push_all_metas(batch=0, q_len=qlen, kv_dim=0)
        torch.ops.ring.producer(engine.payload_tensor(), x.cuda(), HOOK_TYPE_RESID_PRE, 0)
        assert engine.drain_to_sink_and_wait(0)
    finally:
        torch.cuda.synchronize()
        engine.flush_and_wait()
        rt.deactivate()
        engine.stop()
    return delivered, x


def _run_probe() -> None:
    os.environ.pop("DMI_PRODUCER_LARGE_BLOCKS", None)
    for setting in (1, 7, 264, 1000, 0):
        copies, expected = _record_copies(setting)
        assert len(copies) == len(expected), (setting, len(copies))
        for got, want in zip(copies, expected):
            assert torch.equal(got.reshape(-1).view(torch.uint8),
                               want.reshape(-1).view(torch.uint8)), setting
        delivered, x = _legacy_copy(setting)
        assert len(delivered) == 1, (setting, len(delivered))
        assert torch.equal(delivered[0].reshape(-1).view(torch.uint8),
                           x.reshape(-1).view(torch.uint8)), setting
    # The environment applies when the config is unset; config wins.
    os.environ["DMI_PRODUCER_LARGE_BLOCKS"] = "9"
    _legacy_copy(0)
    _legacy_copy(11)


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
def test_large_copies_deliver_bytes_and_print_once_per_engine():
    repo_root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items()
           if key != "DMI_PRODUCER_LARGE_BLOCKS"}
    env["PYTHONPATH"] = os.pathsep.join((str(repo_root), str(repo_root / "src")))
    result = subprocess.run(
        [sys.executable, str(Path(__file__)), "--large-probe"],
        cwd=repo_root, env=env, check=False, capture_output=True, text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    lines = [line for line in result.stderr.splitlines()
             if line.startswith("DMI_EFFECTIVE_PRODUCER_LARGE_BLOCKS=")]
    # Per setting: one record engine and one legacy engine, each printing
    # once although each makes several large copies; then env 9, config 11.
    expected = []
    for value in ("1", "7", "264", "1000", "unset (proportional grid)"):
        expected += [f"DMI_EFFECTIVE_PRODUCER_LARGE_BLOCKS={value}"] * 2
    expected += ["DMI_EFFECTIVE_PRODUCER_LARGE_BLOCKS=9",
                 "DMI_EFFECTIVE_PRODUCER_LARGE_BLOCKS=11"]
    assert lines == expected


def _run_small_probe() -> None:
    """Copies of exactly 32 MiB with the setting at 7: delivered, no print."""
    from dmi.api.v1 import (
        HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
    )
    from dmi.hooks.record import HookOutput
    from dmi.storage.capture import CaptureRecordFormat
    from dmi.transport import native

    config = RingConfig()
    config.task_ring_entries = 64
    config.payload_ring_bytes = 64 * MiB
    config.pinned_staging_bytes = 64 * MiB
    config.producer_large_blocks = 7
    record_format = CaptureRecordFormat()
    target = _CopyTarget()
    sink = native.ReferencePythonCaptureSink(target, record_format.LAYOUT_NAME)
    engine = MonitoringEngine(model_id="small", ring_config=config)
    source = torch.arange(32 * MiB // 4, dtype=torch.float32)
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink)
        hook = HookPointV1(HookSpecV1("small", (TransportSpec("p"),)))
        hook_runtime = _HookRuntime(runtime)
        runtime.bind_hook(hook, hook_runtime=hook_runtime)
        for step in range(2):
            hook_runtime.metadata = _metadata(source, step)
            hook(HookOutput(source.cuda()))
            engine.flush_and_wait(60.0)
    finally:
        engine.close()
    assert len(target.copies) == 2
    assert all(torch.equal(got.reshape(-1), source) for got in target.copies)


@pytest.mark.gpu
@pytest.mark.native_backend
@require_cuda()
@require_native_backend()
def test_copies_up_to_32_mib_print_nothing():
    repo_root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items()
           if key != "DMI_PRODUCER_LARGE_BLOCKS"}
    env["PYTHONPATH"] = os.pathsep.join((str(repo_root), str(repo_root / "src")))
    result = subprocess.run(
        [sys.executable, str(Path(__file__)), "--small-probe"],
        cwd=repo_root, env=env, check=False, capture_output=True, text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "DMI_EFFECTIVE_PRODUCER_LARGE_BLOCKS" not in result.stderr


if __name__ == "__main__" and sys.argv[1:] == ["--large-probe"]:
    _run_probe()
if __name__ == "__main__" and sys.argv[1:] == ["--small-probe"]:
    _run_small_probe()
