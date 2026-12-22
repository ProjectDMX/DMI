"""The Python payload alignment and its check against the native extension."""

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest

from dmi.engine import MonitoringEngine

pytestmark = pytest.mark.cpu


class _OldRing:
    def __init__(self):
        self.stop_calls = 0
        self.null_mode_calls = []

    def set_null_mode(self, enabled):
        self.null_mode_calls.append(enabled)

    def stop(self):
        self.stop_calls += 1


def _engine_with_old_ring():
    engine = MonitoringEngine(enable_ring_transport=False)
    transport = SimpleNamespace(null_offload=False, force_eager=False)
    ring = _OldRing()
    engine._ring_transport = transport
    engine._ring_engine = ring
    return engine, transport, ring


def _record_format():
    from dmi.records import (
        RecordCellType,
        RecordColumn,
        RecordLayout,
        RecordSchema,
    )

    class _Format:
        schema = RecordSchema(
            (
                RecordLayout(
                    "events",
                    "events",
                    (RecordColumn("event_id", RecordCellType.INT64),),
                    primary_key=("event_id",),
                    order_by=("event_id",),
                ),
            )
        )

        def encode(self, metadata, entry):
            raise AssertionError("encoding is not part of runtime construction")

    return _Format()


_BAD_NATIVE_ALIGNMENT = (
    pytest.param(None, "rebuild", id="native-without-PAYLOAD_ALIGN"),
    pytest.param(32, "mismatch", id="native-PAYLOAD_ALIGN-32"),
)


def _fake_native(alignment):
    native = ModuleType("dmi.transport.native")
    if alignment is not None:
        native.PAYLOAD_ALIGN = alignment
    native.DMXHostEngine = type("DMXHostEngine", (), {})
    native.RingEngine = SimpleNamespace(
        create_record=lambda *_args: pytest.fail("no ring may be built"),
    )
    native._load_extension = lambda: pytest.fail(
        "the native extension must not be used after the alignment check fails"
    )
    return native


@pytest.mark.parametrize(("alignment", "match"), _BAD_NATIVE_ALIGNMENT)
def test_record_runtime_checks_alignment_before_taking_a_sink(
    monkeypatch, alignment, match,
):
    engine, old_transport, old_ring = _engine_with_old_ring()
    engine._ring_config = object()
    native = _fake_native(alignment)

    class _RecordSink:
        def _acquire_engine(self):
            pytest.fail("no sink lease may be taken")

    native.RecordSink = _RecordSink
    monkeypatch.setitem(sys.modules, "dmi.transport.native", native)

    with pytest.raises(RuntimeError, match=match):
        engine.create_record_runtime(_record_format(), record_sink=_RecordSink())

    assert old_ring.stop_calls == 0
    assert engine._ring_engine is old_ring
    assert engine._ring_transport is old_transport
    assert engine._record_mode is False


@pytest.mark.parametrize(("alignment", "match"), _BAD_NATIVE_ALIGNMENT)
def test_ring_transport_checks_alignment_before_replacing_the_ring(
    monkeypatch, alignment, match,
):
    engine, old_transport, old_ring = _engine_with_old_ring()
    native = _fake_native(alignment)
    native.RingEngine = lambda *_args: pytest.fail("no ring may be built")
    deactivated = []
    ring_module = ModuleType("dmi.transport.ring")
    ring_module.RingTransport = lambda *_args: pytest.fail("no transport may be built")
    ring_module.activate = lambda *_args: pytest.fail("nothing may be activated")
    ring_module.deactivate = lambda: deactivated.append(True)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", native)
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", ring_module)

    with pytest.raises(RuntimeError, match=match):
        engine.enable_ring_transport(object())

    assert old_ring.stop_calls == 0
    assert old_ring.null_mode_calls == []
    assert deactivated == []
    assert engine._ring_engine is old_ring
    assert engine._ring_transport is old_transport


def test_payload_alignment_constant_imports_without_torch():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['torch'] = None; "
                "import dmi.hooks.catalog as catalog; "
                "assert catalog.PAYLOAD_ALIGN == 16, catalog.PAYLOAD_ALIGN"
            ),
        ],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    import dmi.configuration.estimate as estimate
    import dmi.hooks.catalog as catalog

    assert estimate.PAYLOAD_ALIGN is catalog.PAYLOAD_ALIGN


def test_payload_alignment_does_not_load_the_native_backend(monkeypatch):
    import dmi.hooks.producer_plan as plans

    # A None entry makes any import of the native facade raise ImportError.
    monkeypatch.setitem(sys.modules, "dmi.transport.native", None)
    clear = getattr(plans._payload_alignment, "cache_clear", lambda: None)
    clear()
    try:
        assert plans._payload_alignment() == 16
        assert plans._align_up(17) == 32
    finally:
        clear()
