"""Focused tests for MonitoringEngine's narrow ring runtime surface."""

import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest

from dmi.engine import MonitoringEngine, RingCapacities

pytestmark = pytest.mark.cpu


class _FakeRingEngine:
    def __init__(self, transport=None, *, fail_null_mode=False):
        self.transport = transport
        self.fail_null_mode = fail_null_mode
        self.null_mode_calls = []
        self.stop_calls = 0
        self.init_calls = 0
        self.start_calls = 0

    def payload_cap(self):
        return 1024

    def staging_cap(self):
        return 768

    def task_cap(self):
        return 32

    def set_null_mode(self, enabled):
        self.null_mode_calls.append(
            (
                enabled,
                None if self.transport is None else self.transport.null_offload,
                None if self.transport is None else self.transport.force_eager,
            )
        )
        if self.fail_null_mode:
            raise RuntimeError("native transition failed")

    def payload_tensor(self):
        return object()

    def init(self):
        self.init_calls += 1

    def start(self):
        self.start_calls += 1

    def stop(self):
        self.stop_calls += 1


def _engine_with_fake_ring(
    *, null_offload=False, force_eager=False, fail_null_mode=False
):
    engine = MonitoringEngine(enable_ring_transport=False)
    transport = SimpleNamespace(
        null_offload=null_offload,
        force_eager=force_eager,
    )
    ring_engine = _FakeRingEngine(
        transport,
        fail_null_mode=fail_null_mode,
    )
    engine._ring_transport = transport
    engine._ring_engine = ring_engine
    return engine, transport, ring_engine


def test_ring_capacities_is_frozen_snapshot_with_effective_limit():
    engine, _transport, _ring_engine = _engine_with_fake_ring()

    capacities = engine.ring_capacities()

    assert capacities == RingCapacities(
        payload_bytes=1024,
        staging_bytes=768,
        task_entries=32,
    )
    assert capacities.effective_bytes == 768
    assert not hasattr(capacities, "__dict__")
    with pytest.raises(FrozenInstanceError):
        capacities.payload_bytes = 1


def test_capture_toggle_changes_metadata_flag_after_native_transition():
    engine, transport, ring_engine = _engine_with_fake_ring(force_eager=True)
    assert engine.capture_enabled is True

    engine.set_capture_enabled(False)

    assert transport.null_offload is True
    assert transport.force_eager is False
    assert engine.capture_enabled is False
    assert ring_engine.null_mode_calls == [(True, False, True)]

    engine.set_capture_enabled(True)

    assert transport.null_offload is False
    assert transport.force_eager is False
    assert engine.capture_enabled is True
    assert ring_engine.null_mode_calls[-1] == (False, True, False)


def test_capture_toggle_is_a_noop_when_state_already_matches():
    engine, _transport, ring_engine = _engine_with_fake_ring()

    engine.set_capture_enabled(True)

    assert ring_engine.null_mode_calls == []


def test_capture_toggle_leaves_python_flags_unchanged_on_native_failure():
    engine, transport, ring_engine = _engine_with_fake_ring(
        force_eager=True,
        fail_null_mode=True,
    )

    with pytest.raises(RuntimeError, match="native transition failed"):
        engine.set_capture_enabled(False)

    assert ring_engine.null_mode_calls == [(True, False, True)]
    assert transport.null_offload is False
    assert transport.force_eager is True
    assert engine.capture_enabled is True


def test_close_restores_device_global_null_mode_before_ring_stop():
    engine, transport, ring_engine = _engine_with_fake_ring(null_offload=True)

    engine.close()

    assert ring_engine.null_mode_calls == [(False, True, False)]
    assert ring_engine.stop_calls == 1
    assert transport.null_offload is False
    assert engine.capture_enabled is False


def test_replacing_disabled_ring_restores_native_null_mode(monkeypatch):
    engine, _transport, old_ring = _engine_with_fake_ring(null_offload=True)
    new_ring = _FakeRingEngine()
    activated = []
    deactivated = []

    class _FakeTransport:
        def __init__(self, ring_engine):
            self._ring_engine = ring_engine
            self._ring_payload = ring_engine.payload_tensor()
            self.null_offload = False
            self.force_eager = False

        def set_model_cfg(self, _model_shape):
            pass

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activated.append
    fake_transport_module.deactivate = lambda: deactivated.append(True)

    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RingEngine = lambda _config, _host: new_ring
    fake_native_module.DMXHostEngine = type("DMXHostEngine", (), {})

    monkeypatch.setitem(
        sys.modules, "dmi.transport.ring", fake_transport_module
    )
    monkeypatch.setitem(
        sys.modules, "dmi.transport.native", fake_native_module
    )
    engine.enable_ring_transport(object())

    assert old_ring.null_mode_calls == [(False, True, False)]
    assert old_ring.stop_calls == 1
    assert deactivated == [True]
    assert new_ring.init_calls == 1
    assert new_ring.start_calls == 1
    assert activated == [engine._ring_transport]
    assert engine.capture_enabled is True

    engine.close()
    assert new_ring.stop_calls == 1
    assert deactivated == [True, True]


def test_replacing_record_ring_preserves_it_when_stop_fails(monkeypatch):
    engine, old_transport, _old_ring = _engine_with_fake_ring()
    events = []

    class _FailingRing(_FakeRingEngine):
        def stop(self):
            self.stop_calls += 1
            raise RuntimeError("stop failed before join")

    old_ring = _FailingRing(old_transport)
    engine._ring_engine = old_ring
    engine._record_mode = True

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.deactivate = lambda: events.append("deactivate")
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.DMXHostEngine = type("DMXHostEngine", (), {})
    fake_native_module.RingEngine = lambda *_args: pytest.fail(
        "replacement ring must not be created while the old worker may be alive"
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    with pytest.raises(RuntimeError, match="stop failed before join"):
        engine.enable_ring_transport(object())

    assert old_ring.stop_calls == 1
    assert engine._ring_engine is old_ring
    assert engine._ring_transport is old_transport
    assert events == []


def test_ring_runtime_api_requires_an_enabled_transport():
    engine = MonitoringEngine(enable_ring_transport=False)

    assert engine.capture_enabled is False
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.ring_capacities()
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.set_capture_enabled(True)
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.create_record_runtime(object())
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.flush_and_wait()


@pytest.mark.parametrize("deferred", [False, True])
def test_closed_engine_cannot_create_a_record_runtime(deferred):
    if deferred:
        engine = MonitoringEngine(ring_config=object())
    else:
        engine, _, _ = _engine_with_fake_ring()
        engine._ring_config = object()
    engine.close()

    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.create_record_runtime(object())


def test_create_record_runtime_is_additive_and_uses_active_transport(monkeypatch):
    from dmi.records import (
        RecordCellType,
        RecordColumn,
        RecordLayout,
        RecordSchema,
    )

    engine, _old_transport, old_ring = _engine_with_fake_ring()
    ring_config = object()
    engine._ring_config = ring_config
    host_engine = object()
    engine._host_engine = host_engine
    new_ring = _FakeRingEngine()
    activated = []
    deactivated = []
    created = []
    validated = []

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

    class _FakeTransport:
        def __init__(self, native_ring):
            self._ring_engine = native_ring
            self._ring_payload = native_ring.payload_tensor()
            self.null_offload = False
            self.force_eager = False

        def _record_payload_tensor(self):
            return self._ring_payload

        def configure_record_schema(self, schema):
            self._record_schema = schema

        def reserve_and_submit_records(self, *_args, **_kwargs):
            raise AssertionError("nothing may be submitted")

    class _Factory:
        @staticmethod
        def create_record(config, host, **_options):
            created.append((config, host))
            return new_ring

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activated.append
    fake_transport_module.deactivate = lambda: deactivated.append(True)
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RingEngine = _Factory
    fake_native_module._load_extension = lambda: SimpleNamespace(
        _validate_record_host_schema=lambda host, schema: (
            validated.append((host, schema, old_ring.stop_calls))
        )
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    engine.create_record_runtime(_Format())

    assert engine._ring_transport._record_schema.layout("events").table == "events"
    assert validated == [(host_engine, _Format.schema, 0)]
    assert old_ring.stop_calls == 1
    assert deactivated == [True]
    assert created == [(ring_config, host_engine)]
    assert new_ring.init_calls == 1
    assert new_ring.start_calls == 1
    assert activated == [engine._ring_transport]
    assert engine._record_mode is True


def test_record_schema_mismatch_fails_before_replacing_active_ring(monkeypatch):
    from dmi.records import (
        RecordCellType,
        RecordColumn,
        RecordLayout,
        RecordSchema,
    )

    engine, old_transport, old_ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._host_engine = object()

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

    def reject_schema(_host, _schema):
        assert old_ring.stop_calls == 0
        raise ValueError("record runtime schema does not match")

    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module._load_extension = lambda: SimpleNamespace(
        _validate_record_host_schema=reject_schema
    )
    fake_native_module.RingEngine = SimpleNamespace(
        create_record=lambda *_args: pytest.fail(
            "record ring must not be created after a schema mismatch"
        )
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    with pytest.raises(ValueError, match="schema does not match"):
        engine.create_record_runtime(_Format())

    assert old_ring.stop_calls == 0
    assert engine._ring_engine is old_ring
    assert engine._ring_transport is old_transport
    assert engine._record_mode is False


def test_flush_and_wait_forwards_one_checked_deadline():
    engine, transport, _ring_engine = _engine_with_fake_ring()
    calls = []
    transport.flush_records_and_wait = calls.append
    engine._record_mode = True

    engine.flush_and_wait(17.25)

    assert calls == [17.25]


def _explicit_sink_format():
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


def test_explicit_record_sink_lease_is_owned_by_native_ring(monkeypatch):
    engine, _old_transport, old_ring = _engine_with_fake_ring()
    ring_config = object()
    host_engine = object()
    engine._ring_config = ring_config
    engine._host_engine = host_engine
    new_ring = _FakeRingEngine()
    created = []
    activated = []
    deactivated = []

    class _Lease:
        def __init__(self):
            self.events = []

        def release(self):
            self.events.append(("release", new_ring.stop_calls))

    class _RecordSink:
        def __init__(self):
            self.lease = _Lease()

        def _acquire_engine(self):
            self.lease.events.append(("acquire", old_ring.stop_calls))
            return self.lease

    sink = _RecordSink()

    original_stop = new_ring.stop

    def stop_and_release():
        original_stop()
        sink.lease.release()

    new_ring.stop = stop_and_release

    class _Factory:
        @staticmethod
        def create_record(config, target, **_options):
            created.append((config, target))
            return new_ring

    class _FakeTransport:
        def __init__(self, native_ring):
            self._ring_payload = native_ring.payload_tensor()
            self.null_offload = False
            self.force_eager = False

        def _record_payload_tensor(self):
            return self._ring_payload

        def configure_record_schema(self, schema):
            self._record_schema = schema

        def reserve_and_submit_records(self, *_args, **_kwargs):
            raise AssertionError("nothing may be submitted")

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activated.append
    fake_transport_module.deactivate = lambda: deactivated.append(True)
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RecordSink = _RecordSink
    fake_native_module.RingEngine = _Factory

    def reject_host_validation():
        pytest.fail("an explicit sink must not validate or use the ClickHouse host")

    fake_native_module._load_extension = reject_host_validation
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    engine.create_record_runtime(_explicit_sink_format(), record_sink=sink)

    assert created == [(ring_config, sink.lease)]
    assert sink.lease.events == [("acquire", 0)]
    assert old_ring.stop_calls == 1
    assert activated == [engine._ring_transport]

    engine.close()

    assert new_ring.stop_calls == 1
    assert sink.lease.events == [("acquire", 0), ("release", 1)]
    assert deactivated == [True, True]


def test_record_runtime_rollback_stops_the_new_ring_before_dropping_it(monkeypatch):
    """The post-switch rollback must stop the new ring before releasing it.

    Dropping the Python owners alone would still release the lease, because
    ``~RingEngine`` releases the record sink -- but that destructor path joins
    the record worker with the GIL held, and a Python sink's worker re-enters
    Python, so a drop without the GIL-releasing ``stop()`` first can deadlock.
    Stop-before-drop is the ordering ``docs/integration-api-v1.md`` promises, so
    this pins the order, not merely the absence of a leak.

    The old ring is already stopped and deactivated by the time the new one
    fails, so the rollback also owes the caller a clean "no ring" state rather
    than a half-switched engine.
    """
    engine, _old_transport, old_ring = _engine_with_fake_ring()
    ring_config = object()
    engine._ring_config = ring_config
    engine._host_engine = object()
    new_ring = _FakeRingEngine()
    activated = []
    deactivated = []
    order = []

    class _Lease:
        def release(self):
            order.append(("release", new_ring.stop_calls))

    class _RecordSink:
        def __init__(self):
            self.lease = _Lease()

        def _acquire_engine(self):
            return self.lease

    sink = _RecordSink()

    original_stop = new_ring.stop

    def stop_and_release():
        # Stands in for the native ``stop()``: the GIL-releasing join that must
        # happen before anything drops the last reference to the ring.
        order.append(("stop", None))
        original_stop()
        sink.lease.release()

    def failing_start():
        raise RuntimeError("record ring could not start")

    new_ring.stop = stop_and_release
    new_ring.start = failing_start

    class _Factory:
        @staticmethod
        def create_record(config, target, **_options):
            return new_ring

    class _FakeTransport:
        def __init__(self, native_ring):
            pytest.fail("the transport must not be built after start fails")

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activated.append
    fake_transport_module.deactivate = lambda: deactivated.append(True)
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RecordSink = _RecordSink
    fake_native_module.RingEngine = _Factory

    def reject_host_validation():
        pytest.fail("an explicit sink must not validate or use the ClickHouse host")

    fake_native_module._load_extension = reject_host_validation
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    with pytest.raises(RuntimeError, match="could not start"):
        engine.create_record_runtime(_explicit_sink_format(), record_sink=sink)

    assert order == [("stop", None), ("release", 1)]
    assert new_ring.stop_calls == 1
    assert activated == []
    # One deactivate for the switch away from the old ring, one for the rollback.
    assert deactivated == [True, True]
    assert engine._ring_engine is None
    assert engine._ring_transport is None
    assert engine._record_mode is False
    assert old_ring.stop_calls == 1


def test_explicit_sink_preflight_failure_preserves_the_active_ring(monkeypatch):
    engine, old_transport, old_ring = _engine_with_fake_ring()
    engine._ring_config = object()

    class _RecordSink:
        def _acquire_engine(self):
            raise RuntimeError("sink is not ready")

    sink = _RecordSink()
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RecordSink = _RecordSink
    fake_native_module.RingEngine = SimpleNamespace(
        create_record=lambda *_args: pytest.fail(
            "record ring must not be created after sink preflight fails"
        )
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    with pytest.raises(RuntimeError, match="sink is not ready"):
        engine.create_record_runtime(_explicit_sink_format(), record_sink=sink)

    assert old_ring.stop_calls == 0
    assert engine._ring_engine is old_ring
    assert engine._ring_transport is old_transport
    assert engine._record_mode is False


def test_plain_dmi_import_does_not_load_native_or_transport_modules():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import dmi; "
                "assert 'dmi.transport.native' not in sys.modules; "
                "assert 'dmi.transport.ring' not in sys.modules"
            ),
        ],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# --- the declarative storage switch ------------------------------------------


def _config(backend: str):
    from dmi.config import MonitoringConfig

    return MonitoringConfig(storage_backend=backend)


def test_storage_backend_rejects_an_unknown_name():
    from dmi.config import MonitoringConfig

    with pytest.raises(ValueError, match="storage_backend must be one of"):
        MonitoringConfig(storage_backend="object-store")


@pytest.mark.parametrize("backend", ["auto", "in-memory", "none"])
def test_a_sink_config_under_a_backend_that_cannot_use_it_is_refused(
    backend: str,
):
    """The combination that used to write nothing and say nothing.

    ``capture_sink_config`` is consumed in exactly one branch, guarded by
    ``storage_backend == "persistent"``. Under any other backend -- the DEFAULT
    "auto" included, which is never resolved into "persistent" anywhere -- the
    config passed the engine's type check and then fell through
    ``create_record_runtime`` with ``record_sink=None``: no packs written, no
    diagnostic. A startup error instead, naming both fields.
    """
    from dmi.config import MonitoringConfig
    from dmi.storage.capture.native_sink import NativeSinkConfig

    with pytest.raises(ValueError) as caught:
        MonitoringConfig(
            storage_backend=backend,
            capture_sink_config=NativeSinkConfig(spool_root="/tmp/unused"),
        )
    message = str(caught.value)
    assert "capture_sink_config" in message
    assert "storage_backend" in message
    assert repr(backend) in message


def test_the_capture_backend_still_takes_its_sink_config():
    """The control: the one combination that works keeps working."""
    from dmi.config import MonitoringConfig
    from dmi.storage.capture.native_sink import NativeSinkConfig

    sink_config = NativeSinkConfig(spool_root="/tmp/unused")
    config = MonitoringConfig(
        storage_backend="persistent", capture_sink_config=sink_config
    )
    assert config.capture_sink_config is sink_config
    # And a bare config is untouched: the refusal is about a sink config that
    # was actually passed, not about the backend on its own.
    assert MonitoringConfig(storage_backend="none").capture_sink_config is None


def test_native_backend_requires_a_host_engine():
    """Declaring the C++ path without one is a configuration error, not a
    silently transport-only engine."""
    with pytest.raises(ValueError, match="needs a host engine"):
        MonitoringEngine(
            config=_config("in-memory"),
            model_id="m",
            enable_ring_transport=False,
        )


@pytest.mark.parametrize("backend", ["persistent", "none"])
def test_a_non_native_backend_refuses_a_host_engine(backend: str):
    """Configured together, the host engine starts, connects and is never fed.

    A record runtime is handed either the host or an explicit record_sink and
    never both, so the ClickHouse insert pipeline would sit there holding
    threads and connections while every record went to the other backend.
    """
    with pytest.raises(ValueError, match="does not use the C\\+\\+ ClickHouse host"):
        MonitoringEngine(
            config=_config(backend),
            model_id="m",
            host_engine=object(),
            enable_ring_transport=False,
        )


def test_capture_backend_requires_the_sink_that_selects_it(monkeypatch):
    """The two halves of the choice are made in two different places; this is
    the one that actually routes the records."""
    engine, _old, _ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._storage_backend = "persistent"

    with pytest.raises(ValueError, match="capture_sink_config"):
        engine.create_record_runtime(_explicit_sink_format())


def test_native_backend_refuses_an_explicit_sink(monkeypatch):
    engine, _old, _ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._storage_backend = "in-memory"

    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16

    class _RecordSink:
        pass

    fake_native_module.RecordSink = _RecordSink
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)

    with pytest.raises(ValueError, match="does not use an explicit"):
        engine.create_record_runtime(
            _explicit_sink_format(), record_sink=_RecordSink()
        )


def test_auto_keeps_the_inference_every_earlier_caller_relied_on():
    """The default has to be a no-op: the field is additive, and every caller
    written before it existed passes no config at all."""
    from dmi.config import MonitoringConfig

    assert MonitoringConfig().storage_backend == "auto"
    engine = MonitoringEngine(model_id="m", enable_ring_transport=False)
    assert engine._storage_backend == "auto"
    # Both combinations stay legal under "auto", which is what the existing
    # host-path and explicit-sink tests above exercise.
    engine._reject_a_sink_the_config_did_not_ask_for(None)
    engine._reject_a_sink_the_config_did_not_ask_for(object())


def test_capture_backend_defaults_to_the_native_pack_sink(monkeypatch, tmp_path):
    """C3: the capture path's default writer is the native pack sink.

    The gates the plan set for D4's flip have all passed (Checkpoint A,
    Checkpoint B, the read-parity and hydration legs), so a caller who
    selects the capture backend without naming a sink gets the native
    writer — the reference sink stays available by passing it explicitly,
    which is the documented rollback.
    """
    from dmi.config import MonitoringConfig
    from dmi.storage.capture.native_sink import NativeSinkConfig

    engine, _old_transport, old_ring = _engine_with_fake_ring()
    ring_config = object()
    engine._ring_config = ring_config
    engine._storage_backend = "persistent"

    sink_config = NativeSinkConfig(spool_root=str(tmp_path / "spool"))

    class _Lease:
        def release(self):
            pass

    used_sinks = []

    class _RecordSink:
        def _acquire_engine(self):
            return _Lease()

    class _NativePackSink(_RecordSink):
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            used_sinks.append(self)

        def _acquire_engine(self):
            return _Lease()

    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RecordSink = _RecordSink
    fake_native_module._load_named_extension = lambda name: SimpleNamespace(
        NativePackSink=_NativePackSink
    )

    new_ring = _FakeRingEngine()
    created, activated, deactivated = [], [], []

    class _FakeTransport:
        def __init__(self, native_ring):
            self._ring_payload = native_ring.payload_tensor()
            self.null_offload = False
            self.force_eager = False

        def _record_payload_tensor(self):
            return self._ring_payload

        def configure_record_schema(self, schema):
            self._record_schema = schema

        def reserve_and_submit_records(self, *_args, **_kwargs):
            raise AssertionError("nothing may be submitted")

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activated.append
    fake_transport_module.deactivate = lambda: deactivated.append(True)
    fake_native_module.RingEngine = type(
        "RingEngine",
        (),
        {"create_record": staticmethod(
            lambda config, target, **_options: new_ring)},
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)
    # `from ...transport import native` reads the parent package's cached
    # attribute — an earlier real import binds it, and the sink loader would
    # then find the real extension instead of the fake.
    import dmi.transport

    monkeypatch.setattr(
        dmi.transport, "native", fake_native_module, raising=False)

    engine._capture_sink_config = sink_config
    runtime = engine.create_record_runtime(_explicit_sink_format())

    # The default resolved to the native pack sink, built from the config's
    # bounds — not a refusal, and not the ClickHouse host path.
    assert len(used_sinks) == 1
    assert used_sinks[0].kwargs["spool_root"] == sink_config.spool_root
    assert runtime is not None


# --- the sink extension's RecordSink base is bound once, at import ------------
#
# _dmi_native_sink derives NativePackSink from the ring RecordSink the MAIN
# backend registers, which is what makes the sink pass this engine's
# isinstance check and inherit `_acquire_engine`. That binding is chosen when
# the extension initialises and is final for the process: if the main backend
# was unreachable then, the sink bound its own stand-in, and a main backend
# arriving later does not re-parent it -- no registration collision, just an
# isinstance that is quietly False and a refusal that blames the sink rather
# than the import order. Measured against two extensions built from one
# pybind11, in all three orders. The loader says so precisely instead.


def _sink_loader_with(monkeypatch, *, main_backend, stand_ins):
    """The sink loader against a stubbed transport module."""
    import dmi.transport
    from dmi.storage.capture import native_sink

    fake = ModuleType("dmi.transport.native")
    fake.PAYLOAD_ALIGN = 16

    def _load_extension():
        if not main_backend:
            raise ImportError("no full native backend on this host")
        return SimpleNamespace()

    fake._load_extension = _load_extension
    fake._load_named_extension = lambda name: SimpleNamespace(
        RING_TYPES_ARE_STANDINS=stand_ins
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake)
    monkeypatch.setattr(dmi.transport, "native", fake, raising=False)
    return native_sink._load_native_sink_extension


def test_a_stand_in_record_sink_beside_a_real_backend_is_refused(monkeypatch):
    """The unattachable combination names the cause: import order."""
    load = _sink_loader_with(monkeypatch, main_backend=True, stand_ins=True)
    with pytest.raises(ImportError, match="before the main native backend"):
        load()


def test_stand_ins_alone_are_fine_and_a_real_base_is_fine(monkeypatch):
    """The two legitimate states must both load.

    Stand-ins WITHOUT a main backend is the torch-CPU host, where there is
    no engine to attach to; a real base with the backend present is the
    production case. Only the mismatch above is refused.
    """
    load = _sink_loader_with(monkeypatch, main_backend=False, stand_ins=True)
    assert load().RING_TYPES_ARE_STANDINS is True

    load = _sink_loader_with(monkeypatch, main_backend=True, stand_ins=False)
    assert load().RING_TYPES_ARE_STANDINS is False


def test_the_sink_loader_tolerates_a_transport_module_without_the_loader(
        monkeypatch):
    """A stub module need not carry _load_extension at all."""
    import dmi.transport
    from dmi.storage.capture import native_sink

    fake = ModuleType("dmi.transport.native")
    fake.PAYLOAD_ALIGN = 16
    fake._load_named_extension = lambda name: SimpleNamespace(
        RING_TYPES_ARE_STANDINS=True
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake)
    monkeypatch.setattr(dmi.transport, "native", fake, raising=False)
    # The module the loader returns, not merely "not None": the loader can
    # only raise or hand back _load_named_extension's result, so `is not
    # None` was satisfied by construction and would have held for any other
    # object too. Same assertion style as the two tests above.
    assert native_sink._load_native_sink_extension().RING_TYPES_ARE_STANDINS \
        is True


# --- the record switch is a transaction: one runtime, or none at all ----------
#
# create_record_runtime tears the plain ring down before it builds the record
# one, so every failure between those two points leaves the engine with no
# transport at all. The guard below refuses a second runtime instead of
# stopping the live record ring, and the rollback arm has to put the engine
# back into the honest "not enabled" state -- never a _record_mode that points
# at a transport that was never activated.


def _record_ring_fakes(monkeypatch, *, create_record, activate, deactivated):
    """The two fake modules create_record_runtime imports lazily."""

    class _FakeTransport:
        def __init__(self, native_ring):
            self._ring_payload = native_ring.payload_tensor()
            self.null_offload = False
            self.force_eager = False

        def _record_payload_tensor(self):
            return self._ring_payload

        def configure_record_schema(self, schema):
            self._record_schema = schema

        def reserve_and_submit_records(self, *_args, **_kwargs):
            raise AssertionError("nothing may be submitted")

    fake_transport_module = ModuleType("dmi.transport.ring")
    fake_transport_module.RingTransport = _FakeTransport
    fake_transport_module.activate = activate
    fake_transport_module.deactivate = lambda: deactivated.append(True)
    fake_native_module = ModuleType("dmi.transport.native")
    fake_native_module.PAYLOAD_ALIGN = 16
    fake_native_module.RecordSink = object
    fake_native_module.RingEngine = SimpleNamespace(create_record=create_record)
    fake_native_module._load_extension = lambda: SimpleNamespace(
        _validate_record_host_schema=lambda host, schema: None
    )
    monkeypatch.setitem(sys.modules, "dmi.transport.ring", fake_transport_module)
    monkeypatch.setitem(sys.modules, "dmi.transport.native", fake_native_module)


def test_second_record_runtime_is_refused_while_one_is_active(monkeypatch):
    """The refusal happens before the teardown, so the live ring survives."""
    engine, _old_transport, _old_ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._host_engine = object()
    new_ring = _FakeRingEngine()
    created = []
    activated = []
    deactivated = []

    def create_record(config, target, **_options):
        created.append((config, target))
        return new_ring

    _record_ring_fakes(
        monkeypatch,
        create_record=create_record,
        activate=activated.append,
        deactivated=deactivated,
    )

    engine.create_record_runtime(_explicit_sink_format())
    live_transport = engine._ring_transport

    with pytest.raises(RuntimeError, match="already active"):
        engine.create_record_runtime(_explicit_sink_format())

    assert len(created) == 1
    assert engine._ring_transport is live_transport
    assert engine._ring_engine is new_ring
    assert engine._record_mode is True
    assert new_ring.stop_calls == 0


@pytest.mark.parametrize("failing_step", ["create_record", "init", "start"])
def test_record_ring_construction_failure_rolls_the_engine_back(
    monkeypatch, failing_step
):
    """The plain ring is already gone, so the engine must report "not enabled".

    A half-built record engine is stopped on the way out -- its native lease
    joins the record worker -- and no transport is ever activated.
    """
    engine, _old_transport, old_ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._host_engine = object()
    activated = []
    deactivated = []

    class _Boom(_FakeRingEngine):
        def init(self):
            if failing_step == "init":
                raise RuntimeError("record ring init failed")
            super().init()

        def start(self):
            if failing_step == "start":
                raise RuntimeError("record ring start failed")
            super().start()

    new_ring = _Boom()

    def create_record(config, target, **_options):
        if failing_step == "create_record":
            raise RuntimeError("record ring create failed")
        return new_ring

    _record_ring_fakes(
        monkeypatch,
        create_record=create_record,
        activate=activated.append,
        deactivated=deactivated,
    )

    with pytest.raises(RuntimeError, match="record ring .* failed"):
        engine.create_record_runtime(_explicit_sink_format())

    assert engine._record_mode is False
    assert engine._ring_transport is None
    assert engine._ring_engine is None
    assert activated == []
    assert old_ring.stop_calls == 1
    if failing_step != "create_record":
        assert new_ring.stop_calls == 1
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.flush_and_wait(1.0)
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.create_record_runtime(_explicit_sink_format())


def test_activate_failure_rolls_back_the_half_installed_record_ring(monkeypatch):
    """The one failure that reaches the rollback with the fields already set.

    activate() is the last step, and by then _ring_transport, _ring_engine and
    _record_mode all name the new record ring. Only here does the rollback's
    state reset do observable work -- on the create/init/start paths the fields
    are still the None the switch left behind. The second deactivate() is the
    point: one during the switch, one undoing the activation attempt.
    """
    engine, _old_transport, _old_ring = _engine_with_fake_ring()
    engine._ring_config = object()
    engine._host_engine = object()
    new_ring = _FakeRingEngine()
    deactivated = []

    def boom_activate(_transport):
        raise RuntimeError("ring activation failed")

    _record_ring_fakes(
        monkeypatch,
        create_record=lambda config, target, **_options: new_ring,
        activate=boom_activate,
        deactivated=deactivated,
    )

    with pytest.raises(RuntimeError, match="ring activation failed"):
        engine.create_record_runtime(_explicit_sink_format())

    assert engine._record_mode is False
    assert engine._ring_transport is None
    assert engine._ring_engine is None
    assert new_ring.stop_calls == 1
    assert deactivated == [True, True]
    with pytest.raises(RuntimeError, match="Ring transport is not enabled"):
        engine.flush_and_wait(1.0)


def test_next_auto_group_id_returns_distinct_increasing_group_prefixes():
    """Every claim must hand back a fresh integer, starting at zero.

    The HF adapter bumps the group on each prefill or batch-size change and
    then mints per-request IDs as f"{group}:{i}"
    (``adapters/huggingface/adapter.py:393-399``), so a counter that failed to
    advance would make two successive ``generate()`` calls both emit
    ``"0:0"``, ``"0:1"``, ... . The offload table is a ``MergeTree`` with no
    dedup (``native/csrc/clickhouse_client.cpp:389``), so those rows would
    collide inside one catalog namespace instead of being separable runs. The
    documented contract is "engine-scoped integers starting at zero"
    (``docs/integration-api-v1.md:242``).
    """
    engine = MonitoringEngine(enable_ring_transport=False)

    assert [engine.next_auto_group_id() for _ in range(3)] == [0, 1, 2]
