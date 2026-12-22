"""RecordRuntime submits each record batch through one combined transport call."""

from __future__ import annotations

import pytest
import torch

from dmi.adapters.base import StepReservation
from dmi.hooks import point as _hook_point
from dmi.hooks.producer_plan import ProducerPlanBuilder
from dmi.hooks.record import HookOutput, HookPointV1, HookSpecV1, TransportSpec
from dmi.records import (
    PayloadSlice,
    RecordCellType,
    RecordColumn,
    RecordDescriptor,
    RecordLayout,
    RecordRuntime,
    RecordSchema,
)
from dmi.transport.ring import RingTransport

pytestmark = pytest.mark.cpu

_SCHEMA = RecordSchema((RecordLayout(
    "rows", "rows",
    (RecordColumn("tag", RecordCellType.STRING),
     RecordColumn("payload", RecordCellType.TENSOR,
                  "payload_dtype", "payload_shape", "payload_bytes")),
    primary_key=("tag",), order_by=("tag",),
),))


class _Format:
    schema = _SCHEMA

    def encode(self, metadata, entry):
        return RecordDescriptor(
            "rows",
            ((str(metadata), PayloadSlice(dtype=entry.dtype, shape=entry.output_shape)),),
            output_id=entry.output_id,
        )


class _WrongWidthFormat(_Format):
    def encode(self, metadata, entry):
        return RecordDescriptor("rows", ((str(metadata),),), output_id=entry.output_id)


class _NativeEncodedFormat(_Format):
    def __init__(self):
        self.bound_to = None

    def _bind_native_encoder(self, transport):
        self.bound_to = transport
        return lambda metadata, entry: ("native", metadata, entry.output_id)


class _Transport:
    null_offload = False

    def __init__(self, result=StepReservation.RESERVED):
        self.result = result
        self.calls = []
        self.direct = []
        self.payload = torch.empty(0, dtype=torch.uint8)

    def _record_payload_tensor(self):
        return self.payload

    def configure_record_schema(self, schema):
        self.schema = schema

    def _bind_record_output_ids(self, output_ids):
        self.bound_output_ids = output_ids

    def reserve_and_submit_records(self, items, descriptors, *, submit_oversized):
        self.calls.append((tuple(items), tuple(descriptors), submit_oversized))
        return int(self.result)

    def submit_record_cpu_direct(self, output, entry):
        self.direct.append(entry)


class _HookRuntime:
    def should_emit(self, hook):
        return True

    def prepare_output(self, **kwargs):
        return None


@pytest.fixture
def debug_off(monkeypatch):
    monkeypatch.setattr(_hook_point, "_MONITORING_DEBUG", False)


def _bound(runtime):
    hook = HookPointV1(HookSpecV1("hook", (TransportSpec("x"),)))
    runtime.bind_hook(hook, hook_runtime=_HookRuntime())
    output = HookOutput(torch.ones(3, dtype=torch.float32))
    entry = ProducerPlanBuilder().record_output(
        output_id=hook._output_ids[0], output_spec=hook.spec.outputs[0], output=output)
    return entry, output


@pytest.mark.parametrize("result", [StepReservation.RESERVED, StepReservation.OVERSIZED])
def test_eager_emit_is_one_combined_call(debug_off, result):
    transport = _Transport(result)
    runtime = RecordRuntime(transport, _Format())
    entry, output = _bound(runtime)

    assert runtime.emit_output(entry, "m", output) is result

    assert transport.calls == [(
        runtime._reservation_items((entry,)),
        (runtime._encode("m", entry),),
        True,
    )]
    assert transport.direct == ([entry] if result is StepReservation.OVERSIZED else [])


def test_replay_is_one_combined_call_without_oversized_submission(debug_off):
    transport = _Transport()
    runtime = RecordRuntime(transport, _Format())
    entry, output = _bound(runtime)
    builder = ProducerPlanBuilder()
    builder.record_output(output_id=entry.output_id, output_spec=TransportSpec("x"),
                          output=output)
    plan = builder.build()

    assert runtime.prepare_replay(plan, ["a"]) is StepReservation.RESERVED

    assert transport.calls == [(
        runtime._reservation_items(plan.entries),
        (runtime._encode("a", plan.entries[0]),),
        False,
    )]
    assert transport.direct == []


def test_a_bad_descriptor_reserves_nothing(debug_off):
    transport = _Transport()
    runtime = RecordRuntime(transport, _WrongWidthFormat())
    entry, output = _bound(runtime)

    with pytest.raises(ValueError):
        runtime.emit_output(entry, "m", output)
    assert transport.calls == []


def test_the_two_step_transport_methods_are_gone():
    assert hasattr(RingTransport, "reserve_and_submit_records")
    assert not hasattr(RingTransport, "reserve_record")
    assert not hasattr(RingTransport, "push_record_descriptors")

    class _TwoStepOnly:
        def configure_record_schema(self, schema):
            pass

        def reserve_record(self, items):
            return 0

        def push_record_descriptors(self, descriptors):
            pass

    with pytest.raises(AttributeError, match="reserve_and_submit_records"):
        RecordRuntime(_TwoStepOnly(), _Format())


def test_native_encoder_is_used_unless_monitoring_debug(monkeypatch):
    transport = _Transport()
    fmt = _NativeEncodedFormat()
    runtime = RecordRuntime(transport, fmt)
    assert fmt.bound_to is transport
    entry, output = _bound(runtime)
    # The transport checks native packets against the runtime's live bound ids
    # and the entry carried in each reservation item.
    assert transport.bound_output_ids is runtime._bound_output_ids
    assert entry.output_id in transport.bound_output_ids

    monkeypatch.setattr(_hook_point, "_MONITORING_DEBUG", False)
    runtime.emit_output(entry, "m", output)
    assert transport.calls[-1][1] == (("native", "m", entry.output_id),)
    assert transport.calls[-1][0] == ((entry.aligned_reservation_bytes, False, entry),)

    monkeypatch.setattr(_hook_point, "_MONITORING_DEBUG", True)
    runtime.emit_output(entry, "m", output)
    assert transport.calls[-1][1] == (runtime._encode("m", entry),)


def test_a_format_without_a_native_encoder_uses_encode(debug_off):
    transport = _Transport()
    runtime = RecordRuntime(transport, _Format())
    assert runtime._native_encode is None
    entry, output = _bound(runtime)
    runtime.emit_output(entry, "m", output)
    assert transport.calls[-1][1] == (runtime._encode("m", entry),)
