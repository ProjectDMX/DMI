"""Configured transports compile schemas once and keep native rows owned."""

import gc
import os
import uuid
from types import SimpleNamespace

import pytest
import torch

from dmi.records import (
    PayloadSlice, RecordCellType, RecordColumn, RecordDescriptor,
    RecordLayout, RecordSchema,
)
from dmi.transport import native
from dmi.transport.ring import RingTransport
from tests._requirements import (
    require_clickhouse, require_cuda, require_native_backend,
)


def _schema(name="values", table=None):
    return RecordSchema((RecordLayout(
        name=name, table=table or name,
        columns=(RecordColumn("key", RecordCellType.INT32),
                 RecordColumn("tensor", RecordCellType.TENSOR,
                              dtype_column="dtype", shape_column="shape",
                              bytes_column="bytes")),
        primary_key=("key",), order_by=("key",),
    ),))


def _records_host(semantic):
    clickhouse_config = native.ClickHouseClientConfig()
    clickhouse_config.host = os.environ.get("DMX_DB_HOST", "127.0.0.1")
    clickhouse_config.port = int(os.environ.get("DMX_DB_PORT", "9000"))
    clickhouse_config.database = "default"
    clickhouse_config.create_database_if_missing = True
    clickhouse_config.drop_existing_database = False
    host = native.DMXHostEngine(native.StageConfig.clickhouse_records(
        clickhouse_config, semantic, parallelism=1, name="compiled_record_schema"))
    host.start()
    assert host.wait_until_ready(10.0)
    return host


def _stored_keys_then_drop(clickhouse_driver, host, table):
    client = clickhouse_driver.Client(host=os.environ.get("DMX_DB_HOST", "127.0.0.1"),
                                      port=int(os.environ.get("DMX_DB_PORT", "9000")))
    try:
        assert host.flush_and_wait(10.0)
        return [key for (key,) in client.execute(
            f"SELECT key FROM `default`.`{table}` ORDER BY key")]
    finally:
        client.execute(f"DROP TABLE IF EXISTS `default`.`{table}`")


class _CountingSchema:
    def __init__(self, schema):
        self.schema = schema
        self.reads = 0
        self.index_granularity = schema.index_granularity

    @property
    def layouts(self):
        self.reads += 1
        assert self.reads == 1, "configured schema was converted again"
        return self.schema.layouts


@pytest.mark.cpu
def test_transport_keeps_independent_handles_and_configures_once(monkeypatch):
    compiled = []
    submissions = []

    def compile_schema(schema):
        handle = object()
        compiled.append((schema, handle))
        return handle

    monkeypatch.setattr(native, "_load_extension", lambda: SimpleNamespace(
        _compile_record_schema=compile_schema, PAYLOAD_ALIGN=16))
    transports = [object.__new__(RingTransport) for _ in range(2)]
    for i, transport in enumerate(transports):
        transport._ring_engine = SimpleNamespace(
            reserve_and_submit_records=lambda items, rows, handle, oversized:
                submissions.append((rows, handle)) or 0)
        transport.configure_record_schema(_schema(f"values_{i}"))
        for _ in range(10):
            transport.reserve_and_submit_records((), (), submit_oversized=False)
        with pytest.raises(RuntimeError, match="already configured"):
            transport.configure_record_schema(_schema())
    assert len(compiled) == 2
    assert compiled[0][1] is not compiled[1][1]
    assert all(handle is compiled[0][1] for _, handle in submissions[:10])
    assert all(handle is compiled[1][1] for _, handle in submissions[10:])


@pytest.mark.native_backend
@require_native_backend()
def test_native_compilation_validates_and_owns_schema():
    backend = native._load_extension()
    source = _CountingSchema(_schema())
    handle = backend._compile_record_schema(source)
    assert isinstance(handle, backend._CompiledRecordSchema)
    assert source.reads == 1
    with pytest.raises(AttributeError):
        handle.schema = _schema("replacement")
    with pytest.raises(ValueError, match="index_granularity"):
        backend._compile_record_schema(SimpleNamespace(
            layouts=_schema().layouts, index_granularity=0))


@pytest.mark.native_backend
@require_native_backend()
def test_record_alignment_uses_native_constant():
    from dmi.hooks.producer_plan import _align_up, _payload_alignment

    assert native.PAYLOAD_ALIGN == native._load_extension().PAYLOAD_ALIGN
    assert _payload_alignment() == native.PAYLOAD_ALIGN
    for value in range(4 * native.PAYLOAD_ALIGN):
        expected = ((value + native.PAYLOAD_ALIGN - 1) // native.PAYLOAD_ALIGN
                    * native.PAYLOAD_ALIGN)
        assert _align_up(value) == expected


@pytest.mark.native_backend
@require_native_backend()
def test_column_roles_are_checked_at_binding():
    backend = native._load_extension()
    schema = backend._compile_record_schema(_schema())
    for varying, payload in [((0, 0), 1), ((1,), 1), ((3,), 1), ((), 3)]:
        with pytest.raises(ValueError):
            backend._compile_record_layout(schema, "values", varying, payload)


@pytest.mark.gpu
@pytest.mark.clickhouse
@require_cuda()
@require_clickhouse()
@require_native_backend()
def test_columnar_submission_owns_mutable_inputs_and_empty_rows():
    clickhouse_driver = pytest.importorskip("clickhouse_driver")
    backend = native._load_extension()
    table = f"dmi_columnar_record_{uuid.uuid4().hex[:12]}"
    schema = _schema(table=table)
    handle = backend._compile_record_schema(schema)
    layout = backend._compile_record_layout(handle, "values", (), 1)
    host = _records_host(schema)
    config = native.RingConfig()
    config.task_ring_entries = 8
    config.payload_ring_bytes = 256
    config.pinned_staging_bytes = 256
    engine = native.RingEngine.create_record(config, host)
    engine.init()
    engine.start()
    try:
        for key in range(3):
            common = [key]
            shape = [128]
            rows = [] if key == 1 else [[(), 0, 512, torch.float32, shape]]
            packet = (layout, common, rows, 65536)
            assert engine.reserve_and_submit_records(((512, False),), (packet,), handle, True) == 2
            common[0] = 999
            shape[0] = 1
            rows.clear()
            del packet
            gc.collect()
            payload = torch.arange(128, dtype=torch.float32).view(torch.uint8)
            engine.submit_record_cpu_direct(payload, payload.nbytes)
            assert engine.flush_records_and_wait(5000)
    finally:
        engine.stop()
    try:
        assert _stored_keys_then_drop(clickhouse_driver, host, table) == [0, 2]
    finally:
        host.stop(False, 10.0)


@pytest.mark.gpu
@pytest.mark.clickhouse
@require_cuda()
@require_clickhouse()
@require_native_backend()
def test_native_submissions_keep_conversion_checks_and_owned_rows():
    clickhouse_driver = pytest.importorskip("clickhouse_driver")
    backend = native._load_extension()
    table = f"dmi_compiled_record_schema_{uuid.uuid4().hex[:12]}"
    semantic = _schema(table=table)
    source = _CountingSchema(semantic)
    schema = backend._compile_record_schema(source)
    host = _records_host(semantic)
    config = native.RingConfig()
    config.task_ring_entries = 8
    config.payload_ring_bytes = 256
    config.pinned_staging_bytes = 256
    engine = native.RingEngine.create_record(config, host)
    engine.init()
    engine.start()
    try:
        payload = torch.arange(128, dtype=torch.float32).view(torch.uint8)
        for key in range(3):
            descriptor = RecordDescriptor("values", ((key,
                PayloadSlice(dtype=torch.float32, shape=(128,))),))
            # A graph cannot enqueue an oversized descriptor; eager then
            # submits exactly one descriptor for its CPU-direct fallback.
            assert engine.reserve_and_submit_records(((payload.nbytes, False),),
                (descriptor,), schema, False) == 2
            assert engine.reserve_and_submit_records(((payload.nbytes, False),),
                (descriptor,), schema, True) == 2
            del descriptor
            gc.collect()
            engine.submit_record_cpu_direct(payload, payload.nbytes)
            assert engine.flush_records_and_wait(5000)

        with pytest.raises(ValueError, match="INT32.*out of range"):
            engine.reserve_and_submit_records(((16, False),), (RecordDescriptor("values", ((1 << 40,
                PayloadSlice(dtype=torch.float32, shape=(128,))),)),), schema, True)
        with pytest.raises(ValueError, match="row width"):
            engine.reserve_and_submit_records(((16, False),),
                (RecordDescriptor("values", ((1,),)),), schema, True)
        # Conversion failure must not leave a reserved task without payload.
        assert engine.flush_records_and_wait(5000)
        other = backend._compile_record_schema(_schema("other"))
        with pytest.raises((ValueError, RuntimeError), match="layout"):
            engine.reserve_and_submit_records(((16, False),),
                (RecordDescriptor("values", ()),), other, True)
        assert source.reads == 1
        del schema, source
        gc.collect()
    finally:
        engine.stop()
    try:
        assert _stored_keys_then_drop(clickhouse_driver, host, table) == [0, 1, 2]
    finally:
        host.stop(False, 10.0)
