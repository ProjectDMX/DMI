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


class _NativeSliceFormat:
    """One record per output whose payload slice is sized from the entry's
    declared output shape, through the native packet encoder."""

    schema = RecordSchema((RecordLayout(
        name="rows", table="rows",
        columns=(RecordColumn("tag", RecordCellType.STRING),
                 RecordColumn("batch", RecordCellType.INT64),
                 RecordColumn("microbatch", RecordCellType.INT32),
                 RecordColumn("payload", RecordCellType.TENSOR, dtype_column="dtype",
                              shape_column="shape", bytes_column="bytes")),
        primary_key=("tag",), order_by=("tag",),
    ),))

    @staticmethod
    def _nbytes(entry):
        count = 1
        for dim in entry.output_shape:
            count *= dim
        return count * entry.element_size

    def encode(self, metadata, entry):
        return RecordDescriptor("rows", ((metadata, 0, 0, PayloadSlice(
            nbytes=self._nbytes(entry), dtype=entry.dtype, shape=entry.output_shape)),),
            output_id=entry.output_id)

    def _bind_native_encoder(self, transport):
        layout = transport._compile_record_layout("rows", (0,), 3)
        return lambda metadata, entry: (layout, [0, 0], [(
            (metadata,), 0, self._nbytes(entry), entry.dtype, list(entry.output_shape))],
            entry.output_id)


class _EntryHookRuntime:
    """Emits each hook output eagerly; ``spec``/``output_id`` override the
    hook's own for the next call; ``reservation_bytes`` is the resolved size
    passed with every call."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.tag = None
        self.spec = None
        self.output_id = None
        self.reservation_bytes = None

    def should_emit(self, hook):
        return True

    def prepare_output(self, *, hook, output_index, output_id, output_spec, output):
        from dmi.hooks.producer_plan import ProducerPlanEntry

        entry = ProducerPlanEntry.from_output(
            output_id=self.output_id if self.output_id is not None else output_id,
            output_spec=self.spec or output_spec, output=output)
        self.spec = self.output_id = None
        return self.runtime.emit_output(
            entry, self.tag, output, reservation_bytes=self.reservation_bytes)


@pytest.mark.gpu
@require_cuda()
@require_native_backend()
@pytest.mark.parametrize("debug", [False, True])
def test_native_packets_are_checked_at_the_hook_like_python_descriptors(
        tmp_path, monkeypatch, debug):
    import json

    from dmi.hooks import point as hook_point
    from dmi.hooks.record import HookOutput, HookPointV1, HookSpecV1, TransportSpec
    from dmi.api.v1 import MonitoringEngine, RingConfig

    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", debug)
    fmt = _NativeSliceFormat()
    sink = native._load_extension()._TestingRecordSink(fmt.schema, str(tmp_path), 0)
    config = RingConfig()
    config.task_ring_entries = 8
    config.payload_ring_bytes = 4096
    config.pinned_staging_bytes = 4096
    engine = MonitoringEngine(model_id="native-packet-checks", ring_config=config)
    try:
        runtime = engine.create_record_runtime(fmt, record_sink=sink)
        assert runtime._native_encode is not None
        hook_runtime = _EntryHookRuntime(runtime)
        hook = HookPointV1(HookSpecV1("h", (TransportSpec("x"),)))
        runtime.bind_hook(hook, hook_runtime=hook_runtime)

        def emit(tag, *, spec=None, output_id=None):
            hook_runtime.tag, hook_runtime.spec, hook_runtime.output_id = tag, spec, output_id
            hook(HookOutput(torch.arange(4, dtype=torch.float32).view(1, 4).cuda()))

        emit("before")
        # A (1, 8) float32 slice needs 32 bytes; the (1, 4) output has 16.
        with pytest.raises(ValueError, match="PayloadSlice exceeds producer reservation bound"):
            emit("oversized", spec=TransportSpec("x", output_shape=(1, 8)))
        with pytest.raises(ValueError, match="output_id 7 is not bound to this runtime"):
            emit("unbound", output_id=7)
        # Templates convert the same packets with the same checks.
        from dmi.hooks.producer_plan import ProducerPlanEntry

        templates = native._load_extension().RecordTemplates(runtime._transport._ring_engine)
        schema = runtime._transport._compiled_record_schema
        output = HookOutput(torch.zeros(1, 4).cuda())
        for spec, output_id, error in (
                (TransportSpec("x", output_shape=(1, 8)), hook._output_ids[0], "exceeds"),
                (TransportSpec("x"), 7, "not bound")):
            entry = ProducerPlanEntry.from_output(
                output_id=output_id, output_spec=spec, output=output)
            packet = runtime._native_encode("template", entry)
            with pytest.raises(ValueError, match=error):
                templates.add_template(runtime._reservation_items((entry,)), (packet,),
                                       schema, 0, 1)
        # The other per-entry checks of the Python path.
        from dmi.hooks.record import OutputStorage

        entry = ProducerPlanEntry.from_output(
            output_id=hook._output_ids[0], output_spec=TransportSpec("x"), output=output)
        layout, common, ((values, _, _, dtype, shape),), output_id = runtime._native_encode(
            "template", entry)
        scalar = ProducerPlanEntry.from_output(
            output_id=output_id, output_spec=TransportSpec("x", storage=OutputStorage.SCALAR_FLOAT),
            output=output)
        for item, rows, packet_id, error in (
                (entry, [(values, 0, 16, torch.float16, shape)], output_id, "dtype changed"),
                (entry, [(values, 0, None, dtype, shape)] * 2, output_id, "at most one"),
                (entry, [(values, 0, 16, dtype, shape)], output_id + 1, "does not match"),
                (scalar, [(values, 0, 16, dtype, shape)], output_id, "storage")):
            with pytest.raises(ValueError, match=error):
                templates.add_template(runtime._reservation_items((item,)),
                                       ((layout, common, rows, packet_id),), schema, 0, 1)
        assert templates.add_template(runtime._reservation_items((entry,)),
                                      ((layout, common, [(values, 0, 16, dtype, shape)], output_id),),
                                      schema, 0, 1) == 0
        # Nothing was reserved for the refused outputs: capture continues.
        runtime.begin_step()
        emit("after")
        engine.flush_and_wait(10.0)
    finally:
        engine.close()
    rows = [row for line in (tmp_path / "rank_00000" / "events.jsonl").read_text().splitlines()
            for row in json.loads(line).get("rows", ())]
    assert [(row["tag"], row["shape"]) for row in rows] == [("before", [1, 4]), ("after", [1, 4])]


class _FixedRowsFormat(_NativeSliceFormat):
    """Two fixed 16-byte float32 rows per output, through either encoder."""

    def encode(self, metadata, entry):
        return RecordDescriptor("rows", tuple(
            (metadata, 0, 0, PayloadSlice(offset_bytes=16 * row, nbytes=16,
                                          dtype=entry.dtype, shape=(1, 4)))
            for row in range(2)), output_id=entry.output_id)

    def _bind_native_encoder(self, transport):
        layout = transport._compile_record_layout("rows", (0,), 3)
        return lambda metadata, entry: (layout, [0, 0], [
            ((metadata,), 16 * row, 16, entry.dtype, [1, 4]) for row in range(2)],
            entry.output_id)


@pytest.mark.gpu
@require_cuda()
@require_native_backend()
@pytest.mark.parametrize("debug", [False, True])
def test_fixed_slices_are_checked_against_the_resolved_reservation(
        tmp_path, monkeypatch, debug):
    import json

    from dmi.hooks import point as hook_point
    from dmi.hooks.producer_plan import ProducerPlanEntry
    from dmi.hooks.record import HookOutput, HookPointV1, HookSpecV1, TransportSpec
    from dmi.api.v1 import MonitoringEngine, RingConfig, TransportType

    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", debug)
    fmt = _FixedRowsFormat()
    sink = native._load_extension()._TestingRecordSink(fmt.schema, str(tmp_path), 0)
    config = RingConfig()
    config.task_ring_entries = 8
    config.payload_ring_bytes = 4096
    config.pinned_staging_bytes = 4096
    engine = MonitoringEngine(model_id="resolved-slice-checks", ring_config=config)
    try:
        runtime = engine.create_record_runtime(fmt, record_sink=sink)
        hook_runtime = _EntryHookRuntime(runtime)
        spec = TransportSpec("x", transport_type=TransportType.PREFIX_STRIP,
                             row_bytes=16, output_shape=(-1, 4))
        hook = HookPointV1(HookSpecV1("h", (spec,)))
        runtime.bind_hook(hook, hook_runtime=hook_runtime)
        x = torch.arange(16, dtype=torch.float32, device="cuda").view(4, 4)

        def emit(tag, reservation_bytes, rows):
            hook_runtime.tag, hook_runtime.reservation_bytes = tag, reservation_bytes
            hook(HookOutput(x, (torch.tensor([rows], dtype=torch.int64, device="cuda"),)))

        runtime.begin_step()
        # The entry admits all four rows (64 bytes); this call resolves to one.
        with pytest.raises(ValueError, match="PayloadSlice exceeds producer reservation bound"):
            emit("short", 16, 1)
        templates = native._load_extension().RecordTemplates(runtime._transport._ring_engine)
        schema = runtime._transport._compiled_record_schema
        entry = ProducerPlanEntry.from_output(
            output_id=hook._output_ids[0], output_spec=spec, output=HookOutput(x))
        assert entry.reservation_upper_bytes == 64
        packet = runtime._native_encode("template", entry)
        with pytest.raises(ValueError, match="PayloadSlice exceeds producer reservation bound"):
            templates.add_template(runtime._reservation_items((entry,), (16,)), (packet,),
                                   schema, 0, 1)
        assert templates.add_template(runtime._reservation_items((entry,), (32,)), (packet,),
                                      schema, 0, 1) == 0
        # Nothing was reserved for the refused output: capture continues.
        emit("fits", 32, 2)
        engine.flush_and_wait(10.0)
    finally:
        engine.close()
    rows = [row for line in (tmp_path / "rank_00000" / "events.jsonl").read_text().splitlines()
            for row in json.loads(line).get("rows", ())]
    assert [(row["tag"], row["shape"]) for row in rows] == [("fits", [1, 4])] * 2
