"""RecordTemplates submits a stored record descriptor with patched batch ids."""

from __future__ import annotations

import os
import uuid

import pytest
import torch

from dmi.adapters.base import StepReservation
from dmi.hooks import point as _hook_point
from dmi.hooks.producer_plan import ProducerPlanBuilder
from tests._requirements import (
    require_clickhouse,
    require_cuda,
    require_native_backend,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.clickhouse,
    pytest.mark.native_backend,
    require_cuda(),
    require_clickhouse(),
    require_native_backend(),
]

# Common cells: tag (0), batch (1, Int64), microbatch (2, Int32); one varying
# cell (row) and the payload.
BATCH, MICROBATCH = 1, 2
ROW_FLOATS = 4


def _schema(table):
    from dmi.records import RecordCellType, RecordColumn, RecordLayout, RecordSchema

    return RecordSchema((RecordLayout(
        name="tmpl", table=table,
        columns=(RecordColumn("tag", RecordCellType.STRING),
                 RecordColumn("batch", RecordCellType.INT64),
                 RecordColumn("microbatch", RecordCellType.INT32),
                 RecordColumn("row", RecordCellType.INT32),
                 RecordColumn("payload", RecordCellType.TENSOR,
                              dtype_column="payload_dtype",
                              shape_column="payload_shape",
                              bytes_column="payload_bytes")),
        primary_key=("batch", "microbatch", "row"),
        order_by=("batch", "microbatch", "row"),
    ),))


class _Format:
    """One row per ROW_FLOATS-wide slice of the output; metadata is
    ``(tag, batch, microbatch)``."""

    def __init__(self, schema):
        self.schema = schema

    @staticmethod
    def _rows(entry):
        width = ROW_FLOATS * 4
        count = int(entry.output_shape[0])
        return [((r,), r * width, width, entry.dtype, [ROW_FLOATS]) for r in range(count)]

    def encode(self, metadata, entry):
        from dmi.records import PayloadSlice, RecordDescriptor

        return RecordDescriptor("tmpl", tuple(
            (*metadata, r, PayloadSlice(offset_bytes=offset, nbytes=width,
                                        dtype=dtype, shape=tuple(shape)))
            for (r,), offset, width, dtype, shape in self._rows(entry)
        ), output_id=entry.output_id)

    def _bind_native_encoder(self, transport):
        layout = transport._compile_record_layout("tmpl", (3,), 4)
        return lambda metadata, entry: (
            layout, list(metadata), self._rows(entry), entry.output_id)


class _TemplateHookRuntime:
    """Registers one template on the first output, then submits every output
    through it with the batch ids given by ``ids``."""

    def __init__(self, runtime, templates):
        self.runtime = runtime
        self.templates = templates
        self.template_id = None
        self.ids = None

    def should_emit(self, hook):
        return True

    def register(self, entry):
        runtime = self.runtime
        descriptor = runtime._encode_submission(("t", 0, 0), entry)
        items = runtime._reservation_items((entry,))
        self.template_id = self.templates.add_template(
            items, (descriptor,), runtime._transport._compiled_record_schema,
            BATCH, MICROBATCH)

    def prepare_output(self, *, hook, output_index, output_id, output_spec, output):
        entry = ProducerPlanBuilder().record_output(
            output_id=output_id, output_spec=output_spec, output=output)
        if self.template_id is None:
            self.register(entry)
        return StepReservation(self.templates.submit(self.template_id, *self.ids))


@pytest.fixture
def capture(monkeypatch):
    """A ClickHouse-backed record runtime, a bound hook and its templates."""
    clickhouse_driver = pytest.importorskip("clickhouse_driver")
    from dmi.api.v1 import (
        ClickHouseClientConfig, DMXHostEngine, HookPointV1, HookSpecV1,
        MonitoringEngine, RingConfig, StageConfig, TransportSpec,
    )
    from dmi.transport import native

    monkeypatch.setattr(_hook_point, "_MONITORING_DEBUG", False)
    db_host = os.environ.get("DMX_DB_HOST", "127.0.0.1")
    db_port = int(os.environ.get("DMX_DB_PORT", "9000"))
    table = f"dmi_record_templates_{uuid.uuid4().hex[:12]}"
    schema = _schema(table)
    config = ClickHouseClientConfig()
    config.host = db_host
    config.port = db_port
    config.database = "default"
    config.create_database_if_missing = True
    config.drop_existing_database = False
    host = DMXHostEngine(StageConfig.clickhouse_records(
        config, schema, parallelism=1, name="record_templates"))
    ring_config = RingConfig()
    ring_config.task_ring_entries = 64
    ring_config.payload_ring_bytes = 1024 * 1024
    ring_config.pinned_staging_bytes = 1024 * 1024
    client = clickhouse_driver.Client(host=db_host, port=db_port)
    engine = None
    try:
        engine = MonitoringEngine(model_id="record-templates", host_engine=host,
                                  ring_config=ring_config)
        assert host.wait_until_ready(10.0)
        runtime = engine.create_record_runtime(_Format(schema))
        assert runtime._native_encode is not None
        templates = native._load_extension().RecordTemplates(
            runtime._transport._ring_engine)
        hook_runtime = _TemplateHookRuntime(runtime, templates)
        hook = HookPointV1(HookSpecV1("tmpl", (TransportSpec("payload"),)))
        runtime.bind_hook(hook, hook_runtime=hook_runtime)

        def emit(ids, tensor):
            hook_runtime.ids = ids
            hook(tensor.cuda())

        def stored():
            engine.flush_and_wait(30.0)
            return client.execute(
                f"SELECT tag, batch, microbatch, row, hex(payload_bytes) "
                f"FROM `default`.`{table}` ORDER BY batch, microbatch, row")

        yield type("Capture", (), dict(
            emit=staticmethod(emit), stored=staticmethod(stored),
            runtime=runtime, templates=templates, hook_runtime=hook_runtime,
            engine=engine, output_id=hook._output_ids[0]))
    finally:
        try:
            if engine is not None:
                engine.close()
            else:
                host.stop(False, 10.0)
        finally:
            client.execute(f"DROP TABLE IF EXISTS `default`.`{table}`")


def _payload(seed, rows=2):
    return torch.arange(rows * ROW_FLOATS, dtype=torch.float32).reshape(rows, ROW_FLOATS) + seed


def _expected(tag, batch, microbatch, tensor):
    return [(tag, batch, microbatch, r, tensor[r].numpy().tobytes().hex().upper())
            for r in range(tensor.shape[0])]


def test_patched_ids_are_stored_in_every_row(capture):
    # Batch 1 << 40 only fits the Int64 column; the Int32 column keeps its width.
    ids = [(0, 0), (1, 3), (1 << 40, 5)]
    tensors = [_payload(10 * i) for i in range(len(ids))]
    for pair, tensor in zip(ids, tensors):
        capture.emit(pair, tensor)
    assert capture.hook_runtime.template_id == 0
    assert capture.stored() == [
        row for pair, tensor in zip(ids, tensors) for row in _expected("t", *pair, tensor)]


def test_template_owns_its_inputs(capture):
    runtime, templates = capture.runtime, capture.templates
    output = _payload(0)
    entry = ProducerPlanBuilder().record_output(
        output_id=capture.output_id, output_spec=_spec(), output=_hook_output(output))
    layout, common, rows, output_id = runtime._encode_submission(("t", 0, 0), entry)
    items = list(runtime._reservation_items((entry,)))
    packet = (layout, common, rows, output_id)
    capture.hook_runtime.template_id = templates.add_template(
        items, (packet,), runtime._transport._compiled_record_schema, BATCH, MICROBATCH)
    common[0] = "changed"
    rows.clear()
    items.clear()
    del packet
    capture.emit((2, 1), output)
    assert capture.stored() == _expected("t", 2, 1, output)


def test_oversized_template_pushes_nothing(capture):
    runtime, templates = capture.runtime, capture.templates
    entry = ProducerPlanBuilder().record_output(
        output_id=capture.output_id, output_spec=_spec(), output=_hook_output(_payload(0)))
    descriptor = runtime._encode_submission(("big", 0, 0), entry)
    too_big = 2 * 1024 * 1024
    oversized = templates.add_template(
        ((too_big, False),), (descriptor,), runtime._transport._compiled_record_schema,
        BATCH, MICROBATCH)
    assert templates.submit(oversized, 7, 7) == int(StepReservation.OVERSIZED)
    output = _payload(5)
    capture.emit((3, 0), output)
    assert capture.stored() == _expected("t", 3, 0, output)


def test_add_template_rejects_bad_indices_and_counts(capture):
    runtime, templates = capture.runtime, capture.templates
    entry = ProducerPlanBuilder().record_output(
        output_id=capture.output_id, output_spec=_spec(), output=_hook_output(_payload(0)))
    descriptor = runtime._encode_submission(("t", 0, 0), entry)
    items = runtime._reservation_items((entry,))
    schema = runtime._transport._compiled_record_schema
    with pytest.raises(ValueError, match="outside the common"):
        templates.add_template(items, (descriptor,), schema, 3, MICROBATCH)
    with pytest.raises(ValueError, match="outside the common"):
        templates.add_template(items, (descriptor,), schema, BATCH, 3)
    with pytest.raises(ValueError, match="count mismatch"):
        templates.add_template(items + items, (descriptor,), schema, BATCH, MICROBATCH)


def test_non_integer_id_cell_raises_before_reserving(capture):
    runtime, templates = capture.runtime, capture.templates
    entry = ProducerPlanBuilder().record_output(
        output_id=capture.output_id, output_spec=_spec(), output=_hook_output(_payload(0)))
    descriptor = runtime._encode_submission(("t", 0, 0), entry)
    # Common cell 0 is the STRING tag.
    bad = templates.add_template(
        runtime._reservation_items((entry,)), (descriptor,),
        runtime._transport._compiled_record_schema, 0, MICROBATCH)
    with pytest.raises(RuntimeError, match="not an integer"):
        templates.submit(bad, 1, 1)
    output = _payload(1)
    capture.emit((4, 2), output)
    assert capture.stored() == _expected("t", 4, 2, output)


def test_out_of_range_int32_id_raises_before_reserving(capture):
    first = _payload(3)
    capture.emit((8, 0), first)
    template_id = capture.hook_runtime.template_id
    with pytest.raises(ValueError, match="INT32 value is out of range"):
        capture.templates.submit(template_id, 9, 1 << 31)
    with pytest.raises(ValueError, match="INT32 value is out of range"):
        capture.templates.submit(template_id, 9, -(1 << 31) - 1)
    # Nothing was reserved: the next output and the flush complete.
    second = _payload(4)
    capture.emit((9, 1), second)
    assert capture.stored() == _expected("t", 8, 0, first) + _expected("t", 9, 1, second)


def test_unknown_template_id_raises(capture):
    with pytest.raises(IndexError):
        capture.templates.submit(0, 1, 1)
    with pytest.raises(IndexError):
        capture.templates.submit(-1, 1, 1)
    output = _payload(2)
    capture.emit((6, 3), output)
    assert capture.stored() == _expected("t", 6, 3, output)


def test_only_the_template_api_is_bound():
    from dmi.transport import native

    backend = native._load_extension()
    cls = backend.RecordTemplates
    for name in ("add_template", "submit", "clear_templates"):
        assert hasattr(cls, name)
    for name in ("add", "set_counts", "launch"):
        assert not hasattr(cls, name)
    assert not hasattr(backend, "StaticLauncher")


def test_clear_templates_invalidates_old_ids(capture):
    first = _payload(0)
    capture.emit((5, 0), first)
    assert capture.hook_runtime.template_id == 0
    capture.templates.clear_templates()
    with pytest.raises(IndexError):
        capture.templates.submit(0, 6, 0)
    # The failed submit reserved nothing: the next flush completes.
    capture.engine.flush_and_wait(30.0)
    capture.hook_runtime.template_id = None
    second = _payload(100)
    capture.emit((7, 1), second)
    assert capture.hook_runtime.template_id == 0
    assert capture.stored() == _expected("t", 5, 0, first) + _expected("t", 7, 1, second)


def _spec():
    from dmi.hooks.record import TransportSpec

    return TransportSpec("payload")


def _hook_output(tensor):
    from dmi.hooks.record import HookOutput

    return HookOutput(tensor.cuda())
