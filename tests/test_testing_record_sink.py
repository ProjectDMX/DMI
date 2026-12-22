"""Test-only record sink: per-rank JSONL rows, asynchronous completion, real CUDA transport."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest
import torch

from dmi.api.v1 import (
    MonitoringConfig, MonitoringEngine, PayloadSlice,
    RecordCellType, RecordColumn, RecordDescriptor, RecordLayout, RecordSchema,
    OutputStorage,
)
from tests._requirements import require_native_backend

pytestmark = [pytest.mark.native_backend, require_native_backend()]


def schema():
    return RecordSchema((
        RecordLayout(
            name="tensor", table="tensor_rows",
            columns=(RecordColumn("identity", RecordCellType.STRING),
                     RecordColumn("row_index", RecordCellType.INT64),
                     RecordColumn("tensor", RecordCellType.TENSOR,
                                  dtype_column="dtype", shape_column="shape", bytes_column="bytes")),
            primary_key=("identity",), order_by=("identity",),
        ),
        RecordLayout(
            name="scalar", table="scalar_rows",
            columns=(RecordColumn("identity", RecordCellType.STRING),
                     RecordColumn("value", RecordCellType.FLOAT64)),
            primary_key=("identity",), order_by=("identity",),
        ),
    ))


def sink(root, rank=0):
    return _sink_class()(schema(), str(root), rank)


def submit_tensor(target, identity="a", shape=(2, 3)):
    tensor = torch.arange(6, dtype=torch.float32)
    descriptor = RecordDescriptor("tensor", ((identity, 17,
        PayloadSlice(dtype=torch.float32, shape=shape)),))
    target.submit(descriptor, tensor.view(torch.uint8))


def events(root, rank=0):
    return [json.loads(line) for line in
            (Path(root) / f"rank_{rank:05d}" / "events.jsonl").read_text().splitlines()]


def test_schema_metadata_dynamic_empty_scalar_and_append(tmp_path):
    target = sink(tmp_path)
    submit_tensor(target, 'quote"\n雪', shape=(-1, 3))
    target.submit(RecordDescriptor("tensor", (("empty", 18,
        PayloadSlice(dtype=torch.float32, shape=(-1, 3))),)), torch.empty(0, dtype=torch.uint8))
    target.submit(RecordDescriptor("scalar", (("loss",
        PayloadSlice(dtype=torch.float32, shape=(), storage=OutputStorage.SCALAR_FLOAT)),)),
        torch.tensor([2.5], dtype=torch.float32).view(torch.uint8))
    assert target.flush_and_wait(5)
    first = events(tmp_path)
    assert first[1]["rows"] == [{"identity": 'quote"\n雪', "row_index": 17,
                                  "dtype": "torch.float32", "shape": [2, 3]}]
    assert first[2]["rows"][0]["shape"] == [0, 3]
    assert first[3]["rows"] == [{"identity": "loss", "value": 2.5}]
    assert all("bytes" not in row for event in first for row in event.get("rows", []))
    target.close()
    reopened = sink(tmp_path)
    submit_tensor(reopened, "later")
    reopened.close()
    assert events(tmp_path)[:len(first)] == first


def test_flush_accepts_timeout_longer_than_24_hours(tmp_path):
    target = sink(tmp_path)
    try:
        submit_tensor(target)
        assert target.flush_and_wait(48 * 60 * 60)
        assert events(tmp_path)[1]["rows"][0]["identity"] == "a"
    finally:
        target.close()


def test_one_writer_per_rank_and_concurrent_producers_drain(tmp_path):
    target = sink(tmp_path, rank=3)
    with pytest.raises(RuntimeError, match="another writer"):
        sink(tmp_path, rank=3)
    other = sink(tmp_path, rank=4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: submit_tensor(target, str(i)), range(200)))
    submit_tensor(other, "other")
    target.close()
    other.close()
    records = [row for row in events(tmp_path, 3) if row["type"] == "record"]
    assert len(records) == 200
    assert {row["rows"][0]["identity"] for row in records} == {str(i) for i in range(200)}
    assert events(tmp_path, 4)[1]["rows"][0]["identity"] == "other"
    with pytest.raises(RuntimeError, match="after close"):
        submit_tensor(target)


def test_write_failure_surfaces_at_barrier_and_close(tmp_path):
    directory = tmp_path / "rank_00000"
    directory.mkdir()
    (directory / "events.jsonl").symlink_to("/dev/full")
    target = sink(tmp_path)
    with pytest.raises(RuntimeError):
        target.flush_and_wait(5)
    with pytest.raises(RuntimeError):
        target.close()


def _sink_class():
    from dmi.transport import native
    return native._load_extension()._TestingRecordSink


def test_testing_sink_is_private_to_the_native_extension():
    import dmi
    import dmi.api.v1 as v1
    from dmi.transport import native
    cls = _sink_class()
    assert issubclass(cls, native._load_extension().RecordSink)
    for name in ("_TestingRecordSink", "TestingRecordSink"):
        assert name not in native._RING_EXPORTS
        assert not hasattr(native, name)
        assert not hasattr(dmi, name)
        assert not hasattr(v1, name)
    assert not hasattr(v1, "DropConfig")
    with pytest.raises(ValueError, match="storage_backend must be one of"):
        MonitoringConfig(storage_backend="drop")


def _record_rows(root, rank):
    return [(row["layout"], row["rows"]) for row in events(root, rank)
            if row["type"] == "record"]


@pytest.mark.gpu
def test_ring_delivery_matches_direct_submission(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from dmi.api.v1 import (
        HookOutput, HookPointV1, HookSpecV1, ProducerPlanBuilder, RingConfig,
        TransportSpec,
    )

    class Format:
        schema = schema()

        def encode(self, metadata, entry):
            if entry.storage is OutputStorage.SCALAR_FLOAT:
                return RecordDescriptor("scalar", ((metadata, PayloadSlice(
                    dtype=entry.dtype, storage=OutputStorage.SCALAR_FLOAT)),),
                    output_id=entry.output_id)
            return RecordDescriptor("tensor", ((metadata, 0, PayloadSlice(
                dtype=entry.dtype, shape=entry.output_shape)),),
                output_id=entry.output_id)

    specs = (TransportSpec("source", output_shape=(-1, 6)),
             TransportSpec("loss", storage=OutputStorage.SCALAR_FLOAT))
    inputs = {5: (torch.arange(24, dtype=torch.float32).reshape(4, 6),
                  torch.tensor([5.5], dtype=torch.float32)),
              6: (torch.arange(12, dtype=torch.float32).reshape(2, 6),
                  torch.tensor([6.5], dtype=torch.float32))}
    record_format = Format()
    cfg = RingConfig()
    cfg.payload_ring_bytes = cfg.pinned_staging_bytes = 1024 * 1024
    cfg.task_ring_entries = 64
    cls = _sink_class()
    sink_a = cls(schema(), str(tmp_path / "ring"), 7)
    engine = MonitoringEngine(model_id="testing-sink", ring_config=cfg)
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink_a)

        class HookRuntime:
            metadata = ""

            def should_emit(self, hook):
                return True

            def prepare_output(self, *, output_id, output_spec, output, **kwargs):
                entry = ProducerPlanBuilder().record_output(
                    output_id=output_id, output_spec=output_spec, output=output)
                return runtime.emit_output(entry, self.metadata, output)

        hook_runtime = HookRuntime()
        hook = HookPointV1(HookSpecV1("testing_sink", specs))
        runtime.bind_hook(hook, hook_runtime=hook_runtime)
        for iteration, tensors in inputs.items():
            hook_runtime.metadata = str(iteration)
            hook(*(tensor.cuda() for tensor in tensors))
        engine.close()  # No explicit flush: shutdown must deliver the pending records.
    finally:
        engine.close()

    sink_b = cls(schema(), str(tmp_path / "direct"), 7)
    for iteration, tensors in inputs.items():
        for output_id, spec, tensor in zip(hook._output_ids, specs, tensors):
            entry = ProducerPlanBuilder().record_output(
                output_id=output_id, output_spec=spec, output=HookOutput(tensor))
            sink_b.submit(record_format.encode(str(iteration), entry),
                          tensor.contiguous().view(-1).view(torch.uint8))
    sink_b.close()

    ring = _record_rows(tmp_path / "ring", 7)
    direct = _record_rows(tmp_path / "direct", 7)
    expected = [
        ("tensor", [{"identity": "5", "row_index": 0, "dtype": "torch.float32", "shape": [4, 6]}]),
        ("scalar", [{"identity": "5", "value": 5.5}]),
        ("tensor", [{"identity": "6", "row_index": 0, "dtype": "torch.float32", "shape": [2, 6]}]),
        ("scalar", [{"identity": "6", "value": 6.5}]),
    ]
    key = lambda item: json.dumps(item, sort_keys=True)
    assert sorted(direct, key=key) == sorted(expected, key=key)
    assert sorted(ring, key=key) == sorted(direct, key=key)
