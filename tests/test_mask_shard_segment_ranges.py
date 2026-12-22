"""ring::mask_shard_segment_ranges: segment ranges of selected row shards of a
[rows, cols] bool mask, in the order of the mask's stable column-major
permutation (e.g. an MoE routing map [tokens, experts]).

* results equal a torch reference for many shapes and selections;
* the op captures into a CUDA graph and replays against a changed mask;
* every invalid argument is rejected;
* its ranges drive the segmented-pack record producer end to end;
* it runs on the mask's device when another device is current;
* concurrent calls of two widths that need extra shared memory both launch.
"""

from __future__ import annotations

import threading

import pytest
import torch

from tests._requirements import require_cuda, require_native_backend

pytestmark = [pytest.mark.gpu, pytest.mark.native_backend, require_cuda(),
              require_native_backend()]


@pytest.fixture(scope="module")
def op():
    from dmi.transport import native  # noqa: F401  (registers torch.ops.ring)

    return torch.ops.ring.mask_shard_segment_ranges


def _reference(mask, shards, num_shards):
    """(starts, ends, counts) on the CPU, from the definition."""
    mask = mask.cpu().to(torch.int64)
    rows, cols = mask.shape
    shard_rows = rows // num_shards
    col_start = torch.cumsum(mask.sum(0), 0) - mask.sum(0)
    starts, ends = [], []
    counts = torch.zeros(cols, dtype=torch.int64)
    for c in range(cols):
        for shard in shards:
            lo = shard * shard_rows
            before = int(mask[:lo, c].sum())
            within = int(mask[lo:lo + shard_rows, c].sum())
            start = int(col_start[c]) + before
            starts.append(start)
            ends.append(start + within)
            counts[c] += within
    return (torch.tensor(starts, dtype=torch.int64),
            torch.tensor(ends, dtype=torch.int64), counts)


def _outputs(cols, count, device="cuda"):
    return (torch.full((cols * count,), -1, dtype=torch.int64, device=device),
            torch.full((cols * count,), -1, dtype=torch.int64, device=device),
            torch.full((cols,), -1, dtype=torch.int64, device=device))


def _check(op, mask, shards, num_shards):
    starts, ends, counts = _outputs(mask.shape[1], len(shards), mask.device)
    op(mask, shards, num_shards, starts, ends, counts)
    want = _reference(mask, shards, num_shards)
    assert torch.equal(starts.cpu(), want[0])
    assert torch.equal(ends.cpu(), want[1])
    assert torch.equal(counts.cpu(), want[2])


@pytest.mark.parametrize("cols", [1, 7, 64, 128, 1000, 1024])
def test_matches_reference(op, cols):
    generator = torch.Generator().manual_seed(cols)
    for rows, num_shards, shards in (
        (16, 4, [1]),
        (64, 8, [0, 3, 7]),
        (256, 16, [0, 1, 2, 3, 4, 5, 6, 7]),
        (1024, 8, [7]),
        (96, 3, [0, 2]),
    ):
        dense = torch.rand(rows, cols, generator=generator) < 0.3
        _check(op, dense.cuda(), shards, num_shards)
    # All-false and all-true columns.
    mask = torch.zeros(64, cols, dtype=torch.bool)
    mask[:, ::2] = True
    _check(op, mask.cuda(), [1, 2], 4)
    _check(op, torch.zeros(32, cols, dtype=torch.bool, device="cuda"), [0], 2)


def test_matches_reference_for_many_rows(op):
    generator = torch.Generator().manual_seed(7)
    # MoE-like routing map: each token routes to 8 of 64 experts.
    rows, cols = 65536, 64
    choice = torch.rand(rows, cols, generator=generator).argsort(1)[:, :8]
    mask = torch.zeros(rows, cols, dtype=torch.bool).scatter_(1, choice, True)
    _check(op, mask.cuda(), [3, 9, 14], 16)


def test_graph_replay_uses_the_current_mask(op):
    generator = torch.Generator().manual_seed(11)
    rows, cols, shards, num_shards = 512, 32, [1, 4], 8
    mask = (torch.rand(rows, cols, generator=generator) < 0.5).cuda()
    starts, ends, counts = _outputs(cols, len(shards))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op(mask, shards, num_shards, starts, ends, counts)  # warm up
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(mask, shards, num_shards, starts, ends, counts)
    for seed in (1, 2):
        replacement = torch.rand(rows, cols, generator=torch.Generator().manual_seed(seed)) < 0.5
        mask.copy_(replacement.cuda())
        graph.replay()
        torch.cuda.synchronize()
        want = _reference(replacement, shards, num_shards)
        assert torch.equal(starts.cpu(), want[0])
        assert torch.equal(ends.cpu(), want[1])
        assert torch.equal(counts.cpu(), want[2])


def _invalid_cases():
    mask = torch.zeros(8, 4, dtype=torch.bool, device="cuda")
    good = _outputs(4, 1)
    long2 = torch.zeros(8, dtype=torch.int64, device="cuda")
    return [
        ((mask.cpu(), [0], 2, *good), "contiguous CUDA bool"),
        ((mask.to(torch.uint8), [0], 2, *good), "contiguous CUDA bool"),
        ((mask.reshape(-1), [0], 2, *good), "contiguous CUDA bool"),
        ((torch.zeros(4, 8, dtype=torch.bool, device="cuda").T, [0], 2, *good),
         "contiguous CUDA bool"),
        ((mask, [0], 3, *good), "divisible"),
        ((mask, [0], 0, *good), "divisible"),
        ((mask, [], 2, *good), "1..8 selected shards"),
        ((torch.zeros(18, 4, dtype=torch.bool, device="cuda"), list(range(9)), 9,
          *_outputs(4, 9)), "1..8 selected shards"),
        ((mask, [2], 2, *good), "out of range"),
        ((mask, [-1], 2, *good), "out of range"),
        ((mask, [1, 0], 2, *_outputs(4, 2)), "strictly increasing"),
        ((mask, [1, 1], 2, *_outputs(4, 2)), "strictly increasing"),
        ((mask, [0], 2, good[0].int(), good[1], good[2]), "starts/ends"),
        ((mask, [0], 2, good[0], long2, good[2]), "starts/ends"),
        ((mask, [0], 2, good[0].cpu(), good[1], good[2]), "starts/ends"),
        ((mask, [0], 2, good[0], good[1], long2), "counts"),
        ((mask, [0], 2, good[0], good[1], good[2].cpu()), "counts"),
        ((torch.zeros(2, 1025, dtype=torch.bool, device="cuda"), [0], 1,
          *_outputs(1025, 1)), "cols <= 1024"),
    ]


def test_invalid_arguments_are_rejected(op):
    for args, message in _invalid_cases():
        with pytest.raises((RuntimeError, ValueError), match=message):
            op(*args)


# ------------------------------------------------------ end to end (record ring)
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
    def __init__(self, runtime, metadata):
        self._runtime = runtime
        self.metadata = metadata

    def should_emit(self, hook):
        return True

    def prepare_output(self, *, hook, output_index, output_id, output_spec, output):
        from dmi.api.v1 import ProducerPlanBuilder

        entry = ProducerPlanBuilder().record_output(
            output_id=output_id, output_spec=output_spec, output=output)
        return self._runtime.emit_output(entry, self.metadata, output)


def test_ranges_drive_the_segmented_pack_producer(op):
    from dmi.api.v1 import (
        HookPointV1, HookSpecV1, MonitoringEngine, RingConfig, TransportSpec,
    )
    from dmi.hooks.record import HookOutput, TransportType
    from dmi.storage.capture import CaptureMetadata, CaptureRecordFormat
    from dmi.transport import native

    tokens, experts, topk, hidden, num_shards, shards = 256, 16, 4, 64, 8, [2, 5]
    generator = torch.Generator().manual_seed(3)
    choice = torch.rand(tokens, experts, generator=generator).argsort(1)[:, :topk]
    routing = torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, choice, True)
    # Expert-major rows: for each expert, its tokens in increasing order.
    order = routing.T.reshape(-1).nonzero().squeeze(1)
    token_of_row = order % tokens
    values = torch.randn(tokens * topk, hidden)
    starts, ends, counts = _outputs(experts, len(shards))
    op(routing.cuda(), shards, num_shards, starts, ends, counts)
    shard_rows = tokens // num_shards
    selected = torch.tensor([
        row for row in range(tokens * topk)
        if int(token_of_row[row]) // shard_rows in shards])
    expected = values[selected]

    config = RingConfig()
    config.task_ring_entries = 64
    config.payload_ring_bytes = 4 << 20
    config.pinned_staging_bytes = 4 << 20
    record_format = CaptureRecordFormat()
    target = _CopyTarget()
    sink = native.ReferencePythonCaptureSink(target, record_format.LAYOUT_NAME)
    engine = MonitoringEngine(model_id="mask-shard", ring_config=config)
    metadata = CaptureMetadata(
        capture_id="c", tenant_id="t", experiment_id="e", run_id="r",
        session_id="s", request_id="q", sequence_id="q", model_id="m",
        model_revision="v", adapter_revision=None, capture_policy_version="p",
        hook_name="selected", layer_number=0, producer_rank=0, step_number=0,
        token_start=0, token_end=1, batch_position=0, dtype="float32",
        shape=tuple(expected.shape), captured_at_ns=0)
    try:
        runtime = engine.create_record_runtime(record_format, record_sink=sink)
        spec = TransportSpec(
            "selected", transport_type=TransportType.SEGMENTED_PACK,
            feature_bytes=hidden * 4, output_shape=(-1, hidden))
        hook = HookPointV1(HookSpecV1("selected", (spec,)))
        runtime.bind_hook(hook, hook_runtime=_HookRuntime(runtime, metadata))
        hook(HookOutput(values.cuda(), (starts, ends)))
        engine.flush_and_wait(60.0)
    finally:
        engine.close()
    assert int(counts.sum()) == expected.shape[0]
    assert len(target.copies) == 1
    assert torch.equal(target.copies[0].reshape(-1).view(torch.uint8),
                       expected.reshape(-1).view(torch.uint8))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_runs_on_the_mask_device_when_another_device_is_current(op):
    generator = torch.Generator().manual_seed(5)
    mask = torch.rand(128, 16, generator=generator) < 0.4
    with torch.cuda.device(0):
        _check(op, mask.to("cuda:1"), [0, 3], 4)


def test_concurrent_calls_of_two_widths_both_launch(op):
    # 8 shards of 1024 and of 512 columns need different amounts of dynamic
    # shared memory above the default limit.  That limit is one per-kernel,
    # per-device attribute shared by all threads and streams: a narrower
    # call must never lower it under a wider call's launch.
    # Many calls per thread: the race needs a set and launch to interleave.
    shards, iterations = list(range(8)), 20000
    barrier = threading.Barrier(2)
    errors = []

    def calls(cols):
        try:
            host = torch.rand(8, cols, generator=torch.Generator().manual_seed(cols)) < 0.5
            mask = host.cuda()
            outputs = _outputs(cols, len(shards))
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            barrier.wait()
            with torch.cuda.stream(stream):
                for _ in range(iterations):
                    op(mask, shards, len(shards), *outputs)
            stream.synchronize()
            for got, want in zip(outputs, _reference(host, shards, len(shards))):
                assert torch.equal(got.cpu(), want)
        except BaseException as error:  # noqa: BLE001 -- reported below
            barrier.abort()
            errors.append(error)

    threads = [threading.Thread(target=calls, args=(cols,)) for cols in (1024, 512)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
