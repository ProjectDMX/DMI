# Ring Transport Configuration

All parameters are set on `RingConfig` before constructing `RingEngine`.
Changing them does not require re-capturing the CUDA graph.

Source: `native/csrc/ring/ring_config.h`
Python binding: `native/csrc/bindings.cpp` -> `RingConfig`

---

## GPU Ring Buffers

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `task_ring_entries` | `uint64_t` | 1024 | Number of 64-bit publication slots in the GPU task/control ring. Power of 2 recommended. |
| `payload_ring_bytes` | `uint64_t` | 256 MiB | Total size of the GPU circular payload byte buffer (HBM). Must be a multiple of `PAYLOAD_ALIGN` (16). |
| `producer_large_blocks` | `uint32_t` | 0 | CUDA blocks for producer copies above 32 MiB (static, prefix and chunked producers, both ring kinds; never gather/head/fused/pack). `0` = not set: `DMI_PRODUCER_LARGE_BLOCKS`, else the proportional grid (one block per 16 KiB, at most 264). Static and prefix copies use the value as is; chunked copies with more than one chunk round it to a multiple of the chunk count within 264. Must be at most 2^31 - 1; an environment value outside 1 .. 2^31 - 1 fails engine construction. Each engine prints the effective value once to stderr, at its first copy above 32 MiB. |

## Pinned Staging

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pinned_staging_bytes` | `uint64_t` | 0 | Pinned staging ring size (host memory, `cudaHostAlloc`). `0` = defaults to `payload_ring_bytes`; the effective capacity must be a multiple of `PAYLOAD_ALIGN` (16). |

## Payload Size and Accounting

DMI uses the following terms consistently:

- `actual_size` is the number of meaningful tensor bytes produced by the GPU.
  It is published in the task slot and is used for tensor shape validation and
  final reconstruction.
- `transport_size = align_up(actual_size, PAYLOAD_ALIGN)` is the virtual padded
  size occupied by that tensor in the transport. GPU payload-head advancement,
  D2H copies, pinned-staging placement, transport-capacity accounting, and
  normal payload release use `transport_size`. Padding bytes have no tensor
  meaning and are discarded during reconstruction.
- `reserved_transport_size` is the CPU reservation for one task. It equals
  `transport_size` when the CPU knows `actual_size`; only a producer whose size
  is unknown before launch may reserve a larger, aligned upper bound. CPU
  reservation and CPU payload-head accounting use `reserved_transport_size`.
- `release` is the normal completion accounting for transported data. Payload
  ring capacity becomes reusable after D2H completion, by `transport_size`;
  pinned-staging capacity becomes reusable after the `actual_size` meaningful
  bytes have been copied to pageable memory. This happens for every ring task.
- `reclaim` is different: it corrects an earlier conservative reservation when
  the CPU reserved more than the GPU ultimately produced. Its amount is
  `reserved_transport_size - transport_size` and is subtracted from CPU
  reservation accounting. It does not release produced payload or staging
  data.

The generic v1 record transport retains machinery for conservative
reservations, but there is currently no reclaim in an integrated hook path.
CUDA-graph hooks do not currently include a dynamically sized EP producer, and
eager v1 EP hooks know their actual size before reservation. They therefore
reserve exactly `transport_size` and later perform only the normal release.

## Drain Thread

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `drain_poll_timeout_us` | `uint64_t` | 100 | Drain thread sleep timeout in microseconds. Must be > 0. |
| `drain_policy` | `str` | `"autonomous"` | `"autonomous"`: flush on the `drain_flush` rules below and the poll timeout. `"step_gated"` (record rings only; a legacy ring refuses it): the drain never flushes on its own; it flushes the ring records `RecordRuntime.allow_flush_step()` grants once per model step (see the record runtime section of `integration-api-v1.md`). The `drain_flush` rules and the poll timeout are unused. |

### Drain Flush Thresholds (`drain_flush`)

Controls when the drain thread flushes scanned entries to the pinned staging
ring. Force flush at 100% capacity is always active (prevents deadlock).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `drain_flush_task_ratio` | `float` | 0.0 | Flush when scanned entries >= this fraction of `task_ring_entries`. 0 = disabled. |
| `drain_flush_payload_ratio` | `float` | 0.5 | Flush when scanned payload bytes >= this fraction of `payload_ring_bytes`. 0 = disabled. |
| `drain_flush_entry_threshold` | `uint64_t` | 0 | Flush after N entries ready. 0 = disabled. |
| `drain_flush_byte_threshold` | `uint64_t` | 0 | Flush after N payload bytes ready. 0 = disabled. |
| `drain_flush_timeout_us` | `uint64_t` | 0 | If a complete tensor has been pending for longer than this many microseconds, flush unconditionally. 0 = disabled. |

By default, timeout-based flushing is disabled and the drain thread flushes at
50% payload-ring usage. If `drain_flush_payload_ratio` and all other thresholds
are explicitly set to 0, the drain thread only flushes when the ring is 100%
full or at `stop()` time.

## Recurring D2H Windows (`recurring_d2h_windows`)

This grouped configuration is disabled by default and is supported only by the
HookPointV1 encoded-record path: pass the `RingConfig` to `MonitoringEngine`
and create a `RecordRuntime` (which builds the record ring) before defining a
pattern. A legacy ring refuses an enabled configuration.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | `bool` | false | Enable recurring-window scheduling. |
| `fallback_entry_threshold` | `uint64_t` | 1 | While windows are not scheduling (no pattern active yet, suspended, or terminal fallback), a batched flush starts at this many ready entries in place of `drain_flush_entry_threshold`; the other `drain_flush` rules still apply. 0 keeps `drain_flush_entry_threshold`. |
| `progress` | native enum | packed version/counter | Fixed progress backend for this version; leave unchanged. |
| `grant_policy` | native enum | binary adaptive | Fixed byte-grant policy for this version; leave unchanged. |
| `minimum_record_probe_retry_interval_occurrences` | `uint64_t` | 0 | Window occurrences between minimum-record probes; must be positive when enabled. |
| `timing_revalidation_retry_interval_occurrences` | `uint64_t` | 4 | Base window occurrences between failed timing-revalidation probes; must be positive when enabled. |
| `capacity_flush_fallback_threshold` | `uint64_t` | 0 | Completed capacity-forced flushes before permanent batched fallback; must be positive when enabled. |
| `capacity_flush_count_reset_interval_periods` | `uint64_t` | 32 | Complete pattern periods of progress after which isolated capacity-forced-flush evidence ages out; must be positive when enabled. |
| `debug_enabled` | `bool` | false | Log every real window-scheduled D2H issue and completion, plus each pattern-version activation. |

The integration defines sorted, non-overlapping half-open window offsets
within a positive period, then calls `RecordRuntime.advance_boundary()` at each
ordered framework boundary. Both operations must use the same framework CUDA
stream, and the pattern must be defined before the first marker or CUDA Graph
capture.

Windows cannot be combined with `drain_policy="step_gated"`: ring creation
refuses the pair. `RingEngine.request_flush()` is refused on a ring with
windows; use `MonitoringEngine.flush_and_wait()` to flush and wait, or
`RecordRuntime.set_d2h_window_suspended(True)` to drain without windows.

```python
from dmi.api import v1 as dmi

windows = dmi.RecurringD2HWindowConfig()
windows.enabled = True
windows.minimum_record_probe_retry_interval_occurrences = 4
windows.timing_revalidation_retry_interval_occurrences = 4
windows.capacity_flush_fallback_threshold = 3

cfg = dmi.RingConfig()
cfg.recurring_d2h_windows = windows

engine = dmi.MonitoringEngine(
    model_id="my-run",
    host_engine=host,
    ring_config=cfg,
)
runtime = engine.create_record_runtime(record_format)
runtime.define_d2h_window_pattern(period=100, windows=[(20, 30), (70, 80)])
runtime.advance_boundary()
```

## P2P Thread / Output

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `clone_slices` | `bool` | false | Clone per-request slices before submitting to the host engine. When true (and batch > 1), each slice is an independent tensor so the full assembled tensor can be freed immediately. When false, slices are views that keep the full tensor alive until consumed. |
| `insert_queue_max_bytes` | `uint64_t` | 4 GiB | ClickHouse insert queue byte limit. The p2p thread blocks when the queue is full. |
| `insert_queue_max_items` | `uint64_t` | 65536 | ClickHouse insert queue item-count limit. |
| `record_p2p_copy_threads` | `uint64_t` | 0 | Record rings: threads that copy one record from staging to pageable memory, each a disjoint byte slice, joined before the record is delivered (delivery order unchanged). `0` = not set: `DMI_P2P_COPY_THREADS`, else 1. The extra threads start at the first record split across them. A value that is not a non-negative integer, or `0` threads, in the environment fails engine construction. Each record ring prints the effective value once to stderr, at its first copied record. |
| `record_p2p_copy_parallel_min_bytes` | `uint64_t` | 0 | Record rings: smaller records are copied by one thread. `0` = not set: `DMI_P2P_COPY_PARALLEL_MIN_BYTES`, else 8 MiB (`0` in the environment splits every record). Printed with the thread count. |
| `record_pool_cap_bytes` | `uint64_t` | 0 | Record rings: idle bytes the record payload pool retains. `0` disables the pool: every record payload is an exact-size allocation. With a pool, payloads of at least 1 MiB use recycled blocks rounded up to 2 MiB, 2 MiB-aligned with transparent huge-page advice, so the staging-to-pageable copy does not fault in fresh pages; a payload keeps its block until the sink drops it, and a failed block allocation fails that record. Smaller payloads are allocated exactly. |

## Constants (not configurable)

| Constant | Value | Location | Description |
|----------|-------|----------|-------------|
| `PAYLOAD_ALIGN` | 16 bytes | `ring_config.h` | Transport-slot alignment. `transport_size` is `actual_size` rounded up to this value. Payload and effective staging capacities must be multiples of it. A producer uses vectorized `uint4` copying only when both effective source and destination addresses are aligned; otherwise it uses byte copying. |
| `PUBLICATION_READY` | `1 << 63` | `publication_word.h` | Ready bit in the atomic publication word. |
| `PUBLICATION_SIZE_MASK` | `(1 << 63) - 1` | `publication_word.h` | Mask for the actual tensor size in a publication word. |
| Publication slot size | 8 bytes | `publication_word.h` | One CPU-preferred managed `uint64_t` per task slot. |

## Python Usage

```python
from dmi.transport.native import RingConfig, RingEngine

cfg = RingConfig()
cfg.task_ring_entries = 512
cfg.payload_ring_bytes = 128 * 1024 * 1024
cfg.pinned_staging_bytes = 128 * 1024 * 1024
cfg.drain_poll_timeout_us = 100
cfg.drain_flush_entry_threshold = 64
cfg.drain_flush_timeout_us = 1000
cfg.clone_slices = False
cfg.insert_queue_max_items = 4096

engine = RingEngine(cfg, host_engine)
engine.init(stream_handle)
engine.start()
# ... generate ...
engine.stop()
```

---

## E2E Test Environment Variables

All E2E ring parameters are set via `E2E_*` environment variables
(see `tests/test_e2e_correctness_vs_hf.py::_make_ring_cfg`).

| Env Var | Default | Maps to |
|---------|---------|---------|
| `E2E_RING_TASK_ENTRIES` | 16384 | `task_ring_entries` |
| `E2E_RING_PAYLOAD_BYTES` | 4 GiB | `payload_ring_bytes` |
| `E2E_RING_PINNED_BYTES` | 4 GiB | `pinned_staging_bytes` |
| `E2E_DRAIN_POLL_TIMEOUT_US` | 100 | `drain_poll_timeout_us` |
| `E2E_DRAIN_FLUSH_TASK_RATIO` | 0.0 | `drain_flush_task_ratio` |
| `E2E_DRAIN_FLUSH_PAYLOAD_RATIO` | 0.5 | `drain_flush_payload_ratio` |
| `E2E_DRAIN_FLUSH_ENTRY_THRESHOLD` | 0 | `drain_flush_entry_threshold` |
| `E2E_DRAIN_FLUSH_BYTE_THRESHOLD` | 0 | `drain_flush_byte_threshold` |
| `E2E_DRAIN_FLUSH_TIMEOUT_US` | 0 | `drain_flush_timeout_us` |
| `E2E_CLONE_SLICES` | 0 | `clone_slices` |
| `E2E_INSERT_QUEUE_MAX_BYTES` | 512 MiB | `insert_queue_max_bytes` |
| `E2E_INSERT_QUEUE_MAX_ITEMS` | 4096 | `insert_queue_max_items` |
| `E2E_CH_PARALLELISM` | 10 | ClickHouse insert parallelism |
| `E2E_CH_QUEUE_MAX_ITEMS` | 1024 | ClickHouse queue item limit |
| `E2E_CH_QUEUE_MAX_BYTES` | 2 GiB | ClickHouse queue byte limit |

## Benchmark CLI Arguments

All benchmark ring parameters are set via CLI flags
(see `benchmarks/bench_hf_transport.py`).

```
Ring engine -- GPU buffers:
  --ring-task-entries N       Task ring slot count (default: 65536)
  --ring-payload-mb N         GPU payload ring size in MiB (default: 4096)
  --ring-pinned-mb N          Pinned staging ring size in MiB (default: 4096)

Ring engine -- drain thread:
  --drain-poll-timeout-us N        Drain thread poll timeout in microseconds (default: 100)
  --drain-flush-task-ratio F       Flush at F fraction of task ring (default: 0.0)
  --drain-flush-payload-ratio F    Flush at F fraction of payload ring (default: 0.0)
  --drain-flush-entry-threshold N  Flush after N entries (default: 0)
  --drain-flush-byte-threshold N   Flush after N bytes (default: 0)
  --drain-flush-timeout-us N       Per-tensor flush timeout in microseconds (default: 100000)

Ring engine -- p2p / output:
  --clone-slices              Clone per-request slices before submit

ClickHouse stage:
  --ch-parallelism N          Insert thread parallelism (default: 10)
  --ch-queue-max-items N      Insert queue item limit (default: 1024)
  --ch-queue-max-size-mb N    Insert queue byte limit in MiB (default: 2048)
```
