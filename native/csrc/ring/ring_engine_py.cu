// ring/ring_engine_py.cu -- Pimpl implementation of RingEnginePy.
// Compiled with nvcc so it can instantiate ring::RingEngine (needs CUDA).

#include "ring_engine_py.h"
#include "ring/ring_engine.h"
#include "ring/drain_thread.h"
#include "ring/ring_state.h"
#include "ring/ring_config.h"
#include "ring/tensor_meta.h"
#include "ring/ring_torch_op.h"
#include "ring/producer.cuh"
#include "ring/ring_debug.h"
#include "ring/record_stall_budget.h"
#include "ring/toggle_registry.h"
#include "ring/toggle_device.h"
#include <ATen/cuda/CUDAContext.h>  // at::cuda::getCurrentCUDAStream
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

// Forward-declare symbols from producer.cu
namespace ring {
void set_ring_null_mode(bool enabled);
}  // namespace ring

namespace ring_py {

namespace {

using FlushClock = std::chrono::steady_clock;

std::string describe(const std::exception_ptr& failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "unknown record failure";
    }
}

void check_flush_cuda(cudaError_t error, const char* operation) {
    if (error == cudaSuccess) return;
    // Consume the failure as this thread's last CUDA error: the exception
    // reports it, and later GPU work on this thread does not fail with it.
    cudaGetLastError();
    throw std::runtime_error(
        std::string("record flush ") + operation + " failed: " +
        cudaGetErrorString(error));
}

class ScopedFlushEvent {
public:
    ScopedFlushEvent() {
        check_flush_cuda(
            cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
            "cudaEventCreateWithFlags");
    }

    ~ScopedFlushEvent() noexcept {
        if (event_ != nullptr) cudaEventDestroy(event_);
    }

    ScopedFlushEvent(const ScopedFlushEvent&) = delete;
    ScopedFlushEvent& operator=(const ScopedFlushEvent&) = delete;

    cudaEvent_t get() const { return event_; }

    cudaError_t destroy() noexcept {
        if (event_ == nullptr) return cudaSuccess;
        cudaEvent_t event = event_;
        event_ = nullptr;
        return cudaEventDestroy(event);
    }

private:
    cudaEvent_t event_{nullptr};
};

bool wait_for_stream_prefix_until(
    cudaStream_t stream, FlushClock::time_point deadline) {
    ScopedFlushEvent event;
    check_flush_cuda(cudaEventRecord(event.get(), stream), "cudaEventRecord");

    for (;;) {
        const cudaError_t status = cudaEventQuery(event.get());
        if (status == cudaSuccess) {
            check_flush_cuda(event.destroy(), "cudaEventDestroy");
            return true;
        }
        if (status != cudaErrorNotReady) {
            check_flush_cuda(status, "cudaEventQuery");
        }

        const auto now = FlushClock::now();
        if (now >= deadline) {
            check_flush_cuda(event.destroy(), "cudaEventDestroy");
            return false;
        }
        std::this_thread::sleep_until(
            std::min(deadline, now + std::chrono::microseconds(50)));
    }
}

FlushClock::time_point record_flush_deadline(uint64_t timeout_ms) {
    const auto now = FlushClock::now();
    const auto max_remaining = FlushClock::time_point::max() - now;
    const auto max_milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(max_remaining);
    if (timeout_ms >= static_cast<uint64_t>(max_milliseconds.count())) {
        return FlushClock::time_point::max();
    }
    return now + std::chrono::milliseconds(timeout_ms);
}

// The legacy producer protocol -- a step reservation, then producers whose
// payloads the drain pairs with pushed TensorMetas -- and the record
// protocol share one ring but not its bookkeeping. A legacy reservation on
// a record ring advances the CPU heads with no record publication behind
// it, so the space is never reclaimed and every later reserve_record's
// reclaim sequence is off by the phantom task count. A legacy payload
// carries no record descriptor, so the record consumer pairs it with the
// next record's descriptor, or fails the ring when none is queued. Refuse
// before either happens, as push_step refuses legacy metadata.
void refuse_on_record_ring(bool record_mode, const char* what) {
    if (record_mode) {
        throw std::logic_error(
            std::string(what) + " cannot be used on a record ring");
    }
}

// Free room in a legacy ring of `cap` entries (or bytes) whose CPU
// accounting has reserved up to `head` and released up to `tail`, saturated
// at 0. The accounting can hold more than the ring: a flush releases only
// what producers published, so a reservation nothing publishes (a step that
// fails after prepare_step) stays, and prepare_step's flushed path reserves
// on top of it without checking again. Unsaturated, cap - (head - tail) then
// wraps to ~2^64, every check admits every reservation, and the producers
// publish over unread slots.
//
// Saturated at the other end too: the tail can run ahead of the head when
// producers recorded into a CUDA graph also fire during capture-time warmup
// runs and the drain consumes them with no step reservation behind them.
// The ring is then empty, not full; unsaturated, head - tail wraps to ~2^64
// and every later step takes a spurious flush.
uint64_t legacy_ring_room(uint64_t cap, uint64_t head, uint64_t tail) {
    if (head < tail) return cap;
    const uint64_t outstanding = head - tail;
    return outstanding >= cap ? 0 : cap - outstanding;
}

// Wait for the work queued on `stream` so far, or until `deadline`.  Records
// a timing-free event and polls it with a short, growing sleep instead of an
// unbounded cudaStreamSynchronize.  Returns false on timeout (the stream's
// work is still pending), and when the event API fails: completion cannot be
// proven then, which the caller reports as not delivered.
bool wait_stream_until(cudaStream_t stream,
                       std::chrono::steady_clock::time_point deadline) {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    bool done = false;
    if (cudaEventRecord(ev, stream) == cudaSuccess) {
        auto backoff = std::chrono::microseconds(20);
        while (true) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) { done = true; break; }
            if (q != cudaErrorNotReady) { cudaGetLastError(); break; }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) break;
            const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
                deadline - now);
            std::this_thread::sleep_for(std::min(backoff, left));
            backoff = std::min(backoff * 2, std::chrono::microseconds(1000));
        }
    } else {
        cudaGetLastError();
    }
    cudaEventDestroy(ev);
    return done;
}

}  // namespace

// ---------------------------------------------------------------------------
struct RingEnginePy::Impl {
    TensorMetaFifo   fifo;
    ring::RingEngine engine;
    uint32_t         current_hook_idx{0};

    // Snapshot of the device-side actual_bytes_counter as of the last
    // prepare_step call.  Used to compute the per-step delta of bytes the
    // producer actually wrote, for reclamation accounting when a step's
    // reservation overshoots its actual writes.  Consumed by future
    // GPU-side-strip flows where the producer's src_bytes is set from a
    // device tensor at execution time and the CPU can't know it upfront.
    uint64_t         last_counter_read{0};

    // Cached torch.Tensor view of the payload buffer.  Built once at
    // engine init; returned by payload_tensor().  Used as the
    // Tensor(a!) mutation alias passed to every producer op call.
    at::Tensor       payload_view;
    bool             record_mode{false};

    // Runtime CUDA-graph node toggling: all state and graph operations live
    // in the registry; the engine methods delegate.
    ToggleRegistry   toggle;

    // Host mirror of the per-HookPoint row tables (set_gather_host_mirror).
    // gather_dev_base is the arming word: written last, cleared first.
    std::atomic<uint64_t> gather_dev_base{0};
    uint64_t              gather_host_base{0};
    uint64_t              gather_row_bytes{0};
    uint64_t              gather_rows{0};
    std::atomic<uint64_t> gather_host_skips{0};
    std::atomic<uint64_t> head_launches{0};

    // prepare_step telemetry (get_stats).
    std::atomic<uint64_t> prepare_ok{0}, prepare_flushed{0}, prepare_oversized{0};
    HostWaitCounter       prepare_sync, prepare_drain;

    // True when the mirrored row at `table` holds the disabled sentinel.
    // A pointer outside the mirror is never treated as disabled.
    bool mirrored_row_disabled(uint64_t table) const {
        const uint64_t base = gather_dev_base.load(std::memory_order_acquire);
        if (base == 0 || table < base) return false;
        const uint64_t off = table - base;
        return off % gather_row_bytes == 0
            && off / gather_row_bytes < gather_rows
            && *reinterpret_cast<const volatile int64_t*>(
                   gather_host_base + off) == -1;
    }

    // Step-gated drain: ring records reserved since the last allow_flush_step()
    // (the current step's gap).  Written by the reserving thread only.
    uint64_t         gap_records{0};

    // Record rings only.  The step state is written by the reserving
    // thread; the atomics let record_capture_status read from any thread.
    RecordRuntimeOptions         record_options;
    // The sink's admission bound, when a budget needs one (see the ctor),
    // and the time the drain may take past it to move what the ring holds
    // once a budget is spent (ring::record_drain_grace).
    FlushClock::duration         sink_admission_bound{};
    FlushClock::duration         drain_grace{};
    std::atomic<uint64_t>        step_wait_ns{0};
    std::atomic<uint64_t>        reserve_wait_ns{0};
    std::atomic<uint64_t>        max_step_wait_ns{0};
    std::atomic<uint64_t>        stall_budget_exhaustions{0};
    std::atomic<uint64_t>        skipped_steps{0};
    // begin_record_step() has run at least once.
    std::atomic<bool>            step_started{false};
    // This step's budget ran out: its remaining records are being skipped.
    std::atomic<bool>            skipping_step{false};
    // kRaiseAtProducer: the spent budget, raised at the next step boundary
    // and at flush rather than inside the forward that ran out of it.
    mutable std::mutex           step_failure_mu;
    std::exception_ptr           step_failure;

    Impl(ring::RingConfig cfg, SubmitFn sf, BatchSink bs = nullptr)
        : engine(std::move(cfg), fifo, std::move(sf), std::move(bs))
    {
        const auto& state = engine.ring_state();
        int dev_idx = 0;
        cudaGetDevice(&dev_idx);
        payload_view = at::from_blob(
            state.payload_buf,
            {static_cast<int64_t>(state.payload_cap)},
            at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev_idx));
    }

    Impl(ring::RingConfig cfg, std::shared_ptr<ring::RecordSinkLease> lease,
         RecordRuntimeOptions options)
        : engine(std::move(cfg), std::move(lease), options.failure_policy),
          record_mode(true), record_options(options)
    {
        if (options.step_stall_budget_ms != 0) {
            // Past the budget the forward still waits for the one envelope
            // the sink is admitting; only a sink that bounds its admission
            // makes that wait, and so the step's stall, bounded.
            const auto sink = engine.record_sink();
            const auto bound = sink ? sink->admission_bound() : std::nullopt;
            if (!bound) {
                throw std::invalid_argument(
                    "step_stall_budget_ms needs a record sink with an "
                    "admission bound (a NativePackSink with overload "
                    "'drop_newest', or 'block' with an admission_timeout_s); "
                    "this sink's admission has no bound, so a stall past the "
                    "budget would not be bounded either");
            }
            sink_admission_bound =
                std::chrono::duration_cast<FlushClock::duration>(*bound);
            drain_grace = std::chrono::duration_cast<FlushClock::duration>(
                ring::record_drain_grace(
                    engine.payload_cap(), engine.staging_cap()));
        }
        const auto& state = engine.ring_state();
        int dev_idx = 0;
        cudaGetDevice(&dev_idx);
        payload_view = at::from_blob(
            state.payload_buf,
            {static_cast<int64_t>(state.payload_cap)},
            at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev_idx));
    }

    void account_record_wait(FlushClock::time_point started) {
        const uint64_t waited = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                FlushClock::now() - started).count());
        reserve_wait_ns.fetch_add(waited, std::memory_order_relaxed);
        const uint64_t step = step_wait_ns.fetch_add(
            waited, std::memory_order_relaxed) + waited;
        uint64_t worst = max_step_wait_ns.load(std::memory_order_relaxed);
        while (step > worst && !max_step_wait_ns.compare_exchange_weak(
                   worst, step, std::memory_order_relaxed)) {
        }
    }

    // Make room for a record reservation that did not fit: finish the
    // producers already queued, then drain the ring.  The drain is held back
    // by the record worker, and the worker by the sink, so this is where a
    // slow or stuck sink reaches the forward.  The wait is bounded by what
    // is left of this step's stall budget.  Past it the rest of the step is
    // skipped: every record still queued for the sink, from any step, and
    // every record the step still reserves are discarded, which leaves the
    // drain waiting only for the envelope the sink is admitting.
    // counts_for_fallback: a ring-full wait (not an oversized reservation),
    // which recurring D2H windows count toward their batched fallback.
    void wait_for_record_space(bool counts_for_fallback) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        cudaStreamSynchronize(stream);
        auto& drain = engine.drain_thread();
        auto& consumer = engine.record_consumer();
        const bool disable = record_options.failure_policy ==
            ring::RecordFailurePolicy::kDisableCapture;
        const auto started = FlushClock::now();
        if (record_options.step_stall_budget_ms == 0) {
            drain.force_flush_and_wait_until(FlushClock::time_point::max(),
                                             counts_for_fallback);
            account_record_wait(started);
            return;
        }
        // Already skipping this step, or capture is off: the worker discards
        // instead of submitting, so the sink is out of the path.
        if (skipping_step.load(std::memory_order_relaxed) ||
            (disable && consumer.failed())) {
            wait_past_the_budget(started, counts_for_fallback);
            return;
        }
        const auto budget = std::chrono::duration_cast<FlushClock::duration>(
            std::chrono::milliseconds(record_options.step_stall_budget_ms));
        const auto spent = std::chrono::duration_cast<FlushClock::duration>(
            std::chrono::nanoseconds(
                step_wait_ns.load(std::memory_order_relaxed)));
        const auto deadline =
            started + (spent < budget ? budget - spent : FlushClock::duration{});
        const bool drained =
            drain.force_flush_and_wait_until(deadline, counts_for_fallback);
        account_record_wait(started);
        if (drained) return;

        stall_budget_exhaustions.fetch_add(1, std::memory_order_relaxed);
        skipped_steps.fetch_add(1, std::memory_order_relaxed);
        skipping_step.store(true, std::memory_order_relaxed);
        consumer.begin_discard_window();
        if (!disable) {
            const auto step_ms =
                step_wait_ns.load(std::memory_order_relaxed) / 1'000'000ull;
            std::lock_guard<std::mutex> lock(step_failure_mu);
            if (!step_failure) {
                step_failure = std::make_exception_ptr(std::runtime_error(
                    "record capture stall budget exhausted: reservations "
                    "waited " + std::to_string(step_ms) + " ms in one step "
                    "for the sink to free ring space (step_stall_budget_ms=" +
                    std::to_string(record_options.step_stall_budget_ms) +
                    "); the step's remaining records and every record still "
                    "queued for the sink, from any step, were discarded"));
            }
        }
        // The reservation must still complete: under CUDA-graph replay the
        // producers launch whatever the host decides.
        wait_past_the_budget(FlushClock::now(), counts_for_fallback);
    }

    // With the sink out of the path, what is left is the envelope it is
    // admitting (at most its admission bound) and moving what the ring
    // holds out to the worker, which discards it (at most drain_grace).
    // Past both the ring is failed under either policy: the alternative is
    // a forward that never returns.  Either the sink held its admission past
    // its bound or the drain was slower than the grace assumes; the wait
    // cannot tell which, so the error names both.
    void wait_past_the_budget(FlushClock::time_point started,
                              bool counts_for_fallback) {
        auto& drain = engine.drain_thread();
        const auto deadline = started + sink_admission_bound + drain_grace;
        const bool drained =
            drain.force_flush_and_wait_until(deadline, counts_for_fallback);
        account_record_wait(started);
        if (drained) return;
        const auto ms = [](FlushClock::duration duration) {
            return std::to_string(std::chrono::duration_cast<
                std::chrono::milliseconds>(duration).count());
        };
        const std::exception_ptr failure =
            std::make_exception_ptr(std::runtime_error(
                "record ring did not drain, with the sink out of the path, "
                "within the sink's admission bound (" +
                ms(sink_admission_bound) + " ms) plus the drain grace (" +
                ms(drain_grace) + " ms: 2 s plus the ring and staging bytes "
                "at 1 GB/s); either the sink held an admission past its bound "
                "or the drain was slower than the grace allows"));
        engine.record_consumer().record_failure(failure);
        std::rethrow_exception(failure);
    }

    // kRaiseAtProducer: the spent budget of an earlier step, if any.
    std::exception_ptr pending_step_failure() const {
        std::lock_guard<std::mutex> lock(step_failure_mu);
        return step_failure;
    }
};

// ---------------------------------------------------------------------------
static ring::RingConfig convert(const RingConfig& c) {
    ring::RingConfig r{};
    r.task_ring_entries           = c.task_ring_entries;
    r.payload_ring_bytes          = c.payload_ring_bytes;
    r.pinned_staging_bytes        = c.pinned_staging_bytes;
    r.producer_large_blocks       = c.producer_large_blocks;
    r.drain_poll_timeout_us       = c.drain_poll_timeout_us;
    r.drain_flush.task_ratio      = c.drain_flush_task_ratio;
    r.drain_flush.payload_ratio   = c.drain_flush_payload_ratio;
    r.drain_flush.entry_threshold = c.drain_flush_entry_threshold;
    r.drain_flush.byte_threshold  = c.drain_flush_byte_threshold;
    r.drain_flush.timeout_us      = c.drain_flush_timeout_us;
    r.clone_slices                = c.clone_slices;
    r.p2p_pool_cap_bytes          = c.p2p_pool_cap_bytes;
    r.record_pool_cap_bytes       = c.record_pool_cap_bytes;
    r.record_p2p_copy_threads     = c.record_p2p_copy_threads;
    r.record_p2p_copy_parallel_min_bytes = c.record_p2p_copy_parallel_min_bytes;
    r.batch_submit                = c.batch_submit;
    r.insert_queue_max_bytes      = c.insert_queue_max_bytes;
    r.insert_queue_max_items      = c.insert_queue_max_items;
    if (c.drain_policy == "step_gated") {
        r.drain_step_gated = true;
    } else if (c.drain_policy != "autonomous") {
        throw std::invalid_argument(
            "drain_policy must be 'autonomous' or 'step_gated', got '" +
            c.drain_policy + "'");
    }
    r.recurring_d2h_windows       = c.recurring_d2h_windows;
    if (r.drain_step_gated && r.recurring_d2h_windows.enabled) {
        // Both decide when the drain flushes; neither handles the other.
        throw std::invalid_argument(
            "recurring D2H windows cannot be combined with drain_policy 'step_gated'");
    }
    return r;
}

// ---------------------------------------------------------------------------
RingEnginePy::RingEnginePy(RingConfig cfg, SubmitFn submit_fn,
                           BatchSink batch_sink) {
    if (cfg.drain_policy == "step_gated") {
        throw std::invalid_argument(
            "drain_policy 'step_gated' requires a record ring");
    }
    impl_ = std::make_unique<Impl>(convert(cfg), std::move(submit_fn),
                                   std::move(batch_sink));
}

RingEnginePy::RingEnginePy(
    RingConfig cfg, std::shared_ptr<ring::RecordSink> sink,
    RecordRuntimeOptions options)
    : RingEnginePy(
          std::move(cfg), ring::RecordSinkLease::acquire(std::move(sink)),
          options) {}

RingEnginePy::RingEnginePy(
    RingConfig cfg, std::shared_ptr<ring::RecordSinkLease> lease,
    RecordRuntimeOptions options) {
    impl_ = std::make_unique<Impl>(convert(cfg), std::move(lease), options);
}

RingEnginePy::~RingEnginePy() = default;

void RingEnginePy::init(uint64_t stream_handle) {
    impl_->engine.init(reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::start() {
    ring_diag_reset_host_counters();
    impl_->engine.start();
}

void RingEnginePy::stop() {
    impl_->engine.stop();
#if RING_DEBUG
    ring_diag_print_host_counters();
#endif
}

void RingEnginePy::set_null_mode(bool enabled) {
    // cudaMemcpyToSymbol goes through the legacy default stream, which does
    // NOT synchronize with PyTorch's non-blocking compute streams.  Sync
    // before to drain pending producer kernels that need the old value,
    // and after to ensure the new value is visible before the next launch.
    cudaDeviceSynchronize();
    ring::set_ring_null_mode(enabled);
    cudaDeviceSynchronize();
}



void RingEnginePy::push_step(StepContext* ctx, std::vector<TensorMeta>& metas) {
    if (impl_->record_mode) {
        delete ctx;
        throw std::logic_error("legacy metadata cannot be pushed to a record ring");
    }
    impl_->fifo.push_step(ctx, metas);
}

// ---------------------------------------------------------------------------
// hook_no_notify (3 variants) -- unconditional producer launches.
//
// No condition gating.  Space is guaranteed by the pre-forward capacity
// check in Python.  Each variant maps to one torch op.  Legacy rings only:
// a record ring's producers are the record_no_notify* family.
// ---------------------------------------------------------------------------
void RingEnginePy::hook_no_notify(uint64_t d_ptr, uint64_t nbytes,
                                  uint32_t hook_type,
                                  uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    RING_DBG("[hook_no_notify_static] idx=%u nbytes=%lu\n",
            impl_->current_hook_idx, (unsigned long)nbytes);
    impl_->current_hook_idx++;
    ring::launch_producer_static(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr),
        nbytes, hook_type, stream);
}

void RingEnginePy::hook_no_notify_prefix(uint64_t d_ptr, uint64_t nbytes_upper,
                                          uint64_t row_count_dev_ptr,
                                          uint64_t row_bytes,
                                          uint32_t hook_type,
                                          uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    RING_DBG("[hook_no_notify_prefix] idx=%u nbytes_upper=%lu row_bytes=%lu\n",
            impl_->current_hook_idx, (unsigned long)nbytes_upper,
            (unsigned long)row_bytes);
    impl_->current_hook_idx++;
    ring::launch_producer_prefix(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr),
        nbytes_upper,
        reinterpret_cast<const int64_t*>(row_count_dev_ptr),
        row_bytes,
        hook_type, stream);
}

void RingEnginePy::hook_no_notify_chunked(uint64_t d_ptr, uint64_t nbytes_upper,
                                           uint64_t chunk_bytes_dev_ptr,
                                           uint32_t K,
                                           uint32_t hook_type,
                                           uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    RING_DBG("[hook_no_notify_chunked] idx=%u nbytes_upper=%lu K=%u\n",
            impl_->current_hook_idx, (unsigned long)nbytes_upper, K);
    impl_->current_hook_idx++;
    ring::launch_producer_chunked(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr),
        nbytes_upper,
        reinterpret_cast<const int64_t*>(chunk_bytes_dev_ptr),
        K,
        hook_type, stream);
}

void RingEnginePy::record_no_notify(
    uint64_t d_ptr, uint64_t nbytes,
    uint64_t emit_gate_ptr, int32_t emit_value,
    uint64_t stream_handle) {
    if (!impl_->record_mode) {
        throw std::logic_error("record producer requires a record ring");
    }
    ring::launch_record_producer_static(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes,
        reinterpret_cast<const int32_t*>(emit_gate_ptr), emit_value,
        reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::record_no_notify_prefix(
    uint64_t d_ptr, uint64_t nbytes_upper,
    uint64_t row_count_dev_ptr, uint64_t row_bytes,
    uint64_t emit_gate_ptr, int32_t emit_value,
    uint64_t stream_handle) {
    if (!impl_->record_mode) {
        throw std::logic_error("record producer requires a record ring");
    }
    ring::launch_record_producer_prefix(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(row_count_dev_ptr), row_bytes,
        reinterpret_cast<const int32_t*>(emit_gate_ptr), emit_value,
        reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::record_no_notify_chunked(
    uint64_t d_ptr, uint64_t nbytes_upper,
    uint64_t chunk_bytes_dev_ptr, uint32_t chunk_count,
    uint64_t emit_gate_ptr, int32_t emit_value,
    uint64_t stream_handle) {
    if (!impl_->record_mode) {
        throw std::logic_error("record producer requires a record ring");
    }
    ring::launch_record_producer_chunked(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(chunk_bytes_dev_ptr), chunk_count,
        reinterpret_cast<const int32_t*>(emit_gate_ptr), emit_value,
        reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::record_no_notify_seq_prefix_pack(
    uint64_t d_ptr, uint64_t nbytes_upper,
    uint64_t valid_count_dev_ptr, uint64_t valid_prefix_sum_dev_ptr,
    uint32_t batch, uint64_t feature_bytes,
    uint64_t emit_gate_ptr, int32_t emit_value,
    uint64_t stream_handle) {
    if (!impl_->record_mode) {
        throw std::logic_error("record producer requires a record ring");
    }
    ring::launch_record_producer_seq_prefix_pack(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(valid_count_dev_ptr),
        reinterpret_cast<const int64_t*>(valid_prefix_sum_dev_ptr), batch,
        feature_bytes, reinterpret_cast<const int32_t*>(emit_gate_ptr),
        emit_value, reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::record_no_notify_segmented_pack(
    uint64_t d_ptr, uint64_t nbytes_upper,
    uint64_t segment_start_dev_ptr, uint64_t segment_end_dev_ptr,
    uint32_t segment_count, uint64_t feature_bytes,
    uint64_t emit_gate_ptr, int32_t emit_value,
    uint64_t stream_handle) {
    if (!impl_->record_mode) {
        throw std::logic_error("record producer requires a record ring");
    }
    ring::launch_record_producer_segmented_pack(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(segment_start_dev_ptr),
        reinterpret_cast<const int64_t*>(segment_end_dev_ptr), segment_count,
        feature_bytes, reinterpret_cast<const int32_t*>(emit_gate_ptr),
        emit_value, reinterpret_cast<cudaStream_t>(stream_handle));
}

void RingEnginePy::notify_drain() {
    impl_->engine.drain_thread().notify();
}

// ---------------------------------------------------------------------------
// prepare_step -- single Python->C++ call for pre-forward capacity check.
//
// Fast path (STEP_RING_OK): reads two uint64_t counters, returns immediately.
// No stream resolution, no sync, no flush.
//
// Slow path (STEP_RING_FLUSHED / STEP_OVERSIZED): resolves the current CUDA
// stream via at::cuda::getCurrentCUDAStream(), synchronises it, then asks the
// drain thread to flush all pending entries.
// ---------------------------------------------------------------------------
int RingEnginePy::prepare_step(uint64_t step_total_bytes,
                               uint32_t num_hooks,
                               bool reserve)
{
    // Record rings reserve through reserve_record.
    refuse_on_record_ring(impl_->record_mode, "legacy step reservation");
    if (sink_failed()) {
        throw std::runtime_error(
            "ring consumer failed (abort-on-sink-error is armed): " +
            last_sink_error());
    }
    impl_->current_hook_idx = 0;
    if (step_total_bytes % ring::PAYLOAD_ALIGN != 0) {
        throw std::invalid_argument(
            "prepare_step total must be a sum of per-tensor aligned "
            "transport sizes");
    }

    // actual_bytes_counter reclamation: DISABLED for now (see below).
    //
    // The counter exists to reclaim ring space when a step's reservation
    // OVER-estimates what the producer actually writes.  That only happens for
    // producers whose written byte count the CPU cannot size up front -- i.e.
    // variable-byte / EP "chunked" producers that reserve an upper bound.  No
    // hook currently uses that path: the vLLM adapter only wires the prefix
    // producer (CPU-known actual_q_len * row_bytes) and the basic producer
    // (CPU-known x.nbytes()), both of which reserve exactly what they write and
    // need no reclamation.  The reclamation consumer was also never landed, so
    // the delta is unused.
    //
    // Reading the counter here is NOT free: it is a host dereference of a
    // cudaMallocManaged page whose preferred location is the GPU and which the
    // producer writes every step, so the read forces a UVM coherence stall
    // (measured ~430 us/step on Llama-8B -- effectively a per-step implicit GPU
    // sync, despite no explicit cudaStreamSynchronize).  Keep it commented out
    // until a chunked-style producer AND a reclamation consumer actually exist;
    // when they do, read the counter OFF the prepare_step critical path (e.g.
    // on the drain thread, which already synchronizes) rather than here.
    //
    // const uint64_t counter_cur = *impl_->engine.ring_state().actual_bytes_counter;
    // const uint64_t counter_delta = counter_cur - impl_->last_counter_read;
    // impl_->last_counter_read = counter_cur;

    const uint64_t pcap = impl_->engine.payload_cap();
    const uint64_t scap = impl_->engine.staging_cap();
    const uint64_t effective_cap = std::min(pcap, scap);
    const uint64_t tcap = impl_->engine.task_cap();

    auto& drain = impl_->engine.drain_thread();

    // Case B: single step exceeds capacity (payload OR task entries).
    // Caller falls back to the per-hook safety net (force_eager + eager
    // dispatch).  We still flush so the ring is empty when the safety
    // net starts firing.
    if (step_total_bytes > effective_cap || num_hooks > tcap) {
        cudaStream_t ms = at::cuda::getCurrentCUDAStream().stream();
        impl_->prepare_sync.measure([&] { return cudaStreamSynchronize(ms); });
        impl_->prepare_drain.measure([&] { drain.force_flush_and_wait(); });
        impl_->prepare_oversized.fetch_add(1, std::memory_order_relaxed);
        return STEP_OVERSIZED;
    }

    // Case A: step fits.  Check available space for BOTH payload AND tasks.
    const uint64_t payload_avail = available_capacity();
    const uint64_t task_avail = available_task_slots();

    if (step_total_bytes <= payload_avail && num_hooks <= task_avail) {
        if (reserve) drain.reserve(step_total_bytes, num_hooks);
        impl_->prepare_ok.fetch_add(1, std::memory_order_relaxed);
        return STEP_RING_OK;  // fast path -- no CUDA or thread interaction
    }

    // Either payload or task ring full from prior steps.  Sync main
    // stream so all producer kernels finish writing, then flush.
    cudaStream_t ms = at::cuda::getCurrentCUDAStream().stream();
    impl_->prepare_sync.measure([&] { return cudaStreamSynchronize(ms); });
    impl_->prepare_drain.measure([&] { drain.force_flush_and_wait(true); });
    if (reserve) drain.reserve(step_total_bytes, num_hooks);
    impl_->prepare_flushed.fetch_add(1, std::memory_order_relaxed);
    return STEP_RING_FLUSHED;
}

int RingEnginePy::reserve_record(
    const std::vector<std::pair<uint64_t, bool>>& reservation_items) {
    if (!impl_->record_mode) {
        throw std::logic_error("record reservation requires a record ring");
    }
    uint64_t reservation_bytes = 0;
    std::vector<ring::RecordReservationItem> items;
    items.reserve(reservation_items.size());
    for (const auto& item : reservation_items) {
        if (item.first % ring::PAYLOAD_ALIGN != 0) {
            throw std::invalid_argument(
                "record reservation bytes must be PAYLOAD_ALIGN-aligned");
        }
        if (reservation_bytes >
            std::numeric_limits<uint64_t>::max() - item.first) {
            throw std::overflow_error("record reservation byte total overflow");
        }
        reservation_bytes += item.first;
        items.push_back({item.first, item.second});
    }
    if (items.empty()) return STEP_RING_OK;
    const uint64_t num_tasks = items.size();

    const uint64_t payload_cap = impl_->engine.payload_cap();
    const uint64_t staging_cap = impl_->engine.staging_cap();
    const uint64_t effective_cap = std::min(payload_cap, staging_cap);
    const uint64_t task_cap = impl_->engine.task_cap();
    auto& drain = impl_->engine.drain_thread();
    drain.rethrow_drain_failure();
    drain.rethrow_record_reclaim_failure();
    drain.apply_pending_record_reclaims();
    // A latched failure raises here, before anything is reserved, rather
    // than from the descriptor push after a reservation no producer uses.
    // Under kDisableCapture it never raises: the ring keeps its protocol
    // and the consumer discards.
    if (impl_->record_options.failure_policy ==
        ring::RecordFailurePolicy::kRaiseAtProducer) {
        impl_->engine.record_consumer().rethrow_if_failed();
    }
    if (impl_->record_options.step_stall_budget_ms != 0 &&
        !impl_->step_started.load(std::memory_order_relaxed)) {
        // Without step boundaries the budget would span the runtime's whole
        // life, and once spent every later wait would skip at once.
        throw std::logic_error(
            "step_stall_budget_ms is set, but no record step has begun: call "
            "RecordRuntime.begin_step() once per model step, before its "
            "first reservation");
    }

    if (reservation_bytes > effective_cap || num_tasks > task_cap) {
        impl_->wait_for_record_space(/*counts_for_fallback=*/false);
        drain.rethrow_drain_failure();
        drain.rethrow_record_reclaim_failure();
        drain.apply_pending_record_reclaims();
        if (drain.pending_record_reclaims() != 0) {
            throw std::runtime_error(
                "record flush found incomplete producer reclaims");
        }
        return STEP_OVERSIZED;
    }

    const uint64_t payload_used =
        drain.cpu_payload_head() - drain.cpu_payload_tail_committed();
    const uint64_t task_used =
        drain.cpu_task_head() - drain.cpu_task_tail_committed();
    if (reservation_bytes <= payload_cap - payload_used &&
        num_tasks <= task_cap - task_used) {
        drain.reserve_record(items);
        if (impl_->engine.drain_step_gated()) impl_->gap_records += num_tasks;
        return STEP_RING_OK;
    }

    impl_->wait_for_record_space(/*counts_for_fallback=*/true);
    drain.rethrow_drain_failure();
    drain.rethrow_record_reclaim_failure();
    drain.apply_pending_record_reclaims();
    if (drain.pending_record_reclaims() != 0) {
        throw std::runtime_error(
            "record flush found incomplete producer reclaims");
    }
    drain.reserve_record(items);
    if (impl_->engine.drain_step_gated()) impl_->gap_records += num_tasks;
    return STEP_RING_FLUSHED;
}

void RingEnginePy::begin_record_step() {
    if (!impl_->record_mode) {
        throw std::logic_error("record steps require a record ring");
    }
    if (impl_->engine.drain_step_gated() && impl_->gap_records != 0) {
        // Those records would never be granted to the drain.
        throw std::logic_error(
            "step-gated drain: a record step began while the previous step "
            "still has ring records not granted by allow_flush_step()");
    }
    auto& consumer = impl_->engine.record_consumer();
    if (impl_->record_options.failure_policy ==
        ring::RecordFailurePolicy::kRaiseAtProducer) {
        // A spent budget latches here, at the step boundary: from now on
        // the runtime is failed like after any other refusal.
        if (const std::exception_ptr failure = impl_->pending_step_failure()) {
            consumer.record_failure(failure);
        }
        consumer.rethrow_if_failed();
    }
    impl_->step_wait_ns.store(0, std::memory_order_relaxed);
    impl_->step_started.store(true, std::memory_order_relaxed);
    if (impl_->skipping_step.exchange(false, std::memory_order_relaxed)) {
        consumer.end_discard_window();
    }
    consumer.begin_step();
}

void RingEnginePy::allow_flush_step() {
    if (!impl_->record_mode || !impl_->engine.drain_step_gated()) {
        throw std::logic_error(
            "allow_flush_step requires a record ring with drain_policy "
            "'step_gated'");
    }
    const uint64_t records = impl_->gap_records;
    if (records == 0) return;  // nothing entered the ring in this gap
    impl_->engine.drain_thread().allow_flush_step(
        records, at::cuda::getCurrentCUDAStream().stream());
    // Cleared only once the grant is queued: a failed grant leaves the
    // records pending, and a retry grants them.
    impl_->gap_records = 0;
}

RecordCaptureStatus RingEnginePy::record_capture_status() const {
    if (!impl_->record_mode) {
        throw std::logic_error("record capture status requires a record ring");
    }
    const ring::RecordConsumerSnapshot consumer =
        impl_->engine.record_consumer().snapshot();
    RecordCaptureStatus status;
    status.failure_policy = consumer.policy;
    status.failed = consumer.failed;
    status.failure = consumer.failure;
    status.discarded_descriptors = consumer.discarded_descriptors;
    status.discarded_payloads = consumer.discarded_payloads;
    status.step_stall_budget_ms = impl_->record_options.step_stall_budget_ms;
    status.stall_budget_exhaustions =
        impl_->stall_budget_exhaustions.load(std::memory_order_relaxed);
    status.skipped_steps =
        impl_->skipped_steps.load(std::memory_order_relaxed);
    status.steps_with_discards = consumer.steps_with_discards;
    if (!status.failed) {
        if (const std::exception_ptr failure = impl_->pending_step_failure()) {
            status.failed = true;
            status.failure = describe(failure);
        }
    }
    status.reserve_wait_ns =
        impl_->reserve_wait_ns.load(std::memory_order_relaxed);
    status.max_step_wait_ns =
        impl_->max_step_wait_ns.load(std::memory_order_relaxed);
    return status;
}

void RingEnginePy::push_record_descriptors(
    std::vector<ring::RecordDescriptor> descriptors) {
    if (!impl_->record_mode) {
        throw std::logic_error("record descriptors require a record ring");
    }
    impl_->engine.record_consumer().push_descriptors(std::move(descriptors));
}

void RingEnginePy::submit_record_cpu_direct(
    at::Tensor cpu_tensor, uint64_t tensor_bytes) {
    if (!impl_->record_mode) {
        throw std::logic_error("record CPU submission requires a record ring");
    }
    impl_->engine.drain_thread().submit_cpu_direct(
        std::move(cpu_tensor), tensor_bytes);
}

bool RingEnginePy::flush_records_and_wait(uint64_t timeout_ms) {
    if (!impl_->record_mode) {
        throw std::logic_error("record flush requires a record ring");
    }
    const auto deadline = record_flush_deadline(timeout_ms);
    auto& drain = impl_->engine.drain_thread();
    auto& consumer = impl_->engine.record_consumer();
    drain.rethrow_drain_failure();
    drain.rethrow_record_reclaim_failure();
    // Under kDisableCapture a latched failure is reported only once the
    // drain has delivered what the forward already emitted: the consumer
    // discards it, so ring and staging space come back and the discard
    // counters are complete when the caller hears why capture stopped.
    if (consumer.failed() &&
        impl_->record_options.failure_policy ==
            ring::RecordFailurePolicy::kDisableCapture) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        if (wait_for_stream_prefix_until(stream, deadline)) {
            drain.force_flush_and_wait_until(deadline);
        }
    }
    consumer.rethrow_if_failed();
    if (const std::exception_ptr failure = impl_->pending_step_failure()) {
        std::rethrow_exception(failure);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (!wait_for_stream_prefix_until(stream, deadline)) return false;
    if (!drain.force_flush_and_wait_until(deadline)) return false;
    drain.rethrow_record_reclaim_failure();

    drain.apply_pending_record_reclaims();
    if (drain.pending_record_reclaims() != 0) {
        throw std::runtime_error(
            "record flush found incomplete producer reclaims");
    }

    const auto now = FlushClock::now();
    const auto remaining = now < deadline
        ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
        : std::chrono::milliseconds::zero();
    if (!consumer.wait_until_idle(remaining)) return false;
    consumer.finish();

    const auto sink = impl_->engine.record_sink();
    if (sink) {
        try {
            sink->rethrow_if_failed();
            const auto before_sink = FlushClock::now();
            if (before_sink >= deadline) return false;
            const auto sink_timeout =
                std::chrono::duration_cast<ring::RecordSink::Duration>(
                    deadline - before_sink);
            if (!sink->flush_and_wait(sink_timeout)) return false;
            sink->rethrow_if_failed();
        } catch (...) {
            // A sink failure found at the barrier (a pipeline failure, a
            // record lost after admission) is as much a refusal as one at
            // submit: it latches, so capture stops and says why.
            consumer.record_failure(std::current_exception());
            throw;
        }
    }
    if (FlushClock::now() > deadline) return false;
    return true;
}

void RingEnginePy::submit_cpu_direct(at::Tensor cpu_tensor, uint64_t tensor_bytes) {
    // Record rings submit through submit_record_cpu_direct.
    refuse_on_record_ring(impl_->record_mode, "legacy CPU submission");
    impl_->engine.drain_thread().submit_cpu_direct(std::move(cpu_tensor), tensor_bytes);
}

// ---------------------------------------------------------------------------
// Capacity queries (startup only, not per-step)
// ---------------------------------------------------------------------------
uint64_t RingEnginePy::payload_cap() const {
    return impl_->engine.payload_cap();
}

uint64_t RingEnginePy::staging_cap() const {
    return impl_->engine.staging_cap();
}

uint64_t RingEnginePy::task_cap() const {
    return impl_->engine.task_cap();
}

at::Tensor RingEnginePy::payload_tensor() const {
    return impl_->payload_view;
}

// ---------------------------------------------------------------------------
// Runtime queries / actions used by the safety-net branch in
// HookPoint.forward.  All three are called only when force_eager is active
// (eager mode); never run during CUDA-graph capture or replay.
//
// Thread safety of the check-and-reserve pattern used by the safety net:
//
//   if nbytes <= available_capacity() and available_task_slots() > 0:
//       reserve_one(nbytes)
//
// Both halves are needed.  A step with more hooks than task entries gets
// STEP_OVERSIZED and runs through the safety net with plenty of payload
// room, so a bytes-only check lets the (task_cap+1)-th producer publish
// over slot 0 while its READY word is still unread.
//
// The main thread (this thread) is the only writer of cpu_payload_head_
// and cpu_task_head_ (they advance only through reserve / reserve_one
// calls).  The drain thread only ever advances the committed tails
// forward as it frees ring space.  Between the check and the reserve:
//   - tail may move forward (drain freed more): actual available at
//     reserve time is >= what we observed.
//   - head is unchanged (single-threaded writer).
// So the check's "fits" decision remains valid at reserve time.  No extra
// locking around the pair is required.  The same holds for the task
// head and tail.
//
// Within available_capacity() (and likewise available_task_slots()), the
// two accessor calls happen under separate mutex acquires
// (drain.cpu_payload_head() and drain.cpu_payload_tail_committed() each
// take mgmt_mu_ internally).
// The observed snapshot is non-atomic: if drain advances tail between
// the two reads, available_observed = pcap - head + tail_later, which
// is >= the true available at the time of the head read.  That is, the
// non-atomicity errs on the "over-estimate available" side -- the
// reserve will still succeed because the actual ring state has at least
// as much room as we computed.
// ---------------------------------------------------------------------------

namespace {

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    return !(cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
             status == cudaStreamCaptureStatusNone);
}

}  // namespace

void RingEnginePy::hook_no_notify_gather(uint64_t d_ptr, uint64_t nbytes_upper,
                                         uint64_t seg_table_dev_ptr,
                                         int64_t seg_table_numel,
                                         uint64_t row_bytes,
                                         uint32_t hook_type,
                                         uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy gather producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    impl_->current_hook_idx++;
    // A disabled row on an uncaptured launch: the kernel's first read is the
    // row's n, uploaded on this stream from the pinned row read here, and -1
    // makes it return with no reservation, task or payload, so not launching
    // is the same observation.  A capture always launches: the graph bakes
    // the node and re-reads the device row at every replay.
    if (impl_->mirrored_row_disabled(seg_table_dev_ptr) &&
        !stream_is_capturing(stream)) {
        impl_->gather_host_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#if DMX_HAS_DEVICE_GRAPH_UPDATE
    // Device-side toggling: a capture outside the toggle capture window (the
    // graphs the host does not toggle, e.g. partial-model segment graphs)
    // launches the producer as a device-updatable node, preceded once per
    // captured forward by the planner node.  Graphs inside the window keep
    // host toggling, where SetEnabled calls are rare (set changes only).
    if (impl_->toggle.device_armed() && !impl_->toggle.capture_enabled()) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        unsigned long long cid = 0;
        cudaGraph_t g = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
        if (dmx_capture_info(stream, &st, &cid, &g, &deps, &nd) == cudaSuccess
                && st == cudaStreamCaptureStatusActive && g != nullptr) {
            bool fresh = false;
            const int slot = impl_->toggle.device_slot(
                reinterpret_cast<uint64_t>(g),
                reinterpret_cast<const int64_t*>(seg_table_dev_ptr), &fresh);
            if (slot >= 0) {
                if (fresh)
                    ring::launch_toggle_planner(impl_->toggle.device_pool(),
                                                slot, stream);
                const cudaError_t le = ring::launch_producer_gather_device_updatable(
                    impl_->engine.ring_state(),
                    reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
                    reinterpret_cast<const int64_t*>(seg_table_dev_ptr),
                    seg_table_numel, row_bytes, hook_type, stream);
                if (le != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("device-updatable producer launch failed: ") +
                        cudaGetErrorString(le));
                }
                if (dmx_capture_info(stream, &st, &cid, &g, &deps, &nd) != cudaSuccess
                        || nd < 1) {
                    impl_->toggle.note_anomaly();
                    return;
                }
                cudaGraphNode_t node = deps[nd - 1];
                cudaKernelNodeAttrValue value = {};
                cudaGraphDeviceNode_t dev = nullptr;
                if (cudaGraphKernelNodeGetAttribute(
                        node, cudaKernelNodeAttributeDeviceUpdatableKernelNode,
                        &value) == cudaSuccess &&
                    value.deviceUpdatableKernelNode.deviceUpdatable)
                    dev = value.deviceUpdatableKernelNode.devNode;
                impl_->toggle.register_device_entry(
                    slot, reinterpret_cast<uint64_t>(g),
                    reinterpret_cast<uint64_t>(node),
                    reinterpret_cast<const int64_t*>(seg_table_dev_ptr), dev);
                return;
            }
            // Pool exhausted: launch normally; the node stays enabled and
            // early-exits on a -1 row, but activation reports the anomaly.
            impl_->toggle.note_anomaly();
        }
    }
#endif
    ring::launch_producer_gather(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(seg_table_dev_ptr),
        seg_table_numel, row_bytes, hook_type, stream);
}

void RingEnginePy::hook_no_notify_head(uint64_t d_ptr, uint64_t nbytes_upper,
                                       uint64_t seg_table_dev_ptr,
                                       int64_t seg_table_numel,
                                       uint32_t hidden, uint32_t src_elem_bytes,
                                       uint64_t arena_dev_ptr, uint32_t K,
                                       uint32_t hook_type,
                                       uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy head producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    impl_->current_hook_idx++;
    if (impl_->mirrored_row_disabled(seg_table_dev_ptr) &&
        !stream_is_capturing(stream)) {
        impl_->gather_host_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    impl_->head_launches.fetch_add(1, std::memory_order_relaxed);
    ring::launch_producer_head(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper,
        reinterpret_cast<const int64_t*>(seg_table_dev_ptr), seg_table_numel,
        hidden, src_elem_bytes,
        reinterpret_cast<const float*>(arena_dev_ptr), K, hook_type, stream);
}

void RingEnginePy::hook_no_notify_fused(uint64_t d_ptr, uint64_t nbytes_upper,
                                        uint32_t hidden, uint32_t src_elem_bytes,
                                        uint64_t gather_table_dev_ptr,
                                        int64_t gather_table_numel,
                                        uint64_t head_table_dev_ptr,
                                        int64_t head_table_numel,
                                        uint64_t arena_dev_ptr, uint32_t K,
                                        uint32_t weight_bf16,
                                        uint64_t acc_dev_ptr, uint64_t acc_rows,
                                        uint32_t hook_type,
                                        uint64_t stream_handle)
{
    refuse_on_record_ring(impl_->record_mode, "legacy fused producer");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    impl_->current_hook_idx++;
    // Skip an uncaptured launch only when every present part is disabled.
    auto disabled = [&](uint64_t table) {
        return table == 0 || impl_->mirrored_row_disabled(table);
    };
    if (disabled(gather_table_dev_ptr) && disabled(head_table_dev_ptr) &&
        !stream_is_capturing(stream)) {
        impl_->gather_host_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    impl_->head_launches.fetch_add(1, std::memory_order_relaxed);
    ring::launch_producer_fused(
        impl_->engine.ring_state(),
        reinterpret_cast<const uint8_t*>(d_ptr), nbytes_upper, hidden,
        src_elem_bytes,
        reinterpret_cast<const int64_t*>(gather_table_dev_ptr), gather_table_numel,
        reinterpret_cast<const int64_t*>(head_table_dev_ptr), head_table_numel,
        reinterpret_cast<const int32_t*>(arena_dev_ptr), K, weight_bf16,
        reinterpret_cast<float*>(acc_dev_ptr), acc_rows, hook_type, stream);
}

uint64_t RingEnginePy::head_launches() const {
    return impl_->head_launches.load(std::memory_order_relaxed);
}

void RingEnginePy::set_gather_host_mirror(uint64_t dev_base, uint64_t host_base,
                                          uint64_t row_bytes, uint64_t rows)
{
    if (rows != 0 && (dev_base == 0 || host_base == 0 ||
                      row_bytes < sizeof(int64_t) ||
                      row_bytes % sizeof(int64_t) != 0)) {
        throw std::invalid_argument(
            "gather host mirror needs base pointers and whole int64 rows");
    }
    // Disarm first so a reader never pairs old and new fields.
    impl_->gather_dev_base.store(0, std::memory_order_release);
    impl_->gather_rows = rows;
    impl_->gather_row_bytes = row_bytes;
    impl_->gather_host_base = host_base;
    impl_->gather_dev_base.store(rows ? dev_base : 0, std::memory_order_release);
}

uint64_t RingEnginePy::gather_host_skips() const {
    return impl_->gather_host_skips.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Runtime CUDA-graph node toggling -- thin delegates to ToggleRegistry.  The
// engine adds only the process-global capture flag the producer ops read
// (ring_set_toggle_capture) and the current ATen stream for replay events.
void RingEnginePy::enable_toggle_capture(bool enabled) {
    if (enabled) refuse_on_record_ring(impl_->record_mode, "node-toggle capture");
    impl_->toggle.set_capture(enabled);
    ring_set_toggle_capture(enabled);
}

bool RingEnginePy::toggle_capture_enabled() const {
    return impl_->toggle.capture_enabled();
}

void RingEnginePy::register_capture_node(uint64_t graph, int hook_type,
                                         int layer_no, uint64_t node) {
    impl_->toggle.register_node(graph, hook_type, layer_no, node);
}

void RingEnginePy::note_capture_anomaly() {
    impl_->toggle.note_anomaly();
}

uint64_t RingEnginePy::capture_anomaly_count() const {
    return impl_->toggle.anomaly_count();
}

void RingEnginePy::bind_graph_exec(uint64_t graph, uint64_t exec) {
    impl_->toggle.bind_exec(graph, exec);
}

uint64_t RingEnginePy::toggle_registry_version() const {
    return impl_->toggle.version();
}

void RingEnginePy::set_enabled_hooks(
    const std::vector<std::pair<int,int>>& enabled) {
    impl_->toggle.set_enabled(enabled);
}

int RingEnginePy::apply_toggle() {
    return impl_->toggle.apply_all();
}

bool RingEnginePy::is_hook_enabled(int hook_type, int layer_no) const {
    return impl_->toggle.is_enabled(hook_type, layer_no);
}

std::vector<int> RingEnginePy::effective_enabled_mask(
    const std::vector<std::pair<int,int>>& query) const {
    return impl_->toggle.effective_mask(query);
}

int RingEnginePy::ensure_graph_current(uint64_t graph) {
    return impl_->toggle.ensure_current(graph);
}

int RingEnginePy::record_replay_event(uint64_t graph) {
    return impl_->toggle.record_replay_event(
        graph, at::cuda::getCurrentCUDAStream().stream());
}

void RingEnginePy::set_toggle_pre_apply_sync(bool enabled) {
    impl_->toggle.set_pre_apply_sync(enabled);
}

uint64_t RingEnginePy::toggle_node_count() const {
    return impl_->toggle.node_count();
}

uint64_t RingEnginePy::toggle_node_count_for_graph(uint64_t graph) const {
    return impl_->toggle.node_count_for(graph);
}

uint64_t RingEnginePy::producer_launch_count() const {
    return ring_producer_launch_count();
}

uint64_t RingEnginePy::bound_graph_count() const {
    return impl_->toggle.bound_count();
}

uint64_t RingEnginePy::last_apply_count() const {
    return impl_->toggle.last_apply_count();
}

bool RingEnginePy::toggle_registry_uniform() const {
    return impl_->toggle.uniform();
}

bool RingEnginePy::is_graph_ready(uint64_t graph) const {
    return impl_->toggle.is_ready(graph);
}

bool RingEnginePy::toggle_registry_complete() const {
    return impl_->toggle.complete();
}

void RingEnginePy::clear_toggle_registry() {
    impl_->toggle.clear();
    ring_set_toggle_capture(false);
}

bool RingEnginePy::enable_device_toggle(bool enabled) {
    return impl_->toggle.set_device_mode(enabled);
}

bool RingEnginePy::toggle_device_mode() const {
    return impl_->toggle.device_mode();
}

uint64_t RingEnginePy::toggle_device_node_count() const {
    return impl_->toggle.device_node_count();
}

uint64_t RingEnginePy::toggle_device_errors() const {
    return impl_->toggle.device_errors();
}

int RingEnginePy::upload_graph_exec(uint64_t graph, uint64_t exec) {
    return impl_->toggle.upload_device_graph(graph, exec);
}

void RingEnginePy::_test_force_apply_error(int code) {
    impl_->toggle.force_apply_error(code);
}

bool RingEnginePy::_test_applied_current(uint64_t graph) const {
    return impl_->toggle.applied_current(graph);
}

RingFlushStats RingEnginePy::get_stats() const {
    refuse_on_record_ring(impl_->record_mode, "legacy ring telemetry");
    RingFlushStats st{};
    auto& drain = impl_->engine.drain_thread();
    st.cpu_payload_head           = drain.cpu_payload_head();
    st.cpu_payload_tail_committed = drain.cpu_payload_tail_committed();
    st.cpu_task_head              = drain.cpu_task_head();
    st.cpu_task_tail_committed    = drain.cpu_task_tail_committed();
    st.prepare_ok_calls        = impl_->prepare_ok.load(std::memory_order_relaxed);
    st.prepare_flushed_calls   = impl_->prepare_flushed.load(std::memory_order_relaxed);
    st.prepare_oversized_calls = impl_->prepare_oversized.load(std::memory_order_relaxed);
    const auto sync = impl_->prepare_sync.snapshot();
    st.prepare_sync_calls = sync.calls;
    st.prepare_sync_ns = sync.ns;
    st.prepare_sync_errors = sync.errors;
    const auto flush = impl_->prepare_drain.snapshot();
    st.prepare_drain_calls = flush.calls;
    st.prepare_drain_ns = flush.ns;
    st.prepare_drain_errors = flush.errors;
    const auto toggle = impl_->toggle.replay_wait_stats();
    st.toggle_wait_calls = toggle.calls;
    st.toggle_wait_ns = toggle.ns;
    st.toggle_wait_errors = toggle.errors;
    const auto& pipeline = drain.telemetry();
    const auto staging = pipeline.staging_wait.snapshot();
    st.staging_wait_calls = staging.calls;
    st.staging_wait_ns = staging.ns;
    st.staging_wait_errors = staging.errors;
    st.ready_commit_tasks = pipeline.ready_commit_tasks.load(std::memory_order_relaxed);
    st.ready_commit_us = pipeline.ready_commit_us.load(std::memory_order_relaxed);
    st.ready_commit_invalid = pipeline.ready_commit_invalid.load(std::memory_order_relaxed);
    st.d2h_copy_errors = pipeline.d2h_copy_errors.load(std::memory_order_relaxed);
    st.d2h_sync_errors = pipeline.d2h_sync_errors.load(std::memory_order_relaxed);
    if (const auto* p2p = impl_->engine.p2p_thread()) {
        const auto& copy = p2p->copy_telemetry();
        const auto elapsed = copy.elapsed.snapshot();
        st.pageable_copy_calls = elapsed.calls;
        st.pageable_copy_ns = elapsed.ns;
        st.pageable_copy_bytes = copy.bytes.load(std::memory_order_relaxed);
    }
    return st;
}

bool RingEnginePy::request_flush() {
    // Decided by the configuration, not the current window mode, so the
    // result never depends on timing.  While windows schedule D2H the drain
    // would never see the request.
    if (impl_->engine.recurring_d2h_windows_enabled()) {
        throw std::logic_error(
            "RingEngine.request_flush() is not supported on a ring with "
            "recurring D2H windows; use MonitoringEngine.flush_and_wait() to "
            "flush and wait, or RecordRuntime.set_d2h_window_suspended(True) "
            "to drain without windows");
    }
    return impl_->engine.drain_thread().request_flush();
}

bool RingEnginePy::drain_to_sink_and_wait(uint32_t timeout_ms) {
    refuse_on_record_ring(impl_->record_mode, "legacy delivery barrier");
    cudaStream_t ms = at::cuda::getCurrentCUDAStream().stream();
    if (timeout_ms == 0) {
        // No timeout: wait for the producer stream, the flush and delivery.
        cudaStreamSynchronize(ms);
        return impl_->engine.drain_to_sink_and_wait_until(std::nullopt);
    }
    // A finite timeout bounds the WHOLE barrier: one deadline, taken here,
    // covers producer-stream completion, the flush and the delivery wait.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (!wait_stream_until(ms, deadline)) return false;
    return impl_->engine.drain_to_sink_and_wait_until(deadline);
}

uint64_t RingEnginePy::submit_exceptions() const {
    const auto* p2p = impl_->engine.p2p_thread();
    return p2p ? p2p->submit_exceptions() : 0;
}

std::string RingEnginePy::last_sink_error() const {
    const auto* p2p = impl_->engine.p2p_thread();
    return p2p ? p2p->last_error() : std::string{};
}

void RingEnginePy::set_abort_on_sink_error(bool enabled) {
    auto* p2p = impl_->engine.p2p_thread();
    if (p2p) p2p->set_abort_on_sink_error(enabled);
}

bool RingEnginePy::sink_failed() const {
    const auto* p2p = impl_->engine.p2p_thread();
    return p2p && p2p->sink_failed();
}

uint64_t RingEnginePy::available_capacity() const {
    auto& drain = impl_->engine.drain_thread();
    const uint64_t head = drain.cpu_payload_head();
    return legacy_ring_room(impl_->engine.payload_cap(), head,
                            drain.cpu_payload_tail_committed());
}

uint64_t RingEnginePy::available_task_slots() const {
    auto& drain = impl_->engine.drain_thread();
    const uint64_t head = drain.cpu_task_head();
    return legacy_ring_room(impl_->engine.task_cap(), head,
                            drain.cpu_task_tail_committed());
}

// Per-hook reservation: claim nbytes of payload + 1 task entry for an
// upcoming producer kernel launch.  Caller must have checked
// available_capacity() and available_task_slots() first.  The task check
// is repeated here because producers never read the tails: an entry past
// task_cap silently overwrites an unread slot rather than failing.
// drain.reserve takes mgmt_mu_ internally.
void RingEnginePy::reserve_one(uint64_t nbytes) {
    refuse_on_record_ring(impl_->record_mode, "legacy per-hook reservation");
    auto& drain = impl_->engine.drain_thread();
    if (available_task_slots() == 0) {
        // A failed drain never frees an entry again, and on a legacy ring
        // its flush_and_wait returns at once without raising (the failure
        // went to stderr), so a caller that just flushed lands here.  Name
        // that failure rather than asking for the flush it already made.
        drain.rethrow_drain_failure();
        throw std::logic_error(
            "reserve_one: every task-ring entry is reserved; call "
            "flush_and_wait first. A flush frees only entries a producer "
            "published, so right after one the entries belong to "
            "reservations nothing publishes, such as a step that failed "
            "after prepare_step");
    }
    drain.reserve(ring::align_up(nbytes, ring::PAYLOAD_ALIGN), 1);
}

// Synchronise the current CUDA stream so all queued producer kernels
// finish writing, then force the drain thread to flush all outstanding
// task entries through the consumer pipeline.  Blocking call; the
// Python binding releases the GIL.
void RingEnginePy::flush_and_wait() {
    cudaStream_t ms = at::cuda::getCurrentCUDAStream().stream();
    cudaStreamSynchronize(ms);
    impl_->engine.drain_thread().force_flush_and_wait();
}

bool RingEnginePy::set_d2h_window_suspended(bool suspended, uint64_t timeout_ms) {
    if (!impl_->engine.recurring_d2h_windows_enabled())
        throw std::logic_error("D2H policy switch requires recurring windows");
    if (timeout_ms == 0) throw std::invalid_argument("D2H policy timeout must be positive");
    auto& drain = impl_->engine.drain_thread();
    drain.rethrow_drain_failure();
    drain.rethrow_record_reclaim_failure();
    // A switch requested after a capture failure does nothing (one the drain
    // already took still completes); the failure itself is reported by the
    // runtime under its failure_policy.
    auto& consumer = impl_->engine.record_consumer();
    if (consumer.failed()) return true;
    if (drain.window_suspended() == suspended) return true;
    const auto deadline = record_flush_deadline(timeout_ms);
    // Wait on the progress tensors' device's current stream.  One device
    // query on the common path; the guard switches and restores only on a
    // mismatch.
    const auto device =
        impl_->engine.d2h_window_progress_state().device_packed_progress.device();
    std::optional<c10::cuda::CUDAGuard> device_guard;
    if (c10::cuda::current_device() != device.index())
        device_guard.emplace(device);
    const auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    cudaStreamCaptureStatus capture_status;
    check_flush_cuda(cudaStreamIsCapturing(stream, &capture_status), "cudaStreamIsCapturing");
    if (capture_status != cudaStreamCaptureStatusNone)
        throw std::logic_error("D2H policy switch cannot run inside CUDA graph capture");
    const auto target = drain.cpu_task_head();
    if (!suspended && !wait_for_stream_prefix_until(stream, deadline))
        throw std::runtime_error("D2H resume timed out waiting for producers; do not reuse runtime");
    if (!drain.set_window_suspended_until(suspended, target, deadline)) {
        // The sink did not take the backlog in time: a capture failure, so
        // the runtime's failure_policy decides.  Windows stay suspended.
        consumer.record_failure(std::make_exception_ptr(std::runtime_error(
            "D2H window resume timed out waiting for the record sink")));
        return false;
    }
    return true;
}

bool RingEnginePy::d2h_window_suspended() const {
    return impl_->engine.drain_thread().window_suspended();
}

bool RingEnginePy::define_d2h_window_pattern(
    uint64_t period,
    std::vector<ring::D2HWindowOffset> windows,
    std::optional<uint64_t> initial_counter) {
    // Define on the progress tensors' device's current stream.  One device
    // query on the common path; the guard switches and restores only on a
    // mismatch.
    const auto device =
        impl_->engine.d2h_window_progress_state().device_packed_progress.device();
    std::optional<c10::cuda::CUDAGuard> device_guard;
    if (c10::cuda::current_device() != device.index())
        device_guard.emplace(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    return impl_->engine.define_d2h_window_pattern(
        period, std::move(windows), initial_counter, stream);
}

bool RingEnginePy::recurring_d2h_windows_enabled() const {
    return impl_->engine.recurring_d2h_windows_enabled();
}

at::Tensor RingEnginePy::d2h_window_device_progress_tensor() const {
    return impl_->engine.d2h_window_progress_state().device_packed_progress;
}

at::Tensor RingEnginePy::d2h_window_cpu_visible_progress_tensor() const {
    return impl_->engine.d2h_window_progress_state().cpu_visible_packed_progress;
}

uint8_t RingEnginePy::d2h_window_progress_kind() const {
    if (!impl_->engine.recurring_d2h_windows_enabled()) {
        throw std::logic_error("recurring D2H windows are not enabled");
    }
    return static_cast<uint8_t>(impl_->engine.d2h_window_progress_kind());
}

ring::D2HWindowRuntimeSnapshot
RingEnginePy::d2h_window_runtime_snapshot() const {
    return impl_->engine.d2h_window_runtime_snapshot();
}

}  // namespace ring_py
