// CUDA integration tests for producer -> drain -> pinned-staging delivery.

#include "ring/drain_thread.h"
#include "ring/p2p_thread.h"
#include "ring/d2h_window_marker.h"
#include "ring/d2h_window_mode.h"
#include "ring/d2h_window_progress.h"
#include "ring/d2h_window_subsystem.h"
#include "ring/pinned_staging.h"
#include "ring/producer.cuh"
#include "ring/recurring_d2h_grant_controller.h"
#include "ring/ring_alloc.h"
#include "ring/ring_engine.h"
#include "ring/ring_engine_py.h"
#include "ring/record_sink.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

class TrackingRecordSink final : public ring::RecordSink {
public:
    void submit(ring::RecordEnvelope) override { ++submissions; }

    bool flush_and_wait(Duration timeout) override {
        observed_timeout = timeout;
        ++flushes;
        return true;
    }

    void rethrow_if_failed() const override { ++failure_checks; }

    std::atomic<int> submissions{0};
    std::atomic<int> flushes{0};
    mutable std::atomic<int> failure_checks{0};
    Duration observed_timeout{0};
};

class UnusedDrainPause final : public ring::DrainPauseControl {
public:
    ring::DrainPauseToken pause_after_flush_and_wait() override {
        return ring::DrainPauseToken{1};
    }

    void resume(ring::DrainPauseToken) override {}
};

// RingEnginePy's diagnostic hooks are irrelevant to this focused native
// executable; the extension supplies their real definitions.
void ring_diag_reset_host_counters() {}
void ring_diag_print_host_counters() {}
void ring_set_toggle_capture(bool) {}
// The producer-launch counter lives with the producer ops in
// ring_torch_op.cpp, which this executable does not link.
uint64_t ring_producer_launch_count() { return 0; }

#define CUDA_CHECK(expr)                                                    \
    do {                                                                    \
        cudaError_t error_ = (expr);                                        \
        if (error_ != cudaSuccess) {                                        \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",             \
                         __FILE__, __LINE__, cudaGetErrorString(error_));    \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

#define EXPECT(condition)                                                   \
    do {                                                                    \
        if (!(condition)) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n",                      \
                         __FILE__, __LINE__, #condition);                    \
            ++g_fail;                                                       \
        } else {                                                            \
            ++g_pass;                                                       \
        }                                                                   \
    } while (0)

static void banner(const char* name) {
    std::printf("[ TEST ] %s\n", name);
}

static ring::RingConfig make_config(uint64_t capacity = 4096) {
    ring::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = capacity;
    cfg.pinned_staging_bytes = capacity;
    cfg.drain_poll_timeout_us = 100;
    cfg.drain_flush.task_ratio = 0.0f;
    cfg.drain_flush.payload_ratio = 0.0f;
    cfg.drain_flush.entry_threshold = 0;
    cfg.drain_flush.byte_threshold = 0;
    cfg.drain_flush.timeout_us = 0;
    return cfg;
}

static std::vector<uint8_t> pattern(uint64_t size, uint8_t seed) {
    std::vector<uint8_t> result(size);
    for (uint64_t i = 0; i < size; ++i) {
        result[i] = static_cast<uint8_t>(seed + i * 29);
    }
    return result;
}

static uint8_t* upload(const std::vector<uint8_t>& source,
                       cudaStream_t stream) {
    if (source.empty()) {
        return nullptr;
    }
    uint8_t* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, source.size()));
    CUDA_CHECK(cudaMemcpyAsync(device, source.data(), source.size(),
                               cudaMemcpyHostToDevice, stream));
    return device;
}

static std::vector<uint8_t> task_bytes(const ring::DrainTask& task) {
    std::vector<uint8_t> result(task.tensor_total_bytes);
    if (task.data_len1 > 0) {
        std::memcpy(result.data(), task.data_ptr1, task.data_len1);
    }
    if (task.data_len2 > 0) {
        std::memcpy(result.data() + task.data_len1,
                    task.data_ptr2, task.data_len2);
    }
    return result;
}

class DrainHarness {
public:
    explicit DrainHarness(
        const ring::RingConfig& config,
        ring::D2HGrantController* grant_controller = nullptr,
        ring::D2HWindowModeController* mode_controller = nullptr,
        std::function<void()> capacity_flush_callback = {})
        : cfg(config), allocated(cfg) {
        allocated.init();
        staging.init(cfg.effective_staging_bytes());
        drain = std::make_unique<ring::DrainThread>(
            allocated.state(), staging, cfg, grant_controller, mode_controller,
            std::move(capacity_flush_callback));
        CUDA_CHECK(cudaStreamCreate(&stream));
        drain->start();
    }

    ~DrainHarness() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        drain->stop();
        drain->signal_p2p_stop();
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    DrainHarness(const DrainHarness&) = delete;
    DrainHarness& operator=(const DrainHarness&) = delete;

    ring::DrainTask flush_one() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        drain->force_flush_and_wait();
        const uint64_t count = drain->wait_for_tasks();
        EXPECT(count == 1);
        std::vector<ring::DrainTask> tasks;
        drain->pop_tasks(count, tasks);
        EXPECT(tasks.size() == 1);
        return std::move(tasks.front());
    }

    void release(const ring::DrainTask& task) {
        drain->notify_staging_freed_bytes(task.alloc_bytes);
    }

    ring::RingConfig cfg;
    ring::AllocatedRing allocated;
    ring::PinnedStaging staging;
    std::unique_ptr<ring::DrainThread> drain;
    cudaStream_t stream{};
};

class OneAdmissionController final : public ring::D2HGrantController {
public:
    explicit OneAdmissionController(uint64_t byte_limit)
        : byte_limit_(byte_limit) {}

    std::optional<ring::D2HWindowAdmission> poll(
        ring::D2HWindowAvailability availability) override {
        ++polls;
        if (!enabled || committed ||
            !availability.first_record_bytes.has_value()) {
            return std::nullopt;
        }
        ring::D2HWindowGrantDecision decision;
        decision.byte_limit = byte_limit_;
        decision.full_grant_bytes = availability.full_grant_bytes;
        return ring::D2HWindowAdmission{
            1, ring::D2HWindowOccurrence{0, 0, 0, 1000000}, decision};
    }

    bool commit(
        const ring::D2HWindowAdmission&,
        uint64_t actual_bytes) override {
        ++commits;
        if (committed || actual_bytes > byte_limit_) return false;
        committed = true;
        committed_bytes = actual_bytes;
        return true;
    }

    void complete(
        const ring::D2HWindowAdmission&,
        uint64_t actual_bytes) override {
        ++completions;
        completed_bytes = actual_bytes;
    }

    void note_observation_gap() noexcept override { ++observation_gaps; }

    bool enabled{true};
    bool committed{false};
    uint64_t committed_bytes{0};
    uint64_t completed_bytes{0};
    std::atomic<uint64_t> polls{0};
    std::atomic<uint64_t> commits{0};
    std::atomic<uint64_t> completions{0};
    std::atomic<uint64_t> observation_gaps{0};

private:
    uint64_t byte_limit_{0};
};

static void test_ring_geometry_requires_payload_alignment() {
    banner("payload and staging rings enforce transport alignment");

    bool payload_rejected = false;
    try {
        ring::AllocatedRing invalid(make_config(255));
    } catch (const std::invalid_argument&) {
        payload_rejected = true;
    }
    EXPECT(payload_rejected);

    bool staging_rejected = false;
    try {
        ring::PinnedStaging invalid;
        invalid.init(255);
    } catch (const std::invalid_argument&) {
        staging_rejected = true;
    }
    EXPECT(staging_rejected);

    ring::AllocatedRing payload(make_config());
    ring::PinnedStaging staging;
    staging.init(make_config().effective_staging_bytes());
    EXPECT(reinterpret_cast<uintptr_t>(payload.state().payload_buf) %
               ring::PAYLOAD_ALIGN == 0);
    EXPECT(payload.state().payload_cap % ring::PAYLOAD_ALIGN == 0);
    EXPECT(reinterpret_cast<uintptr_t>(staging.base()) % ring::PAYLOAD_ALIGN ==
           0);
    EXPECT(staging.capacity() % ring::PAYLOAD_ALIGN == 0);
}

static ring_py::RingConfig make_py_config() {
    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    return cfg;
}

static void test_native_reservation_uses_transport_alignment() {
    banner("native reservation accepts only aligned step totals");
    // A legacy ring: prepare_step and reserve_one are its reservations, and
    // a record ring refuses both (next test).
    ring_py::RingEnginePy engine(make_py_config(), ring_py::SubmitFn{});
    engine.init();

    bool rejected = false;
    try {
        (void)engine.prepare_step(17, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    EXPECT(rejected);

    const uint64_t before = engine.available_capacity();
    engine.reserve_one(17);
    EXPECT(before - engine.available_capacity() == 32);
}

static void test_reserve_one_refuses_without_a_free_task_slot() {
    banner("reserve_one refuses once every task entry is reserved");
    // Producers never read the tails, so a reservation past task_cap would
    // publish over an unread READY word. Payload room is plentiful here:
    // the task ring is the only limit, as for a STEP_OVERSIZED step whose
    // hook count exceeds task_ring_entries.
    ring_py::RingEnginePy engine(make_py_config(), ring_py::SubmitFn{});
    engine.init();
    const uint64_t task_cap = engine.task_cap();
    EXPECT(engine.available_task_slots() == task_cap);
    for (uint64_t i = 0; i < task_cap; ++i) {
        engine.reserve_one(16);
    }
    EXPECT(engine.available_task_slots() == 0);

    const uint64_t bytes = engine.available_capacity();
    EXPECT(bytes >= 16);
    bool refused = false;
    try {
        engine.reserve_one(16);
    } catch (const std::logic_error& error) {
        refused = std::strstr(error.what(), "task-ring entry") != nullptr;
    }
    EXPECT(refused);
    EXPECT(engine.available_task_slots() == 0);
    EXPECT(engine.available_capacity() == bytes);
}

// A step that fails after prepare_step reserved it (HF's driver swallows the
// error on the legacy ring) leaves a reservation no producer publishes, and
// a flush frees only published entries. prepare_step's flushed path then
// reserves on top of it without checking again, so the CPU accounting can
// hold more than the ring. The free counts must read 0 there, not wrap to
// ~2^64: a wrapped count admits every reservation, the eager safety net
// stops flushing, and producers publish over unread slots.
static void test_ring_room_saturates_past_capacity() {
    banner("free task entries and bytes read 0 once reservations pass the ring");
    ring_py::RingConfig cfg = make_py_config();
    cfg.task_ring_entries = 2;
    ring_py::RingEnginePy engine(cfg, ring_py::SubmitFn{});
    engine.init();
    engine.start();
    const uint64_t payload_cap = engine.payload_cap();

    // Two failed steps: the first takes the whole ring, the second flushes
    // (freeing nothing) and reserves on top.
    EXPECT(engine.prepare_step(payload_cap, 2) ==
           ring_py::RingEnginePy::STEP_RING_OK);
    EXPECT(engine.prepare_step(16, 1) ==
           ring_py::RingEnginePy::STEP_RING_FLUSHED);
    EXPECT(engine.available_task_slots() == 0);
    EXPECT(engine.available_capacity() == 0);

    bool refused = false;
    try {
        engine.reserve_one(16);
    } catch (const std::logic_error& error) {
        refused = std::strstr(error.what(), "task-ring entry") != nullptr;
    }
    EXPECT(refused);
    // Not the fast path: by its own accounting the ring has no room.
    EXPECT(engine.prepare_step(16, 1) ==
           ring_py::RingEnginePy::STEP_RING_FLUSHED);
    EXPECT(engine.available_task_slots() == 0);
    EXPECT(engine.available_capacity() == 0);
    engine.stop();
}

// A step that fires more hooks than the task ring has entries gets
// STEP_OVERSIZED, and every hook goes through HookPoint.forward's eager
// safety net: reserve without a flush only while the bytes AND a task entry
// are free, otherwise flush_and_wait first. The task ring wraps several
// times inside the one step, so each payload must still reach the consumer
// byte for byte and paired with its own TensorMeta. Row counts differ per
// hook, so a payload paired with its neighbour's meta fails the shape check
// in the consumer and goes undelivered.
static void check_eager_delivery_past_the_task_ring(uint32_t task_slots) {
    constexpr int hooks = 9;
    constexpr int64_t cols = 24;  // not a multiple of PAYLOAD_ALIGN
    ring_py::RingConfig cfg = make_py_config();
    cfg.task_ring_entries = task_slots;

    struct Delivery {
        std::string act_name;
        int32_t layer_no;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::mutex delivered_mu;
    std::vector<Delivery> delivered;
    ring_py::RingEnginePy engine(
        cfg,
        [&](const std::string&, int32_t, const std::string&,
            const std::string& act_name, int32_t layer_no, int32_t, int32_t,
            at::Tensor slice, int64_t, ring_py::CaptureLease) {
            const uint8_t* data = slice.data_ptr<uint8_t>();
            Delivery delivery{act_name, layer_no, slice.sizes().vec(),
                              std::vector<uint8_t>(data, data + slice.nbytes())};
            std::lock_guard<std::mutex> lock(delivered_mu);
            delivered.push_back(std::move(delivery));
        });
    engine.init();
    engine.start();

    std::vector<std::vector<uint8_t>> sources;
    std::vector<uint8_t*> devices;
    std::vector<ring_py::TensorMeta> metas;
    uint64_t step_bytes = 0;
    for (int hook = 0; hook < hooks; ++hook) {
        const int64_t rows = 1 + hook % 3;
        sources.push_back(pattern(static_cast<uint64_t>(rows * cols),
                                  static_cast<uint8_t>(17 * hook + task_slots)));
        uint8_t* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, sources.back().size()));
        CUDA_CHECK(cudaMemcpy(device, sources.back().data(),
                              sources.back().size(), cudaMemcpyHostToDevice));
        devices.push_back(device);
        ring_py::TensorMeta meta;
        meta.hook_type = ring_py::HOOK_TYPE_RESID_PRE;
        meta.layer_no = hook;
        meta.shape = {1, rows, cols};
        meta.dtype = static_cast<int>(at::kByte);
        meta.last_in_step = hook == hooks - 1;
        metas.push_back(std::move(meta));
        step_bytes += ring::align_up(sources.back().size(), ring::PAYLOAD_ALIGN);
    }
    auto* context = new ring_py::StepContext();
    context->model_id = "model";
    context->requests.push_back({"request", 0, 4, 0, 0});
    engine.push_step(context, metas);

    EXPECT(engine.prepare_step(step_bytes, hooks) ==
           ring_py::RingEnginePy::STEP_OVERSIZED);
    const uint64_t effective_cap =
        std::min(engine.payload_cap(), engine.staging_cap());
    uint64_t most_outstanding = 0;
    bool refused = false;
    for (int hook = 0; hook < hooks; ++hook) {
        const uint64_t nbytes = sources[hook].size();
        const uint64_t transport_bytes =
            ring::align_up(nbytes, ring::PAYLOAD_ALIGN);
        try {
            if (transport_bytes > std::min(engine.available_capacity(),
                                           effective_cap) ||
                engine.available_task_slots() == 0) {
                engine.flush_and_wait();
            }
            engine.reserve_one(nbytes);
        } catch (const std::logic_error&) {
            refused = true;
            break;
        }
        most_outstanding = std::max(
            most_outstanding,
            engine.task_cap() - engine.available_task_slots());
        engine.hook_no_notify(reinterpret_cast<uint64_t>(devices[hook]),
                              nbytes, ring_py::HOOK_TYPE_RESID_PRE, 0);
    }
    engine.flush_and_wait();
    EXPECT(!refused);
    EXPECT(most_outstanding <= task_slots);
    EXPECT(engine.available_task_slots() == task_slots);
    EXPECT(engine.available_capacity() == engine.payload_cap());
    // stop() lets the consumer finish every task already drained.
    engine.stop();

    EXPECT(delivered.size() == static_cast<size_t>(hooks));
    for (size_t hook = 0; hook < delivered.size() && hook < sources.size();
         ++hook) {
        const Delivery& delivery = delivered[hook];
        const int64_t rows = 1 + static_cast<int64_t>(hook) % 3;
        EXPECT(delivery.layer_no == static_cast<int32_t>(hook));
        EXPECT(delivery.act_name == "blocks.hook_resid_pre");
        EXPECT((delivery.shape == std::vector<int64_t>{rows, cols}));
        EXPECT(delivery.bytes == sources[hook]);
    }
    for (uint8_t* device : devices) {
        CUDA_CHECK(cudaFree(device));
    }
}

static void test_eager_safety_net_delivers_past_the_task_ring() {
    banner("eager safety net delivers nine hooks through 1, 2 and 4 task slots");
    for (uint32_t task_slots : {1u, 2u, 4u}) {
        check_eager_delivery_past_the_task_ring(task_slots);
    }
}

template <typename Fn>
static bool refuses_as_legacy_on_record_ring(Fn&& call) {
    try {
        call();
    } catch (const std::logic_error& error) {
        return std::strstr(error.what(), "record ring") != nullptr;
    }
    return false;
}

static void test_record_ring_refuses_every_legacy_producer_entry() {
    banner("record ring refuses legacy reservations, producers and CPU submits");
    ring_py::RingEnginePy engine(
        make_py_config(), std::shared_ptr<ring::RecordSink>{});
    engine.init();
    const uint64_t capacity = engine.available_capacity();

    // A legacy reservation would advance the CPU heads with no record
    // publication behind it: the space is never reclaimed, and every later
    // reserve_record's reclaim sequence is off by the phantom task count.
    EXPECT(refuses_as_legacy_on_record_ring(
        [&] { (void)engine.prepare_step(32, 1); }));
    EXPECT(refuses_as_legacy_on_record_ring([&] { engine.reserve_one(32); }));
    EXPECT(engine.available_capacity() == capacity);

    // A legacy producer publishes a payload with no record descriptor; the
    // record consumer pairs it with the NEXT record's descriptor, or fails
    // the ring when none is queued. Real device buffers, so that a missing
    // guard shows up as a failed EXPECT rather than a faulting launch.
    uint8_t* source = nullptr;
    int64_t* counts = nullptr;
    CUDA_CHECK(cudaMalloc(&source, 32));
    CUDA_CHECK(cudaMalloc(&counts, 2 * sizeof(int64_t)));
    const int64_t host_counts[2] = {1, 1};
    CUDA_CHECK(cudaMemcpy(counts, host_counts, sizeof(host_counts),
                          cudaMemcpyHostToDevice));
    const auto src = reinterpret_cast<uint64_t>(source);
    const auto cnt = reinterpret_cast<uint64_t>(counts);
    EXPECT(refuses_as_legacy_on_record_ring(
        [&] { engine.hook_no_notify(src, 32, 0, 0); }));
    EXPECT(refuses_as_legacy_on_record_ring(
        [&] { engine.hook_no_notify_prefix(src, 32, cnt, 16, 0, 0); }));
    EXPECT(refuses_as_legacy_on_record_ring(
        [&] { engine.hook_no_notify_chunked(src, 32, cnt, 2, 0, 0); }));
    EXPECT(refuses_as_legacy_on_record_ring([&] {
        engine.submit_cpu_direct(at::zeros({32}, at::kByte), 32);
    }));
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT(engine.available_capacity() == capacity);
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaFree(source));
}

static void test_delivery_barrier_returns_once_the_consumer_thread_exits() {
    banner("delivery barrier returns when the consumer thread has exited");
    DrainHarness harness(make_config());
    ring_py::TensorMetaFifo fifo;
    ring::P2PThread p2p(*harness.drain, fifo, harness.cfg, ring::SubmitFn{});
    p2p.start();
    harness.drain->stop();
    harness.drain->signal_p2p_stop();     // the consumer loop exits
    // An unbounded wait for a task that will never be processed must not
    // hang: a watchdog fails the test instead of the whole suite stalling.
    auto verdict = std::make_shared<std::promise<bool>>();
    auto result = verdict->get_future();
    std::thread([&p2p, verdict] {
        verdict->set_value(p2p.wait_until_processed(1, 0));
    }).detach();
    if (result.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        std::fprintf(stderr, "FAIL: wait_until_processed hung after thread exit\n");
        std::_Exit(1);
    }
    EXPECT(result.get() == false);
    EXPECT(p2p.wait_until_processed(0, 0) == true);
    EXPECT(p2p.wait_until_processed(1, 50) == false);
    p2p.stop();
}

static void test_static_force_flush() {
    banner("static producer drains exact data");
    DrainHarness harness(make_config());
    const std::vector<uint8_t> source = pattern(333, 7);
    uint8_t* device = upload(source, harness.stream);

    const uint64_t reserved = ring::align_up(source.size(), ring::PAYLOAD_ALIGN);
    harness.drain->reserve(reserved, 1);
    ring::launch_producer_static(harness.allocated.state(), device,
                                 source.size(), 0, harness.stream);
    ring::DrainTask task = harness.flush_one();

    EXPECT(task.tensor_total_bytes == source.size());
    EXPECT(task.alloc_bytes == reserved);
    EXPECT(task.data_len1 + task.data_len2 == source.size());
    EXPECT(task_bytes(task) == source);
    EXPECT(harness.drain->cpu_task_head() == 1);
    EXPECT(harness.drain->cpu_task_tail_committed() == 1);
    EXPECT(harness.drain->cpu_payload_head() == reserved);
    EXPECT(harness.drain->cpu_payload_tail_committed() == reserved);

    harness.release(task);
    CUDA_CHECK(cudaFree(device));
}

static void test_prefix_force_flush() {
    banner("prefix producer drains selected rows");
    DrainHarness harness(make_config());
    constexpr uint64_t row_bytes = 32;
    const std::vector<uint8_t> source = pattern(8 * row_bytes, 23);
    uint8_t* device = upload(source, harness.stream);
    int64_t row_count = 3;
    int64_t* device_count = nullptr;
    CUDA_CHECK(cudaMalloc(&device_count, sizeof(row_count)));
    CUDA_CHECK(cudaMemcpyAsync(device_count, &row_count, sizeof(row_count),
                               cudaMemcpyHostToDevice, harness.stream));

    constexpr uint64_t actual = 3 * row_bytes;
    harness.drain->reserve(actual, 1);
    ring::launch_producer_prefix(harness.allocated.state(), device,
                                 source.size(), device_count, row_bytes, 0,
                                 harness.stream);
    ring::DrainTask task = harness.flush_one();

    std::vector<uint8_t> expected(source.begin(), source.begin() + actual);
    EXPECT(task.tensor_total_bytes == actual);
    EXPECT(task.alloc_bytes == actual);
    EXPECT(task_bytes(task) == expected);
    EXPECT(harness.drain->cpu_payload_tail_committed() == actual);

    harness.release(task);
    CUDA_CHECK(cudaFree(device_count));
    CUDA_CHECK(cudaFree(device));
}

static void test_chunked_short_then_static_preserves_payload_offset() {
    banner("short chunked producer preserves the next payload offset");
    DrainHarness harness(make_config());

    constexpr uint32_t chunks = 4;
    constexpr uint64_t chunk_bytes = 64;
    const std::vector<uint8_t> chunked_source =
        pattern(chunks * chunk_bytes, 41);
    const std::vector<int64_t> selected = {16, 32, 0, 8};
    std::vector<uint8_t> chunked_expected;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const auto begin = chunked_source.begin() + chunk * chunk_bytes;
        chunked_expected.insert(
            chunked_expected.end(), begin, begin + selected[chunk]);
    }

    uint8_t* chunked_device = upload(chunked_source, harness.stream);
    int64_t* selected_device = nullptr;
    CUDA_CHECK(cudaMalloc(&selected_device,
                          selected.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMemcpyAsync(selected_device, selected.data(),
                               selected.size() * sizeof(int64_t),
                               cudaMemcpyHostToDevice, harness.stream));

    harness.drain->reserve(
        ring::align_up(chunked_source.size(), ring::PAYLOAD_ALIGN), 1);
    ring::launch_producer_chunked(
        harness.allocated.state(), chunked_device, chunked_source.size(),
        selected_device, chunks, 0, harness.stream);
    ring::DrainTask first = harness.flush_one();
    EXPECT(task_bytes(first) == chunked_expected);
    harness.release(first);

    const std::vector<uint8_t> static_source = pattern(64, 173);
    uint8_t* static_device = upload(static_source, harness.stream);
    harness.drain->reserve(
        ring::align_up(static_source.size(), ring::PAYLOAD_ALIGN), 1);
    ring::launch_producer_static(
        harness.allocated.state(), static_device, static_source.size(), 0,
        harness.stream);
    ring::DrainTask second = harness.flush_one();
    EXPECT(task_bytes(second) == static_source);
    harness.release(second);

    CUDA_CHECK(cudaFree(static_device));
    CUDA_CHECK(cudaFree(selected_device));
    CUDA_CHECK(cudaFree(chunked_device));
}

static void test_repeated_wrap_delivery() {
    banner("repeated flushes preserve data across GPU and staging wraps");
    constexpr uint64_t capacity = 256;
    constexpr uint64_t bytes_per_tensor = 80;
    DrainHarness harness(make_config(capacity));

    for (uint64_t sequence = 0; sequence < 4; ++sequence) {
        const std::vector<uint8_t> source =
            pattern(bytes_per_tensor, static_cast<uint8_t>(50 + sequence));
        uint8_t* device = upload(source, harness.stream);
        harness.drain->reserve(bytes_per_tensor, 1);
        ring::launch_producer_static(harness.allocated.state(), device,
                                     source.size(), 0, harness.stream);
        ring::DrainTask task = harness.flush_one();

        EXPECT(task.tensor_total_bytes == bytes_per_tensor);
        EXPECT(task_bytes(task) == source);
        if (sequence == 3) {
            EXPECT(task.data_len1 == 16);
            EXPECT(task.data_len2 == 64);
        }
        harness.release(task);
        CUDA_CHECK(cudaFree(device));
    }

    EXPECT(*harness.allocated.state().task_head == 4);
    EXPECT(*harness.allocated.state().payload_head == 320);
    EXPECT(harness.drain->cpu_task_tail_committed() == 4);
    EXPECT(harness.drain->cpu_payload_tail_committed() == 320);
    EXPECT(harness.staging.head() == 320);
    EXPECT(harness.staging.tail() == 320);
}

static void test_zero_byte_delivery() {
    banner("zero-byte tensor still publishes one task");
    DrainHarness harness(make_config());
    harness.drain->reserve(0, 1);
    ring::launch_producer_static(harness.allocated.state(), nullptr, 0, 0,
                                 harness.stream);
    ring::DrainTask task = harness.flush_one();

    EXPECT(task.tensor_total_bytes == 0);
    EXPECT(task.alloc_bytes == 0);
    EXPECT(task.data_ptr1 == nullptr);
    EXPECT(task.data_len1 == 0);
    EXPECT(task.data_ptr2 == nullptr);
    EXPECT(task.data_len2 == 0);
    EXPECT(harness.drain->cpu_task_tail_committed() == 1);
    EXPECT(harness.drain->cpu_payload_tail_committed() == 0);
    harness.release(task);
}

static void test_zero_byte_record_reclaims_full_upper_bound() {
    banner("zero-byte record reclaims its full upper-bound reservation");
    DrainHarness harness(make_config());
    constexpr uint64_t upper = 256;
    constexpr uint64_t row_bytes = 32;
    const std::vector<uint8_t> source = pattern(upper, 101);
    uint8_t* device = upload(source, harness.stream);
    int64_t row_count = 0;
    int64_t* device_count = nullptr;
    CUDA_CHECK(cudaMalloc(&device_count, sizeof(row_count)));
    CUDA_CHECK(cudaMemcpyAsync(device_count, &row_count, sizeof(row_count),
                               cudaMemcpyHostToDevice, harness.stream));

    harness.drain->reserve_record({{upper, true}});
    ring::launch_record_producer_prefix(
        harness.allocated.state(), device, source.size(), device_count,
        row_bytes, nullptr, 0, harness.stream);
    ring::DrainTask task = harness.flush_one();

    EXPECT(task.tensor_total_bytes == 0);
    EXPECT(task.alloc_bytes == 0);
    harness.drain->apply_pending_record_reclaims();
    EXPECT(harness.drain->cpu_payload_head() == 0);
    EXPECT(harness.drain->cpu_payload_tail_committed() == 0);
    harness.drain->rethrow_record_reclaim_failure();

    harness.release(task);
    CUDA_CHECK(cudaFree(device_count));
    CUDA_CHECK(cudaFree(device));
}

static void test_cpu_direct_does_not_touch_ring_accounting() {
    banner("CPU-direct carries real bytes without a ring allocation");
    DrainHarness harness(make_config());
    constexpr uint64_t actual_bytes = 17;
    at::Tensor tensor = at::empty(
        {static_cast<int64_t>(actual_bytes)},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));

    const uint64_t payload_head_before = harness.drain->cpu_payload_head();
    const uint64_t payload_tail_before =
        harness.drain->cpu_payload_tail_committed();
    harness.drain->submit_cpu_direct(tensor, actual_bytes);

    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    if (!tasks.empty()) {
        EXPECT(tasks.front().tensor_total_bytes == actual_bytes);
        EXPECT(tasks.front().alloc_bytes == 0);
        EXPECT(tasks.front().cpu_paged_tensor.defined());
    }
    EXPECT(harness.drain->cpu_payload_head() == payload_head_before);
    EXPECT(harness.drain->cpu_payload_tail_committed() == payload_tail_before);
    EXPECT(harness.staging.head() == 0);
    EXPECT(harness.staging.tail() == 0);
}

static void test_record_reservation_reclaims_per_entry() {
    banner("record reservation reclaims each possibly-short task independently");
    DrainHarness harness(make_config());

    constexpr uint64_t row_bytes = 32;
    const std::vector<uint8_t> dynamic_source = pattern(256, 111);
    const std::vector<uint8_t> fixed_source = pattern(64, 137);
    uint8_t* dynamic_device = upload(dynamic_source, harness.stream);
    uint8_t* fixed_device = upload(fixed_source, harness.stream);
    int64_t row_count = 1;
    int64_t* device_count = nullptr;
    CUDA_CHECK(cudaMalloc(&device_count, sizeof(row_count)));
    CUDA_CHECK(cudaMemcpyAsync(device_count, &row_count, sizeof(row_count),
                               cudaMemcpyHostToDevice, harness.stream));

    const uint64_t dynamic_upper =
        ring::align_up(dynamic_source.size(), ring::PAYLOAD_ALIGN);
    const uint64_t fixed_bytes =
        ring::align_up(fixed_source.size(), ring::PAYLOAD_ALIGN);
    const uint64_t upper = dynamic_upper + fixed_bytes;
    harness.drain->reserve_record({
        {dynamic_upper, true},
        {fixed_bytes, false},
    });

    ring::launch_record_producer_prefix(
        harness.allocated.state(), dynamic_device, dynamic_source.size(),
        device_count, row_bytes, nullptr, 0, harness.stream);
    ring::DrainTask first = harness.flush_one();
    EXPECT(first.tensor_total_bytes == row_bytes);
    EXPECT(harness.drain->cpu_payload_head() == upper);
    EXPECT(harness.drain->pending_record_reclaims() == 0);
    harness.drain->apply_pending_record_reclaims();
    const uint64_t actual_aligned =
        ring::align_up(row_bytes, ring::PAYLOAD_ALIGN) + fixed_bytes;
    EXPECT(harness.drain->cpu_payload_head() == actual_aligned);
    harness.release(first);

    ring::launch_record_producer_static(
        harness.allocated.state(), fixed_device, fixed_source.size(),
        nullptr, 0, harness.stream);
    ring::DrainTask second = harness.flush_one();
    EXPECT(second.tensor_total_bytes == fixed_source.size());
    EXPECT(harness.drain->pending_record_reclaims() == 0);
    EXPECT(harness.drain->cpu_payload_head() == actual_aligned);
    EXPECT(harness.drain->cpu_payload_tail_committed() == actual_aligned);
    harness.drain->rethrow_record_reclaim_failure();
    harness.release(second);

    CUDA_CHECK(cudaFree(device_count));
    CUDA_CHECK(cudaFree(fixed_device));
    CUDA_CHECK(cudaFree(dynamic_device));
}

static void test_timed_drain_flush_uses_request_generations() {
    banner("timed drain flush does not reuse another request generation");
    ring::RingConfig cfg = make_config(512);
    cfg.pinned_staging_bytes = 256;
    DrainHarness harness(cfg);

    const std::vector<uint8_t> first_source = pattern(256, 191);
    uint8_t* first_device = upload(first_source, harness.stream);
    harness.drain->reserve(first_source.size(), 1);
    ring::launch_producer_static(
        harness.allocated.state(), first_device, first_source.size(), 0,
        harness.stream);
    ring::DrainTask first = harness.flush_one();

    // Keep the first task's staging allocation outstanding so the next flush
    // generation has a deterministic wait point inside the drain worker.
    const std::vector<uint8_t> second_source = pattern(64, 211);
    uint8_t* second_device = upload(second_source, harness.stream);
    harness.drain->reserve(second_source.size(), 1);
    ring::launch_producer_static(
        harness.allocated.state(), second_device, second_source.size(), 0,
        harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));

    const bool blocked_generation_completed =
        harness.drain->force_flush_and_wait_until(
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(25));
    EXPECT(!blocked_generation_completed);

    harness.release(first);
    bool next_generation_completed =
        harness.drain->force_flush_and_wait_until(
            std::chrono::steady_clock::now() + std::chrono::seconds(2));
    EXPECT(next_generation_completed);
    if (!next_generation_completed) {
        harness.drain->force_flush_and_wait();
    }

    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    if (!tasks.empty()) {
        EXPECT(task_bytes(tasks.front()) == second_source);
        harness.release(tasks.front());
    }

    CUDA_CHECK(cudaFree(second_device));
    CUDA_CHECK(cudaFree(first_device));
}

struct BlockingCallbackState {
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
};

static void CUDART_CB blocking_host_callback(void* data) {
    auto* state = static_cast<BlockingCallbackState*>(data);
    state->entered.store(true, std::memory_order_release);
    while (!state->release.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

static void test_drain_worker_binds_owner_device() {
    banner("drain worker binds the ring owner device");

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        std::printf("[ SKIP ] requires two CUDA devices\n");
        return;
    }

    int original_device = 0;
    CUDA_CHECK(cudaGetDevice(&original_device));

    BlockingCallbackState callback;
    cudaStream_t blocked_stream{};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&blocked_stream,
                                         cudaStreamNonBlocking));
    CUDA_CHECK(cudaLaunchHostFunc(blocked_stream, blocking_host_callback,
                                  &callback));

    const auto callback_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!callback.entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < callback_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool callback_entered =
        callback.entered.load(std::memory_order_acquire);
    EXPECT(callback_entered);

    bool stopped_without_waiting_for_device_zero = false;
    if (callback_entered) {
        CUDA_CHECK(cudaSetDevice(1));
        ring::RingConfig cfg = make_config();
        ring::AllocatedRing allocated(cfg);
        allocated.init();
        ring::PinnedStaging staging;
        staging.init(cfg.effective_staging_bytes());
        auto drain = std::make_unique<ring::DrainThread>(
            allocated.state(), staging, cfg);

        CUDA_CHECK(cudaSetDevice(0));
        drain->start();
        auto stopped = std::async(std::launch::async, [&drain] {
            drain->stop();
        });
        stopped_without_waiting_for_device_zero =
            stopped.wait_for(std::chrono::seconds(2)) ==
            std::future_status::ready;

        callback.release.store(true, std::memory_order_release);
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(blocked_stream));
        stopped.get();

        CUDA_CHECK(cudaSetDevice(1));
        drain.reset();
    } else {
        callback.release.store(true, std::memory_order_release);
        CUDA_CHECK(cudaStreamSynchronize(blocked_stream));
    }

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamDestroy(blocked_stream));
    CUDA_CHECK(cudaSetDevice(original_device));
    EXPECT(stopped_without_waiting_for_device_zero);
}

static void test_record_flush_bounds_current_stream_prefix_wait() {
    banner("record flush bounds its exact current-stream prefix wait");

    const c10::cuda::CUDAStream test_stream =
        c10::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard stream_guard(test_stream);

    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    ring_py::RingEnginePy engine(
        cfg, std::shared_ptr<ring::RecordSink>{});
    engine.init();
    engine.start();

    BlockingCallbackState callback;
    cudaStream_t stream = test_stream.stream();
    CUDA_CHECK(cudaLaunchHostFunc(stream, blocking_host_callback, &callback));

    const auto callback_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!callback.entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < callback_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool callback_entered =
        callback.entered.load(std::memory_order_acquire);
    EXPECT(callback_entered);

    bool completed = true;
    bool threw = false;
    std::chrono::steady_clock::duration elapsed{};
    if (callback_entered) {
        std::atomic<bool> flush_returned{false};
        std::thread watchdog([&] {
            const auto watchdog_deadline =
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(500);
            while (!flush_returned.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < watchdog_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            callback.release.store(true, std::memory_order_release);
        });

        const auto started = std::chrono::steady_clock::now();
        try {
            completed = engine.flush_records_and_wait(20);
        } catch (...) {
            threw = true;
        }
        elapsed = std::chrono::steady_clock::now() - started;
        flush_returned.store(true, std::memory_order_release);
        callback.release.store(true, std::memory_order_release);
        watchdog.join();
    } else {
        callback.release.store(true, std::memory_order_release);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT(!threw);
    if (!threw && callback_entered) {
        EXPECT(!completed);
        EXPECT(elapsed < std::chrono::milliseconds(250));
    }
    engine.stop();
}

static void test_record_flush_reaches_sink_durability_boundary() {
    banner("record flush reaches the configured sink boundary");

    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    auto sink = std::make_shared<TrackingRecordSink>();
    ring_py::RingEnginePy engine(cfg, sink);
    engine.init();
    engine.start();

    const bool completed = engine.flush_records_and_wait(1000);

    EXPECT(completed);
    EXPECT(sink->submissions.load(std::memory_order_acquire) == 0);
    EXPECT(sink->flushes.load(std::memory_order_acquire) == 1);
    EXPECT(sink->failure_checks.load(std::memory_order_acquire) == 2);
    EXPECT(sink->observed_timeout > std::chrono::milliseconds(0));
    EXPECT(sink->observed_timeout <= std::chrono::milliseconds(1000));
    engine.stop();
}

// A sink that admits every record, each after `admission` -- a slow disk or
// a full queue with a bounded admission timeout. While it is inside
// submit(), the record worker holds every later payload's staging bytes.
//
// `bound` is the admission bound it declares to the ring (see
// RecordSink::admission_bound): by default the admission it really takes; a
// shorter one makes a sink that breaks its own bound, and nullopt a sink
// that cannot say.
class SlowRecordSink final : public ring::RecordSink {
public:
    explicit SlowRecordSink(std::chrono::milliseconds admission)
        : admission_(admission), bound_(admission) {}
    SlowRecordSink(std::chrono::milliseconds admission,
                   std::optional<Duration> bound)
        : admission_(admission), bound_(bound) {}

    void submit(ring::RecordEnvelope) override {
        std::this_thread::sleep_for(admission_);
        submissions.fetch_add(1, std::memory_order_acq_rel);
    }

    bool flush_and_wait(Duration) override { return true; }
    void rethrow_if_failed() const override {}
    std::optional<Duration> admission_bound() const override {
        return bound_;
    }

    std::atomic<int> submissions{0};

private:
    std::chrono::milliseconds admission_;
    std::optional<Duration> bound_;
};

static ring::RecordDescriptor stall_descriptor() {
    ring::RecordDescriptor descriptor;
    descriptor.layout = "stall";
    descriptor.rows = {{std::vector<ring::EncodedRecordCell>{
        std::string("record"), ring::PayloadSlice{}}}};
    return descriptor;
}

// Reserve, publish and launch one 1 KiB record, as RecordRuntime.emit_output
// and the hook it returns to do.
static int emit_stall_record(ring_py::RingEnginePy& engine,
                             const uint8_t* device) {
    constexpr uint64_t kBytes = 1024;
    const int reservation = engine.reserve_record({{kBytes, false}});
    engine.push_record_descriptors({stall_descriptor()});
    engine.record_no_notify(
        reinterpret_cast<uint64_t>(device), kBytes, 0, 0,
        reinterpret_cast<uint64_t>(at::cuda::getCurrentCUDAStream().stream()));
    return reservation;
}

struct StallOutcome {
    bool threw{false};
    std::string error;
    int reservation{-1};
    std::chrono::steady_clock::duration stall{};
    ring_py::RecordCaptureStatus status;
    bool next_step_threw{false};
    std::string next_step_error;
    bool later_reserve_threw{false};
    std::chrono::steady_clock::duration later_reserve{};
    bool flush_threw{false};
    std::string flush_error;
    ring_py::RecordCaptureStatus flushed_status;
    int submissions{0};
};

// Fill a 4 KiB ring twice while the sink sits inside its first admission:
// records 1-4 reach the worker (which blocks in record 1), records 5-8 fill
// the ring again and cannot drain, because 2-4 still hold the staging. The
// ninth reservation has to wait for the sink, and the budget runs out. The
// step after it emits one more record.
static StallOutcome run_stalled_reservation(ring::RecordFailurePolicy policy) {
    constexpr auto kBudget = std::chrono::milliseconds(50);
    constexpr auto kAdmission = std::chrono::milliseconds(400);
    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    ring_py::RecordRuntimeOptions options;
    options.failure_policy = policy;
    options.step_stall_budget_ms = kBudget.count();
    auto sink = std::make_shared<SlowRecordSink>(kAdmission);
    ring_py::RingEnginePy engine(cfg, sink, options);
    engine.init();
    engine.start();

    const std::vector<uint8_t> source = pattern(1024, 7);
    uint8_t* device = upload(source, at::cuda::getCurrentCUDAStream().stream());

    StallOutcome outcome;
    for (int index = 0; index < 8; ++index) {
        engine.begin_record_step();
        emit_stall_record(engine, device);
    }
    engine.begin_record_step();
    const auto started = std::chrono::steady_clock::now();
    try {
        outcome.reservation = emit_stall_record(engine, device);
    } catch (const std::runtime_error& error) {
        outcome.threw = true;
        outcome.error = error.what();
    }
    outcome.stall = std::chrono::steady_clock::now() - started;
    outcome.status = engine.record_capture_status();

    try {
        engine.begin_record_step();
    } catch (const std::runtime_error& error) {
        outcome.next_step_threw = true;
        outcome.next_step_error = error.what();
    }
    const auto later = std::chrono::steady_clock::now();
    try {
        emit_stall_record(engine, device);
    } catch (const std::runtime_error&) {
        outcome.later_reserve_threw = true;
    }
    outcome.later_reserve = std::chrono::steady_clock::now() - later;

    try {
        engine.flush_records_and_wait(5000);
    } catch (const std::runtime_error& error) {
        outcome.flush_threw = true;
        outcome.flush_error = error.what();
    }
    outcome.flushed_status = engine.record_capture_status();
    engine.stop();
    outcome.submissions = sink->submissions.load(std::memory_order_acquire);
    CUDA_CHECK(cudaFree(device));
    return outcome;
}

static void test_raise_policy_skips_the_step_and_raises_at_the_next() {
    banner("raise policy: a spent budget skips the step, raises at the next");
    const StallOutcome outcome =
        run_stalled_reservation(ring::RecordFailurePolicy::kRaiseAtProducer);
    // Nothing raises inside the forward: the step's capture is skipped.
    EXPECT(!outcome.threw);
    EXPECT(outcome.reservation == ring_py::RingEnginePy::STEP_RING_FLUSHED);
    EXPECT(outcome.stall >= std::chrono::milliseconds(50));
    EXPECT(outcome.stall < std::chrono::milliseconds(50 + 400 + 250));
    EXPECT(outcome.status.failed);
    EXPECT(outcome.status.failure.find("stall budget") != std::string::npos);
    EXPECT(outcome.status.failure.find("from any step") != std::string::npos);
    EXPECT(outcome.status.stall_budget_exhaustions == 1);
    EXPECT(outcome.status.skipped_steps == 1);
    // One skip, but records 2-8 were still queued: steps 2-9 lost records.
    EXPECT(outcome.status.steps_with_discards == 8);
    EXPECT(outcome.status.step_stall_budget_ms == 50);
    // The next step boundary raises it, outside the forward.
    EXPECT(outcome.next_step_threw);
    EXPECT(outcome.next_step_error.find("stall budget") != std::string::npos);
    // Latched from then on: a reservation raises before it waits.
    EXPECT(outcome.later_reserve_threw);
    EXPECT(outcome.later_reserve < std::chrono::milliseconds(50));
    EXPECT(outcome.flush_threw);
    EXPECT(outcome.flush_error.find("stall budget") != std::string::npos);
    // Only the record the sink was already admitting reached it.
    EXPECT(outcome.submissions == 1);
}

static void test_disable_capture_skips_the_step_and_resumes() {
    banner("disable_capture: a spent budget skips the step; capture resumes");
    const StallOutcome outcome =
        run_stalled_reservation(ring::RecordFailurePolicy::kDisableCapture);
    EXPECT(!outcome.threw);
    EXPECT(outcome.reservation == ring_py::RingEnginePy::STEP_RING_FLUSHED);
    // At most the budget plus the one admission already in progress; the
    // records queued behind it and the rest of the step are discarded.
    EXPECT(outcome.stall >= std::chrono::milliseconds(50));
    EXPECT(outcome.stall < std::chrono::milliseconds(50 + 400 + 250));
    EXPECT(outcome.status.failure_policy ==
           ring::RecordFailurePolicy::kDisableCapture);
    EXPECT(!outcome.status.failed);
    EXPECT(outcome.status.stall_budget_exhaustions == 1);
    EXPECT(outcome.status.skipped_steps == 1);
    // One skip, but records 2-8 were still queued: steps 2-9 lost records.
    EXPECT(outcome.status.steps_with_discards == 8);
    EXPECT(outcome.status.max_step_wait_ns >= 50'000'000ull);
    // The next step captures again, without raising or stalling long.
    EXPECT(!outcome.next_step_threw);
    EXPECT(!outcome.later_reserve_threw);
    EXPECT(outcome.later_reserve < std::chrono::milliseconds(200));
    // A skipped step is not a failure: the flush succeeds.
    EXPECT(!outcome.flush_threw);
    EXPECT(!outcome.flushed_status.failed);
    // Records 2-8, still queued at the exhaustion from steps 2-8, and the
    // ninth: one skipped step, eight steps with discards.
    EXPECT(outcome.flushed_status.discarded_descriptors == 8);
    EXPECT(outcome.flushed_status.discarded_payloads == 8);
    EXPECT(outcome.flushed_status.skipped_steps == 1);
    EXPECT(outcome.flushed_status.steps_with_discards == 8);
    // The record in the sink at the exhaustion, and the next step's.
    EXPECT(outcome.submissions == 2);
}

static ring_py::RingConfig small_record_ring() {
    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    return cfg;
}

static void test_a_stall_budget_needs_a_bounded_sink_admission() {
    banner("a stall budget is refused for a sink with no admission bound");
    for (const auto policy : {ring::RecordFailurePolicy::kRaiseAtProducer,
                              ring::RecordFailurePolicy::kDisableCapture}) {
        ring_py::RecordRuntimeOptions options;
        options.failure_policy = policy;
        options.step_stall_budget_ms = 50;
        bool unbounded_refused = false;
        try {
            ring_py::RingEnginePy engine(
                small_record_ring(),
                std::make_shared<SlowRecordSink>(
                    std::chrono::milliseconds(1), std::nullopt),
                options);
        } catch (const std::invalid_argument& error) {
            unbounded_refused =
                std::string(error.what()).find("admission bound") !=
                std::string::npos;
        }
        EXPECT(unbounded_refused);
        bool sinkless_refused = false;
        try {
            ring_py::RingEnginePy engine(
                small_record_ring(), std::shared_ptr<ring::RecordSink>(),
                options);
        } catch (const std::invalid_argument&) {
            sinkless_refused = true;
        }
        EXPECT(sinkless_refused);
        // With no budget nothing is promised, so nothing is refused.
        options.step_stall_budget_ms = 0;
        bool unbudgeted_threw = false;
        try {
            ring_py::RingEnginePy engine(
                small_record_ring(),
                std::make_shared<SlowRecordSink>(
                    std::chrono::milliseconds(1), std::nullopt),
                options);
        } catch (const std::exception&) {
            unbudgeted_threw = true;
        }
        EXPECT(!unbudgeted_threw);
    }
}

static void test_a_stall_budget_needs_begin_record_step() {
    banner("a stall budget refuses reservations until a step has begun");
    ring_py::RecordRuntimeOptions options;
    options.failure_policy = ring::RecordFailurePolicy::kDisableCapture;
    options.step_stall_budget_ms = 50;
    auto sink = std::make_shared<SlowRecordSink>(std::chrono::milliseconds(0));
    ring_py::RingEnginePy engine(small_record_ring(), sink, options);
    engine.init();
    engine.start();
    bool refused = false;
    try {
        engine.reserve_record({{1024, false}});
    } catch (const std::logic_error& error) {
        refused = std::string(error.what()).find("begin") != std::string::npos;
    }
    EXPECT(refused);
    engine.begin_record_step();
    const std::vector<uint8_t> source = pattern(1024, 3);
    uint8_t* device = upload(source, at::cuda::getCurrentCUDAStream().stream());
    bool threw = false;
    try {
        emit_stall_record(engine, device);
        EXPECT(engine.flush_records_and_wait(5000));
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT(!threw);
    EXPECT(sink->submissions.load(std::memory_order_acquire) == 1);
    engine.stop();
    CUDA_CHECK(cudaFree(device));
}

static void test_record_engine_stop_waits_for_a_slow_sink() {
    banner("record RingEngine.stop() delivers every record to a sink slower than its bound");
    ring_py::RecordRuntimeOptions options;
    options.failure_policy = ring::RecordFailurePolicy::kRaiseAtProducer;
    // Declares 10 ms per record, takes 100 ms: stop() still waits for all.
    auto sink = std::make_shared<SlowRecordSink>(
        std::chrono::milliseconds(100), std::chrono::milliseconds(10));
    ring_py::RingEnginePy engine(small_record_ring(), sink, options);
    engine.init();
    engine.start();
    const std::vector<uint8_t> source = pattern(1024, 7);
    uint8_t* device = upload(source, at::cuda::getCurrentCUDAStream().stream());
    constexpr int kRecords = 6;  // more than the 4 KiB ring holds at once
    for (int index = 0; index < kRecords; ++index) {
        engine.begin_record_step();
        emit_stall_record(engine, device);
    }
    CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
    engine.stop();
    EXPECT(sink->submissions.load() == kRecords);
    EXPECT(!engine.record_capture_status().failed);
    CUDA_CHECK(cudaFree(device));
}

static void test_a_sink_past_its_admission_bound_is_a_ring_failure() {
    banner("a ring not drained by the admission bound plus the grace raises");
    // Declares 10 ms, takes 2.5 s: past the bound and the drain grace, which
    // for this 4 KiB ring and 4 KiB staging is 2 s plus 8 us.
    ring_py::RecordRuntimeOptions options;
    options.failure_policy = ring::RecordFailurePolicy::kDisableCapture;
    options.step_stall_budget_ms = 50;
    auto sink = std::make_shared<SlowRecordSink>(
        std::chrono::milliseconds(2500), std::chrono::milliseconds(10));
    ring_py::RingEnginePy engine(small_record_ring(), sink, options);
    engine.init();
    engine.start();
    const std::vector<uint8_t> source = pattern(1024, 5);
    uint8_t* device = upload(source, at::cuda::getCurrentCUDAStream().stream());
    for (int index = 0; index < 8; ++index) {
        engine.begin_record_step();
        emit_stall_record(engine, device);
    }
    engine.begin_record_step();
    const auto started = std::chrono::steady_clock::now();
    std::string error;
    try {
        emit_stall_record(engine, device);
    } catch (const std::runtime_error& caught) {
        error = caught.what();
    }
    const auto stall = std::chrono::steady_clock::now() - started;
    EXPECT(error.find("did not drain") != std::string::npos);
    EXPECT(error.find("admission bound") != std::string::npos);
    // Bounded by budget + declared bound + grace, not by the sink.
    EXPECT(stall < std::chrono::milliseconds(2400));
    const ring_py::RecordCaptureStatus status = engine.record_capture_status();
    EXPECT(status.failed);
    EXPECT(status.failure.find("admission bound") != std::string::npos);
    CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
    engine.stop();
    CUDA_CHECK(cudaFree(device));
}

// A sink whose checked flush reports lost records (NativePackSink's loss
// counters): the failure latches the record runtime, so capture stops and
// says why, instead of only failing that one flush.
class LossyFlushSink final : public ring::RecordSink {
public:
    void submit(ring::RecordEnvelope) override {
        submissions.fetch_add(1, std::memory_order_acq_rel);
    }
    bool flush_and_wait(Duration) override {
        throw std::runtime_error("pipeline reported lost records");
    }
    void rethrow_if_failed() const override {}

    std::atomic<int> submissions{0};
};

static void test_a_failed_sink_flush_latches_the_runtime() {
    banner("a sink flush that fails latches the record runtime");
    ring_py::RecordRuntimeOptions options;
    options.failure_policy = ring::RecordFailurePolicy::kDisableCapture;
    auto sink = std::make_shared<LossyFlushSink>();
    ring_py::RingEnginePy engine(small_record_ring(), sink, options);
    engine.init();
    engine.start();
    const std::vector<uint8_t> source = pattern(1024, 9);
    uint8_t* device = upload(source, at::cuda::getCurrentCUDAStream().stream());
    emit_stall_record(engine, device);
    bool flush_threw = false;
    try {
        engine.flush_records_and_wait(5000);
    } catch (const std::runtime_error&) {
        flush_threw = true;
    }
    EXPECT(flush_threw);
    const ring_py::RecordCaptureStatus status = engine.record_capture_status();
    EXPECT(status.failed);
    EXPECT(status.failure.find("lost records") != std::string::npos);
    // Capture is off: the next record is discarded, not submitted.
    emit_stall_record(engine, device);
    CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
    try {
        engine.flush_records_and_wait(5000);
    } catch (const std::runtime_error&) {
    }
    EXPECT(sink->submissions.load(std::memory_order_acquire) == 1);
    // The record worker discards the payload as the drain delivers it, so
    // the count can trail the flush by a moment.
    const auto discard_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (engine.record_capture_status().discarded_payloads == 0 &&
           std::chrono::steady_clock::now() < discard_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT(engine.record_capture_status().discarded_payloads == 1);
    engine.stop();
    CUDA_CHECK(cudaFree(device));
}

static void test_active_window_mode_suppresses_batched_drain() {
    banner("active window mode suppresses batched draining");
    ring::RingConfig cfg = make_config();
    cfg.drain_flush.entry_threshold = 1;
    ring::D2HWindowModeController mode(3);
    mode.record_pattern_version_activation();
    OneAdmissionController controller(32);
    controller.enabled = false;
    DrainHarness harness(cfg, &controller, &mode);

    const std::vector<uint8_t> source = pattern(32, 31);
    uint8_t* device = upload(source, harness.stream);
    harness.drain->reserve(32, 1);
    ring::launch_producer_static(
        harness.allocated.state(), device, source.size(), 0, harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));
    harness.drain->notify();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    EXPECT(controller.polls.load(std::memory_order_acquire) > 0);
    EXPECT(harness.drain->cpu_task_tail_committed() == 0);

    harness.drain->force_flush_and_wait();
    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == source);
    harness.release(tasks.front());
    CUDA_CHECK(cudaFree(device));
}

static void test_drain_reports_observation_gaps_before_blocking_flushes() {
    banner("drain reports an observation gap before batching and forced flushes");
    ring::RingConfig cfg = make_config();
    cfg.drain_flush.entry_threshold = 1;
    // No active pattern: the window path declines, so the batched flush runs.
    ring::D2HWindowModeController mode(3);
    OneAdmissionController controller(32);
    controller.enabled = false;
    DrainHarness harness(cfg, &controller, &mode);
    EXPECT(controller.observation_gaps.load(std::memory_order_acquire) == 0);

    const std::vector<uint8_t> source = pattern(32, 41);
    uint8_t* device = upload(source, harness.stream);
    harness.drain->reserve(32, 1);
    ring::launch_producer_static(
        harness.allocated.state(), device, source.size(), 0, harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));
    harness.drain->notify();
    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == source);
    harness.release(tasks.front());
    EXPECT(controller.observation_gaps.load(std::memory_order_acquire) == 1);

    harness.drain->force_flush_and_wait();
    EXPECT(controller.observation_gaps.load(std::memory_order_acquire) == 2);
    CUDA_CHECK(cudaFree(device));
}

static void test_window_admission_rounds_to_complete_record_prefix() {
    banner("window admission transfers only its complete-record prefix");
    ring::RingConfig cfg = make_config();
    ring::D2HWindowModeController mode(3);
    mode.record_pattern_version_activation();
    OneAdmissionController controller(32);
    DrainHarness harness(cfg, &controller, &mode);

    const std::vector<uint8_t> first = pattern(32, 9);
    const std::vector<uint8_t> second = pattern(32, 91);
    uint8_t* first_device = upload(first, harness.stream);
    uint8_t* second_device = upload(second, harness.stream);
    harness.drain->reserve(64, 2);
    ring::launch_producer_static(
        harness.allocated.state(), first_device, first.size(), 0,
        harness.stream);
    ring::launch_producer_static(
        harness.allocated.state(), second_device, second.size(), 0,
        harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));
    harness.drain->notify();

    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == first);
    EXPECT(controller.commits.load(std::memory_order_acquire) == 1);
    EXPECT(controller.completions.load(std::memory_order_acquire) == 1);
    EXPECT(controller.committed_bytes == 32);
    EXPECT(controller.completed_bytes == 32);
    harness.release(tasks.front());

    harness.drain->force_flush_and_wait();
    const uint64_t remaining_count = harness.drain->wait_for_tasks();
    EXPECT(remaining_count == 1);
    harness.drain->pop_tasks(remaining_count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == second);
    harness.release(tasks.front());
    CUDA_CHECK(cudaFree(second_device));
    CUDA_CHECK(cudaFree(first_device));
}

static void test_generic_pause_blocks_decisions_until_matching_resume() {
    banner("generic drain pause blocks decisions until resume");
    ring::RingConfig cfg = make_config();
    cfg.drain_flush.entry_threshold = 1;
    DrainHarness harness(cfg);

    auto pause = std::async(std::launch::async, [&harness] {
        return harness.drain->pause_after_flush_and_wait();
    });
    EXPECT(pause.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    const ring::DrainPauseToken token = pause.get();

    const std::vector<uint8_t> source = pattern(32, 55);
    uint8_t* device = upload(source, harness.stream);
    harness.drain->reserve(32, 1);
    ring::launch_producer_static(
        harness.allocated.state(), device, source.size(), 0, harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));
    harness.drain->notify();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(harness.drain->cpu_task_tail_committed() == 0);

    harness.drain->resume(token);
    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == source);
    harness.release(tasks.front());
    CUDA_CHECK(cudaFree(device));
}

static void test_overlapping_pause_requests_serialise() {
    banner("overlapping drain pauses serialise instead of deadlocking");
    ring::RingConfig cfg = make_config();
    cfg.drain_flush.entry_threshold = 1;
    DrainHarness harness(cfg);

    auto first = std::async(std::launch::async, [&harness] {
        return harness.drain->pause_after_flush_and_wait();
    });
    EXPECT(first.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    const ring::DrainPauseToken first_token = first.get();

    // A second requester must wait for the first to resume.  Handing it a
    // token of its own would leave the loop paused on a generation only the
    // newer waiter could release, hanging every later flush.
    auto second = std::async(std::launch::async, [&harness] {
        return harness.drain->pause_after_flush_and_wait();
    });
    EXPECT(second.wait_for(std::chrono::milliseconds(200)) ==
           std::future_status::timeout);

    // A token the loop cannot act on is rejected rather than dropped: a silent
    // return would leave the drain paused for good.
    bool rejected = false;
    try {
        harness.drain->resume(ring::DrainPauseToken{first_token.generation + 7});
    } catch (const std::logic_error&) {
        rejected = true;
    }
    EXPECT(rejected);

    harness.drain->resume(first_token);
    EXPECT(second.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    const ring::DrainPauseToken second_token = second.get();
    EXPECT(second_token.generation == first_token.generation + 1);

    // Resuming the same token twice is a mistake, not a no-op.
    rejected = false;
    try {
        harness.drain->resume(first_token);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    EXPECT(rejected);

    harness.drain->resume(second_token);

    const std::vector<uint8_t> source = pattern(32, 91);
    uint8_t* device = upload(source, harness.stream);
    harness.drain->reserve(32, 1);
    ring::launch_producer_static(
        harness.allocated.state(), device, source.size(), 0, harness.stream);
    CUDA_CHECK(cudaStreamSynchronize(harness.stream));
    harness.drain->notify();
    const uint64_t count = harness.drain->wait_for_tasks();
    EXPECT(count == 1);
    std::vector<ring::DrainTask> tasks;
    harness.drain->pop_tasks(count, tasks);
    EXPECT(tasks.size() == 1);
    EXPECT(task_bytes(tasks.front()) == source);
    harness.release(tasks.front());
    CUDA_CHECK(cudaFree(device));
}

static void test_packed_progress_reset_marker_and_graph_replay() {
    banner("packed progress reset and marker preserve stream order");
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    ring::PackedVersionCounterProgressSource progress(device);
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    const auto initial = progress.load();
    EXPECT(initial.version ==
           ring::D2HWindowPackedProgressLayout::kNoPatternVersion);
    EXPECT(initial.counter == 0);

    progress.enqueue_reset(7, 4, stream);
    const auto state = progress.state();
    auto* device_word = reinterpret_cast<
        ring::D2HWindowPackedProgressLayout::Word*>(
            state.device_packed_progress.data_ptr<int64_t>());
    auto* cpu_visible_word = reinterpret_cast<
        ring::D2HWindowPackedProgressLayout::Word*>(
            state.cpu_visible_packed_progress.data_ptr<int64_t>());
    ring::launch_d2h_window_boundary(device_word, cpu_visible_word, stream);
    ring::launch_d2h_window_boundary(device_word, cpu_visible_word, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto observed = progress.load();
    EXPECT(observed.version == 7);
    EXPECT(observed.counter == 6);

    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ring::launch_d2h_window_boundary(device_word, cpu_visible_word, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    observed = progress.load();
    EXPECT(observed.version == 7);
    EXPECT(observed.counter == 8);

    ring::D2HWindowPackedProgressLayout::Word authoritative = 0;
    CUDA_CHECK(cudaMemcpy(
        &authoritative,
        device_word,
        sizeof(authoritative),
        cudaMemcpyDeviceToHost));
    EXPECT(authoritative ==
           ring::D2HWindowPackedProgressLayout::pack(7, 8));

    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void test_multiple_pending_window_definitions() {
    banner("multiple pending window definitions are queued");
    ring_py::RingConfig cfg;
    cfg.task_ring_entries = 16;
    cfg.payload_ring_bytes = 4096;
    cfg.pinned_staging_bytes = 4096;
    cfg.drain_poll_timeout_us = 100;
    cfg.recurring_d2h_windows.enabled = true;
    cfg.recurring_d2h_windows
        .minimum_record_probe_retry_interval_occurrences = 1;
    cfg.recurring_d2h_windows
        .timing_revalidation_retry_interval_occurrences = 1;
    cfg.recurring_d2h_windows.capacity_flush_fallback_threshold = 2;

    ring_py::RingEnginePy engine(cfg, std::shared_ptr<ring::RecordSink>{});
    engine.init();
    engine.start();

    bool threw = false;
    bool accepted_first = false;
    bool accepted_second = false;
    try {
        accepted_first = engine.define_d2h_window_pattern(4, {{1, 3}}, 0);
        accepted_second = engine.define_d2h_window_pattern(6, {{1, 4}}, 0);
    } catch (...) {
        threw = true;
    }
    EXPECT(!threw);
    EXPECT(accepted_first);
    EXPECT(accepted_second);

    CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (engine.d2h_window_runtime_snapshot().mode !=
               ring::D2HWindowMode::ENABLED_ACTIVE &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT(engine.d2h_window_runtime_snapshot().mode ==
           ring::D2HWindowMode::ENABLED_ACTIVE);

    const at::Tensor progress = engine.d2h_window_cpu_visible_progress_tensor();
    ring::D2HWindowPackedProgressLayout::Word packed = 0;
    CUDA_CHECK(cudaMemcpy(
        &packed,
        progress.data_ptr<int64_t>(),
        sizeof(packed),
        cudaMemcpyDeviceToHost));
    EXPECT(ring::D2HWindowPackedProgressLayout::version(packed) == 2);
    EXPECT(ring::D2HWindowPackedProgressLayout::counter(packed) == 0);
    engine.stop();
}

static void test_terminal_fallback_definition_returns_false() {
    banner("terminal fallback ignores later pattern definitions");
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    ring::RecurringD2HWindowConfig cfg;
    cfg.enabled = true;
    cfg.minimum_record_probe_retry_interval_occurrences = 1;
    cfg.timing_revalidation_retry_interval_occurrences = 1;
    cfg.capacity_flush_fallback_threshold = 1;
    ring::RecurringD2HWindowSubsystem subsystem(cfg, device);
    UnusedDrainPause drain_pause;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    EXPECT(subsystem.define_pattern(4, {{1, 3}}, 0, stream, drain_pause));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    subsystem.grant_controller().poll({0, std::nullopt});
    EXPECT(subsystem.snapshot().mode == ring::D2HWindowMode::ENABLED_ACTIVE);

    subsystem.record_capacity_forced_flush();
    EXPECT(subsystem.snapshot().mode == ring::D2HWindowMode::ENABLED_FALLBACK);

    bool threw = false;
    bool accepted = true;
    try {
        accepted = subsystem.define_pattern(6, {{1, 4}}, 0, stream, drain_pause);
    } catch (...) {
        threw = true;
    }
    EXPECT(!threw);
    EXPECT(!accepted);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void test_legacy_engine_rejects_recurring_window_configuration() {
    banner("legacy engine rejects recurring-window configuration");
    ring_py::RingConfig cfg;
    cfg.recurring_d2h_windows.enabled = true;
    cfg.recurring_d2h_windows
        .minimum_record_probe_retry_interval_occurrences = 1;
    cfg.recurring_d2h_windows
        .timing_revalidation_retry_interval_occurrences = 1;
    cfg.recurring_d2h_windows.capacity_flush_fallback_threshold = 1;
    bool rejected = false;
    try {
        ring_py::RingEnginePy engine(cfg, ring_py::SubmitFn{});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    EXPECT(rejected);
}

static void test_suspended_window_uses_batched_threshold(uint64_t entries) {
    banner(entries == 1 ? "suspension uses one-entry batching" : "suspension retains batched tail until resume");
    ring::RingConfig cfg = make_config();
    cfg.recurring_d2h_windows.fallback_entry_threshold = entries;
    ring::D2HWindowModeController mode(3);
    mode.record_pattern_version_activation();
    OneAdmissionController controller(32);
    controller.enabled = false;
    DrainHarness h(cfg, &controller, &mode);
    const auto source = pattern(32, 13);
    auto* device = upload(source, h.stream);
    h.drain->reserve(32, 1);
    // Enter evaluation with an unpublished reservation: entry must not flush/wait.
    EXPECT(h.drain->set_window_suspended_until(true, 1,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    EXPECT(h.drain->window_suspended());
    const auto polls = controller.polls.load();
    ring::launch_producer_static(h.allocated.state(), device, source.size(), 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->notify();
    if (entries == 1) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (h.drain->cpu_payload_tail_committed() != 32 && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        EXPECT(h.drain->cpu_payload_tail_committed() == 32);
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT(h.drain->cpu_payload_tail_committed() == 0);
    }
    EXPECT(controller.polls.load() == polls);
    EXPECT(h.drain->set_window_suspended_until(false, 1,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    EXPECT(!h.drain->window_suspended());
    EXPECT(h.drain->cpu_payload_tail_committed() == 32);
    EXPECT(mode.mode() == ring::D2HWindowMode::ENABLED_ACTIVE);
    const auto n = h.drain->wait_for_tasks();
    EXPECT(n == 1);
    std::vector<ring::DrainTask> tasks;
    h.drain->pop_tasks(n, tasks);
    EXPECT(task_bytes(tasks.front()) == source);
    h.release(tasks.front());
    CUDA_CHECK(cudaFree(device));
}

static void test_suspend_resume_does_not_flush_sink() {
    banner("window phase switch never flushes the storage sink");
    ring_py::RingConfig cfg;
    cfg.payload_ring_bytes = cfg.pinned_staging_bytes = 4096;
    auto& w = cfg.recurring_d2h_windows;
    w.enabled = true;
    w.minimum_record_probe_retry_interval_occurrences = 1;
    w.timing_revalidation_retry_interval_occurrences = 1;
    w.capacity_flush_fallback_threshold = 2;
    auto sink = std::make_shared<TrackingRecordSink>();
    ring_py::RingEnginePy engine(cfg, sink);
    engine.init(); engine.start();
    engine.set_d2h_window_suspended(true, 1000);
    engine.set_d2h_window_suspended(true, 1000);
    EXPECT(engine.d2h_window_suspended());
    engine.set_d2h_window_suspended(false, 1000);
    EXPECT(!engine.d2h_window_suspended());
    EXPECT(sink->flushes == 0);
    EXPECT(engine.d2h_window_runtime_snapshot().mode == ring::D2HWindowMode::ENABLED_NO_PATTERN);
    engine.stop();
}

static void test_resume_rejects_missing_publication() {
    banner("resume rejects an unpublished reservation and stays suspended");
    ring::RingConfig cfg = make_config();
    ring::D2HWindowModeController mode(3);
    OneAdmissionController controller(32);
    controller.enabled = false;
    DrainHarness h(cfg, &controller, &mode);
    EXPECT(h.drain->set_window_suspended_until(true, 0,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    h.drain->reserve(32, 1);
    bool threw = false;
    try {
        h.drain->set_window_suspended_until(false, 1,
            std::chrono::steady_clock::now() + std::chrono::seconds(2));
    } catch (const std::runtime_error& error) {
        threw = std::string(error.what()).find("incomplete producer") != std::string::npos;
    }
    EXPECT(threw);
    EXPECT(h.drain->window_suspended());
}

static void test_window_fallback_default_and_zero_bytes(bool terminal) {
    banner(terminal ? "terminal fallback drains one zero-byte entry" : "no-pattern fallback drains one zero-byte entry");
    ring::RingConfig cfg = make_config();
    ring::D2HWindowModeController mode(1);
    if (terminal) {
        mode.record_pattern_version_activation();
        mode.record_capacity_forced_flush(false);
    }
    OneAdmissionController controller(0);
    controller.enabled = false;
    DrainHarness h(cfg, &controller, &mode);
    h.drain->reserve(0, 1);
    ring::launch_producer_static(h.allocated.state(), nullptr, 0, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->notify();
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (h.drain->cpu_task_tail_committed() != 1 && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT(h.drain->cpu_task_tail_committed() == 1);
    if (h.drain->cpu_task_tail_committed() != 1) return;
    const auto n = h.drain->wait_for_tasks();
    EXPECT(n == 1);
    std::vector<ring::DrainTask> tasks;
    h.drain->pop_tasks(n, tasks);
    EXPECT(tasks.front().tensor_total_bytes == 0);
    h.release(tasks.front());
    EXPECT(mode.mode() == (terminal ? ring::D2HWindowMode::ENABLED_FALLBACK : ring::D2HWindowMode::ENABLED_NO_PATTERN));
}

static void test_suspended_capacity_flush_does_not_count() {
    banner("evaluation capacity flush leaves training fallback count unchanged");
    ring::RingConfig cfg = make_config();
    cfg.recurring_d2h_windows.fallback_entry_threshold = 0;
    ring::D2HWindowModeController mode(1);
    mode.record_pattern_version_activation();
    OneAdmissionController controller(32);
    controller.enabled = false;
    std::atomic<int> callbacks{0};
    DrainHarness h(cfg, &controller, &mode, [&] {
        ++callbacks;
        mode.record_capacity_forced_flush(false);
    });
    EXPECT(h.drain->set_window_suspended_until(true, 0,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    auto* device = upload(pattern(32, 17), h.stream);
    h.drain->reserve(32, 1);
    ring::launch_producer_static(h.allocated.state(), device, 32, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->force_flush_and_wait(true);
    EXPECT(callbacks == 0);
    EXPECT(mode.snapshot().capacity_forced_flush_count == 0);
    const auto n = h.drain->wait_for_tasks();
    std::vector<ring::DrainTask> tasks;
    h.drain->pop_tasks(n, tasks);
    for (const auto& task : tasks) h.release(task);
    EXPECT(h.drain->set_window_suspended_until(false, 1,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    EXPECT(mode.mode() == ring::D2HWindowMode::ENABLED_ACTIVE);
    CUDA_CHECK(cudaFree(device));
}

static void test_stop_ends_a_resume_waiting_for_staging() {
    banner("stop() ends a resume blocked on staging; the final flush delivers its backlog");
    auto cfg = make_config(128);
    cfg.pinned_staging_bytes = 64;  // one record fills staging, not the ring
    cfg.recurring_d2h_windows.fallback_entry_threshold = 0;  // never batch
    ring::D2HWindowModeController mode(3);
    OneAdmissionController controller(64);
    controller.enabled = false;
    DrainHarness h(cfg, &controller, &mode);
    EXPECT(h.drain->set_window_suspended_until(true, 0,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    const auto source = pattern(64, 5);
    auto* device = upload(source, h.stream);
    // First record: flushed and held, so the staging ring stays full.
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->force_flush_and_wait();
    auto n = h.drain->wait_for_tasks();
    std::vector<ring::DrainTask> held;
    h.drain->pop_tasks(n, held);
    // Second record: pending until the resume flushes it.
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    const uint64_t waits_before = h.drain->telemetry().staging_wait.snapshot().calls;

    const auto started = std::chrono::steady_clock::now();
    auto resume = std::async(std::launch::async, [&]() -> std::string {
        try {
            h.drain->set_window_suspended_until(false, 2,
                std::chrono::steady_clock::now() + std::chrono::seconds(30));
            return "returned";
        } catch (const std::runtime_error& error) {
            return error.what();
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(resume.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    // stop() joins only after the final flush, which still needs the held
    // staging bytes; run it aside and release them once the resume is back.
    auto stopping = std::async(std::launch::async, [&] { h.drain->stop(); });
    EXPECT(resume.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    // stop() wins over the resume deadline: a ring error for the caller.
    EXPECT(resume.get().find("drain stopped") != std::string::npos);
    EXPECT(std::chrono::steady_clock::now() - started < std::chrono::seconds(10));
    EXPECT(h.drain->window_suspended());
    EXPECT(h.drain->telemetry().staging_wait.snapshot().calls > waits_before);
    for (const auto& task : held) h.release(task);
    EXPECT(stopping.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    stopping.get();
    // No drain failure: the final flush delivered the record the resume left.
    bool failed = false;
    try { h.drain->rethrow_drain_failure(); }
    catch (const std::runtime_error&) { failed = true; }
    EXPECT(!failed);
    h.drain->signal_p2p_stop();  // a lost batch then fails instead of hanging
    std::vector<ring::DrainTask> rest;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), rest);
    EXPECT(rest.size() == 1);
    if (rest.size() == 1) {
        EXPECT(rest[0].data_len1 == source.size());
        EXPECT(std::memcmp(rest[0].data_ptr1, source.data(), source.size()) == 0);
    }
    for (const auto& task : rest) h.release(task);
    CUDA_CHECK(cudaFree(device));
}

enum class StopFlushPath { kForced, kAutonomous, kStepGated };

// Ring of 256 bytes, staging of 64: the first record is flushed and its task
// held (a slow consumer), the second waits for staging on `path`.
static void stop_during_a_staging_wait(StopFlushPath path) {
    const char* names[] = {"forced", "autonomous", "step-gated"};
    std::string title = std::string("stop() during the ") +
        names[static_cast<int>(path)] +
        " flush's staging wait waits for the consumer and delivers everything";
    banner(title.c_str());
    auto cfg = make_config(256);
    cfg.pinned_staging_bytes = 64;
    if (path == StopFlushPath::kAutonomous) cfg.drain_flush.entry_threshold = 1;
    if (path == StopFlushPath::kStepGated) cfg.drain_step_gated = true;
    DrainHarness h(cfg);
    const auto first = pattern(64, 11);
    const auto second = pattern(64, 13);
    auto* device_first = upload(first, h.stream);
    auto* device_second = upload(second, h.stream);
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_first, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->force_flush_and_wait();
    std::vector<ring::DrainTask> held;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), held);
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_second, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));

    std::future<void> forced;
    if (path == StopFlushPath::kForced) {
        forced = std::async(std::launch::async, [&] { h.drain->force_flush_and_wait(); });
    } else if (path == StopFlushPath::kAutonomous) {
        h.drain->notify();
    } else {
        h.drain->allow_flush_step(2, h.stream);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // The batch's ring slots are released before its staging wait, so the
    // producers are not held back while the consumer is slow.
    EXPECT(h.drain->cpu_task_tail_committed() == 2);
    auto stopping = std::async(std::launch::async, [&] { h.drain->stop(); });
    // stop() waits for the consumer: nothing published is dropped.
    EXPECT(stopping.wait_for(std::chrono::milliseconds(300)) ==
           std::future_status::timeout);
    for (const auto& task : held) h.release(task);
    EXPECT(stopping.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    stopping.get();
    if (forced.valid()) {
        EXPECT(forced.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        forced.get();
    }
    bool failed = false;
    try { h.drain->rethrow_drain_failure(); }
    catch (const std::runtime_error&) { failed = true; }
    EXPECT(!failed);
    h.drain->signal_p2p_stop();  // a lost batch then fails instead of hanging
    std::vector<ring::DrainTask> rest;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), rest);
    EXPECT(rest.size() == 1);
    if (rest.size() == 1) {
        EXPECT(rest[0].data_len1 == second.size());
        EXPECT(std::memcmp(rest[0].data_ptr1, second.data(), second.size()) == 0);
    }
    for (const auto& task : rest) h.release(task);
    CUDA_CHECK(cudaFree(device_first));
    CUDA_CHECK(cudaFree(device_second));
}

static void test_stop_during_staging_waits() {
    for (auto path : {StopFlushPath::kForced, StopFlushPath::kAutonomous,
                      StopFlushPath::kStepGated}) {
        stop_during_a_staging_wait(path);
    }
}

static void test_final_flush_larger_than_staging_delivers_everything() {
    banner("final flush larger than free staging delivers every record in order");
    auto cfg = make_config(256);
    cfg.pinned_staging_bytes = 64;
    DrainHarness h(cfg);
    std::vector<std::vector<uint8_t>> sources;
    std::vector<uint8_t*> devices;
    for (uint8_t seed = 21; seed < 24; ++seed) {
        sources.push_back(pattern(64, seed));
        devices.push_back(upload(sources.back(), h.stream));
        h.drain->reserve(64, 1);
        ring::launch_producer_static(h.allocated.state(), devices.back(), 64, 0, h.stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    std::vector<std::vector<uint8_t>> received;
    auto consumer = std::async(std::launch::async, [&] {
        while (received.size() < sources.size()) {
            const uint64_t n = h.drain->wait_for_tasks();
            if (n == 0) break;  // stopped with nothing left to deliver
            std::vector<ring::DrainTask> tasks;
            h.drain->pop_tasks(n, tasks);
            for (const auto& task : tasks) {
                received.emplace_back(task.data_ptr1, task.data_ptr1 + task.data_len1);
                h.release(task);
            }
        }
    });
    h.drain->stop();  // the whole backlog goes through the final flush
    h.drain->signal_p2p_stop();
    EXPECT(consumer.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    EXPECT(received == sources);
    bool failed = false;
    try { h.drain->rethrow_drain_failure(); }
    catch (const std::runtime_error&) { failed = true; }
    EXPECT(!failed);
    for (auto* device : devices) CUDA_CHECK(cudaFree(device));
}

static void test_requests_after_stop_raise() {
    banner("flush and pause requests after stop() raise \"drain stopped\"");
    DrainHarness h(make_config(4096));
    h.drain->stop();
    auto raises = [](auto call) {
        try { call(); }
        catch (const std::runtime_error& error) {
            return std::string(error.what()).find("drain stopped") != std::string::npos;
        }
        return false;
    };
    EXPECT(raises([&] { h.drain->force_flush_and_wait(); }));
    EXPECT(raises([&] {
        h.drain->force_flush_and_wait_until(
            std::chrono::steady_clock::now() + std::chrono::seconds(1));
    }));
    EXPECT(raises([&] { h.drain->pause_after_flush_and_wait(); }));
}

static void test_requests_during_the_final_flush_are_settled() {
    banner("during the final flush a flush request is settled and a pause raises \"drain stopped\"");
    auto cfg = make_config(256);
    cfg.pinned_staging_bytes = 64;
    DrainHarness h(cfg);
    const auto first = pattern(64, 41);
    const auto second = pattern(64, 43);
    auto* device_first = upload(first, h.stream);
    auto* device_second = upload(second, h.stream);
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_first, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->force_flush_and_wait();
    std::vector<ring::DrainTask> held;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), held);
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_second, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    // The second record is below every flush threshold: the final flush
    // takes it and waits for the staging the first one holds.
    auto stopping = std::async(std::launch::async, [&] { h.drain->stop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(stopping.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    auto flush = std::async(std::launch::async, [&] { h.drain->force_flush_and_wait(); });
    auto pause = std::async(std::launch::async, [&]() -> std::string {
        try {
            h.drain->pause_after_flush_and_wait();
            return "token";
        } catch (const std::runtime_error& error) {
            return error.what();
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(flush.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    EXPECT(pause.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    for (const auto& task : held) h.release(task);
    EXPECT(stopping.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    stopping.get();
    EXPECT(flush.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    flush.get();
    EXPECT(pause.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    EXPECT(pause.get().find("drain stopped") != std::string::npos);
    h.drain->signal_p2p_stop();
    std::vector<ring::DrainTask> rest;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), rest);
    EXPECT(rest.size() == 1);
    if (rest.size() == 1) {
        EXPECT(rest[0].data_len1 == second.size());
        EXPECT(std::memcmp(rest[0].data_ptr1, second.data(), second.size()) == 0);
    }
    for (const auto& task : rest) h.release(task);
    CUDA_CHECK(cudaFree(device_first));
    CUDA_CHECK(cudaFree(device_second));
}

static void test_window_resume_with_no_deadline_is_answered() {
    banner("a window switch whose deadline is the clock's end is answered, not failed");
    ring::D2HWindowModeController mode(3);
    OneAdmissionController controller(64);
    controller.enabled = false;
    DrainHarness h(make_config(4096), &controller, &mode);
    const auto never = std::chrono::steady_clock::time_point::max();
    auto answered = [&](bool suspended) {
        try { return h.drain->set_window_suspended_until(suspended, 0, never); }
        catch (const std::runtime_error&) { return false; }
    };
    EXPECT(answered(true));
    EXPECT(h.drain->window_suspended());
    EXPECT(answered(false));
    EXPECT(!h.drain->window_suspended());
    bool failed = false;
    try { h.drain->rethrow_drain_failure(); }
    catch (const std::runtime_error&) { failed = true; }
    EXPECT(!failed);
}

static void test_pause_queued_at_stop_raises() {
    banner("a pause queued behind a held pause raises \"drain stopped\" at stop()");
    DrainHarness h(make_config(4096));
    const ring::DrainPauseToken token = h.drain->pause_after_flush_and_wait();
    auto queued = std::async(std::launch::async, [&]() -> std::string {
        try {
            h.drain->pause_after_flush_and_wait();
            return "token";
        } catch (const std::runtime_error& error) {
            return error.what();
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(queued.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    auto stopping = std::async(std::launch::async, [&] { h.drain->stop(); });
    EXPECT(stopping.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    stopping.get();
    EXPECT(queued.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    EXPECT(queued.get().find("drain stopped") != std::string::npos);
    h.drain->resume(token);  // the held pause is still released cleanly
}

static void test_window_switch_timeout_under_staging_pressure() {
    banner("resume timeout under host backpressure stays suspended and keeps the batch");
    auto cfg = make_config(128);
    cfg.pinned_staging_bytes = 64;  // one record fills staging, not the ring
    cfg.recurring_d2h_windows.fallback_entry_threshold = 0;  // never batch
    ring::D2HWindowModeController mode(3);
    OneAdmissionController controller(64);
    controller.enabled = false;
    DrainHarness h(cfg, &controller, &mode);
    EXPECT(h.drain->set_window_suspended_until(true, 0,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    const auto first = pattern(64, 7);
    const auto second = pattern(64, 9);
    auto* device_first = upload(first, h.stream);
    auto* device_second = upload(second, h.stream);
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_first, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));
    h.drain->force_flush_and_wait();
    auto n = h.drain->wait_for_tasks();
    std::vector<ring::DrainTask> held;
    h.drain->pop_tasks(n, held); // Keep all staging bytes busy.
    h.drain->reserve(64, 1);
    ring::launch_producer_static(h.allocated.state(), device_second, 64, 0, h.stream);
    CUDA_CHECK(cudaStreamSynchronize(h.stream));

    // The resume flush cannot get staging by the deadline: it reports a
    // timeout, stays suspended and does not fail the drain.
    EXPECT(!h.drain->set_window_suspended_until(false, 2,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
    EXPECT(h.drain->window_suspended());
    bool failed = false;
    try { h.drain->rethrow_drain_failure(); }
    catch (const std::runtime_error&) { failed = true; }
    EXPECT(!failed);

    // The timed-out batch stayed pending: once staging frees it is
    // delivered exactly once, and a retried resume succeeds.
    for (const auto& task : held) h.release(task);
    h.drain->force_flush_and_wait();
    std::vector<ring::DrainTask> rest;
    h.drain->pop_tasks(h.drain->wait_for_tasks(), rest);
    EXPECT(rest.size() == 1);
    if (rest.size() == 1) {
        EXPECT(rest[0].data_len1 + rest[0].data_len2 == second.size());
        EXPECT(std::memcmp(rest[0].data_ptr1, second.data(), rest[0].data_len1) == 0);
    }
    EXPECT(h.drain->set_window_suspended_until(false, 2,
        std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    EXPECT(!h.drain->window_suspended());
    for (const auto& task : rest) h.release(task);
    h.drain->stop();
    CUDA_CHECK(cudaFree(device_first));
    CUDA_CHECK(cudaFree(device_second));
}

static void test_record_engine_refuses_windows_with_step_gated_drain() {
    banner("windows with a step-gated drain are refused at ring creation");
    auto cfg = make_config(4096);
    cfg.drain_step_gated = true;
    cfg.recurring_d2h_windows.enabled = true;
    bool refused = false;
    try {
        ring::RingEngine engine(cfg, std::shared_ptr<ring::RecordSinkLease>{},
                                ring::RecordFailurePolicy::kRaiseAtProducer);
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("step_gated") != std::string::npos;
    }
    EXPECT(refused);

    ring_py::RingConfig py_cfg;
    py_cfg.task_ring_entries = 16;
    py_cfg.payload_ring_bytes = 4096;
    py_cfg.pinned_staging_bytes = 4096;
    py_cfg.drain_policy = "step_gated";
    py_cfg.recurring_d2h_windows.enabled = true;
    refused = false;
    try {
        ring_py::RingEnginePy engine(py_cfg, std::shared_ptr<ring::RecordSink>{});
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("step_gated") != std::string::npos;
    }
    EXPECT(refused);
}

int main() {
    test_suspended_capacity_flush_does_not_count();
    test_window_switch_timeout_under_staging_pressure();
    test_record_engine_refuses_windows_with_step_gated_drain();
    test_stop_during_staging_waits();
    test_final_flush_larger_than_staging_delivers_everything();
    test_requests_after_stop_raise();
    test_pause_queued_at_stop_raises();
    test_requests_during_the_final_flush_are_settled();
    test_window_resume_with_no_deadline_is_answered();
    test_record_engine_stop_waits_for_a_slow_sink();
    test_stop_ends_a_resume_waiting_for_staging();
    test_window_fallback_default_and_zero_bytes(false);
    test_window_fallback_default_and_zero_bytes(true);
    test_suspended_window_uses_batched_threshold(1);
    test_suspended_window_uses_batched_threshold(4);
    test_suspend_resume_does_not_flush_sink();
    test_resume_rejects_missing_publication();
    setbuf(stdout, nullptr);
    ring::set_ring_null_mode(false);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("test_ring_engine (current drain pipeline)\n");
    test_ring_geometry_requires_payload_alignment();
    test_native_reservation_uses_transport_alignment();
    test_reserve_one_refuses_without_a_free_task_slot();
    test_ring_room_saturates_past_capacity();
    test_eager_safety_net_delivers_past_the_task_ring();
    test_record_ring_refuses_every_legacy_producer_entry();
    test_delivery_barrier_returns_once_the_consumer_thread_exits();
    test_static_force_flush();
    test_prefix_force_flush();
    test_chunked_short_then_static_preserves_payload_offset();
    test_repeated_wrap_delivery();
    test_zero_byte_delivery();
    test_zero_byte_record_reclaims_full_upper_bound();
    test_cpu_direct_does_not_touch_ring_accounting();
    test_record_reservation_reclaims_per_entry();
    test_timed_drain_flush_uses_request_generations();
    test_drain_worker_binds_owner_device();
    test_record_flush_bounds_current_stream_prefix_wait();
    test_record_flush_reaches_sink_durability_boundary();
    test_raise_policy_skips_the_step_and_raises_at_the_next();
    test_disable_capture_skips_the_step_and_resumes();
    test_a_stall_budget_needs_a_bounded_sink_admission();
    test_a_stall_budget_needs_begin_record_step();
    test_a_sink_past_its_admission_bound_is_a_ring_failure();
    test_a_failed_sink_flush_latches_the_runtime();
    test_active_window_mode_suppresses_batched_drain();
    test_drain_reports_observation_gaps_before_blocking_flushes();
    test_window_admission_rounds_to_complete_record_prefix();
    test_generic_pause_blocks_decisions_until_matching_resume();
    test_overlapping_pause_requests_serialise();
    test_packed_progress_reset_marker_and_graph_replay();
    test_multiple_pending_window_definitions();
    test_terminal_fallback_definition_returns_false();
    test_legacy_engine_rejects_recurring_window_configuration();

    std::printf("Results: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
