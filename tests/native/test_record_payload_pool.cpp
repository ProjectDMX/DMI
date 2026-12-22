// Record payload pool: BufferPool settings and the record path's use of them.
//
// 1. Default settings keep BufferPool's sizing (power-of-two classes, 64 KiB
//    floor), 64-byte alignment, and an undefined tensor on failure.
// 2. Record settings (as RecordP2PThread uses them): blocks rounded up to
//    2 MiB, 2 MiB-aligned; nothing under 1 MiB; a returned block is reused;
//    the idle cap frees what exceeds it; a failed allocation throws.
// 3. RecordP2PThread: record_pool_cap_bytes == 0 delivers exact-size
//    payloads; with a pool, 1 MiB and larger payloads are pooled and smaller
//    ones are not; a zero-byte payload is delivered; the bytes always equal
//    the source.
// 4. RecordP2PThread::stop() frees the pool's idle blocks; payloads the sink
//    still holds keep their bytes and are freed, not cached, when released.
//
// Compiles the real p2p_thread.cpp and record_consumer.cpp against ATen (CPU
// only).  The DrainThread is never started: its constructor is replaced
// below so no CUDA API runs.  Built and run by
// tests/test_record_payload_pool.py.

#include <ATen/ATen.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

#include "ring/drain_thread.h"
#include "ring/pooled_block.h"
#include "ring/record_sink.h"
// The test drives the private record processing entry point directly and
// reads the pool's shared state, which outlives the pool.
#define private public
#include "ring/buffer_pool.h"
#include "ring/p2p_thread.h"
#undef private

extern "C" cudaError_t cudaFreeHost(void*) { std::abort(); }

namespace ring {
DrainThread::DrainThread(RingState& rs, PinnedStaging& st, const RingConfig& cfg,
                         D2HGrantController*, D2HWindowModeController*,
                         std::function<void()>)
    : ring_(rs), staging_(st), cfg_(cfg) {}
DrainThread::~DrainThread() noexcept = default;
// Staging is never used here (every task has alloc_bytes == 0).
void DrainThread::notify_staging_freed_bytes(uint64_t) { std::abort(); }
// Window pauses are never requested here.
DrainPauseToken DrainThread::pause_after_flush_and_wait() { std::abort(); }
void DrainThread::resume(DrainPauseToken) { std::abort(); }
}  // namespace ring

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

constexpr uint64_t KiB = 1024, MiB = 1024 * KiB;

uint64_t address(const at::Tensor& t) {
    return reinterpret_cast<uint64_t>(t.data_ptr());
}

ring::BufferPoolSettings record_settings() {
    ring::BufferPoolSettings s;
    s.min_bytes = 1 * MiB;
    s.granule = 2 * MiB;
    s.alignment = 2 * MiB;
    s.huge_pages = true;
    s.throw_on_failure = true;
    return s;
}

void test_default_settings_unchanged() {
    ring::BufferPool pool(16 * MiB);
    for (uint64_t n : {uint64_t{1}, 64 * KiB, 64 * KiB + 1, 1 * MiB, 3 * MiB})
        check(pool.capacity(n) == ring::BufferPool::capacity_for(n),
              "default: instance size equals the static size class for " +
                  std::to_string(n));
    at::Tensor small = pool.acquire(1);
    check(small.defined(), "default: 1 byte is pooled");
    check(ring::pooled_block_capacity(small) == 64 * KiB,
          "default: 1 byte uses the 64 KiB class");
    check(address(small) % 64 == 0, "default: 64-byte alignment");
    check(!pool.acquire(1ULL << 50).defined(),
          "default: a failed allocation returns an undefined tensor");
}

void test_record_settings() {
    ring::BufferPool pool(4 * MiB, record_settings());
    // misc's formula: round up to a multiple of 2 MiB.
    for (uint64_t n : {1 * MiB, 1 * MiB + 1, 128 * MiB, 130 * MiB + 5}) {
        const uint64_t want = (n + 2 * MiB - 1) / (2 * MiB) * (2 * MiB);
        check(pool.capacity(n) == want, "record: size of " + std::to_string(n));
    }
    check(!pool.acquire(0).defined(), "record: 0 bytes is not pooled");
    check(!pool.acquire(1 * MiB - 1).defined(), "record: < 1 MiB is not pooled");

    at::Tensor a = pool.acquire(3 * MiB);
    at::Tensor b = pool.acquire(3 * MiB);
    check(a.defined() && b.defined(), "record: 3 MiB is pooled");
    check(ring::pooled_block_capacity(a) == 4 * MiB, "record: 3 MiB uses 4 MiB");
    check(a.nbytes() == 3 * MiB, "record: tensor has the requested length");
    check(address(a) % (2 * MiB) == 0 && address(b) % (2 * MiB) == 0,
          "record: blocks are 2 MiB-aligned");
    const uint64_t a_addr = address(a);
    a.fill_(7);
    a = at::Tensor{};  // returned: idle 4 MiB, at the cap
    b = at::Tensor{};  // would exceed the 4 MiB cap: freed
    check(pool.idle_bytes() == 4 * MiB, "record: the idle cap frees the excess");
    at::Tensor c = pool.acquire(3 * MiB);
    check(address(c) == a_addr, "record: a returned block is reused");
    check(pool.idle_bytes() == 0, "record: the reused block left the free list");

    bool threw = false;
    try {
        pool.acquire(1ULL << 50);
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    check(threw, "record: a failed allocation throws std::bad_alloc");
}

class CapturingSink final : public ring::RecordSink {
public:
    void submit(ring::RecordEnvelope envelope) override {
        submitted.push_back(std::move(envelope));
    }
    bool flush_and_wait(Duration) override { return true; }
    void rethrow_if_failed() const override {}
    std::vector<ring::RecordEnvelope> submitted;
};

ring::RecordDescriptor one_row() {
    ring::RecordDescriptor d;
    d.layout = "values";
    d.rows = {{std::vector<ring::EncodedRecordCell>{
        std::string("row"), ring::PayloadSlice{}}}};
    return d;
}

// Process one staging-copy task per source through a RecordP2PThread with the
// given pool cap; returns the delivered payloads.
std::vector<at::Tensor> deliver(uint64_t pool_cap,
                                const std::vector<at::Tensor>& sources) {
    ring::RingState state{};
    ring::PinnedStaging staging;
    ring::RingConfig cfg;
    ring::DrainThread drain(state, staging, cfg);
    auto sink = std::make_shared<CapturingSink>();
    ring::RecordP2PThread p2p(drain, sink,
                              ring::RecordFailurePolicy::kRaiseAtProducer, pool_cap);
    std::vector<ring::DrainTask> tasks;
    for (const at::Tensor& src : sources) {
        p2p.consumer().push_descriptor(one_row());
        ring::DrainTask task;
        task.tensor_total_bytes = src.nbytes();
        // Two staging ranges, as a payload that wraps the ring.
        const uint64_t first = src.nbytes() / 3;
        task.data_ptr1 = static_cast<uint8_t*>(src.data_ptr());
        task.data_len1 = first;
        task.data_ptr2 = static_cast<uint8_t*>(src.data_ptr()) + first;
        task.data_len2 = src.nbytes() - first;
        tasks.push_back(task);
    }
    p2p.process(tasks);
    check(!p2p.consumer().failed(), "deliver: no consumer failure");
    std::vector<at::Tensor> out;
    for (auto& e : sink->submitted) out.push_back(e.payload);
    return out;
}

at::Tensor source(uint64_t nbytes, int seed) {
    return (at::arange(static_cast<int64_t>(nbytes), at::kLong) * 7 + seed)
        .to(at::kByte);
}

void test_record_thread_uses_the_pool_only_when_enabled() {
    const std::vector<at::Tensor> sources = {
        source(3 * MiB, 1), source(512 * KiB, 2), source(0, 3)};
    for (uint64_t cap : {uint64_t{0}, 64 * MiB}) {
        const std::string tag = "cap " + std::to_string(cap) + ": ";
        auto got = deliver(cap, sources);
        check(got.size() == sources.size(), tag + "every payload is delivered");
        if (got.size() != sources.size()) continue;
        for (size_t i = 0; i < got.size(); ++i)
            check(got[i].nbytes() == sources[i].nbytes() &&
                      at::equal(got[i], sources[i]),
                  tag + "payload " + std::to_string(i) + " bytes equal the source");
        const bool pooled = cap > 0;
        check((ring::pooled_block_capacity(got[0]) == 4 * MiB) == pooled,
              tag + "3 MiB payload pooled iff the pool is on");
        check(!pooled || address(got[0]) % (2 * MiB) == 0,
              tag + "pooled payload is 2 MiB-aligned");
        check(ring::pooled_block_capacity(got[1]) == 0,
              tag + "512 KiB payload is never pooled");
        check(got[2].nbytes() == 0, tag + "zero-byte payload delivered");
    }
}

uint64_t idle_bytes(const ring::BufferPool::State& state) {
    std::lock_guard<std::mutex> lk(state.mu);
    return state.idle_bytes;
}

void test_record_thread_stop_frees_the_pool() {
    ring::RingState state{};
    ring::PinnedStaging staging;
    ring::RingConfig cfg;
    ring::DrainThread drain(state, staging, cfg);
    auto sink = std::make_shared<CapturingSink>();
    ring::RecordP2PThread p2p(drain, sink,
                              ring::RecordFailurePolicy::kRaiseAtProducer, 64 * MiB);
    std::vector<at::Tensor> sources;
    std::vector<ring::DrainTask> tasks;
    for (int i = 0; i < 16; ++i) {
        sources.push_back(source(3 * MiB, i));
        p2p.consumer().push_descriptor(one_row());
        ring::DrainTask task;
        task.tensor_total_bytes = 3 * MiB;
        task.data_ptr1 = static_cast<uint8_t*>(sources.back().data_ptr());
        task.data_len1 = 3 * MiB;
        task.data_ptr2 = nullptr;
        task.data_len2 = 0;
        tasks.push_back(task);
    }
    p2p.process(tasks);
    check(!p2p.consumer().failed(), "stop: no consumer failure");
    check(sink->submitted.size() == sources.size(), "stop: every payload is delivered");
    if (sink->submitted.size() != sources.size()) return;
    // Observes the pool's shared state, which the outstanding payloads keep.
    const std::shared_ptr<ring::BufferPool::State> pool_state = p2p.pool_->state_;
    sink->submitted.erase(sink->submitted.begin());  // returned before stop
    check(idle_bytes(*pool_state) == 4 * MiB, "stop: a returned block is idle before stop");

    p2p.stop();
    check(idle_bytes(*pool_state) == 0, "stop: the idle blocks are freed");
    for (size_t i = 0; i < sink->submitted.size(); ++i)
        check(at::equal(sink->submitted[i].payload, sources[i + 1]),
              "stop: outstanding payload " + std::to_string(i) +
                  " bytes equal the source");
    for (auto& envelope : sink->submitted) {
        envelope.payload = at::Tensor{};
        check(idle_bytes(*pool_state) == 0,
              "stop: a payload released after stop is freed, not cached");
    }
}

}  // namespace

int main() {
    test_default_settings_unchanged();
    test_record_settings();
    test_record_thread_uses_the_pool_only_when_enabled();
    test_record_thread_stop_frees_the_pool();
    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
