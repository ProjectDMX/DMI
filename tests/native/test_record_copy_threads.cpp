// Record staging copy across threads (RecordP2PThread copy settings).
//
// 1. Bytes: every thread count, record size and staging split delivers the
//    source bytes, with and without the payload pool.
// 2. Settings: a RingConfig value (> 0) wins over the environment, the
//    environment over the defaults (1 thread, 8 MiB); an invalid environment
//    value throws std::invalid_argument naming the variable.
// 3. The effective settings are printed once per RecordP2PThread, at its
//    first copied record; a thread that copies nothing prints nothing.
// 4. Workers start only at the first parallel copy and are joined when the
//    RecordP2PThread is destroyed.
//
// Compiles the real p2p_thread.cpp and record_consumer.cpp against ATen (CPU
// only), with the DrainThread stand-in of test_record_payload_pool.cpp.
// Built and run by tests/test_record_copy_threads.py.

#include <ATen/ATen.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ring/drain_thread.h"
#include "ring/record_sink.h"
// The test drives the private record processing entry point directly.
#define private public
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

at::Tensor source(uint64_t nbytes, int seed) {
    return (at::arange(static_cast<int64_t>(nbytes), at::kLong) * 7 + seed)
        .to(at::kByte);
}

// One RecordP2PThread with its stand-in drain and capturing sink.
struct Harness {
    ring::RingState state{};
    ring::PinnedStaging staging;
    ring::RingConfig cfg;
    ring::DrainThread drain{state, staging, cfg};
    std::shared_ptr<CapturingSink> sink = std::make_shared<CapturingSink>();
    std::unique_ptr<ring::RecordP2PThread> p2p;

    Harness(uint64_t threads, uint64_t min_bytes, uint64_t pool_cap = 0)
        : p2p(std::make_unique<ring::RecordP2PThread>(
              drain, sink, ring::RecordFailurePolicy::kRaiseAtProducer,
              pool_cap, threads, min_bytes)) {}

    // Delivers src as one staging-copy task whose first range holds `split`
    // bytes; returns the delivered payload.
    at::Tensor deliver(const at::Tensor& src, uint64_t split) {
        p2p->consumer().push_descriptor(one_row());
        ring::DrainTask task;
        task.tensor_total_bytes = src.nbytes();
        task.data_ptr1 = static_cast<uint8_t*>(src.data_ptr());
        task.data_len1 = split;
        task.data_ptr2 = static_cast<uint8_t*>(src.data_ptr()) + split;
        task.data_len2 = src.nbytes() - split;
        std::vector<ring::DrainTask> tasks{task};
        const size_t before = sink->submitted.size();
        p2p->process(tasks);
        check(!p2p->consumer().failed(), "deliver: no consumer failure");
        if (sink->submitted.size() != before + 1) return at::Tensor{};
        return sink->submitted.back().payload;
    }
};

size_t thread_count() {
    size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        (void)entry;
        ++n;
    }
    return n;
}

// Runs fn with stderr redirected to a file; returns what it wrote.
template <typename Fn>
std::string capture_stderr(Fn fn) {
    std::fflush(stderr);
    char path[] = "/tmp/dmi_copy_threads_XXXXXX";
    const int fd = mkstemp(path);
    const int saved = dup(2);
    dup2(fd, 2);
    fn();
    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);
    close(fd);
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::remove(path);
    return text;
}

size_t count(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos;
         at = text.find(needle, at + 1))
        ++n;
    return n;
}

void test_bytes() {
    const uint64_t min = 1 * MiB;
    for (uint64_t threads : {1, 2, 3, 4, 7}) {
        for (uint64_t pool : {uint64_t{0}, 64 * MiB}) {
            Harness h(threads, min, pool);
            for (uint64_t n : {uint64_t{0}, uint64_t{1}, min - 1, min, min + 1,
                               13 * MiB + 5}) {
                const at::Tensor src = source(n, static_cast<int>(n % 251));
                const uint64_t slice = (n + threads - 1) / threads;
                for (uint64_t split : {uint64_t{0}, std::min<uint64_t>(n, 1), n / 2,
                                       std::min(n, slice), n}) {
                    const at::Tensor got = h.deliver(src, split);
                    check(got.defined() && got.nbytes() == n && at::equal(got, src),
                          "bytes: threads " + std::to_string(threads) + " pool " +
                              std::to_string(pool) + " size " + std::to_string(n) +
                              " split " + std::to_string(split));
                }
            }
        }
    }
}

uint64_t threads_of(const Harness& h) { return h.p2p->copy_threads_; }
uint64_t min_of(const Harness& h) { return h.p2p->copy_parallel_min_bytes_; }

void expect_invalid(const char* name, const char* value) {
    setenv(name, value, 1);
    bool threw = false;
    try {
        Harness h(0, 0);
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find(name) != std::string::npos;
    }
    unsetenv(name);
    check(threw, std::string("settings: ") + name + "=" + value +
                     " throws invalid_argument naming the variable");
}

void test_settings() {
    unsetenv("DMI_P2P_COPY_THREADS");
    unsetenv("DMI_P2P_COPY_PARALLEL_MIN_BYTES");
    {
        Harness h(0, 0);
        check(threads_of(h) == 1 && min_of(h) == 8 * MiB, "settings: defaults 1 / 8 MiB");
    }
    setenv("DMI_P2P_COPY_THREADS", "3", 1);
    setenv("DMI_P2P_COPY_PARALLEL_MIN_BYTES", "4096", 1);
    {
        Harness h(0, 0);
        check(threads_of(h) == 3 && min_of(h) == 4096, "settings: env when config unset");
    }
    {
        Harness h(5, 2 * MiB);
        check(threads_of(h) == 5 && min_of(h) == 2 * MiB, "settings: config wins over env");
    }
    setenv("DMI_P2P_COPY_PARALLEL_MIN_BYTES", "0", 1);
    {
        Harness h(0, 0);
        check(min_of(h) == 0, "settings: env threshold 0 is valid");
    }
    unsetenv("DMI_P2P_COPY_THREADS");
    unsetenv("DMI_P2P_COPY_PARALLEL_MIN_BYTES");
    for (const char* bad : {"-1", "abc", "8MiB", "", " 4", "+4",
                            "18446744073709551616"})
        expect_invalid("DMI_P2P_COPY_THREADS", bad);
    expect_invalid("DMI_P2P_COPY_THREADS", "0");
    for (const char* bad : {"-1", "8MiB", "18446744073709551616"})
        expect_invalid("DMI_P2P_COPY_PARALLEL_MIN_BYTES", bad);
}

void test_print_once_per_thread() {
    const std::string text = capture_stderr([] {
        Harness a(2, 1 * MiB), b(3, 2 * MiB), idle(4, 1 * MiB);
        const at::Tensor src = source(3 * MiB, 1);
        a.deliver(src, 0);
        a.deliver(src, 0);
        b.deliver(src, 0);
        b.deliver(src, 0);
    });
    check(count(text, "DMI_EFFECTIVE_P2P_COPY_THREADS=2 (persistent workers)") == 1,
          "print: first thread prints its thread count once");
    check(count(text, "DMI_EFFECTIVE_P2P_COPY_PARALLEL_MIN_BYTES=1048576") == 1,
          "print: first thread prints its threshold once");
    check(count(text, "DMI_EFFECTIVE_P2P_COPY_THREADS=3 (persistent workers)") == 1,
          "print: second thread prints its own values once");
    check(count(text, "DMI_EFFECTIVE_P2P_COPY_THREADS=") == 2,
          "print: a thread that copied nothing prints nothing");
}

void test_workers_lifecycle() {
    // Sources first: ATen may start its own threads on first use.
    const at::Tensor small = source(512 * KiB, 1), large = source(3 * MiB, 2);
    const size_t base = thread_count();
    {
        Harness h(4, 1 * MiB);
        h.deliver(small, 0);
        check(thread_count() == base, "lifecycle: no workers below the threshold");
        h.deliver(large, 0);
        check(thread_count() == base + 3, "lifecycle: 3 workers after a parallel copy");
        h.deliver(large, 0);
        check(thread_count() == base + 3, "lifecycle: workers are reused");
    }
    check(thread_count() == base, "lifecycle: workers joined at destruction");
}

}  // namespace

int main() {
    test_bytes();
    test_settings();
    test_print_once_per_thread();
    test_workers_lifecycle();
    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
