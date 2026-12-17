// ring/ring_engine.cu -- RingEngine implementation (compiled with nvcc because
// it owns AllocatedRing which calls task_ring_init / cudaMemsetAsync).

#include "ring_engine.h"
#include "record_stall_budget.h"

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ring {

namespace {

RingConfig validate_legacy_config(const RingConfig& config) {
    if (config.recurring_d2h_windows.enabled) {
        throw std::invalid_argument(
            "recurring D2H windows require the HookPointV1 record engine");
    }
    return config;
}

RingConfig validate_record_config(const RingConfig& config) {
    if (config.drain_step_gated && config.recurring_d2h_windows.enabled) {
        throw std::invalid_argument(
            "recurring D2H windows cannot be combined with drain_policy 'step_gated'");
    }
    return config;
}

int current_device() {
    int device = -1;
    const cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string("RingEngine: cudaGetDevice failed: ") +
            cudaGetErrorString(error));
    }
    return device;
}

}  // namespace

// Resolves producer_large_blocks (RingConfig > DMI_PRODUCER_LARGE_BLOCKS >
// unset) into this engine's RingState, with its print-once flag.
void RingEngine::init_producer_large_blocks() {
    constexpr uint64_t kMax = (1ULL << 31) - 1;  // CUDA's grid x limit
    uint64_t blocks = cfg_.producer_large_blocks;
    if (blocks > kMax) {
        throw std::invalid_argument(
            "RingConfig: producer_large_blocks must be at most 2^31 - 1, got " +
            std::to_string(blocks));
    }
    if (blocks == 0) {
        if (const char* v = std::getenv("DMI_PRODUCER_LARGE_BLOCKS")) {
            const char* end = v + std::strlen(v);
            const auto [last, ec] = std::from_chars(v, end, blocks);
            if (v == end || ec != std::errc() || last != end || blocks == 0 ||
                blocks > kMax) {
                throw std::invalid_argument(
                    std::string("DMI_PRODUCER_LARGE_BLOCKS must be an integer in "
                                "1 .. 2^31 - 1, got \"") + v + "\"");
            }
        }
    }
    ring_.state().producer_large_blocks = static_cast<uint32_t>(blocks);
    ring_.state().producer_large_blocks_printed = &producer_large_blocks_printed_;
}

RingEngine::RingEngine(const RingConfig& cfg, ring_py::TensorMetaFifo& fifo,
                       SubmitFn submit_fn, BatchSink batch_sink)
    : cfg_(validate_legacy_config(cfg)), ring_(cfg_)
{
    if (cfg_.payload_ring_bytes % PAYLOAD_ALIGN != 0) {
        throw std::runtime_error("RingConfig: payload_ring_bytes must be a multiple of "
                                 "PAYLOAD_ALIGN (wrap offset alignment)");
    }

    if (cfg_.drain_poll_timeout_us == 0) {
        throw std::runtime_error("RingConfig: drain_poll_timeout_us must be > 0. "
            "The drain thread must poll periodically to process entries "
            "published mid-forward.");
    }

    auto* buf = ring_.state().payload_buf;
    if (reinterpret_cast<uintptr_t>(buf) % PAYLOAD_ALIGN != 0) {
        throw std::runtime_error("RingEngine: payload_buf is not PAYLOAD_ALIGN-aligned "
                                 "(unexpected: cudaMalloc guarantees >= 256-byte alignment)");
    }

    init_producer_large_blocks();

    const uint64_t staging_bytes = cfg.effective_staging_bytes();
    staging_.init(staging_bytes);

    drain_ = std::make_unique<DrainThread>(ring_.state(), staging_, cfg_);
    p2p_   = std::make_unique<P2PThread>(*drain_, fifo, cfg_, std::move(submit_fn),
                                         std::move(batch_sink));
}

bool RingEngine::drain_to_sink_and_wait(uint32_t timeout_ms) {
    if (timeout_ms == 0) return drain_to_sink_and_wait_until(std::nullopt);
    return drain_to_sink_and_wait_until(
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms));
}

bool RingEngine::drain_to_sink_and_wait_until(
    std::optional<std::chrono::steady_clock::time_point> deadline) {
    if (!p2p_) {
        throw std::logic_error(
            "drain_to_sink_and_wait is a legacy-ring barrier; record rings "
            "use flush_records_and_wait");
    }
    // Everything published is handed to the P2P queue by the flush, so the
    // enqueued count read afterwards covers every task produced so far.
    // One deadline bounds both phases: a flush stuck behind saturated
    // staging (slow consumer) times out like the final delivery wait.
    if (!deadline) {
        drain_->force_flush_and_wait();
        drain_->rethrow_drain_failure();
        return p2p_->wait_until_processed(drain_->tasks_enqueued(), 0);
    }
    if (!drain_->force_flush_and_wait_until(*deadline)) return false;
    drain_->rethrow_drain_failure();
    return p2p_->wait_until_processed_until(drain_->tasks_enqueued(), *deadline);
}

RingEngine::RingEngine(const RingConfig& cfg,
                       std::shared_ptr<RecordSinkLease> lease,
                       RecordFailurePolicy failure_policy)
    : cfg_(validate_record_config(cfg)), ring_(cfg),
      record_sink_lease_(std::move(lease))
{
    if (cfg_.payload_ring_bytes % PAYLOAD_ALIGN != 0) {
        throw std::runtime_error(
            "RingConfig: payload_ring_bytes must be a multiple of "
            "PAYLOAD_ALIGN (wrap offset alignment)");
    }
    if (cfg_.drain_poll_timeout_us == 0) {
        throw std::runtime_error(
            "RingConfig: drain_poll_timeout_us must be > 0. "
            "The drain thread must poll periodically to process entries "
            "published mid-forward.");
    }

    auto* buf = ring_.state().payload_buf;
    if (reinterpret_cast<uintptr_t>(buf) % PAYLOAD_ALIGN != 0) {
        throw std::runtime_error(
            "RingEngine: payload_buf is not PAYLOAD_ALIGN-aligned "
            "(unexpected: cudaMalloc guarantees >= 256-byte alignment)");
    }

    init_producer_large_blocks();

    staging_.init(cfg.effective_staging_bytes());
    recurring_d2h_windows_ = make_recurring_d2h_subsystem(
        cfg_.recurring_d2h_windows, current_device());
    drain_ = std::make_unique<DrainThread>(
        ring_.state(),
        staging_,
        cfg_,
        recurring_d2h_windows_
            ? &recurring_d2h_windows_->grant_controller() : nullptr,
        recurring_d2h_windows_
            ? &recurring_d2h_windows_->mode_controller() : nullptr,
        recurring_d2h_windows_
            ? std::function<void()>([this] {
                  recurring_d2h_windows_->record_capacity_forced_flush();
              })
            : std::function<void()>());
    record_sink_ = record_sink_lease_
        ? record_sink_lease_->claim() : nullptr;
    // stop() delivers everything published; it gives up only once the sink
    // has made no progress for longer than it may itself block a record.
    // A sink without an admission bound may block for good: wait as long.
    if (const auto bound = record_sink_ ? record_sink_->admission_bound()
                                        : std::nullopt) {
        drain_->set_final_flush_stall_limit(
            std::chrono::duration_cast<std::chrono::nanoseconds>(*bound) +
            record_drain_grace(cfg_.payload_ring_bytes, staging_.capacity()));
    }
    try {
        record_p2p_ = std::make_unique<RecordP2PThread>(
            *drain_, record_sink_, failure_policy, cfg_.record_pool_cap_bytes,
            cfg_.record_p2p_copy_threads, cfg_.record_p2p_copy_parallel_min_bytes);
    } catch (...) {
        release_record_sink();
        throw;
    }
}

RingEngine::~RingEngine() noexcept {
    if (drain_) {
        drain_->stop();
        drain_->signal_p2p_stop();
    }
    if (p2p_) p2p_->stop();
    if (record_p2p_) record_p2p_->stop();
    release_record_sink();
}

void RingEngine::init(cudaStream_t stream) {
    ring_.init(stream);
}

void RingEngine::start() {
    if (record_mode() && record_sink_released_) {
        throw std::logic_error(
            "record RingEngine cannot restart after stop");
    }
    drain_->start();
    if (p2p_) p2p_->start();
    if (record_p2p_) record_p2p_->start();
}

void RingEngine::stop() {
    // Guard against double-stop (benchmark _timed_close + engine.close).
    if (!drain_->is_running()) {
        release_record_sink();
        return;
    }

    cudaDeviceSynchronize();
    drain_->force_flush_and_wait();

    drain_->stop();
    drain_->signal_p2p_stop();
    if (p2p_) p2p_->stop();
    if (record_p2p_) record_p2p_->stop();
    release_record_sink();
}

void RingEngine::release_record_sink() noexcept {
    if (record_sink_released_) return;
    if (record_sink_lease_) record_sink_lease_->release();
    record_sink_released_ = true;
}

RecordConsumer& RingEngine::record_consumer() {
    if (!record_p2p_) {
        throw std::logic_error("record consumer requested from legacy ring");
    }
    return record_p2p_->consumer();
}

const RecordConsumer& RingEngine::record_consumer() const {
    if (!record_p2p_) {
        throw std::logic_error("record consumer requested from legacy ring");
    }
    return record_p2p_->consumer();
}

bool RingEngine::define_d2h_window_pattern(
    uint64_t period,
    std::vector<D2HWindowOffset> windows,
    std::optional<uint64_t> initial_counter,
    cudaStream_t framework_stream) {
    if (!recurring_d2h_windows_) {
        throw std::logic_error("recurring D2H windows are not enabled");
    }
    return recurring_d2h_windows_->define_pattern(
        period,
        std::move(windows),
        initial_counter,
        framework_stream,
        *drain_);
}

D2HWindowProgressState RingEngine::d2h_window_progress_state() const {
    if (!recurring_d2h_windows_) {
        throw std::logic_error("recurring D2H windows are not enabled");
    }
    return recurring_d2h_windows_->progress_state();
}

D2HWindowRuntimeSnapshot RingEngine::d2h_window_runtime_snapshot() const noexcept {
    if (!recurring_d2h_windows_) {
        return D2HWindowRuntimeSnapshot{};
    }
    return recurring_d2h_windows_->snapshot();
}

}  // namespace ring
