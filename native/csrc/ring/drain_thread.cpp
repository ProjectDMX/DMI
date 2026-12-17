// ring/drain_thread.cpp -- Batch drain thread implementation.
// Compiled with g++ (not nvcc); uses CUDA runtime C API via -lcudart.
//
// No condition tensor, no cuStreamWaitValue32, no large-tensor bypass.
// Space is guaranteed by the pre-forward capacity check in Python.

#include "drain_thread.h"
#include "d2h_window_mode.h"
#include "recurring_d2h_grant_controller.h"
#include "publication_word.h"
#include "ring_config.h"
#include "ring_debug.h"
#include "record_stall_budget.h"

#include <ATen/ATen.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <stdexcept>

namespace ring {

namespace {
int64_t steady_us(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        t.time_since_epoch()).count();
}
}  // namespace

namespace {

static inline bool publication_try_acquire(
    const uint64_t* slot, uint64_t& acquired_word) {
    acquired_word = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    return (acquired_word & PUBLICATION_READY) != 0;
}

static constexpr uint64_t publication_size(uint64_t acquired_word) {
    return acquired_word & PUBLICATION_SIZE_MASK;
}

static inline void publication_clear(uint64_t* slot) {
    __atomic_store_n(slot, uint64_t{0}, __ATOMIC_RELEASE);
}

void throw_cuda_failure(const char* operation, cudaError_t error) {
    if (error == cudaSuccess) return;
    throw std::runtime_error(
        std::string("DrainThread: ") + operation + " failed: " +
        cudaGetErrorString(error));
}

}  // namespace

// ---------------------------------------------------------------------------
DrainThread::DrainThread(
    RingState& rs,
    PinnedStaging& staging,
    const RingConfig& cfg,
    D2HGrantController* grant_controller,
    D2HWindowModeController* mode_controller,
    std::function<void()> capacity_flush_callback)
    : ring_(rs),
      staging_(staging),
      cfg_(cfg),
      grant_controller_(grant_controller),
      mode_controller_(mode_controller),
      capacity_flush_callback_(std::move(capacity_flush_callback))
{
    cudaError_t error = cudaGetDevice(&owner_device_);
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string("DrainThread: cudaGetDevice failed: ") +
            cudaGetErrorString(error));
    }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("DrainThread: cudaStreamCreate failed");
}

DrainThread::~DrainThread() noexcept {
    stop();
    // Grants left at stop were covered by the final flush.
    for (FlushGrant& grant : grants_) cudaEventDestroy(grant.event);
    grants_.clear();
    cudaStreamDestroy(stream_);
}

void DrainThread::start() {
    std::promise<cudaError_t> startup;
    std::future<cudaError_t> startup_result = startup.get_future();
    running_.store(true, std::memory_order_relaxed);
    try {
        thread_ = std::thread(
            [this, startup = std::move(startup)]() mutable {
                cudaError_t error = cudaSetDevice(owner_device_);
                startup.set_value(error);
                if (error != cudaSuccess) {
                    running_.store(false, std::memory_order_relaxed);
                    return;
                }
                loop();
            });
    } catch (...) {
        running_.store(false, std::memory_order_relaxed);
        throw;
    }

    cudaError_t error = startup_result.get();
    if (error != cudaSuccess) {
        if (thread_.joinable()) thread_.join();
        throw std::runtime_error(
            std::string("DrainThread: cudaSetDevice failed: ") +
            cudaGetErrorString(error));
    }
}

void DrainThread::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_.exchange(false)) return;
    }
    cv_.notify_all();
    flush_done_cv_.notify_all();
    // Staging waiters check running_ under staging_mu_, not mu_: taking it
    // here means none can miss this wake-up between its check and its wait.
    { std::lock_guard<std::mutex> lk(staging_mu_); }
    staging_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void DrainThread::set_final_flush_stall_limit(
    std::optional<std::chrono::nanoseconds> limit) {
    std::lock_guard<std::mutex> lk(mu_);
    final_flush_stall_limit_ = limit;
}

void DrainThread::notify() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        notified_ = true;
    }
    cv_.notify_one();
}

bool DrainThread::request_flush() {
    if (!is_running()) return false;
    {
        std::lock_guard<std::mutex> lk(mgmt_mu_);
        if (cpu_task_head_ <= cpu_task_tail_ ||
            cpu_task_head_ <= async_flush_until_task_) return false;
        async_flush_until_task_ = cpu_task_head_;
    }
    notify();
    return true;
}

// ---------------------------------------------------------------------------
// force_flush_and_wait -- signal drain thread to flush, block until done.
//
// Called from Python thread with GIL released.  Caller must have done
// cudaStreamSynchronize(main_stream) first so all GPU writes are visible.
// ---------------------------------------------------------------------------
void DrainThread::force_flush_and_wait(bool counts_for_fallback) {
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // The legacy completion path historically reported drain CUDA errors
        // to stderr instead of throwing.  Preserve that API behavior while
        // allowing stop() to clean up a terminally failed drain worker.
        if (drain_failure_) return;
        if (exited_) throw std::runtime_error("drain stopped");
        generation = ++flush_requested_generation_;
        pending_flush_counts_for_fallback_ =
            pending_flush_counts_for_fallback_ || counts_for_fallback;
        notified_ = true;
    }
    cv_.notify_one();  // wake drain thread

    // Block until drain thread completes the flush
    std::unique_lock<std::mutex> lk(mu_);
    flush_done_cv_.wait(lk, [this, generation] {
        return flush_completed_generation_ >= generation;
    });
}

bool DrainThread::force_flush_and_wait_until(
    std::chrono::steady_clock::time_point deadline,
    bool counts_for_fallback) {
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (drain_failure_) std::rethrow_exception(drain_failure_);
        if (exited_) throw std::runtime_error("drain stopped");
        generation = ++flush_requested_generation_;
        pending_flush_counts_for_fallback_ =
            pending_flush_counts_for_fallback_ || counts_for_fallback;
        notified_ = true;
    }
    cv_.notify_one();

    std::unique_lock<std::mutex> lk(mu_);
    const bool completed = flush_done_cv_.wait_until(
        lk, deadline, [this, generation] {
            return flush_completed_generation_ >= generation ||
                   static_cast<bool>(drain_failure_);
        });
    if (!completed) return false;
    std::exception_ptr failure = drain_failure_;
    lk.unlock();
    if (failure) std::rethrow_exception(failure);
    return true;
}

DrainPauseToken DrainThread::pause_after_flush_and_wait() {
    uint64_t generation = 0;
    {
        std::unique_lock<std::mutex> lock(mu_);
        if (drain_failure_) std::rethrow_exception(drain_failure_);
        // Only one pause may be outstanding.  The loop acknowledges just the
        // newest requested generation, so two concurrent requesters would each
        // leave with a token while only the newer one could ever resume; the
        // loop would then wait forever and every later force_flush_and_wait()
        // or reserve_record() would hang behind it.  Queue instead.
        pause_entry_cv_.wait(lock, [this] {
            return !pause_outstanding_ || static_cast<bool>(drain_failure_) ||
                exited_;
        });
        if (drain_failure_) std::rethrow_exception(drain_failure_);
        if (exited_) throw std::runtime_error("drain stopped");
        pause_outstanding_ = true;
        generation = ++pause_requested_generation_;
        notified_ = true;
    }
    cv_.notify_one();

    std::unique_lock<std::mutex> lock(mu_);
    flush_done_cv_.wait(lock, [this, generation] {
        return pause_acknowledged_generation_ >= generation ||
            pause_failed_generation_ >= generation ||
            static_cast<bool>(drain_failure_);
    });
    if (pause_acknowledged_generation_ < generation &&
        pause_failed_generation_ >= generation) {
        // The drain exited first: no valid token exists for this request.
        pause_outstanding_ = false;
        lock.unlock();
        pause_entry_cv_.notify_one();
        throw std::runtime_error("drain stopped");
    }
    if (drain_failure_) {
        // The loop will never acknowledge this request; release the slot so a
        // later caller reports the failure instead of blocking on entry.
        std::exception_ptr failure = drain_failure_;
        pause_outstanding_ = false;
        lock.unlock();
        pause_entry_cv_.notify_one();
        std::rethrow_exception(failure);
    }
    return DrainPauseToken{generation};
}

void DrainThread::resume(DrainPauseToken token) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (token.generation == 0 || !pause_outstanding_ ||
            token.generation != pause_acknowledged_generation_ ||
            token.generation <= pause_resumed_generation_) {
            // Silently ignoring a token the loop cannot act on leaves the drain
            // paused for good, which surfaces later as an unrelated hang.  Fail
            // where the mistake is.
            throw std::logic_error(
                "DrainThread::resume: token does not match the outstanding "
                "pause");
        }
        pause_resumed_generation_ = token.generation;
        pause_outstanding_ = false;
    }
    cv_.notify_one();
    pause_entry_cv_.notify_one();
}

bool DrainThread::set_window_suspended_until(
    bool suspended, uint64_t target_task_head,
    std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(mu_);
    if (drain_failure_) std::rethrow_exception(drain_failure_);
    if (!running_) throw std::runtime_error("D2H policy switch on a stopped drain");
    if (window_request_generation_ != window_ack_generation_)
        throw std::logic_error("D2H policy switch already pending");
    if (window_suspended_.load() == suspended) return true;
    window_requested_suspended_ = suspended;
    window_target_task_head_ = target_task_head;
    window_request_deadline_ = deadline;
    const auto generation = ++window_request_generation_;
    notified_ = true;
    cv_.notify_one();
    // The drain answers by the deadline unless one batch already in flight
    // (its D2H copy and sync are not deadline-bounded) holds it: allow the
    // drain grace on top.  No answer by then is a stuck drain.
    const auto answer_by = deadline + std::chrono::duration_cast<
        std::chrono::steady_clock::duration>(
            record_drain_grace(ring_.payload_cap, staging_.capacity()));
    const bool ready = flush_done_cv_.wait_until(lk, answer_by, [&] {
        return window_ack_generation_ >= generation || drain_failure_ || !running_;
    });
    if (drain_failure_) std::rethrow_exception(drain_failure_);
    if (!running_) throw std::runtime_error("drain stopped during D2H policy switch");
    if (!ready) {
        lk.unlock();
        auto failure = std::make_exception_ptr(std::runtime_error(
            "D2H policy switch: the drain did not answer; runtime cannot be reused"));
        record_drain_failure(failure);
        std::rethrow_exception(failure);
    }
    return !window_switch_timed_out_;
}

void DrainThread::process_window_request() {
    uint64_t generation, target;
    bool suspended;
    std::chrono::steady_clock::time_point deadline;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (window_request_generation_ == window_ack_generation_) return;
        generation = window_request_generation_;
        suspended = window_requested_suspended_;
        target = window_target_task_head_;
        deadline = window_request_deadline_;
    }
    if (suspended) {
        if (grant_controller_) grant_controller_->suspend_learning();
        window_suspended_.store(true);
    } else {
        // Still suspended. This entire command runs between drain batches,
        // so no separate externally-held pause (or resume waiter) is needed.
        bool timed_out = false;
        do_full_flush(StagingWait::kUntilDeadline, deadline, &timed_out);
        // stop() wins: the caller already reports "drain stopped", and the
        // final flush delivers what this resume left pending.
        if (!running_.load()) return;
        if (!timed_out) {
            rethrow_record_reclaim_failure();
            apply_pending_record_reclaims();
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            if (cpu_task_head_ != target || cpu_task_tail_ != target ||
                !pending_task_reclaims_.empty() || pending_entries_ != 0 ||
                cpu_payload_head_ != cpu_payload_tail_committed_)
                throw std::runtime_error("D2H resume found incomplete producer publications");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (drain_failure_) std::rethrow_exception(drain_failure_);
        // A slow sink: stay suspended (learned grants kept, batched drain
        // continues) and report the timeout to the caller.
        window_switch_timed_out_ =
            timed_out || std::chrono::steady_clock::now() >= deadline;
        if (!window_switch_timed_out_) {
            if (grant_controller_) grant_controller_->resume_learning();
            window_suspended_.store(false);
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (suspended) window_switch_timed_out_ = false;
        window_ack_generation_ = generation;
    }
    flush_done_cv_.notify_all();
}

void DrainThread::record_drain_failure(std::exception_ptr failure) {
    bool first_failure = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!drain_failure_) {
            drain_failure_ = failure;
            first_failure = true;
        }
        // Wake an already-issued checked flush.  Its waiter observes and
        // rethrows drain_failure_ instead of treating this as completion.
        flush_completed_generation_ = flush_requested_generation_;
    }
    flush_done_cv_.notify_all();
    pause_entry_cv_.notify_all();

    if (!first_failure) return;
    try {
        std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[drain] ERROR: %s\n", error.what());
    } catch (...) {
        std::fprintf(stderr, "[drain] ERROR: unknown drain failure\n");
    }
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// Task queue interface for p2p thread
// ---------------------------------------------------------------------------
uint64_t DrainThread::wait_for_tasks() {
    std::unique_lock<std::mutex> lk(pop_mu_);
    pop_cv_.wait(lk, [this] {
        return can_pop_count_ > 0 || p2p_stop_requested_;
    });
    uint64_t n = can_pop_count_;
    can_pop_count_ = 0;
    return n;
}

void DrainThread::signal_p2p_stop() {
    {
        std::lock_guard<std::mutex> lk(pop_mu_);
        p2p_stop_requested_ = true;
    }
    pop_cv_.notify_all();
}

void DrainThread::pop_tasks(uint64_t n, std::vector<DrainTask>& out) {
    out.clear();
    out.reserve(n);
    std::lock_guard<std::mutex> lk(queue_mu_);
    for (uint64_t i = 0; i < n; ++i) {
        out.push_back(std::move(task_queue_.front()));
        task_queue_.pop_front();
    }
}

void DrainThread::notify_staging_freed_bytes(uint64_t nbytes) {
    {
        std::lock_guard<std::mutex> lk(staging_mu_);
        staging_.advance_tail(nbytes);
        staging_freed_total_ += nbytes;
    }
    staging_cv_.notify_one();
}

// ---------------------------------------------------------------------------
// Capacity query accessors
// ---------------------------------------------------------------------------
uint64_t DrainThread::cpu_payload_head() const {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    return cpu_payload_head_;
}

uint64_t DrainThread::cpu_payload_tail_committed() const {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    return cpu_payload_tail_committed_;
}

uint64_t DrainThread::cpu_task_head() const {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    return cpu_task_head_;
}

uint64_t DrainThread::cpu_task_tail_committed() const {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    return cpu_task_tail_;
}

// ---------------------------------------------------------------------------
// reserve -- pre-allocate ring space for the next step.
// Called from prepare_step after confirming space is available.
// ---------------------------------------------------------------------------
void DrainThread::reserve(uint64_t payload_bytes, uint32_t num_tasks) {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    // Producers that ran without a reservation (warmup runs of captured
    // producers) can leave the drain's tails ahead of the reservation heads.
    // Reserve from the tails: otherwise the heads stay behind them for as
    // many reserved tasks as the skew, the room check reads a full ring as
    // empty, and producers publish over unread slots.
    if (cpu_payload_head_ < cpu_payload_tail_committed_)
        cpu_payload_head_ = cpu_payload_tail_committed_;
    if (cpu_task_head_ < cpu_task_tail_)
        cpu_task_head_ = cpu_task_tail_;
    cpu_payload_head_ += payload_bytes;
    cpu_task_head_    += num_tasks;
}

void DrainThread::reserve_record(
    const std::vector<RecordReservationItem>& items) {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    uint64_t payload_bytes = 0;
    for (uint64_t index = 0; index < items.size(); ++index) {
        const auto& item = items[index];
        if (item.reserved_payload_bytes % PAYLOAD_ALIGN != 0) {
            throw std::invalid_argument(
                "DrainThread::reserve_record payload bytes must be aligned");
        }
        if (payload_bytes > std::numeric_limits<uint64_t>::max() -
                                item.reserved_payload_bytes) {
            throw std::overflow_error(
                "DrainThread::reserve_record payload byte total overflow");
        }
        payload_bytes += item.reserved_payload_bytes;
        if (item.needs_reclaim) {
            pending_task_reclaims_.push_back(
                {cpu_task_head_ + index, item.reserved_payload_bytes});
        }
    }
    cpu_payload_head_ += payload_bytes;
    cpu_task_head_ += items.size();
}

void DrainThread::apply_pending_record_reclaims() {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    if (pending_reclaim_bytes_ > cpu_payload_head_) {
        throw std::logic_error("record reclaim exceeds CPU payload head");
    }
    cpu_payload_head_ -= pending_reclaim_bytes_;
    pending_reclaim_bytes_ = 0;
}

uint64_t DrainThread::pending_record_reclaims() const {
    std::lock_guard<std::mutex> lk(mgmt_mu_);
    return pending_task_reclaims_.size();
}

void DrainThread::rethrow_record_reclaim_failure() const {
    std::exception_ptr failure;
    {
        std::lock_guard<std::mutex> lk(mgmt_mu_);
        failure = record_reclaim_failure_;
    }
    if (failure) std::rethrow_exception(failure);
}

void DrainThread::rethrow_drain_failure() {
    std::exception_ptr failure;
    {
        std::lock_guard<std::mutex> lk(mu_);
        failure = drain_failure_;
    }
    if (failure) std::rethrow_exception(failure);
}

// ---------------------------------------------------------------------------
// allow_flush_step -- step-gated drain grant (producing thread).
// ---------------------------------------------------------------------------
void DrainThread::allow_flush_step(uint64_t records, cudaStream_t stream) {
    if (records == 0) return;
    cudaEvent_t event = nullptr;
    throw_cuda_failure(
        "cudaEventCreateWithFlags",
        cudaEventCreateWithFlags(
            &event, cudaEventBlockingSync | cudaEventDisableTiming));
    const cudaError_t recorded = cudaEventRecord(event, stream);
    if (recorded != cudaSuccess) {
        cudaEventDestroy(event);
        throw_cuda_failure("cudaEventRecord", recorded);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (drain_failure_) {
            cudaEventDestroy(event);
            std::rethrow_exception(drain_failure_);
        }
        grants_.push_back({records, event});
    }
    cv_.notify_one();
}

// ---------------------------------------------------------------------------
// submit_cpu_direct -- submit a CPU-direct tensor to drain -> p2p pipeline.
// ---------------------------------------------------------------------------
void DrainThread::submit_cpu_direct(at::Tensor cpu_tensor, uint64_t tensor_bytes) {
    DrainTask task{};
    task.tensor_total_bytes = tensor_bytes;
    task.cpu_paged_tensor   = std::move(cpu_tensor);
    // Already in host memory when handed over: host-visible as of now.
    task.capture_ts_us      = steady_us(std::chrono::steady_clock::now());

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        task_queue_.push_back(std::move(task));
    }
    {
        std::lock_guard<std::mutex> lk(pop_mu_);
        can_pop_count_ += 1;
    }
    tasks_enqueued_.fetch_add(1, std::memory_order_release);
    pop_cv_.notify_one();
}

// ---------------------------------------------------------------------------
// do_full_flush -- drain all pending entries.  Called by drain thread only.
// ---------------------------------------------------------------------------
bool DrainThread::do_full_flush(StagingWait wait,
                                std::chrono::steady_clock::time_point deadline,
                                bool* abandoned) {
    bool moved_data = false;
    for (;;) {
        uint64_t flush_count = 0, flush_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            scan_ready();
            if (pending_entries_ == 0) break;
            for (size_t i = 0; i < scanned_.size(); ++i) {
                uint64_t ab = align_up(scanned_[i], PAYLOAD_ALIGN);
                if (flush_bytes + ab > staging_.capacity()) break;
                flush_bytes += ab;
                flush_count++;
            }
            if (flush_count == 0) break;
        }
        // Wait for staging before releasing ring slots: a batch whose wait
        // gives up stays pending.  Only this thread moves the tails and
        // scanned_, so the batch chosen above is still the ring's prefix.
        if (!wait_for_staging(flush_bytes, wait, deadline)) {
            if (abandoned) *abandoned = true;
            return moved_data;
        }
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            flush_state_update(flush_count, flush_bytes);
        }
        enqueue_d2h(flush_bytes);
        sync_stream();
        moved_data = moved_data || flush_bytes != 0;
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            cpu_payload_tail_committed_ = cpu_payload_tail_;
        }
        submit_to_p2p(flush_count, flush_bytes);
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            trim_scanned(flush_count, flush_bytes);
        }
    }
    return moved_data;
}

// ---------------------------------------------------------------------------
// flush_allowed -- step-gated drain: flush granted records.  Drain thread only.
// Every record below allowed_records_ is published: its producer was enqueued
// before the grant's event, which has completed.  A forced flush may already
// have moved the tail past some of them.
// ---------------------------------------------------------------------------
void DrainThread::flush_allowed() {
    for (;;) {
        uint64_t flush_count = 0, flush_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            if (cpu_task_tail_ >= allowed_records_) return;
            const uint64_t granted = allowed_records_ - cpu_task_tail_;
            scan_ready();
            if (scanned_.size() < granted) {
                throw std::runtime_error(
                    "step-gated drain: a granted record is not published "
                    "after its step event completed");
            }
            for (size_t i = 0; i < scanned_.size() && flush_count < granted; ++i) {
                const uint64_t ab = align_up(scanned_[i], PAYLOAD_ALIGN);
                if (flush_bytes + ab > staging_.capacity()) break;
                flush_bytes += ab;
                flush_count++;
            }
            if (flush_count == 0) {
                throw std::runtime_error(
                    "step-gated drain: a record does not fit the staging ring");
            }
        }
        // Stopping: leave the batch to the final flush.
        if (!wait_for_staging(flush_bytes, StagingWait::kUntilStopped)) return;
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            flush_state_update(flush_count, flush_bytes);
        }
        enqueue_d2h(flush_bytes);
        sync_stream();
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            cpu_payload_tail_committed_ = cpu_payload_tail_;
        }
        submit_to_p2p(flush_count, flush_bytes);
        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            trim_scanned(flush_count, flush_bytes);
        }
    }
}

bool DrainThread::do_window_decision() {
    if (window_suspended_.load()) return false;
    if (!grant_controller_ || !mode_controller_) return false;

    const D2HWindowMode before = mode_controller_->mode();
    if (before != D2HWindowMode::ENABLED_NO_PATTERN &&
        before != D2HWindowMode::ENABLED_ACTIVE) return false;

    uint64_t flush_count = 0;
    uint64_t flush_bytes = 0;
    std::optional<D2HWindowAdmission> admission;
    {
        std::lock_guard<std::mutex> lock(mgmt_mu_);
        scan_ready();

        uint64_t staging_free = 0;
        {
            std::lock_guard<std::mutex> staging_lock(staging_mu_);
            staging_free = staging_.free_bytes();
        }

        // pending_bytes_ is already the aligned sum of scanned_, so the prefix
        // walk is only needed when the backlog cannot fit whole.  In ACTIVE
        // mode data is deliberately held back and scanned_ grows toward
        // task_ring_entries, and this runs every drain_poll_timeout_us while
        // holding the lock prepare_step()/reserve_record() need.
        uint64_t full_count = pending_entries_;
        uint64_t full_bytes = pending_bytes_;
        if (pending_bytes_ > staging_free) {
            full_count = 0;
            full_bytes = 0;
            for (const uint64_t actual_bytes : scanned_) {
                const uint64_t aligned = align_up(actual_bytes, PAYLOAD_ALIGN);
                if (aligned > staging_free - full_bytes) break;
                full_bytes += aligned;
                ++full_count;
            }
        }

        D2HWindowAvailability availability{};
        availability.full_grant_bytes = full_bytes;
        if (full_count != 0) {
            availability.first_record_bytes =
                align_up(scanned_.front(), PAYLOAD_ALIGN);
        }
        admission = grant_controller_->poll(availability);
        if (!mode_controller_->window_scheduling_in_effect()) return false;
        if (!admission.has_value() || full_count == 0) return true;

        if (admission->decision.minimum_record_probe()) {
            const uint64_t aligned =
                align_up(scanned_.front(), PAYLOAD_ALIGN);
            if (aligned <= admission->decision.byte_limit) {
                flush_count = 1;
                flush_bytes = aligned;
            }
        } else {
            for (uint64_t index = 0; index < full_count; ++index) {
                const uint64_t aligned =
                    align_up(scanned_[index], PAYLOAD_ALIGN);
                if (aligned > admission->decision.byte_limit - flush_bytes) break;
                flush_bytes += aligned;
                ++flush_count;
            }
        }

        if (flush_count == 0 ||
            !grant_controller_->commit(*admission, flush_bytes)) {
            return true;
        }
        flush_state_update(flush_count, flush_bytes);
    }

    enqueue_d2h(flush_bytes);
    sync_stream();
    grant_controller_->complete(*admission, flush_bytes);
    {
        std::lock_guard<std::mutex> lock(mgmt_mu_);
        cpu_payload_tail_committed_ = cpu_payload_tail_;
    }
    submit_to_p2p(flush_count, flush_bytes);
    {
        std::lock_guard<std::mutex> lock(mgmt_mu_);
        trim_scanned(flush_count, flush_bytes);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
void DrainThread::loop() {
    RING_DBG("[drain_loop] started, poll_timeout=%lu us\n",
            (unsigned long)cfg_.drain_poll_timeout_us);

    uint64_t loop_iter = 0;

    while (running_.load(std::memory_order_relaxed)) {
        ++loop_iter;

        {
            std::unique_lock<std::mutex> lk(mu_);
            if (drain_failure_) {
                // A failed copy leaves the already-released task/payload
                // accounting unusable.  Keep the worker alive for orderly
                // stop, but never attempt or submit another drain batch.
                cv_.wait(lk, [this] {
                    return !running_.load(std::memory_order_relaxed);
                });
                continue;
            }
        }

        // Check for force-flush and pause requests together so one physical
        // full flush can satisfy the generations observed in this snapshot.
        uint64_t flush_generation = 0;
        uint64_t pause_generation = 0;
        bool counts_for_fallback = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (flush_requested_generation_ > flush_completed_generation_) {
                flush_generation = flush_requested_generation_;
                counts_for_fallback = pending_flush_counts_for_fallback_;
                pending_flush_counts_for_fallback_ = false;
            }
            if (pause_requested_generation_ >
                pause_acknowledged_generation_) {
                pause_generation = pause_requested_generation_;
            }
        }

        if (flush_generation != 0 || pause_generation != 0) {
            bool moved_data = false;
            bool abandoned = false;
            try {
                // A full flush can outlast a window entirely, so the next poll
                // must not read its counter and clock as a fresh observation.
                if (grant_controller_) grant_controller_->note_observation_gap();
                moved_data = do_full_flush(StagingWait::kUntilStopped,
                    std::chrono::steady_clock::time_point::max(), &abandoned);
                if (moved_data && counts_for_fallback && !window_suspended_.load() &&
                    capacity_flush_callback_) {
                    capacity_flush_callback_();
                }
            } catch (...) {
                record_drain_failure(std::current_exception());
                continue;
            }
            // Stopping: these requests are settled after the final flush.
            if (abandoned) continue;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (flush_generation != 0) {
                    flush_completed_generation_ = flush_generation;
                }
                if (pause_generation != 0) {
                    pause_acknowledged_generation_ = pause_generation;
                }
                flush_done_cv_.notify_all();
                if (pause_generation != 0) {
                    cv_.wait(lk, [this, pause_generation] {
                        return pause_resumed_generation_ >= pause_generation ||
                            !running_.load(std::memory_order_relaxed) ||
                            static_cast<bool>(drain_failure_);
                    });
                }
            }
            continue;  // skip normal sleep, re-check immediately
        }

        if (cfg_.drain_step_gated) {
            // Serve one grant: wait for its step event, then flush what it
            // allows.  Otherwise sleep until a grant, a forced flush, or stop.
            FlushGrant grant;
            bool have_grant = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!grants_.empty()) {
                    grant = grants_.front();
                    grants_.pop_front();
                    have_grant = true;
                }
            }
            if (have_grant) {
                try {
                    const cudaError_t waited = cudaEventSynchronize(grant.event);
                    cudaEventDestroy(grant.event);
                    throw_cuda_failure("cudaEventSynchronize", waited);
                    allowed_records_ += grant.records;
                    flush_allowed();
                } catch (...) {
                    record_drain_failure(std::current_exception());
                }
                continue;
            }
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] {
                return !grants_.empty() ||
                       flush_requested_generation_ >
                           flush_completed_generation_ ||
                       !running_.load(std::memory_order_relaxed);
            });
            notified_ = false;
            continue;
        }

        try {
            if (grant_controller_) process_window_request();
            if (grant_controller_ && do_window_decision()) {
                std::unique_lock<std::mutex> lk(mu_);
                auto pred = [this] {
                    return notified_ ||
                        window_request_generation_ > window_ack_generation_ ||
                        flush_requested_generation_ >
                            flush_completed_generation_ ||
                        pause_requested_generation_ >
                            pause_acknowledged_generation_ ||
                        !running_.load(std::memory_order_relaxed);
                };
                cv_.wait_for(
                    lk,
                    std::chrono::microseconds(cfg_.drain_poll_timeout_us),
                    pred);
                notified_ = false;
                continue;
            }
        } catch (...) {
            record_drain_failure(std::current_exception());
            continue;
        }

        uint64_t flush_count = 0, flush_bytes = 0;
        bool needs_flush = false;

        {
            std::lock_guard<std::mutex> lk(mgmt_mu_);
            scan_ready();

            if (should_flush()) {
                for (size_t i = 0; i < scanned_.size(); ++i) {
                    uint64_t ab = align_up(scanned_[i], PAYLOAD_ALIGN);
                    if (flush_bytes + ab > staging_.capacity()) break;
                    flush_bytes += ab;
                    flush_count++;
                }
                if (flush_count > 0) {
                    RING_DBG("[drain_flush] iter=%lu flush_count=%lu flush_bytes=%lu "
                            "pending=%lu staging_free=%lu\n",
                            (unsigned long)loop_iter, (unsigned long)flush_count,
                            (unsigned long)flush_bytes, (unsigned long)pending_entries_,
                            (unsigned long)staging_.free_bytes());

                    needs_flush = true;
                }
            }
        }

        if (needs_flush) {
            try {
                if (grant_controller_) grant_controller_->note_observation_gap();
                // Stopping: leave the batch to the final flush.
                if (!wait_for_staging(flush_bytes, StagingWait::kUntilStopped)) {
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(mgmt_mu_);
                    flush_state_update(flush_count, flush_bytes);
                }

                enqueue_d2h(flush_bytes);
                sync_stream();

                {
                    std::lock_guard<std::mutex> lk(mgmt_mu_);
                    cpu_payload_tail_committed_ = cpu_payload_tail_;
                }

                submit_to_p2p(flush_count, flush_bytes);
                {
                    std::lock_guard<std::mutex> lk(mgmt_mu_);
                    trim_scanned(flush_count, flush_bytes);
                }
            } catch (...) {
                record_drain_failure(std::current_exception());
            }
        }

        {
            std::unique_lock<std::mutex> lk(mu_);
            auto pred = [this] {
                return notified_ ||
                       window_request_generation_ > window_ack_generation_ ||
                       flush_requested_generation_ >
                           flush_completed_generation_ ||
                       pause_requested_generation_ >
                           pause_acknowledged_generation_ ||
                       !running_.load(std::memory_order_relaxed);
            };
            cv_.wait_for(lk, std::chrono::microseconds(cfg_.drain_poll_timeout_us), pred);
            notified_ = false;
        }
    }

    bool failed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        failed = static_cast<bool>(drain_failure_);
    }

    // Final flush: deliver everything already published.
    if (!failed) {
        try {
            throw_cuda_failure("cudaDeviceSynchronize", cudaDeviceSynchronize());
            do_full_flush(StagingWait::kWhileProgressing);
        } catch (...) {
            record_drain_failure(std::current_exception());
        }
    }
    mark_exited();
}

void DrainThread::mark_exited() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        // The final flush covered every flush requested before the exit; a
        // pause cannot be honoured by an exited drain.
        flush_completed_generation_ = flush_requested_generation_;
        pause_failed_generation_ = pause_requested_generation_;
        exited_ = true;
    }
    flush_done_cv_.notify_all();
    pause_entry_cv_.notify_all();
}

bool DrainThread::wait_for_staging(uint64_t bytes, StagingWait mode,
                                   std::chrono::steady_clock::time_point deadline) {
    std::optional<std::chrono::nanoseconds> stall_limit;
    if (mode == StagingWait::kWhileProgressing) {
        std::lock_guard<std::mutex> lk(mu_);
        stall_limit = final_flush_stall_limit_;
    }
    std::unique_lock<std::mutex> lk(staging_mu_);
    const auto has_space = [&] { return staging_.free_bytes() >= bytes; };
    switch (mode) {
    case StagingWait::kUntilStopped:
        telemetry_.wait_for_space(staging_cv_, lk,
            [&] { return has_space() || !running_.load(); });
        return has_space();
    case StagingWait::kUntilDeadline:
        telemetry_.wait_for_space_until(staging_cv_, lk, deadline,
            [&] { return has_space() || !running_.load(); });
        return has_space();
    case StagingWait::kWhileProgressing:
        if (has_space()) return true;
        telemetry_.staging_wait.measure([&] {
            if (!stall_limit) {
                staging_cv_.wait(lk, has_space);
                return;
            }
            uint64_t freed = staging_freed_total_;
            while (!staging_cv_.wait_for(lk, *stall_limit, has_space)) {
                if (staging_freed_total_ == freed) {
                    throw std::runtime_error(
                        "drain final flush: the consumer freed no staging for " +
                        std::to_string(std::chrono::duration_cast<
                            std::chrono::milliseconds>(*stall_limit).count()) +
                        " ms; the pending records are dropped");
                }
                freed = staging_freed_total_;
            }
        });
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// scan_ready -- under mgmt_mu_.
// ---------------------------------------------------------------------------
void DrainThread::scan_ready() {
    const uint64_t task_cap = ring_.task_cap;

    while (true) {
        if (pending_entries_ >= task_cap) break;
        const uint64_t idx = visible_head_ % task_cap;
        uint64_t publication = 0;
        if (!publication_try_acquire(
                &ring_.publication_slots[idx], publication)) break;
        const uint64_t actual_bytes = publication_size(publication);

        account_record_task(visible_head_, actual_bytes);

        const auto now = std::chrono::steady_clock::now();
        scanned_.push_back(actual_bytes);
        scanned_ready_us_.push_back(steady_us(now));
        pending_entries_++;
        pending_bytes_ += align_up(actual_bytes, PAYLOAD_ALIGN);
        visible_head_++;

        if (!has_complete_time_) {
            first_complete_time_ = now;
            has_complete_time_ = true;
        }
    }
}

void DrainThread::account_record_task(uint64_t sequence,
                                      uint64_t actual_bytes) {
    if (pending_task_reclaims_.empty() || record_reclaim_failure_) return;

    const PendingTaskReclaim& pending = pending_task_reclaims_.front();
    if (sequence < pending.task_sequence) return;
    if (sequence != pending.task_sequence) {
        record_reclaim_failure_ = std::make_exception_ptr(std::runtime_error(
            "record reclaim task sequence does not match ready publication"));
        return;
    }

    const uint64_t actual = align_up(actual_bytes, PAYLOAD_ALIGN);
    if (actual > pending.reserved_payload_bytes) {
        record_reclaim_failure_ = std::make_exception_ptr(std::runtime_error(
            "record producer exceeded its conservative payload reservation"));
        pending_task_reclaims_.pop_front();
        return;
    }
    const uint64_t unused = pending.reserved_payload_bytes - actual;
    if (pending_reclaim_bytes_ >
        std::numeric_limits<uint64_t>::max() - unused) {
        record_reclaim_failure_ = std::make_exception_ptr(std::runtime_error(
            "record reclaim byte accounting overflow"));
        pending_task_reclaims_.pop_front();
        return;
    }
    pending_reclaim_bytes_ += unused;
    pending_task_reclaims_.pop_front();
}

// ---------------------------------------------------------------------------
bool DrainThread::should_flush() const {
    if (pending_entries_ == 0) return false;

    const uint64_t fe = pending_entries_;
    const uint64_t fb = pending_bytes_;
    const uint64_t task_cap    = ring_.task_cap;
    const uint64_t payload_cap = ring_.payload_cap;
    const auto& fc = cfg_.drain_flush;

    if (fe >= task_cap) return true;
    if (fb >= payload_cap) return true;
    if (async_flush_until_task_ > cpu_task_tail_) return true;
    if (fc.task_ratio > 0.0f &&
        fe >= static_cast<uint64_t>(fc.task_ratio * task_cap)) return true;
    if (fc.payload_ratio > 0.0f &&
        fb >= static_cast<uint64_t>(fc.payload_ratio * payload_cap)) return true;
    // Fallback uses the same batched drain, with a default one-entry threshold.
    // Active-window capacity thresholds and ordinary batching stay unchanged.
    const bool fallback = mode_controller_ &&
        (window_suspended_.load() || !mode_controller_->window_scheduling_in_effect());
    const auto fallback_entries = cfg_.recurring_d2h_windows.fallback_entry_threshold;
    const auto entry_threshold = fallback && fallback_entries > 0
        ? fallback_entries : fc.entry_threshold;
    if (entry_threshold > 0 && fe >= entry_threshold) return true;
    if (fc.byte_threshold > 0 && fb >= fc.byte_threshold) return true;
    if (fc.timeout_us > 0 && has_complete_time_) {
        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - first_complete_time_).count();
        if (static_cast<uint64_t>(elapsed) >= fc.timeout_us) return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// flush_state_update -- CPU-only state changes under mgmt_mu_.
// ---------------------------------------------------------------------------
void DrainThread::flush_state_update(uint64_t flush_count, uint64_t flush_bytes) {
    for (uint64_t i = 0; i < flush_count; ++i) {
        const uint64_t idx = cpu_task_tail_ % ring_.task_cap;
        publication_clear(&ring_.publication_slots[idx]);
        ++cpu_task_tail_;
    }
    cpu_payload_tail_ += flush_bytes;
}

void DrainThread::sync_stream() {
    const cudaError_t synced = cudaStreamSynchronize(stream_);
    if (synced != cudaSuccess)
        telemetry_.d2h_sync_errors.fetch_add(1, std::memory_order_relaxed);
    throw_cuda_failure("cudaStreamSynchronize", synced);
}

// ---------------------------------------------------------------------------
void DrainThread::enqueue_d2h(uint64_t flush_bytes) {
    if (flush_bytes == 0) return;
    const uint64_t gpu_cap = ring_.payload_cap;
    const uint64_t stg_cap = staging_.capacity();
    uint64_t src_start = cpu_payload_tail_ - flush_bytes;
    uint64_t gpu_cursor = src_start % gpu_cap;
    uint64_t stg_cursor = staging_.head() % stg_cap;
    uint64_t remaining  = flush_bytes;
    int chunk_idx = 0;

    while (remaining > 0) {
        uint64_t gpu_avail = gpu_cap - gpu_cursor;
        uint64_t stg_avail = stg_cap - stg_cursor;
        uint64_t chunk = std::min({remaining, gpu_avail, stg_avail});
        RING_DBG("[enqueue_d2h] chunk=%d src_off=%lu dst_off=%lu "
                "size=%lu remaining=%lu\n",
                chunk_idx, (unsigned long)gpu_cursor, (unsigned long)stg_cursor,
                (unsigned long)chunk, (unsigned long)remaining);

        cudaError_t err = cudaMemcpyAsync(staging_.base() + stg_cursor,
                        ring_.payload_buf + gpu_cursor,
                        chunk, cudaMemcpyDeviceToHost, stream_);
        if (err != cudaSuccess)
            telemetry_.d2h_copy_errors.fetch_add(1, std::memory_order_relaxed);
        throw_cuda_failure("cudaMemcpyAsync", err);
        RING_DBG("[enqueue_d2h] chunk=%d enqueued OK\n", chunk_idx);

        remaining  -= chunk;
        gpu_cursor  = (gpu_cursor + chunk) % gpu_cap;
        stg_cursor  = (stg_cursor + chunk) % stg_cap;
        chunk_idx++;
    }
}

// ---------------------------------------------------------------------------
// submit_to_p2p -- push DrainTasks to p2p queue.  Uses queue_mu_/pop_mu_
// only (NOT mgmt_mu_).  Safe to call with or without mgmt_mu_ held.
// ---------------------------------------------------------------------------
void DrainThread::submit_to_p2p(uint64_t flush_count, uint64_t flush_bytes) {
    uint64_t cumulative = 0;
    const uint64_t staging_batch_start = staging_.head();
    // Called after the batch's D2H copy completed: the commit instant of
    // every task in it.
    const int64_t committed_us = steady_us(std::chrono::steady_clock::now());

    for (uint64_t i = 0; i < flush_count; ++i) {
        const uint64_t actual_bytes = scanned_[i];
        const uint64_t data_len = actual_bytes;
        const uint64_t alloc = align_up(actual_bytes, PAYLOAD_ALIGN);

        DrainTask task{};
        task.tensor_total_bytes = actual_bytes;
        task.alloc_bytes        = alloc;
        task.capture_ts_us      = scanned_ready_us_[i];
        telemetry_.record_commit(task.capture_ts_us, committed_us);

        if (data_len > 0) {
            uint64_t staging_logical = staging_batch_start + cumulative;
            uint64_t staging_phys = staging_logical % staging_.capacity();

            task.data_ptr1 = staging_.base() + staging_phys;
            if (staging_phys + data_len <= staging_.capacity()) {
                task.data_len1 = data_len;
                task.data_ptr2 = nullptr;
                task.data_len2 = 0;
            } else {
                task.data_len1 = staging_.capacity() - staging_phys;
                task.data_ptr2 = staging_.base();
                task.data_len2 = data_len - task.data_len1;
            }
            cumulative += alloc;
        }

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            task_queue_.push_back(std::move(task));
        }
        {
            std::lock_guard<std::mutex> lk(pop_mu_);
            can_pop_count_ += 1;
        }
        tasks_enqueued_.fetch_add(1, std::memory_order_release);
        pop_cv_.notify_one();
    }

    staging_.advance_head(flush_bytes);
}

// ---------------------------------------------------------------------------
// trim_scanned -- update scanned_/pending state after flush.
// Caller MUST hold mgmt_mu_.
// ---------------------------------------------------------------------------
void DrainThread::trim_scanned(uint64_t flush_count, uint64_t flush_bytes) {
    for (uint64_t i = 0; i < flush_count; ++i) {
        scanned_.pop_front();
        scanned_ready_us_.pop_front();
    }
    pending_entries_ -= flush_count;
    pending_bytes_   -= flush_bytes;
    has_complete_time_ = false;
    if (pending_entries_ > 0) {
        first_complete_time_ = std::chrono::steady_clock::now();
        has_complete_time_ = true;
    }
}

}  // namespace ring
