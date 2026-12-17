// ring/drain_thread.h -- Batch drain thread (no condition tensor / backpressure).
//
// The drain thread scans GPU task entries, batches D2H copies via the staging
// ring, and submits completed tasks to the p2p thread for slicing and DB
// insertion.
//
// Space is guaranteed by the pre-forward capacity check in Python.  No
// cuStreamWaitValue32, no condition tensor, no large-tensor bypass.
//
// mgmt_mu_ protects all shared management state.
//
// GIL note: force_flush_and_wait is called with GIL released.

#pragma once
#include "ring_state.h"
#include "ring_config.h"
#include "pinned_staging.h"
#include "drain_task.h"
#include "pipeline_telemetry.h"
#include "d2h_window_pause.h"

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace ring {

class D2HGrantController;
class D2HWindowModeController;

struct RecordReservationItem {
    uint64_t reserved_payload_bytes{0};
    bool needs_reclaim{false};
};

class DrainThread : public DrainPauseControl {
public:
    DrainThread(
        RingState& rs,
        PinnedStaging& staging,
        const RingConfig& cfg,
        D2HGrantController* grant_controller = nullptr,
        D2HWindowModeController* mode_controller = nullptr,
        std::function<void()> capacity_flush_callback = {});
    ~DrainThread() noexcept;

    DrainThread(const DrainThread&)            = delete;
    DrainThread& operator=(const DrainThread&) = delete;

    void start();
    // Stop the loop; the drain then flushes everything already published
    // (the final flush) before the thread exits.  Requests that arrive after
    // the exit raise "drain stopped".
    void stop();

    // How long the final flush may wait for staging without any progress
    // before it gives up and records a drain failure.  Unset (the default):
    // it waits as long as the consumer needs.
    void set_final_flush_stall_limit(
        std::optional<std::chrono::nanoseconds> limit);

    void notify();

    // Expedite the tasks already reserved, without waiting on the producer
    // stream: the drain flushes everything up to the current reservation
    // head as soon as it is published, whatever the flush thresholds say.
    // The target survives a wake-up that comes before the GPU publishes those
    // tasks.  Returns false when nothing is reserved beyond the drain tail.
    bool request_flush();

    // Request the drain thread to flush all pending entries, then block
    // until it finishes.  Caller must have done cudaStreamSynchronize on
    // the main stream first so all GPU writes are visible.
    void force_flush_and_wait(bool counts_for_fallback = false);

    // Deadline-aware form used only by checked generic-record completion.
    // Returns false only when this request's flush generation has not
    // completed by deadline.  A timed-out request remains owned by the drain
    // thread; record-mode callers do not reuse the runtime after timeout.
    bool force_flush_and_wait_until(
        std::chrono::steady_clock::time_point deadline,
        bool counts_for_fallback = false);

    DrainPauseToken pause_after_flush_and_wait() override;
    void resume(DrainPauseToken token) override;

    // Step-gated drain: grant `records` more ring records, flushable once
    // the GPU passes an event recorded now on `stream` (the producers of
    // those records were enqueued on it before this call).  Non-blocking.
    void allow_flush_step(uint64_t records, cudaStream_t stream);
    // Entry is non-flushing. Return flushes/checks the producer prefix first;
    // caller must await its framework stream before requesting return.
    // False: the resume flush did not finish by the deadline; windows stay
    // suspended and the drain stays usable.
    bool set_window_suspended_until(bool suspended, uint64_t target_task_head,
                                   std::chrono::steady_clock::time_point deadline);
    bool window_suspended() const noexcept { return window_suspended_.load(); }

    // Submit a CPU-direct tensor to drain -> p2p pipeline.
    // The tensor is already in pageable CPU memory; skips D2H and staging.
    void submit_cpu_direct(at::Tensor cpu_tensor, uint64_t tensor_bytes);

    // Task queue interface (drain -> p2p)
    uint64_t wait_for_tasks();
    void pop_tasks(uint64_t n, std::vector<DrainTask>& out);
    void signal_p2p_stop();

    void notify_staging_freed_bytes(uint64_t nbytes);

    bool is_running() const { return running_.load(std::memory_order_relaxed); }

    const DrainTelemetry& telemetry() const { return telemetry_; }

    // Cumulative count of DrainTasks pushed to the P2P queue.  Paired with
    // P2PThread::tasks_processed() for a barrier through the consumer.
    uint64_t tasks_enqueued() const {
        return tasks_enqueued_.load(std::memory_order_acquire);
    }

    // Capacity query accessors (called from RingEnginePy::prepare_step).
    uint64_t cpu_payload_head() const;
    uint64_t cpu_payload_tail_committed() const;
    uint64_t cpu_task_head() const;
    uint64_t cpu_task_tail_committed() const;

    // Pre-allocate ring space for the next step's producer kernels.
    // Advances cpu_payload_head_ and cpu_task_head_ under mgmt_mu_.
    // Called from prepare_step after confirming space is available.
    void reserve(uint64_t payload_bytes, uint32_t num_tasks);

    // Record-mode reservation preserves each possibly-short task's upper bound.
    void reserve_record(const std::vector<RecordReservationItem>& items);
    void apply_pending_record_reclaims();
    uint64_t pending_record_reclaims() const;
    void rethrow_record_reclaim_failure() const;
    void rethrow_drain_failure();

private:
    DrainTelemetry  telemetry_;
    RingState&      ring_;
    PinnedStaging&  staging_;
    RingConfig      cfg_;
    D2HGrantController* grant_controller_{nullptr};
    D2HWindowModeController* mode_controller_{nullptr};
    std::function<void()> capacity_flush_callback_;
    int             owner_device_{-1};
    cudaStream_t    stream_{};

    std::thread             thread_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::atomic<bool>       running_{false};
    bool                    notified_{false};

    // ---- mgmt_mu_ protects all state below this line ----
    mutable std::mutex      mgmt_mu_;

    uint64_t                visible_head_{0};
    uint64_t                pending_entries_{0};
    uint64_t                pending_bytes_{0};
    std::deque<uint64_t>    scanned_;
    // Parallel to scanned_: when each entry was first seen published.
    std::deque<int64_t>     scanned_ready_us_;
    // request_flush() target: flush every task below this sequence.
    uint64_t                async_flush_until_task_{0};

    uint64_t                cpu_task_head_{0};
    uint64_t                cpu_payload_head_{0};
    uint64_t                cpu_task_tail_{0};
    uint64_t                cpu_payload_tail_{0};           // pending
    uint64_t                cpu_payload_tail_committed_{0}; // safe after D2H

    struct PendingTaskReclaim {
        uint64_t task_sequence{0};
        uint64_t reserved_payload_bytes{0};
    };
    std::deque<PendingTaskReclaim> pending_task_reclaims_;
    uint64_t                pending_reclaim_bytes_{0};
    std::exception_ptr      record_reclaim_failure_;

    std::chrono::steady_clock::time_point first_complete_time_{};
    bool                    has_complete_time_{false};
    // ---- end mgmt_mu_ protected state ----

    // Force-flush signalling (Python thread -> drain thread).  Generations
    // prevent one completed request from releasing a later overlapping
    // waiter.
    uint64_t                flush_requested_generation_{0};  // guarded by mu_
    uint64_t                flush_completed_generation_{0};  // guarded by mu_
    bool                    pending_flush_counts_for_fallback_{false};
    uint64_t                pause_requested_generation_{0};  // guarded by mu_
    uint64_t                pause_acknowledged_generation_{0}; // guarded by mu_
    uint64_t                pause_resumed_generation_{0};    // guarded by mu_
    // At most one pause at a time: the loop acknowledges only the newest
    // requested generation, so overlapping requesters must queue rather than
    // each leave holding a token only one of them could resume.
    bool                    pause_outstanding_{false};       // guarded by mu_
    std::condition_variable pause_entry_cv_;
    std::exception_ptr      drain_failure_;                  // guarded by mu_
    std::condition_variable flush_done_cv_;
    uint64_t window_request_generation_{0}; // guarded by mu_
    uint64_t window_ack_generation_{0};     // guarded by mu_
    bool window_requested_suspended_{false};
    uint64_t window_target_task_head_{0};
    std::chrono::steady_clock::time_point window_request_deadline_{};
    std::atomic<bool> window_suspended_{false};
    bool window_switch_timed_out_{false};   // guarded by mu_; last resume
    // The loop and its final flush are over (or the loop gave up after a
    // drain failure); requests can no longer be served.
    bool exited_{false};                     // guarded by mu_
    // Pause requests the loop could not honour before it exited.
    uint64_t pause_failed_generation_{0};    // guarded by mu_
    std::optional<std::chrono::nanoseconds> final_flush_stall_limit_; // guarded by mu_

    // Step-gated drain grants (producing thread -> drain thread), guarded by
    // mu_.  allowed_records_ is the drain thread's own running total of
    // granted records whose event completed; a forced flush may move the
    // record tail past it, and later grants then flush only what is below.
    struct FlushGrant {
        uint64_t    records{0};
        cudaEvent_t event{nullptr};
    };
    std::deque<FlushGrant>  grants_;
    uint64_t                allowed_records_{0};  // drain thread only

    std::deque<DrainTask>   task_queue_;
    std::mutex              queue_mu_;
    uint64_t                can_pop_count_{0};
    std::atomic<uint64_t>   tasks_enqueued_{0};  // cumulative tasks pushed
    std::mutex              pop_mu_;
    std::condition_variable pop_cv_;
    bool                    p2p_stop_requested_{false};

    std::mutex              staging_mu_;
    std::condition_variable staging_cv_;
    uint64_t                staging_freed_total_{0};  // guarded by staging_mu_

    // How a flush waits for staging space.  Every flush waits before it
    // releases ring slots, so a wait that gives up leaves the batch pending.
    enum class StagingWait {
        kUntilStopped,     // in-loop: give up when the drain is stopping
        kUntilDeadline,    // window resume: give up at the deadline or stop
        kWhileProgressing, // final flush: wait while the consumer frees staging
    };
    // True when `bytes` of staging are free.  kWhileProgressing throws once
    // the consumer frees nothing for the final-flush stall limit.
    bool wait_for_staging(uint64_t bytes, StagingWait mode,
                          std::chrono::steady_clock::time_point deadline =
                              std::chrono::steady_clock::time_point::max());
    // After the final flush: requests made before the exit are settled.
    void mark_exited();

    void loop();

    // Drain all pending entries -- called by the drain thread for an
    // outstanding flush generation.  Flushes repeatedly until empty.
    // When the staging wait gives up, the batch stays pending, *abandoned
    // is set and the flush returns.
    bool do_full_flush(StagingWait wait,
                       std::chrono::steady_clock::time_point deadline =
                           std::chrono::steady_clock::time_point::max(),
                       bool* abandoned = nullptr);
    bool do_window_decision();
    void process_window_request();

    // Step-gated drain: flush records until the record tail reaches
    // allowed_records_.  Called by the drain thread after a grant's event.
    void flush_allowed();

    // Called under mgmt_mu_:
    void scan_ready();
    void account_record_task(uint64_t sequence, uint64_t actual_bytes);
    bool should_flush() const;
    void flush_state_update(uint64_t flush_count, uint64_t flush_bytes);

    void sync_stream();
    void enqueue_d2h(uint64_t flush_bytes);
    void record_drain_failure(std::exception_ptr failure);

    // Split into two: submit_to_p2p pushes DrainTasks to the p2p queue
    // (uses queue_mu_/pop_mu_, NOT mgmt_mu_).  trim_scanned updates
    // scanned_/pending state (caller MUST hold mgmt_mu_).
    void submit_to_p2p(uint64_t flush_count, uint64_t flush_bytes);
    void trim_scanned(uint64_t flush_count, uint64_t flush_bytes);
};

}  // namespace ring
