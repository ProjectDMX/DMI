// ring/p2p_thread.cpp -- Pinned-to-pageable thread implementation.
// Compiled with g++ (not nvcc); uses ATen for tensor operations.

#include "p2p_thread.h"
#include "buffer_pool.h"
#include "pinned_staging.h"
#include "steady_wait.h"

#include <ATen/ATen.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <condition_variable>
#include <functional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace ring {

// ---------------------------------------------------------------------------
// ATen helpers (no GIL required for CPU tensors)
// ---------------------------------------------------------------------------

static std::once_flag g_submit_failure_log_once;

static void log_submit_failure_once(
    const std::string& model_id,
    const std::string& req_id,
    const std::string& act_name,
    int32_t layer_no,
    int32_t shard_rank,
    int32_t start_token,
    int32_t end_token,
    const char* error)
{
    std::call_once(g_submit_failure_log_once, [&] {
        fprintf(stderr,
                "[DMI][P2P] WARN: failed to submit tensor slice to host "
                "engine; suppressing further submit errors. model_id=%s "
                "request_id=%s act_name=%s layer_no=%d shard_rank=%d "
                "token_range=[%d,%d) error=\"%s\"\n",
                model_id.c_str(),
                req_id.c_str(),
                act_name.c_str(),
                layer_no,
                shard_rank,
                start_token,
                end_token,
                error ? error : "unknown");
        fflush(stderr);
    });
}

// Build ClickHouse act_name from hook_type.
// Per-layer: "blocks.<hook_type_name>"  (e.g. "blocks.attn.hook_pattern")
// Global:    "<hook_type_name>"         (e.g. "hook_embed", "token_ids")
// layer_no is stored in a separate DB column, not embedded in act_name.
static std::string make_act_name(int hook_type, int layer_no) {
    const char* name = ring_py::hook_type_name(hook_type);
    if (layer_no >= 0) {
        return std::string("blocks.") + name;
    }
    return std::string(name);
}

// Resolve shard_rank from hook_type and step context ranks.
static int32_t resolve_shard_rank(int hook_type, const ring_py::StepContext& ctx) {
    if (ring_py::is_tp_sharded(hook_type)) {
        return ctx.tp_rank;
    }
    // For MoE models, MLP hooks are EP-sharded.  But is_tp_sharded already
    // returns true for MLP_IN/MLP_OUT (dense case).  A future MoE flag on
    // StepContext would override this.  For now, TP takes precedence.
    return 0;
}

// HF batched slicing: tensor is [batch, q_len, ...].
static at::Tensor slice_for_request(
    const at::Tensor& tensor,
    int64_t batch_idx,
    int32_t start_token,
    int32_t end_token,
    bool    is_attn,
    int32_t kv_offset = 0)
{
    if (start_token >= end_token) return at::Tensor{};
    int32_t eff = end_token - start_token;

    at::Tensor s = tensor.select(0, batch_idx);

    int token_dim = (is_attn && s.dim() >= 2) ? (s.dim() - 2) : 0;
    if (s.dim() > token_dim) {
        int64_t delta = s.size(token_dim);
        if (delta > eff) {
            int64_t skip = delta - eff;
            s = s.narrow(token_dim, skip, eff);
        }
    }

    if (is_attn && s.dim() >= 2) {
        int key_dim = s.dim() - 1;
        int64_t want_k = static_cast<int64_t>(end_token);
        if (want_k >= 0 && want_k <= s.size(key_dim)) {
            // kv_offset: where real keys start in the kv dimension.
            // Dynamic cache (left-padded): kv_offset = pad_len, real keys at end.
            // Static cache: kv_offset = 0, real keys at start.
            s = s.narrow(key_dim, kv_offset, want_k);
        }
    }

    return s;
}

// vLLM flattened slicing: tensor is [total_tokens, ...], right-padded.
static at::Tensor slice_flattened(
    const at::Tensor& tensor,
    int64_t dim0_offset,
    int32_t start_token,
    int32_t end_token)
{
    int64_t num_tokens = static_cast<int64_t>(end_token - start_token);
    if (num_tokens <= 0) return at::Tensor{};
    if (dim0_offset + num_tokens > tensor.size(0)) return at::Tensor{};
    return tensor.narrow(0, dim0_offset, num_tokens);
}

// ---------------------------------------------------------------------------
P2PThread::P2PThread(DrainThread& drain, ring_py::TensorMetaFifo& fifo,
                     const RingConfig& cfg, SubmitFn submit_fn,
                     BatchSink batch_sink)
    : drain_(drain), fifo_(fifo), cfg_(cfg), submit_fn_(std::move(submit_fn)),
      batch_sink_(std::move(batch_sink)),
      // p2p_pool_cap_bytes == 0: no pool at all -- exact-size at::empty
      // buffers, as before the pool existed (no size-class rounding).
      pool_(cfg.p2p_pool_cap_bytes > 0
                ? std::make_unique<BufferPool>(cfg.p2p_pool_cap_bytes)
                : nullptr)
{}

P2PThread::~P2PThread() noexcept {
    stop();
    delete current_ctx_;
}

void P2PThread::start() {
    {
        std::lock_guard<std::mutex> lk(barrier_mu_);
        stopped_ = false;
    }
    thread_ = std::thread([this] { loop(); });
}

void P2PThread::stop() {
    if (thread_.joinable()) thread_.join();
}

// ---------------------------------------------------------------------------
void P2PThread::loop() {
    // However the loop ends (stop, or an escaping exception), release every
    // delivery barrier: no further task will be processed.
    struct ExitNotice {
        P2PThread* self;
        ~ExitNotice() {
            {
                std::lock_guard<std::mutex> lk(self->barrier_mu_);
                self->stopped_ = true;
            }
            self->barrier_cv_.notify_all();
        }
    } exit_notice{this};
    while (true) {
        uint64_t n = drain_.wait_for_tasks();
        if (n == 0) break;

        std::vector<DrainTask> local;
        drain_.pop_tasks(n, local);
        process(local);

        // Publish progress under barrier_mu_ so a waiter cannot miss the
        // wake-up (it checks the predicate under the same mutex).
        {
            std::lock_guard<std::mutex> lk(barrier_mu_);
            tasks_processed_.fetch_add(local.size(), std::memory_order_release);
        }
        barrier_cv_.notify_all();
    }
}

// ---------------------------------------------------------------------------
bool P2PThread::wait_until_processed(uint64_t target, uint32_t timeout_ms) {
    std::unique_lock<std::mutex> lk(barrier_mu_);
    auto reached = [&] {
        return tasks_processed_.load(std::memory_order_acquire) >= target;
    };
    // A stopped thread processes nothing more: return its final verdict.
    auto done = [&] { return reached() || stopped_; };
    if (timeout_ms == 0)
        barrier_cv_.wait(lk, done);
    else
        barrier_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), done);
    return reached();
}

bool P2PThread::wait_until_processed_until(
    uint64_t target, std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(barrier_mu_);
    auto reached = [&] {
        return tasks_processed_.load(std::memory_order_acquire) >= target;
    };
    wait_until_steady(barrier_cv_, lk, deadline, [&] { return reached() || stopped_; });
    return reached();
}

// ---------------------------------------------------------------------------
void P2PThread::note_submit_error(const char* what) {
    submit_exceptions_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu_);
    last_error_ = what ? what : "unknown consumer error";
}

// ---------------------------------------------------------------------------
void P2PThread::process(std::vector<DrainTask>& tasks) {
    for (size_t i = 0; i < tasks.size(); ++i) {
        DrainTask& task = tasks[i];

        if (task.cpu_paged_tensor.defined()) {
            // CPU-direct tensor -- already in pageable memory, skip staging copy
            at::Tensor tensor = std::move(task.cpu_paged_tensor);
            do_post_processing(tensor, task);
            continue;
        }

        // Normal tensor: copy from pinned staging to pageable.  The
        // destination comes from the warm-page pool; the tensor (and every
        // view derived from it) keeps its pool block alive until the last
        // reference drops (buffer_pool.h).  at::empty, exact size, without
        // a pool (p2p_pool_cap_bytes == 0) or when it cannot serve the
        // request.
        uint64_t total_bytes = task.tensor_total_bytes;

        at::Tensor tensor;
        if (pool_) tensor = pool_->acquire(total_bytes);
        if (!tensor.defined()) {
            tensor = at::empty({static_cast<int64_t>(total_bytes)},
                               at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        }
        uint8_t* dst = tensor.data_ptr<uint8_t>();

        copy_telemetry_.copy(dst, task.data_ptr1, task.data_len1,
                             task.data_ptr2, task.data_len2);

        // Release staging space
        if (task.alloc_bytes > 0) {
            drain_.notify_staging_freed_bytes(task.alloc_bytes);
        }

        do_post_processing(tensor, task);
    }
}

// ---------------------------------------------------------------------------
void P2PThread::do_post_processing(at::Tensor& tensor, const DrainTask& first_task) {
    ring_py::TensorMeta meta;
    if (!fifo_.pop(meta)) {
        return;
    }

    // Get step context -- pop from context queue if this is the first
    // hook in a new step (current_ctx_ is null).
    // Each new context starts a step: every batch of the step carries the
    // same step_seq.
    if (!current_ctx_) {
        current_ctx_ = fifo_.pop_context();
        if (!current_ctx_) return;  // no context available
        step_seq_++;
    }

    if (meta.shape.empty() || first_task.tensor_total_bytes == 0) {
        if (meta.last_in_step) { delete current_ctx_; current_ctx_ = nullptr; }
        return;
    }
    if (!submit_fn_ && !batch_sink_) {
        if (meta.last_in_step) { delete current_ctx_; current_ctx_ = nullptr; }
        return;
    }

    auto dtype = static_cast<at::ScalarType>(meta.dtype);
    int64_t elem_size = at::elementSize(dtype);
    int64_t expected_elems = 1;
    for (auto d : meta.shape) expected_elems *= d;
    int64_t expected_bytes = expected_elems * elem_size;

    // Dynamic-shape hooks (META_FLAG_ALLOW_MISMATCH set): the producer
    // may have written fewer/more bytes than the CPU shape estimate
    // predicted (e.g. EP hooks where token count routed to this rank
    // varies per step).  Recompute dim-0 from the actual bytes using
    // shape[1:] as the fixed inner shape.  Requires shape.size() >= 2.
    if (static_cast<uint64_t>(expected_bytes) != first_task.tensor_total_bytes
        && (meta.flags & ring_py::META_FLAG_ALLOW_MISMATCH)
        && meta.shape.size() >= 2) {
        int64_t inner_elems = 1;
        for (size_t k = 1; k < meta.shape.size(); ++k) inner_elems *= meta.shape[k];
        int64_t inner_bytes = inner_elems * elem_size;
        if (inner_bytes > 0
            && first_task.tensor_total_bytes % static_cast<uint64_t>(inner_bytes) == 0) {
            meta.shape[0] = static_cast<int64_t>(
                first_task.tensor_total_bytes / static_cast<uint64_t>(inner_bytes));
            expected_elems = 1;
            for (auto d : meta.shape) expected_elems *= d;
            expected_bytes = expected_elems * elem_size;
        }
    }

    if (static_cast<uint64_t>(expected_bytes) != first_task.tensor_total_bytes) {
        fprintf(stderr, "[p2p] WARN: shape/bytes mismatch: expected=%ld actual=%lu hook=%s\n",
                (long)expected_bytes, (unsigned long)first_task.tensor_total_bytes,
                ring_py::hook_type_name(meta.hook_type));
        if (meta.last_in_step) { delete current_ctx_; current_ctx_ = nullptr; }
        return;
    }

    tensor = tensor.view(dtype).reshape(
        std::vector<int64_t>(meta.shape.begin(), meta.shape.end()));

    // Build act_name and resolve shard_rank from hook_type
    std::string act_name = make_act_name(meta.hook_type, meta.layer_no);
    int32_t shard_rank = resolve_shard_rank(meta.hook_type, *current_ctx_);
    bool is_attn = ring_py::is_attn_weight_matrix(meta.hook_type);

    // An independently gathered hook carries its own request layout; every
    // other hook uses the step's.
    const auto& requests = meta.requests ? *meta.requests : current_ctx_->requests;

    // Batch handoff: hand the WHOLE reshaped tensor and a segments table to
    // the consumer once, instead of narrowing, copying and submitting one
    // slice per request.  Packed steps only; batched (HF) steps and
    // attention matrices use the per-slice path (with only a batch sink,
    // delivered as one-request items, below).  The tensor is a view of
    // the pooled buffer, never sliced or cloned here: consumers clone what
    // they keep.
    if (cfg_.batch_submit && batch_sink_ && current_ctx_->flattened && !is_attn) {
        // One int32 row per request that yields a non-empty view:
        // (dim0_offset, db_start, db_end, orig_position).  Rows the
        // per-slice path would skip are omitted, so a step with no rows
        // yields an empty table.
        const int64_t n_req = static_cast<int64_t>(requests.size());
        auto segments = at::empty({n_req, 4},
                                  at::TensorOptions().dtype(at::kInt).device(at::kCPU));
        int32_t* seg = segments.data_ptr<int32_t>();
        std::vector<std::string> req_ids;
        req_ids.reserve(requests.size());
        int64_t kept = 0;
        for (size_t j = 0; j < requests.size(); ++j) {
            const ring_py::RequestMeta& req = requests[j];
            int32_t db_start = req.start_token;
            int32_t db_end   = req.end_token;
            int64_t dim0;
            if (meta.hook_type == ring_py::HOOK_TYPE_FINAL_LOGITS) {
                // One logit row per request, indexed by the request's
                // original position; it covers the request's last token.
                dim0 = (req.orig_position >= 0)
                           ? static_cast<int64_t>(req.orig_position)
                           : static_cast<int64_t>(j);
                if (dim0 < 0 || dim0 + 1 > tensor.size(0) || req.end_token <= 0)
                    continue;
                db_start = req.end_token - 1;
                db_end   = req.end_token;
            } else {
                // Widen before subtracting: int32 token positions.
                const int64_t num_tokens = static_cast<int64_t>(req.end_token) -
                                           static_cast<int64_t>(req.start_token);
                if (num_tokens <= 0 || req.dim0_offset < 0 ||
                    req.dim0_offset + num_tokens > tensor.size(0))
                    continue;
                dim0 = req.dim0_offset;
            }
            seg[kept * 4 + 0] = static_cast<int32_t>(dim0);
            seg[kept * 4 + 1] = db_start;
            seg[kept * 4 + 2] = db_end;
            seg[kept * 4 + 3] = req.orig_position;
            req_ids.push_back(req.req_id);
            kept++;
        }
        if (kept < n_req) segments = segments.narrow(0, 0, kept);

        // Nothing to deliver: skip the push, but keep the context pairing.
        if (kept > 0) {
            try {
                batch_sink_(current_ctx_->model_id, shard_rank, act_name,
                            meta.layer_no, step_seq_, meta.last_in_step,
                            tensor, std::move(req_ids), std::move(segments),
                            current_ctx_->capture_lease, first_task.capture_ts_us,
                            /*is_attn=*/false);
            } catch (const std::exception& e) {
                log_submit_failure_once(current_ctx_->model_id, "<batch>",
                                        act_name, meta.layer_no, shard_rank,
                                        0, 0, e.what());
                note_submit_error(e.what());
            } catch (...) {
                log_submit_failure_once(current_ctx_->model_id, "<batch>",
                                        act_name, meta.layer_no, shard_rank,
                                        0, 0, "unknown non-std exception");
                note_submit_error("unknown non-std exception");
            }
        }
        if (meta.last_in_step) { delete current_ctx_; current_ctx_ = nullptr; }
        return;
    }
    // Per-slice path: the legacy consumer (submit_fn_), or -- with only a
    // batch consumer installed -- every capture the whole-batch branch above
    // does not take (HF batched steps: tokens [batch, q_len, ...] and
    // attention matrices [batch, heads, q_len, kv_len]).  Those go to the
    // batch sink as one-request items, one per request slice, so a
    // BatchQueue consumer receives them instead of losing them silently.
    // Packed attention matrices are not sliceable per request on either
    // path and stay skipped.
    const bool to_batch_sink = !submit_fn_;
    bool should_clone = cfg_.clone_slices && requests.size() > 1;

    struct Slice {
        const ring_py::RequestMeta* req;
        int32_t    db_start;
        int32_t    db_end;
        at::Tensor tensor;
    };
    auto deliver = [&](Slice& sl, bool last_item) {
        const ring_py::RequestMeta& req = *sl.req;
        const int32_t db_start = sl.db_start;
        const int32_t db_end   = sl.db_end;
        try {
            if (!to_batch_sink) {
                submit_fn_(current_ctx_->model_id, shard_rank,
                           req.req_id, act_name, meta.layer_no,
                           db_start, db_end,
                           std::move(sl.tensor), first_task.capture_ts_us,
                           current_ctx_->capture_lease);
            } else {
                // One-request batch item.  The tensor IS the request's
                // slice, so its segments row has dim0_offset 0:
                //   token hooks:     [rows, ...], rows = the request's last
                //                    (db_end - db_start) query positions
                //                    (fewer if q_len is shorter);
                //   attention hooks: [heads, rows, kv] (is_attn), taken whole.
                auto segments = at::empty(
                    {1, 4}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
                int32_t* seg = segments.data_ptr<int32_t>();
                seg[0] = 0;
                seg[1] = db_start;
                seg[2] = db_end;
                seg[3] = req.orig_position;
                batch_sink_(current_ctx_->model_id, shard_rank, act_name,
                            meta.layer_no, step_seq_, last_item,
                            std::move(sl.tensor), std::vector<std::string>{req.req_id},
                            std::move(segments), current_ctx_->capture_lease,
                            first_task.capture_ts_us, is_attn);
            }
        } catch (const std::exception& e) {
            log_submit_failure_once(current_ctx_->model_id, req.req_id,
                                    act_name, meta.layer_no, shard_rank,
                                    db_start, db_end, e.what());
            note_submit_error(e.what());
        } catch (...) {
            log_submit_failure_once(current_ctx_->model_id, req.req_id,
                                    act_name, meta.layer_no, shard_rank,
                                    db_start, db_end,
                                    "unknown non-std exception");
            note_submit_error("unknown non-std exception");
        }
    };
    // Batch sink: hold back one slice so the hook's last delivered item can
    // carry last_in_step.  The legacy consumer gets each slice as it is cut.
    std::optional<Slice> pending;
    for (size_t j = 0; j < requests.size(); ++j) {
        const ring_py::RequestMeta& req = requests[j];
        at::Tensor slice;

        int32_t db_start = req.start_token;
        int32_t db_end   = req.end_token;

        if (current_ctx_->flattened) {
            // vLLM: packed [total_tokens, ...], right-padded.
            if (is_attn) continue;
            if (meta.hook_type == ring_py::HOOK_TYPE_FINAL_LOGITS) {
                // Contract: vLLM compute_logits returns exactly one logit
                // per request, flattened to [num_reqs, vocab].  The meta
                // shape matches this (logits_to_keep counts every request
                // of the step, even when the request list was filtered).
                // Index by the request's position in the unfiltered step
                // (orig_position; the list index j when unfiltered), never
                // by the token-based dim0_offset, and extract one row.
                const int64_t row = (req.orig_position >= 0)
                                        ? static_cast<int64_t>(req.orig_position)
                                        : static_cast<int64_t>(j);
                slice = slice_flattened(tensor, /*dim0_offset=*/row,
                                        /*start=*/0, /*end=*/1);
            } else {
                slice = slice_flattened(tensor, req.dim0_offset,
                                        req.start_token, req.end_token);
            }
        } else {
            // HF: [batch, q_len, ...], left-padded tokens
            if (req.dim0_offset >= tensor.size(0)) break;
            slice = slice_for_request(
                tensor, req.dim0_offset,
                req.start_token, req.end_token, is_attn,
                req.kv_offset);
        }

        // final_logits: the tensor's dim0 is logits_to_keep (often 1),
        // not the full q_len.  The slice has the actual number of logit
        // positions.  Adjust DB token range so (start, end) covers just
        // the last N token positions the logits correspond to, rather
        // than the full scheduled range.  Applies to both HF (where
        // generate sets logits_to_keep=1) and vLLM (always 1 per req).
        if (meta.hook_type == ring_py::HOOK_TYPE_FINAL_LOGITS && slice.defined()) {
            int64_t logits_count = slice.size(0);
            db_start = req.end_token - static_cast<int32_t>(logits_count);
            db_end   = req.end_token;
        }
        if (!slice.defined()) {
            continue;
        }

        slice = slice.contiguous();
        if (should_clone) {
            slice = slice.clone();
        }
        Slice sl{&req, db_start, db_end, std::move(slice)};
        if (!to_batch_sink) {
            deliver(sl, false);
        } else {
            if (pending) deliver(*pending, false);
            pending = std::move(sl);
        }
    }
    if (pending) deliver(*pending, meta.last_in_step);

    // Last hook in step -- free context
    if (meta.last_in_step) {
        delete current_ctx_;
        current_ctx_ = nullptr;
    }
}

// ---------------------------------------------------------------------------
// RecordP2PThread -- fixed schema-driven consumer path.
// ---------------------------------------------------------------------------
// Staging -> pageable copy of one record, optionally split across threads.
// copy_threads_ threads copy disjoint byte slices of the SAME record and
// are joined before the caller releases its staging range and hands the payload to the
// consumer, so staging release order and payload/descriptor order are unchanged.
// Records smaller than copy_parallel_min_bytes_ use one thread.  Each setting is the
// RingConfig value when set (> 0), else DMI_P2P_COPY_THREADS /
// DMI_P2P_COPY_PARALLEL_MIN_BYTES, else 1 thread / 8 MiB.

// A copy setting from the environment: a plain non-negative decimal integer.
static std::optional<uint64_t> env_copy_setting(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return std::nullopt;
    const char* end = v + std::strlen(v);
    uint64_t n = 0;
    const auto [last, ec] = std::from_chars(v, end, n);
    if (v == end || ec != std::errc() || last != end) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a non-negative integer, got \"" + v + "\"");
    }
    return n;
}

static uint64_t resolve_copy_threads(uint64_t configured) {
    if (configured > 0) return configured;
    const auto n = env_copy_setting("DMI_P2P_COPY_THREADS");
    if (n && *n == 0) throw std::invalid_argument("DMI_P2P_COPY_THREADS must be at least 1");
    return n.value_or(1);
}

static uint64_t resolve_copy_parallel_min_bytes(uint64_t configured) {
    if (configured > 0) return configured;
    return env_copy_setting("DMI_P2P_COPY_PARALLEL_MIN_BYTES").value_or(8ull << 20);
}

// Persistent workers for the parallel copy, created on the first parallel copy and joined
// with the RecordP2PThread, so a record copy does not create and destroy threads
// (per-thread stack mmap/munmap per record).
class CopyWorkers {
public:
    explicit CopyWorkers(uint64_t n) {
        try {
            for (uint64_t i = 0; i < n; ++i) workers_.emplace_back([this, i] { run(i); });
        } catch (...) {
            // Join the workers already started; the record fails, the process goes on.
            shutdown();
            throw;
        }
    }
    ~CopyWorkers() { shutdown(); }
    // Worker i runs jobs[i] (i < jobs.size()); wait() returns when all of them finished.
    void start(const std::vector<std::function<void()>>& jobs) {
        { std::lock_guard<std::mutex> lk(mu_); jobs_ = &jobs; pending_ = jobs.size(); ++generation_; }
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0; });
        jobs_ = nullptr;
    }
private:
    void run(uint64_t index) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void()>* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                if (jobs_ && index < jobs_->size()) job = &(*jobs_)[index];
            }
            if (!job) continue;
            (*job)();
            std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0) done_cv_.notify_one();
        }
    }
    void shutdown() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; ++generation_; }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    const std::vector<std::function<void()>>* jobs_ = nullptr;
    uint64_t pending_ = 0, generation_ = 0;
    bool stop_ = false;
};

// Record payload pool settings.  A fresh allocation per record maps new
// pages, and their first-touch faults cap the pinned-to-pageable copy (about
// 2 GiB/s for 128 MiB records); recycled blocks are already faulted in.
// Payloads under 1 MiB keep at::empty (the heap serves them); blocks are
// rounded to 2 MiB, 2 MiB-aligned with huge-page advice, and a failed
// allocation fails the record.
static BufferPoolSettings record_pool_settings() {
    BufferPoolSettings s;
    s.min_bytes = 1ULL << 20;
    s.granule = 2ULL << 20;
    s.alignment = 2ULL << 20;
    s.huge_pages = true;
    s.throw_on_failure = true;
    return s;
}

RecordP2PThread::RecordP2PThread(
    DrainThread& drain, std::shared_ptr<RecordSink> sink,
    RecordFailurePolicy failure_policy, uint64_t pool_cap_bytes,
    uint64_t copy_threads, uint64_t copy_parallel_min_bytes)
    : drain_(drain), consumer_(std::move(sink), failure_policy),
      copy_threads_(resolve_copy_threads(copy_threads)),
      copy_parallel_min_bytes_(resolve_copy_parallel_min_bytes(copy_parallel_min_bytes)),
      // pool_cap_bytes == 0: no pool, an exact-size at::empty per record.
      pool_(pool_cap_bytes > 0
                ? std::make_unique<BufferPool>(pool_cap_bytes,
                                               record_pool_settings())
                : nullptr) {}

RecordP2PThread::~RecordP2PThread() noexcept {
    stop();
}

void RecordP2PThread::start() {
    thread_ = std::thread([this] { loop(); });
}

void RecordP2PThread::stop() {
    if (thread_.joinable()) thread_.join();
    // The copy workers serve only the joined loop thread; join them too, so
    // a stopped engine that is still referenced keeps no idle workers.
    copy_workers_.reset();
    // Likewise the payload pool: its idle blocks are freed now, and payloads
    // the sink still holds free their blocks when their last reference drops.
    pool_.reset();
}

void RecordP2PThread::loop() {
    while (true) {
        const uint64_t n = drain_.wait_for_tasks();
        if (n == 0) break;

        std::vector<DrainTask> local;
        drain_.pop_tasks(n, local);
        process(local);
    }
}

void RecordP2PThread::copy_record_payload(uint8_t* dst, const uint8_t* src1, uint64_t len1,
                                         const uint8_t* src2, uint64_t len2) {
    const uint64_t threads = copy_threads_;
    const uint64_t min_bytes = copy_parallel_min_bytes_;
    if (!copy_settings_printed_) {
        // Once per engine, at its first copied record.
        copy_settings_printed_ = true;
        std::fprintf(stderr, "DMI_EFFECTIVE_P2P_COPY_THREADS=%llu (persistent workers)\n", (unsigned long long)threads);
        std::fprintf(stderr, "DMI_EFFECTIVE_P2P_COPY_PARALLEL_MIN_BYTES=%llu\n", (unsigned long long)min_bytes);
    }
    const uint64_t total = len1 + len2;
    // Copies [begin, end) of the logical payload (src1 followed by src2) into dst.
    auto copy_range = [=](uint64_t begin, uint64_t end) {
        if (begin < len1) {
            const uint64_t e = std::min(end, len1);
            std::memcpy(dst + begin, src1 + begin, e - begin);
            begin = e;
        }
        if (begin < end) std::memcpy(dst + begin, src2 + (begin - len1), end - begin);
    };
    if (threads <= 1 || total < min_bytes) {
        copy_range(0, total);
        return;
    }
    // Only the record P2P thread calls this.
    if (!copy_workers_) copy_workers_ = std::make_unique<CopyWorkers>(threads - 1);
    CopyWorkers& workers = *copy_workers_;
    const uint64_t slice = (total + threads - 1) / threads;
    std::vector<std::function<void()>> jobs;
    jobs.reserve(threads - 1);
    for (uint64_t i = 1; i < threads; ++i) {
        const uint64_t b = std::min(total, i * slice), e = std::min(total, (i + 1) * slice);
        jobs.emplace_back([=] { if (b < e) copy_range(b, e); });
    }
    workers.start(jobs);
    copy_range(0, std::min(total, slice));
    workers.wait();
}

void RecordP2PThread::process(std::vector<DrainTask>& tasks) {
    for (DrainTask& task : tasks) {
        try {
            // A skipped step's record, or capture is off: nobody stores
            // these bytes, so free the staging range without copying them.
            // The consumer has accounted the discard exactly as
            // consume_payload would, so the pairing is unchanged.
            if (consumer_.discard_next_payload_if_unwanted()) {
                if (task.alloc_bytes > 0) {
                    drain_.notify_staging_freed_bytes(task.alloc_bytes);
                    task.alloc_bytes = 0;
                }
                continue;
            }
            at::Tensor payload;
            if (task.cpu_paged_tensor.defined()) {
                payload = std::move(task.cpu_paged_tensor);
                if (payload.scalar_type() != at::kByte || payload.dim() != 1) {
                    at::Tensor source = payload.is_contiguous()
                        ? payload : payload.contiguous();
                    payload = at::empty(
                        {static_cast<int64_t>(task.tensor_total_bytes)},
                        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
                    if (task.tensor_total_bytes > 0) {
                        std::memcpy(payload.data_ptr<uint8_t>(),
                                    source.data_ptr(),
                                    task.tensor_total_bytes);
                    }
                }
            } else {
                if (pool_) payload = pool_->acquire(task.tensor_total_bytes);
                if (!payload.defined()) {
                    payload = at::empty(
                        {static_cast<int64_t>(task.tensor_total_bytes)},
                        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
                }
                copy_record_payload(payload.data_ptr<uint8_t>(),
                                    static_cast<const uint8_t*>(task.data_ptr1), task.data_len1,
                                    static_cast<const uint8_t*>(task.data_ptr2), task.data_len2);
            }

            // Once bytes are copied into pageable memory, the pinned range can
            // be reused independently of record materialization and storage.
            if (task.alloc_bytes > 0) {
                drain_.notify_staging_freed_bytes(task.alloc_bytes);
                task.alloc_bytes = 0;
            }
            consumer_.consume_payload(std::move(payload));
        } catch (...) {
            if (task.alloc_bytes > 0) {
                drain_.notify_staging_freed_bytes(task.alloc_bytes);
                task.alloc_bytes = 0;
            }
            consumer_.record_failure(std::current_exception());
        }
    }
}

}  // namespace ring
