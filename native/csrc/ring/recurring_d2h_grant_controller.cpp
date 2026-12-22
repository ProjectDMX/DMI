#include "recurring_d2h_grant_controller.h"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ring {

RecurringD2HGrantController::RecurringD2HGrantController(
    D2HWindowProgressSource& progress, D2HWindowModeController& mode,
    D2HWindowGrantPolicyFactory policy_factory, D2HWindowDebugLogger* debug_logger,
    D2HWindowNowFunction now)
    : progress_(progress), mode_(mode), policy_factory_(std::move(policy_factory)),
      debug_logger_(debug_logger), now_(std::move(now)) {
    if (!policy_factory_) {
        throw std::invalid_argument("D2H window policy factory is required");
    }
    if (!now_)
        now_ = [] { return D2HWindowClock::now(); };
}

std::unique_ptr<RecurringD2HGrantController::VersionBundle>
RecurringD2HGrantController::make_bundle(
    D2HWindowPackedProgressLayout::Version version, uint64_t period,
    const std::vector<D2HWindowOffset>& windows, bool create_policies) const {
    auto bundle = std::make_unique<VersionBundle>(VersionBundle{
        version,
        period,
        windows,
        D2HWindowPatternMatcher(period, windows),
        {},
        std::nullopt,
        0,
    });
    bundle->windows.resize(windows.size());
    if (create_policies)
        create_missing_policies(*bundle);
    return bundle;
}

void RecurringD2HGrantController::create_missing_policies(
    VersionBundle& bundle) const {
    for (auto& window : bundle.windows) {
        if (window.policy)
            continue;
        window.policy = policy_factory_();
        if (!window.policy) {
            throw std::logic_error("D2H window policy factory returned null");
        }
    }
}

void RecurringD2HGrantController::carry_policies(
    VersionBundle& previous, VersionBundle& next,
    const std::optional<D2HWindowProgressSnapshot>& last_seen) const {
    // Only learned grants cross the redefinition.  The new bundle's timing,
    // spent and missed occurrences and capacity-flush counter start empty:
    // observations spanning the gap are not usable.
    uint64_t last_occurrence = 0;
    if (last_seen.has_value() && last_seen->version == previous.version)
        last_occurrence = last_seen->counter / previous.matcher.period();
    next.occurrence_base = previous.occurrence_base + last_occurrence + 1;
    for (size_t index = 0; index < next.windows.size(); ++index)
        next.windows[index].policy = std::move(previous.windows[index].policy);
}

void RecurringD2HGrantController::install_pending(
    D2HWindowPackedProgressLayout::Version version, uint64_t period,
    const std::vector<D2HWindowOffset>& windows) {
    bool reuses_policies = false;
    {
        std::lock_guard<std::mutex> lock(bundle_control_mu_);
        const VersionBundle* latest = !pending_bundles_.empty()
            ? pending_bundles_.back().get() : current_bundle_.get();
        reuses_policies = latest && latest->matcher.same_pattern(period, windows);
    }
    // A redefinition of the latest pattern takes its policies when it is
    // promoted; any other pattern gets fresh ones here.
    auto bundle = make_bundle(version, period, windows, !reuses_policies);
    std::lock_guard<std::mutex> lock(bundle_control_mu_);
    if (!pending_bundles_.empty() &&
        version <= pending_bundles_.back()->version) {
        throw std::logic_error(
            "pending D2H window pattern versions must increase monotonically");
    }
    if (pending_bundles_.empty() && current_bundle_ &&
        version <= current_bundle_->version) {
        throw std::logic_error(
            "pending D2H window pattern version must exceed the current version");
    }
    pending_bundles_.push_back(std::move(bundle));
}

void RecurringD2HGrantController::cancel_pending(
    D2HWindowPackedProgressLayout::Version version) noexcept {
    std::lock_guard<std::mutex> lock(bundle_control_mu_);
    for (auto it = pending_bundles_.begin(); it != pending_bundles_.end(); ++it) {
        if ((*it)->version == version) {
            pending_bundles_.erase(it);
            return;
        }
    }
}

void RecurringD2HGrantController::reset_for_version_reuse() {
    std::lock_guard<std::mutex> lock(bundle_control_mu_);
    current_bundle_.reset();
    pending_bundles_.clear();
    cached_progress_.reset();
}

void RecurringD2HGrantController::cancel_pending_for_fallback() noexcept {
    std::lock_guard<std::mutex> lock(bundle_control_mu_);
    pending_bundles_.clear();
}

void RecurringD2HGrantController::suspend_learning() {
    if (current_bundle_)
        for (auto& window : current_bundle_->windows) window.timing.reset();
}

void RecurringD2HGrantController::resume_learning() {
    // Terminal fallback must never be reactivated by a phase transition.
    if (mode_.mode() == D2HWindowMode::ENABLED_FALLBACK) return;
    // A previously queued training pattern reset can have finished while
    // suspended. Activate it without observing the evaluation time gap.
    reconcile_progress();
    suspend_learning();
    if (!current_bundle_ || !cached_progress_ ||
        cached_progress_->version != current_bundle_->version) return;
    const auto matched = current_bundle_->matcher.match(cached_progress_->counter);
    if (matched)
        current_bundle_->windows.at(matched->window_index).missed_open_occurrence =
            matched->occurrence;
}

bool RecurringD2HGrantController::record_capacity_forced_flush(
    uint64_t count_reset_interval_periods) {
    const auto observed = progress_.load();
    bool reset_accumulated_count = false;
    if (current_bundle_ && observed.version == current_bundle_->version) {
        const auto previous = current_bundle_->last_capacity_forced_flush_counter;
        if (previous.has_value() && observed.counter >= *previous) {
            const uint64_t elapsed_periods =
                (observed.counter - *previous) / current_bundle_->matcher.period();
            reset_accumulated_count = elapsed_periods >= count_reset_interval_periods;
        }
        current_bundle_->last_capacity_forced_flush_counter = observed.counter;
    }

    return mode_.record_capacity_forced_flush(reset_accumulated_count);
}

void RecurringD2HGrantController::note_observation_gap() noexcept {
    observation_gap_pending_ = true;
}

void RecurringD2HGrantController::reconcile_progress() {
    auto observed = progress_.load();
    if (current_bundle_ && observed.version == current_bundle_->version) {
        cached_progress_ = observed;
        return;
    }

    std::lock_guard<std::mutex> lock(bundle_control_mu_);
    observed = progress_.load();
    if (current_bundle_ && observed.version == current_bundle_->version) {
        cached_progress_ = observed;
        return;
    }
    size_t matching_index = 0;
    while (matching_index < pending_bundles_.size() &&
           pending_bundles_[matching_index]->version != observed.version) {
        ++matching_index;
    }
    if (matching_index < pending_bundles_.size()) {
        for (size_t index = 0; index < matching_index; ++index)
            pending_bundles_.pop_front();
        auto previous = std::move(current_bundle_);
        current_bundle_ = std::move(pending_bundles_.front());
        pending_bundles_.pop_front();
        if (previous &&
            previous->matcher.same_pattern(current_bundle_->period,
                                           current_bundle_->offsets)) {
            carry_policies(*previous, *current_bundle_, cached_progress_);
        }
        create_missing_policies(*current_bundle_);
        cached_progress_ = observed;
        mode_.record_pattern_version_activation();
        if (debug_logger_)
            debug_logger_->log_version_activation(current_bundle_->version);
        return;
    }
    cached_progress_ = observed;
}

std::optional<uint64_t> RecurringD2HGrantController::estimate_window_bytes(
    const TimingObservation& timing, D2HWindowClock::time_point close) {
    if (!timing.clean_open || !timing.issue.has_value() ||
        !timing.completion.has_value()) {
        return std::nullopt;
    }
    if (!(timing.open <= *timing.issue &&
          *timing.issue < *timing.completion && *timing.completion < close)) {
        return std::nullopt;
    }

    const auto transfer_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 *timing.completion - *timing.issue)
                                 .count();
    const auto window_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               close - timing.open)
                               .count();
    if (transfer_ns <= 0 || window_ns <= 0)
        return std::nullopt;

    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(timing.bytes) *
        static_cast<uint64_t>(window_ns);
    const unsigned __int128 estimate =
        numerator / static_cast<uint64_t>(transfer_ns);
    const uint64_t maximum = std::numeric_limits<uint64_t>::max();
    if (estimate > maximum)
        return maximum;
    return static_cast<uint64_t>(estimate);
}

void RecurringD2HGrantController::observe_progress(
    const D2HWindowProgressSnapshot& progress, D2HWindowClock::time_point now) {
    if (!current_bundle_ || progress.version != current_bundle_->version)
        return;

    // A stall since the previous poll leaves every observation in flight
    // untrustworthy at both ends: this poll's clock reading is an unknown
    // amount later than the boundary that produced the counter it reads.
    const bool after_gap = observation_gap_pending_;
    observation_gap_pending_ = false;
    if (after_gap) {
        for (auto& state : current_bundle_->windows) {
            if (state.timing.has_value())
                state.timing->clean_open = false;
        }
    }

    for (auto& state : current_bundle_->windows) {
        if (!state.timing.has_value() ||
            progress.counter < state.timing->absolute_close) {
            continue;
        }
        // window_ns is measured as (this poll's clock) - (the clock when the
        // window was first seen open).  That only measures the window if CLOSE
        // is observed at the boundary where it happens: a counter already past
        // absolute_close means later boundaries elapsed unseen while the drain
        // was elsewhere, and charging that time to the window inflates the
        // estimate without bound -- a 10 ms window observed 205 ms late yields
        // a 20x grant that is a guaranteed overrun into the next region.
        const bool close_observed_promptly =
            progress.counter == state.timing->absolute_close;
        const auto estimate = close_observed_promptly
            ? estimate_window_bytes(*state.timing, now)
            : std::nullopt;
        if (estimate.has_value()) {
            state.policy->observe_timing_estimate(state.timing->bytes, *estimate);
        }
        state.timing.reset();
    }

    const auto matched = current_bundle_->matcher.match(progress.counter);
    if (!matched.has_value())
        return;
    auto& state = current_bundle_->windows.at(matched->window_index);
    if (state.timing.has_value() &&
        state.timing->occurrence == matched->occurrence) {
        return;
    }

    bool clean_open = !after_gap;
    if (state.missed_open_occurrence.has_value()) {
        if (*state.missed_open_occurrence == matched->occurrence)
            clean_open = false;
        if (*state.missed_open_occurrence <= matched->occurrence)
            state.missed_open_occurrence.reset();
    }
    state.timing = TimingObservation{
        matched->occurrence,
        matched->absolute_end,
        now,
        clean_open,
        std::nullopt,
        std::nullopt,
        0,
    };
}

std::optional<D2HWindowAdmission> RecurringD2HGrantController::poll(
    D2HWindowAvailability availability) {
    reconcile_progress();
    const auto now = now_();
    if (!current_bundle_ || !cached_progress_.has_value() ||
        cached_progress_->version != current_bundle_->version) {
        return std::nullopt;
    }
    if (cached_progress_->counter == D2HWindowPackedProgressLayout::kCounterExhausted) {
        // The counter no longer advances, so no window can open or close:
        // return to batched draining until a new pattern version activates.
        if (mode_.record_pattern_exhausted()) {
            std::fprintf(stderr, "[d2h_window] warning=counter-exhausted version=%u\n",
                         static_cast<unsigned>(current_bundle_->version));
            std::fflush(stderr);
        }
        return std::nullopt;
    }

    observe_progress(*cached_progress_, now);
    const auto occurrence =
        current_bundle_->matcher.match(cached_progress_->counter);
    if (!occurrence.has_value())
        return std::nullopt;
    auto& state = current_bundle_->windows.at(occurrence->window_index);
    if (state.spent_occurrence == occurrence->occurrence)
        return std::nullopt;
    auto decision = state.policy->choose(
        current_bundle_->occurrence_base + occurrence->occurrence, availability);
    if (!decision.has_value())
        return std::nullopt;
    // observe_progress() has just opened or refreshed this occurrence's timing
    // observation, so it carries whether the drain reached the window on time.
    // Only a positively-known truncation clears the flag.  Suppressing overrun
    // evidence is the dangerous direction -- it lets grants keep growing -- so
    // an unexpectedly absent observation falls back to learning from it.
    decision->clean_occurrence =
        !state.timing.has_value() ||
        state.timing->occurrence != occurrence->occurrence ||
        state.timing->clean_open;
    return D2HWindowAdmission{
        current_bundle_->version,
        *occurrence,
        *decision,
    };
}

bool RecurringD2HGrantController::commit(
    const D2HWindowAdmission& admission, uint64_t actual_bytes) {
    if (!current_bundle_ || admission.version != current_bundle_->version ||
        actual_bytes > admission.decision.byte_limit) {
        return false;
    }
    const auto observed = progress_.load();
    if (observed.version != admission.version)
        return false;
    const auto matched = current_bundle_->matcher.match(observed.counter);
    if (!matched.has_value() ||
        matched->window_index != admission.window.window_index ||
        matched->occurrence != admission.window.occurrence) {
        return false;
    }
    auto& state = current_bundle_->windows.at(admission.window.window_index);
    if (state.spent_occurrence == admission.window.occurrence)
        return false;

    state.spent_occurrence = admission.window.occurrence;
    if (actual_bytes != 0 && state.timing.has_value() &&
        state.timing->occurrence == admission.window.occurrence) {
        state.timing->issue = now_();
        state.timing->bytes = actual_bytes;
    }
    if (debug_logger_ && actual_bytes != 0) {
        debug_logger_->log_issue(
            admission.version, admission.window, observed.counter, actual_bytes,
            admission.decision.minimum_record_probe());
    }
    return true;
}

void RecurringD2HGrantController::warn_record_granularity_stall(
    const D2HWindowAdmission& admission, uint64_t actual_bytes) noexcept {
    if (warned_record_granularity_stall_)
        return;
    warned_record_granularity_stall_ = true;
    std::fprintf(
        stderr,
        "[d2h_window] warning=record-granularity-stall version=%u window=%lu "
        "max_safe=%lu min_unsafe=%lu grant=%lu bytes=%lu available=%lu\n",
        static_cast<unsigned>(admission.version),
        static_cast<unsigned long>(admission.window.window_index),
        static_cast<unsigned long>(
            admission.decision.prior_max_safe.value_or(0)),
        static_cast<unsigned long>(
            admission.decision.prior_min_unsafe.value_or(0)),
        static_cast<unsigned long>(admission.decision.byte_limit),
        static_cast<unsigned long>(actual_bytes),
        static_cast<unsigned long>(admission.decision.full_grant_bytes));
    std::fflush(stderr);
}

void RecurringD2HGrantController::warn_cross_window_overrun(
    const D2HWindowAdmission& admission, uint64_t completion_counter) noexcept {
    if (warned_cross_window_overrun_)
        return;
    warned_cross_window_overrun_ = true;
    std::fprintf(
        stderr,
        "[d2h_window] warning=cross-window-overrun version=%u window=%lu "
        "occurrence=%lu close=%lu completion_counter=%lu\n",
        static_cast<unsigned>(admission.version),
        static_cast<unsigned long>(admission.window.window_index),
        static_cast<unsigned long>(admission.window.occurrence),
        static_cast<unsigned long>(admission.window.absolute_end),
        static_cast<unsigned long>(completion_counter));
    std::fflush(stderr);
}

void RecurringD2HGrantController::complete(
    const D2HWindowAdmission& admission, uint64_t actual_bytes) {
    const auto observed = progress_.load();
    const auto now = now_();
    if (observed.version != admission.version) {
        if (debug_logger_ && actual_bytes != 0) {
            debug_logger_->log_completion(
                admission.version, observed.counter,
                D2HWindowCompletionResult::VERSION_CHANGE_DISCARD);
        }
        if (current_bundle_ && current_bundle_->version == admission.version) {
            current_bundle_->windows.at(admission.window.window_index)
                .timing.reset();
        }
        return;
    }

    const bool overran = observed.counter >= admission.window.absolute_end;
    if (debug_logger_ && actual_bytes != 0) {
        debug_logger_->log_completion(
            admission.version, observed.counter,
            overran ? D2HWindowCompletionResult::OVERRUN
                    : D2HWindowCompletionResult::SUCCESS);
    }
    if (actual_bytes == 0 || !current_bundle_ ||
        current_bundle_->version != admission.version) {
        return;
    }

    auto& state = current_bundle_->windows.at(admission.window.window_index);
    const auto policy_observation = state.policy->observe(D2HWindowAttempt{
        current_bundle_->occurrence_base + admission.window.occurrence,
        actual_bytes,
        overran,
        admission.decision,
    });
    if (policy_observation.entered_record_granularity_stall)
        warn_record_granularity_stall(admission, actual_bytes);

    if (!overran) {
        if (state.timing.has_value() &&
            state.timing->occurrence == admission.window.occurrence &&
            state.timing->issue.has_value()) {
            state.timing->completion = now;
        }
        return;
    }

    state.timing.reset();
    const uint64_t next_open =
        current_bundle_->matcher.next_window_begin(admission.window);
    if (observed.counter < next_open)
        return;

    warn_cross_window_overrun(admission, observed.counter);
    const auto crossed = current_bundle_->matcher.match(observed.counter);
    if (crossed.has_value() &&
        (crossed->window_index != admission.window.window_index ||
         crossed->occurrence != admission.window.occurrence)) {
        current_bundle_->windows.at(crossed->window_index)
            .missed_open_occurrence = crossed->occurrence;
    }
}

}  // namespace ring
