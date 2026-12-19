#include "d2h_window_pattern.h"
#include "d2h_window_progress_layout.h"

#include <stdexcept>

namespace ring {

D2HWindowPatternMatcher::D2HWindowPatternMatcher(uint64_t period,
                                                 std::vector<D2HWindowOffset> windows)
    : period_(period), windows_(std::move(windows)) {
    if (period_ == 0 || period_ >= D2HWindowPackedProgressLayout::kCounterLimit) {
        throw std::invalid_argument(
            "D2H window period must be in the packed counter domain");
    }
    if (windows_.empty()) {
        throw std::invalid_argument("D2H window pattern must not be empty");
    }
    uint64_t prior_end = 0;
    for (size_t index = 0; index < windows_.size(); ++index) {
        const auto& window = windows_[index];
        if (window.begin >= window.end || window.end > period_) {
            throw std::invalid_argument(
                "D2H windows must satisfy begin < end <= period");
        }
        if (index != 0 && window.begin < prior_end) {
            throw std::invalid_argument(
                "D2H windows must be sorted and non-overlapping");
        }
        prior_end = window.end;
    }
}

std::optional<D2HWindowOccurrence>
D2HWindowPatternMatcher::match(uint64_t counter) const noexcept {
    const uint64_t occurrence = counter / period_;
    const uint64_t phase = counter % period_;
    for (uint64_t index = 0; index < windows_.size(); ++index) {
        const auto& window = windows_[index];
        if (phase < window.begin)
            break;
        if (phase < window.end) {
            const uint64_t base = occurrence * period_;
            return D2HWindowOccurrence{
                index,
                occurrence,
                base + window.begin,
                base + window.end,
            };
        }
    }
    return std::nullopt;
}

bool D2HWindowPatternMatcher::same_pattern(
    uint64_t period, const std::vector<D2HWindowOffset>& windows) const noexcept {
    if (period != period_ || windows.size() != windows_.size())
        return false;
    for (size_t index = 0; index < windows_.size(); ++index) {
        if (windows[index].begin != windows_[index].begin ||
            windows[index].end != windows_[index].end) {
            return false;
        }
    }
    return true;
}

uint64_t D2HWindowPatternMatcher::next_window_begin(
    const D2HWindowOccurrence& window) const noexcept {
    if (window.window_index + 1 < windows_.size()) {
        const uint64_t base = window.occurrence * period_;
        return base + windows_[window.window_index + 1].begin;
    }
    return (window.occurrence + 1) * period_ + windows_.front().begin;
}

}  // namespace ring
