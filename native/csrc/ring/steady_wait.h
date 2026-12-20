#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace ring {

// Waits until `ready` holds or `deadline` passes; returns whether it held.
// Never hands libstdc++ a far deadline: built without
// pthread_cond_clockwait (glibc < 2.30) it waits on the system clock, a
// steady_clock deadline near time_point::max() overflows there, every wait
// returns at once and the waiter spins on the mutex, starving the thread
// that would wake it.
template <class Predicate>
bool wait_until_steady(std::condition_variable& cv,
                       std::unique_lock<std::mutex>& lock,
                       std::chrono::steady_clock::time_point deadline,
                       Predicate ready) {
    constexpr auto kSlice = std::chrono::hours(24);
    while (!ready()) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        cv.wait_until(lock, deadline - now > kSlice ? now + kSlice : deadline);
    }
    return true;
}

// The deadline `timeout` from now, saturating at the clock's end.
inline std::chrono::steady_clock::time_point steady_deadline_after(
    std::chrono::steady_clock::duration timeout) {
    const auto now = std::chrono::steady_clock::now();
    return timeout >= std::chrono::steady_clock::time_point::max() - now
        ? std::chrono::steady_clock::time_point::max()
        : now + timeout;
}

}  // namespace ring
