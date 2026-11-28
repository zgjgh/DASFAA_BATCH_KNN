#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace knnbatch {

struct SearchMetrics {
    double seconds = 0.0;
    std::optional<std::uint64_t> cycles;
};

class SearchProfile {
public:
    // The native cycle counter covers the calling thread.
    explicit SearchProfile(bool collect_cycles = false) noexcept;
    ~SearchProfile();

    SearchProfile(const SearchProfile&) = delete;
    SearchProfile& operator=(const SearchProfile&) = delete;

    SearchMetrics stop() noexcept;

private:
    void start_cycle_counter() noexcept;
    void stop_cycle_counter() noexcept;

    std::chrono::steady_clock::time_point start_;
    SearchMetrics metrics_;
    bool stopped_ = false;

#if defined(__linux__)
    int cycle_fd_ = -1;
#elif defined(_WIN32)
    std::optional<std::uint64_t> start_cycles_;
#endif
};

} // namespace knnbatch
