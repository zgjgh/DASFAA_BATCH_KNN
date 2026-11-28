#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0600
#endif

#include "profile.hpp"

#include <limits>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

#ifdef KNNBATCH_USE_ITT
#include <ittnotify.h>
#endif

namespace knnbatch {
namespace {

#ifdef KNNBATCH_USE_ITT
__itt_domain* search_domain() noexcept {
    static auto* domain = __itt_domain_create("knnbatch");
    return domain;
}
#endif

#if defined(__linux__)
struct CycleReading {
    std::uint64_t value;
    std::uint64_t enabled_time;
    std::uint64_t running_time;
};
#endif

} // namespace

SearchProfile::SearchProfile(bool collect_cycles) noexcept {
#ifdef KNNBATCH_USE_ITT
    static auto* task = __itt_string_handle_create("query search");
    auto* domain = search_domain();
#endif
    if (collect_cycles) start_cycle_counter();
#ifdef KNNBATCH_USE_ITT
    __itt_task_begin(domain, __itt_null, __itt_null, task);
#endif
    start_ = std::chrono::steady_clock::now();
}

SearchProfile::~SearchProfile() {
    stop();
}

SearchMetrics SearchProfile::stop() noexcept {
    if (!stopped_) {
        const auto finish = std::chrono::steady_clock::now();
#ifdef KNNBATCH_USE_ITT
        __itt_task_end(search_domain());
#endif
        stop_cycle_counter();
        metrics_.seconds = std::chrono::duration<double>(finish - start_).count();
        stopped_ = true;
    }
    return metrics_;
}

void SearchProfile::start_cycle_counter() noexcept {
#if defined(__linux__)
    perf_event_attr attributes{};
    attributes.size = sizeof(attributes);
    attributes.type = PERF_TYPE_HARDWARE;
    attributes.config = PERF_COUNT_HW_CPU_CYCLES;
    attributes.disabled = 1;
    attributes.exclude_kernel = 1;
    attributes.exclude_hv = 1;
    attributes.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    cycle_fd_ = static_cast<int>(::syscall(SYS_perf_event_open, &attributes,
                                          0, -1, -1, PERF_FLAG_FD_CLOEXEC));
    if (cycle_fd_ >= 0 && ::ioctl(cycle_fd_, PERF_EVENT_IOC_ENABLE, 0) != 0) {
        ::close(cycle_fd_);
        cycle_fd_ = -1;
    }
#elif defined(_WIN32)
    ULONG64 cycles;
    if (QueryThreadCycleTime(GetCurrentThread(), &cycles)) start_cycles_ = cycles;
#endif
}

void SearchProfile::stop_cycle_counter() noexcept {
#if defined(__linux__)
    if (cycle_fd_ < 0) return;
    ::ioctl(cycle_fd_, PERF_EVENT_IOC_DISABLE, 0);
    CycleReading reading{};
    const auto bytes = ::read(cycle_fd_, &reading, sizeof(reading));
    ::close(cycle_fd_);
    cycle_fd_ = -1;
    if (bytes != static_cast<ssize_t>(sizeof(reading)) ||
        reading.running_time == 0 || reading.running_time > reading.enabled_time) {
        return;
    }
    if (reading.running_time == reading.enabled_time) {
        metrics_.cycles = reading.value;
    } else {
        const long double scaled = static_cast<long double>(reading.value) *
                                   reading.enabled_time / reading.running_time;
        if (scaled < std::numeric_limits<std::uint64_t>::max()) {
            metrics_.cycles = static_cast<std::uint64_t>(scaled);
        }
    }
#elif defined(_WIN32)
    ULONG64 cycles;
    if (start_cycles_ && QueryThreadCycleTime(GetCurrentThread(), &cycles) && cycles >= *start_cycles_) {
        metrics_.cycles = cycles - *start_cycles_;
    }
#endif
}

} // namespace knnbatch
