#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace knnbatch {

class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols) : cols_(cols) {
        if (cols == 0 || rows > values_.max_size() / cols) {
            throw std::invalid_argument("invalid matrix shape");
        }
        values_.resize(rows * cols);
    }

    std::size_t rows() const noexcept { return values_.size() / cols_; }
    std::size_t cols() const noexcept { return cols_; }
    float* row(std::size_t i) noexcept { return values_.data() + i * cols_; }
    const float* row(std::size_t i) const noexcept { return values_.data() + i * cols_; }

    void append(const float* values) {
        values_.insert(values_.end(), values, values + cols_);
    }

private:
    std::size_t cols_;
    std::vector<float> values_;
};

inline double squared_distance(const float* x, const float* y, std::size_t dimensions) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < dimensions; ++i) {
        const double difference = static_cast<double>(x[i]) - static_cast<double>(y[i]);
        sum += difference * difference;
    }
    return sum;
}

namespace detail {

inline float squared_distance_float(const float* x, const float* y,
                                    std::size_t dimensions) noexcept {
    float sum = 0.0f;
#ifdef KNNBATCH_SIMD
#pragma omp simd reduction(+:sum)
#endif
    for (std::size_t i = 0; i < dimensions; ++i) {
        const float difference = x[i] - y[i];
        sum += difference * difference;
    }
    return sum;
}

// Upper bound on the float result for a pair within the double distance limit.
// The guard allows for subtraction, squaring and any SIMD reduction order.
// The absolute term covers underflow in the float kernel.
class FloatDistanceLimit {
public:
    explicit FloatDistanceLimit(std::size_t dimensions) noexcept {
        const double operations = 4 * (static_cast<double>(dimensions) + 4);
        relative_ = operations * std::numeric_limits<float>::epsilon();
        absolute_ = operations * std::numeric_limits<float>::min();
    }

    double upper(double squared_bound) const noexcept {
        if (relative_ > 0.5) return std::numeric_limits<double>::infinity();
        return squared_bound * (1.0 + relative_) + absolute_;
    }

private:
    double relative_;
    double absolute_;
};

} // namespace detail

} // namespace knnbatch
