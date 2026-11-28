#pragma once

#include "delta_tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace knnbatch::detail {

inline bool closer(const Neighbor& first, const Neighbor& second) {
    if (first.squared_distance != second.squared_distance) {
        return first.squared_distance < second.squared_distance;
    }
    return first.id < second.id;
}

class TopK {
public:
    TopK(std::size_t k, std::size_t dimensions)
        : k_(k), dimensions_(dimensions), float_limit_(dimensions) {
        entries_.reserve(k);
    }

    void offer_point(std::size_t id, const float* query, const float* reference) {
        if (float_bound_ < std::numeric_limits<float>::max()) {
            const float squared = squared_distance_float(query, reference, dimensions_);
            if (squared > float_bound_ && std::isfinite(squared)) return;
        }
        offer({id, knnbatch::squared_distance(query, reference, dimensions_)});
    }

    void offer(Neighbor candidate) {
        if (entries_.size() < k_) {
            entries_.push_back(candidate);
            std::push_heap(entries_.begin(), entries_.end(), closer);
        } else if (closer(candidate, entries_.front())) {
            std::pop_heap(entries_.begin(), entries_.end(), closer);
            entries_.back() = candidate;
            std::push_heap(entries_.begin(), entries_.end(), closer);
        } else {
            return;
        }
        if (entries_.size() == k_) {
            float_bound_ = float_limit_.upper(entries_.front().squared_distance);
        }
    }

    double squared_bound() const {
        return entries_.size() < k_ ? std::numeric_limits<double>::infinity()
                                    : entries_.front().squared_distance;
    }

    double bound() const { return std::sqrt(squared_bound()); }

    Neighbors sorted() && {
        std::sort_heap(entries_.begin(), entries_.end(), closer);
        return std::move(entries_);
    }

private:
    std::size_t k_;
    std::size_t dimensions_;
    FloatDistanceLimit float_limit_;
    double float_bound_ = std::numeric_limits<double>::infinity();
    Neighbors entries_;
};

}  // namespace knnbatch::detail
