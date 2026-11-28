#include "batch.hpp"
#include "kmeans.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace knnbatch {
namespace {

void validate_points(const Matrix& points) {
    if (points.rows() == 0 || points.cols() == 0) {
        throw std::invalid_argument("clustering requires a nonempty matrix");
    }
    for (std::size_t row = 0; row < points.rows(); ++row) {
        const float* values = points.row(row);
        if (!std::all_of(values, values + points.cols(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::invalid_argument("clustering requires finite coordinates");
        }
    }
}

detail::KMeans fit(const Matrix& points, std::size_t count, std::uint64_t seed,
                   std::size_t iterations) {
    if (count == 0 || count > points.rows() || iterations == 0) {
        throw std::invalid_argument("invalid anchor count or iteration limit");
    }
    validate_points(points);
    return detail::kmeans(points.rows(), points.cols(), count, seed, iterations,
                          [&](std::size_t i) { return points.row(i); });
}

std::size_t nearest_anchor(const DeltaTree::Projection& point,
                           const std::vector<DeltaTree::Projection>& anchors) {
    const auto distance = [&](std::size_t i) {
        return detail::squared_distance(point.data(), anchors[i].data(), point.size());
    };
    std::size_t nearest = 0;
    double best = distance(0);
    for (std::size_t i = 1; i < anchors.size(); ++i) {
        const double candidate = distance(i);
        if (candidate < best) {
            best = candidate;
            nearest = i;
        }
    }
    return nearest;
}

template <typename Search>
void search_clusters(std::size_t clusters, std::size_t threads, const Search& search) {
    if (threads <= 1) {
        for (std::size_t i = 0; i < clusters; ++i) {
            search(i);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::mutex error_mutex;
    std::exception_ptr error;
    const auto run = [&] {
        try {
            while (!stop.load(std::memory_order_relaxed)) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= clusters) {
                    return;
                }
                search(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
            stop.store(true, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    try {
        for (std::size_t i = 1; i < threads; ++i) {
            workers.emplace_back(run);
        }
        run();
    } catch (...) {
        stop.store(true, std::memory_order_relaxed);
        for (auto& worker : workers) {
            worker.join();
        }
        throw;
    }
    for (auto& worker : workers) {
        worker.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

}  // namespace

Matrix fit_anchors(const Matrix& initial, std::size_t count, std::uint64_t seed,
                   std::size_t iterations) {
    const auto fitted = fit(initial, count, seed, iterations);
    Matrix anchors(count, initial.cols());
    for (std::size_t i = 0; i < count; ++i) {
        const auto first = fitted.centers.data() + i * initial.cols();
        std::transform(first, first + initial.cols(), anchors.row(i),
                       [](double value) { return static_cast<float>(value); });
    }
    return anchors;
}

std::vector<double> fit_cluster_radii(const Matrix& points, std::size_t count,
                                      std::uint64_t seed, std::size_t iterations) {
    const auto fitted = fit(points, count, seed, iterations);
    std::vector<double> radii(count, 0.0);
    for (std::size_t row = 0; row < points.rows(); ++row) {
        const auto cluster = fitted.labels[row];
        const auto center = fitted.centers.data() + cluster * points.cols();
        const double squared = detail::squared_distance(points.row(row), center, points.cols());
        radii[cluster] = std::max(radii[cluster], squared);
    }
    for (double& radius : radii) {
        radius = std::sqrt(radius);
    }
    return radii;
}

BatchSearch::BatchSearch(const DeltaTree& tree, const Matrix& anchors) : tree_(tree) {
    if (anchors.rows() == 0 || anchors.cols() != tree_.dimensions()) {
        throw std::invalid_argument("anchors must match the reference dimensions");
    }
    anchors_.reserve(anchors.rows());
    for (std::size_t i = 0; i < anchors.rows(); ++i) {
        anchors_.push_back(tree_.project(anchors.row(i)));
    }
}

std::vector<Neighbors> BatchSearch::search(const Matrix& queries, std::size_t k,
                                           std::size_t threads) const {
    if (queries.cols() != tree_.dimensions()) {
        throw std::invalid_argument("query and reference dimensions differ");
    }
    if (k == 0 || k > tree_.size()) {
        throw std::invalid_argument("k must be between one and the reference count");
    }
    if (threads == 0) {
        throw std::invalid_argument("thread count must be positive");
    }

    std::vector<std::vector<std::size_t>> members(anchors_.size());
    std::vector<DeltaTree::Projection> projected;
    projected.reserve(queries.rows());
    for (std::size_t i = 0; i < queries.rows(); ++i) {
        projected.push_back(tree_.project(queries.row(i)));
        members[nearest_anchor(projected.back(), anchors_)].push_back(i);
    }

    std::vector<std::size_t> active;
    active.reserve(anchors_.size());
    for (std::size_t i = 0; i < anchors_.size(); ++i) {
        if (!members[i].empty()) {
            active.push_back(i);
        }
    }

    std::vector<Neighbors> results(queries.rows());
    search_clusters(active.size(), std::min(threads, active.size()), [&](std::size_t i) {
        const auto anchor = active[i];
        tree_.search_cluster(queries, projected, members[anchor], anchors_[anchor], k, results);
    });
    return results;
}

void BatchSearch::append(const Matrix& queries, std::size_t k, std::vector<Neighbors>& table,
                         std::size_t threads) const {
    if (!table.empty() && table.front().size() != k) {
        throw std::invalid_argument("k must match the result table");
    }
    auto results = search(queries, k, threads);
    table.insert(table.end(), std::make_move_iterator(results.begin()),
                 std::make_move_iterator(results.end()));
}

}  // namespace knnbatch
