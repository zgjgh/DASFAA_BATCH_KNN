#include "baselines.hpp"

#include "batch.hpp"
#include "top_k.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

#if defined(KNNBATCH_USE_FAISS) || defined(KNNBATCH_USE_NANOFLANN)
#include <future>
#endif

#ifdef KNNBATCH_USE_FAISS
#include <faiss/IndexFlat.h>
#include <omp.h>
#endif

#ifdef KNNBATCH_USE_NANOFLANN
#include <nanoflann.hpp>
#endif

namespace knnbatch {
namespace {

Neighbors scan(const Matrix& references, const float* query, std::size_t k) {
    detail::TopK neighbors(k, references.cols());
    for (std::size_t id = 0; id < references.rows(); ++id) {
        neighbors.offer_point(id, query, references.row(id));
    }
    return std::move(neighbors).sorted();
}

class IDistance {
public:
    IDistance(const Matrix& references, std::size_t partitions, std::uint64_t seed)
        : references_(references),
          centers_(fit_anchors(references, std::min(partitions, references.rows()), seed)),
          keys_(centers_.rows()) {
        for (std::size_t id = 0; id < references_.rows(); ++id) {
            const auto* point = references_.row(id);
            std::size_t closest = 0;
            double best_distance = std::numeric_limits<double>::infinity();
            for (std::size_t partition = 0; partition < centers_.rows(); ++partition) {
                const double distance = squared_distance(point, centers_.row(partition), centers_.cols());
                if (distance < best_distance) {
                    closest = partition;
                    best_distance = distance;
                }
            }
            keys_[closest].push_back({std::sqrt(best_distance), id});
        }
        for (auto& keys : keys_) {
            std::sort(keys.begin(), keys.end(), [](const Key& left, const Key& right) {
                return left.radius < right.radius;
            });
        }
    }

    Neighbors search(const float* query, std::size_t k) const {
        const double tolerance = (8.0 * references_.cols() + 16.0)
                               * std::numeric_limits<double>::epsilon();
        std::priority_queue<Cursor, std::vector<Cursor>, LargerBound> pending;
        std::vector<double> query_radii(keys_.size());
        auto enqueue = [&](std::size_t partition, std::size_t position, bool decreasing) {
            const double radius = keys_[partition][position].radius;
            const double query_radius = query_radii[partition];
            const double gap = std::max(0.0, std::abs(radius - query_radius)
                                            - tolerance * (radius + query_radius));
            pending.push({gap * gap, partition, position, decreasing});
        };

        // Each sorted partition stores the radial part of its iDistance keys.
        // The triangle bound grows outward from the query's radial key in both directions.
        for (std::size_t partition = 0; partition < keys_.size(); ++partition) {
            const auto& keys = keys_[partition];
            if (keys.empty()) {
                continue;
            }
            query_radii[partition] = std::sqrt(squared_distance(query, centers_.row(partition), centers_.cols()));
            const auto middle = std::lower_bound(keys.begin(), keys.end(), query_radii[partition],
                                                  [](const Key& key, double radius) {
                                                      return key.radius < radius;
                                                  });
            const auto position = static_cast<std::size_t>(middle - keys.begin());
            if (middle != keys.end()) {
                enqueue(partition, position, false);
            }
            if (position > 0) {
                enqueue(partition, position - 1, true);
            }
        }

        detail::TopK neighbors(k, references_.cols());
        while (!pending.empty() && pending.top().squared_bound <= neighbors.squared_bound() * (1.0 + tolerance)) {
            const Cursor cursor = pending.top();
            pending.pop();
            const auto& keys = keys_[cursor.partition];
            const auto id = keys[cursor.position].id;
            neighbors.offer_point(id, query, references_.row(id));
            if (cursor.decreasing && cursor.position > 0) {
                enqueue(cursor.partition, cursor.position - 1, true);
            } else if (!cursor.decreasing && cursor.position + 1 < keys.size()) {
                enqueue(cursor.partition, cursor.position + 1, false);
            }
        }
        return std::move(neighbors).sorted();
    }

private:
    struct Key {
        double radius;
        std::size_t id;
    };

    struct Cursor {
        double squared_bound;
        std::size_t partition;
        std::size_t position;
        bool decreasing;
    };

    struct LargerBound {
        bool operator()(const Cursor& left, const Cursor& right) const {
            return left.squared_bound > right.squared_bound;
        }
    };

    const Matrix& references_;
    Matrix centers_;
    std::vector<std::vector<Key>> keys_;
};

#if defined(KNNBATCH_USE_FAISS) || defined(KNNBATCH_USE_NANOFLANN)
template<class SearchRows>
void search_in_workers(std::size_t rows, std::size_t threads, const SearchRows& search_rows) {
    const auto workers = std::min(rows, threads);
    if (workers == 0) return;
    if (workers == 1) {
        search_rows(0, rows);
        return;
    }

    const auto chunk = rows / workers;
    const auto extra = rows % workers;
    std::vector<std::future<void>> tasks;
    tasks.reserve(workers);
    std::size_t first = 0;
    for (std::size_t worker = 0; worker < workers; ++worker) {
        const auto last = first + chunk + (worker < extra);
        tasks.push_back(std::async(std::launch::async, search_rows, first, last));
        first = last;
    }
    for (auto& task : tasks) {
        task.get();
    }
}
#endif

#ifdef KNNBATCH_USE_FAISS
class SingleOpenMpThread {
public:
    SingleOpenMpThread() : previous_count_(omp_get_max_threads()) {
        omp_set_num_threads(1);
    }
    ~SingleOpenMpThread() {
        omp_set_num_threads(previous_count_);
    }

private:
    int previous_count_;
};

std::vector<Neighbors> search_faiss(const faiss::IndexFlatL2& index, const Matrix& queries,
                                   std::size_t k, std::size_t threads) {
    std::vector<Neighbors> result(queries.rows());
    search_in_workers(queries.rows(), threads, [&](std::size_t first, std::size_t last) {
        const SingleOpenMpThread single_thread;
        std::vector<float> distances(k);
        std::vector<faiss::idx_t> ids(k);
        for (std::size_t i = first; i < last; ++i) {
            index.search(1, queries.row(i), static_cast<faiss::idx_t>(k),
                         distances.data(), ids.data());
            auto& row = result[i];
            row.reserve(k);
            for (std::size_t j = 0; j < k; ++j) {
                if (ids[j] < 0) {
                    throw std::runtime_error("FAISS did not return k finite neighbors");
                }
                row.push_back({static_cast<std::size_t>(ids[j]), distances[j]});
            }
        }
    });
    return result;
}
#endif

#ifdef KNNBATCH_USE_NANOFLANN
struct NanoflannPoints {
    const Matrix& references;

    std::size_t kdtree_get_point_count() const {
        return references.rows();
    }
    double kdtree_get_pt(std::size_t row, std::size_t column) const {
        return references.row(row)[column];
    }
    template<class Box> bool kdtree_get_bbox(Box&) const {
        return false;
    }
};

using NanoflannTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, NanoflannPoints, double, std::size_t>,
    NanoflannPoints, -1, std::size_t>;

struct NanoflannIndex {
    explicit NanoflannIndex(const Matrix& references)
        : points{references}, tree(static_cast<int>(references.cols()), points, {}) {}

    NanoflannPoints points;
    NanoflannTree tree;
};

std::vector<Neighbors> search_nanoflann(const NanoflannTree& tree, const Matrix& queries,
                                       std::size_t k, std::size_t threads) {
    std::vector<Neighbors> result(queries.rows());
    search_in_workers(queries.rows(), threads, [&](std::size_t first, std::size_t last) {
        std::vector<double> query(queries.cols());
        std::vector<double> distances(k);
        std::vector<std::size_t> ids(k);
        for (std::size_t i = first; i < last; ++i) {
            std::copy_n(queries.row(i), queries.cols(), query.begin());
            if (tree.knnSearch(query.data(), k, ids.data(), distances.data()) != k) {
                throw std::runtime_error("nanoflann did not return k neighbors");
            }
            auto& row = result[i];
            row.reserve(k);
            for (std::size_t j = 0; j < k; ++j) {
                row.push_back({ids[j], distances[j]});
            }
        }
    });
    return result;
}
#endif

}  // namespace

struct Baseline::Index {
    std::unique_ptr<IDistance> idistance;
#ifdef KNNBATCH_USE_FAISS
    std::unique_ptr<faiss::IndexFlatL2> faiss;
#endif
#ifdef KNNBATCH_USE_NANOFLANN
    std::unique_ptr<NanoflannIndex> nanoflann;
#endif
};

Baseline::Baseline(BaselineMethod method, const Matrix& references,
                   std::size_t partitions, std::uint64_t seed)
    : method_(method), references_(references), index_(std::make_unique<Index>()) {
    if (references.rows() == 0 || references.cols() == 0) {
        throw std::invalid_argument("baseline requires a nonempty reference matrix");
    }
    switch (method_) {
        case BaselineMethod::scan:
            break;
        case BaselineMethod::idistance:
            if (partitions == 0) {
                throw std::invalid_argument("iDistance requires at least one partition");
            }
            index_->idistance = std::make_unique<IDistance>(references, partitions, seed);
            break;
        case BaselineMethod::faiss:
#ifdef KNNBATCH_USE_FAISS
            if (references.cols() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                references.rows() > static_cast<std::size_t>(std::numeric_limits<faiss::idx_t>::max())) {
                throw std::length_error("reference matrix exceeds FAISS index limits");
            }
            index_->faiss = std::make_unique<faiss::IndexFlatL2>(static_cast<faiss::idx_t>(references.cols()));
            index_->faiss->add(static_cast<faiss::idx_t>(references.rows()), references.row(0));
            break;
#else
            throw std::invalid_argument("FAISS support requires KNNBATCH_USE_FAISS at build time");
#endif
        case BaselineMethod::nanoflann:
#ifdef KNNBATCH_USE_NANOFLANN
            if (references.cols() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::length_error("reference dimension exceeds nanoflann index limits");
            }
            index_->nanoflann = std::make_unique<NanoflannIndex>(references);
            break;
#else
            throw std::invalid_argument("nanoflann support requires KNNBATCH_USE_NANOFLANN at build time");
#endif
    }
}

Baseline::~Baseline() = default;

std::vector<Neighbors> Baseline::search(const Matrix& queries, std::size_t k,
                                        std::size_t threads) const {
    if (queries.cols() != references_.cols() || k == 0 || k > references_.rows() || threads == 0) {
        throw std::invalid_argument("invalid baseline query dimensions, neighbor count, or thread count");
    }
    switch (method_) {
#ifdef KNNBATCH_USE_FAISS
        case BaselineMethod::faiss:
            return search_faiss(*index_->faiss, queries, k, threads);
#endif
#ifdef KNNBATCH_USE_NANOFLANN
        case BaselineMethod::nanoflann:
            return search_nanoflann(index_->nanoflann->tree, queries, k, threads);
#endif
        case BaselineMethod::scan:
        case BaselineMethod::idistance: {
            if (threads != 1) {
                throw std::invalid_argument("scan and iDistance baselines are serial");
            }
            std::vector<Neighbors> result;
            result.reserve(queries.rows());
            for (std::size_t i = 0; i < queries.rows(); ++i) {
                if (method_ == BaselineMethod::scan) {
                    result.push_back(scan(references_, queries.row(i), k));
                } else {
                    result.push_back(index_->idistance->search(queries.row(i), k));
                }
            }
            return result;
        }
        default:
            throw std::logic_error("baseline backend is unavailable");
    }
}

}  // namespace knnbatch
